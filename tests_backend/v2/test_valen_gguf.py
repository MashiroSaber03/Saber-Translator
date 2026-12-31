"""Offline unit tests for the pure-PyTorch Valen-Decision-1.5 Q8_0 GGUF loader."""

from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np
from PIL import Image
import pytest
import torch

from src.backend_v2.font_matching import valen_gguf


def _pack_q8_0(weight: np.ndarray) -> np.ndarray:
    """Reference GGML Q8_0 quantization: [float16 scale, int8[32] quants] per 32-element block."""
    w = np.asarray(weight, dtype=np.float32)
    out_features, in_features = w.shape
    assert in_features % 32 == 0
    n_blocks = in_features // 32
    blocks = w.reshape(out_features, n_blocks, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scales = (amax / 127.0).astype(np.float16)
    inv_scales = np.where(scales.astype(np.float32) > 0, 1.0 / scales.astype(np.float32), 0.0)
    quants = np.clip(np.round(blocks * inv_scales), -127, 127).astype(np.int8)
    packed = np.empty((out_features, n_blocks, 34), dtype=np.uint8)
    packed[:, :, :2] = scales.view(np.uint8)
    packed[:, :, 2:] = quants.view(np.uint8)
    return packed.reshape(out_features, n_blocks * 34)


def _reorder_v_heads(tensor: torch.Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int) -> torch.Tensor:
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1 :]
    reshaped = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return reshaped.permute(*perm).contiguous().reshape(*shape)


def test_q8_linear_and_embedding_match_fp32_reference():
    rng = np.random.default_rng(7)
    weight_np = rng.normal(0.0, 0.25, size=(64, 128)).astype(np.float32)
    bias_np = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)
    packed = _pack_q8_0(weight_np)

    q, s = valen_gguf.unpack_q8_0(packed, 64, 128)
    deq = valen_gguf.dequantize_q8_0(q, s, torch.float32).numpy()
    assert np.max(np.abs(deq - weight_np)) < 0.01

    layer = valen_gguf.Q8Linear(q, s, bias=torch.from_numpy(bias_np))
    x = torch.from_numpy(rng.normal(0.0, 0.5, size=(2, 5, 128)).astype(np.float32))
    actual = layer(x)
    ref_deq = torch.nn.functional.linear(x, torch.from_numpy(deq), torch.from_numpy(bias_np))
    ref = torch.nn.functional.linear(x, torch.from_numpy(weight_np), torch.from_numpy(bias_np))
    assert torch.equal(actual, ref_deq)
    assert torch.max(torch.abs(actual - ref)).item() < 0.05

    emb = valen_gguf.Q8Embedding(q, s, compute_dtype=torch.float32)
    ids = torch.tensor([[0, 5, 63], [12, 1, 7]], dtype=torch.long)
    emb_actual = emb(ids)
    emb_ref = torch.from_numpy(weight_np)[ids]
    assert torch.max(torch.abs(emb_actual - emb_ref)).item() < 0.01


def test_q8_v_head_unreorder_is_bit_exact():
    rng = np.random.default_rng(11)
    num_k, num_v_per_k, head_dim = 2, 2, 64
    rows = num_k * num_v_per_k * head_dim  # 256

    # Row-side (attn_gate / attn_qkv V slice)
    orig_row = torch.from_numpy(rng.normal(0.0, 0.3, size=(rows, 128)).astype(np.float32))
    q_orig, s_orig = valen_gguf.unpack_q8_0(_pack_q8_0(orig_row.numpy()), rows, 128)
    reordered_row = _reorder_v_heads(orig_row, 0, num_k, num_v_per_k, head_dim)
    q_re, s_re = valen_gguf.unpack_q8_0(_pack_q8_0(reordered_row.numpy()), rows, 128)
    q_inv, s_inv = valen_gguf.unreorder_q8_rows(q_re, s_re, num_k, num_v_per_k, head_dim)
    assert torch.equal(q_inv, q_orig)
    assert torch.equal(s_inv, s_orig)

    # Column-side (ssm_out, head_dim=64 = 2 Q8_0 blocks per head)
    orig_col = torch.from_numpy(rng.normal(0.0, 0.3, size=(64, rows)).astype(np.float32))
    qc_orig, sc_orig = valen_gguf.unpack_q8_0(_pack_q8_0(orig_col.numpy()), 64, rows)
    reordered_col = _reorder_v_heads(orig_col, 1, num_k, num_v_per_k, head_dim)
    qc_re, sc_re = valen_gguf.unpack_q8_0(_pack_q8_0(reordered_col.numpy()), 64, rows)
    qc_inv, sc_inv = valen_gguf.unreorder_q8_cols(qc_re, sc_re, num_k, num_v_per_k, head_dim)
    assert torch.equal(qc_inv, qc_orig)
    assert torch.equal(sc_inv, sc_orig)


def _write_synthetic_valen_gguf_pair(directory: Path) -> None:
    """Create a tiny valid 4-layer Valen-1.5 Q8_0 text GGUF + 2-layer vision F32 GGUF."""
    rng = np.random.default_rng(42)
    hidden = 64
    ff = 128
    n_layers = 4
    n_heads = 4
    n_kv = 2
    head_dim = 32
    rope_dim = 8
    conv_k = 4
    ssm_k_heads = 2
    ssm_v_heads = 4
    ssm_k_dim = 32
    ssm_v_dim = 32
    ssm_inner = ssm_v_heads * ssm_v_dim  # 128
    qk_dim = ssm_k_heads * ssm_k_dim * 2  # 128
    recurrent = [True, True, True, False]

    # Minimal valid byte-level vocab covering all 256 bytes + required Qwen3.5 special tokens.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    extra = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
    b2u = {byte: chr(code) for byte, code in zip(bs, cs)}
    tokens = [b2u[b] for b in range(256)]
    token_types = [1] * len(tokens)
    merges = []
    # Add a couple of deterministic merges so tokenizer builds cleanly.
    pair_tok = b2u[ord("a")] + b2u[ord("b")]
    tokens.append(pair_tok)
    token_types.append(1)
    merges.append(f"{b2u[ord('a')]} {b2u[ord('b')]}")
    specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    ]
    for sp in specials:
        tokens.append(sp)
        token_types.append(3)
    vocab_size = len(tokens)

    # --- Text GGUF ---
    tw = gguf.GGUFWriter(str(directory / "Valen-Decision-1.5-4B-Q8_0.gguf"), "valen")
    tw.add_uint32("valen.block_count", n_layers)
    tw.add_uint32("valen.context_length", 2048)
    tw.add_uint32("valen.embedding_length", hidden)
    tw.add_uint32("valen.feed_forward_length", ff)
    tw.add_uint32("valen.attention.head_count", n_heads)
    tw.add_uint32("valen.attention.head_count_kv", n_kv)
    tw.add_array("valen.rope.dimension_sections", [2, 1, 1, 0])
    tw.add_float32("valen.rope.freq_base", 10000.0)
    tw.add_float32("valen.attention.layer_norm_rms_epsilon", 1e-6)
    tw.add_uint32("valen.attention.key_length", head_dim)
    tw.add_uint32("valen.attention.value_length", head_dim)
    tw.add_uint32("valen.ssm.conv_kernel", conv_k)
    tw.add_uint32("valen.ssm.state_size", ssm_k_dim)
    tw.add_uint32("valen.ssm.group_count", ssm_k_heads)
    tw.add_uint32("valen.ssm.time_step_rank", ssm_v_heads)
    tw.add_uint32("valen.ssm.inner_size", ssm_inner)
    tw.add_array("valen.attention.recurrent_layers", recurrent)
    tw.add_uint32("valen.full_attention_interval", 4)
    tw.add_uint32("valen.rope.dimension_count", rope_dim)
    tw.add_string("valen.attention.mask", "bbox_blocks")
    tw.add_string("valen.decision.version", "1.5")
    tw.add_uint32("valen.mixer.layers", 2)
    tw.add_uint32("valen.mixer.width", 32)
    tw.add_uint32("valen.mixer.token_hidden", 8)
    tw.add_uint32("valen.mixer.channel_hidden", 64)
    tw.add_uint32("valen.grounding.hidden", 32)
    tw.add_uint32("valen.grounding.width", 16)
    tw.add_string("valen.execution", "shared_state")
    tw.add_string("valen.compiler.config", json.dumps({
        "valen_full_attention_mask": "bbox_blocks",
        "valen_max_length": 2048,
        "valen_media_kwargs": {"images_kwargs": {"size": {"longest_edge": 65536, "shortest_edge": 4096}}},
    }))
    tw.add_string("tokenizer.ggml.model", "gpt2")
    tw.add_string("tokenizer.ggml.pre", "qwen35")
    tw.add_array("tokenizer.ggml.tokens", tokens)
    tw.add_array("tokenizer.ggml.token_type", token_types)
    tw.add_array("tokenizer.ggml.merges", merges)
    tw.add_uint32("tokenizer.ggml.eos_token_id", tokens.index("<|im_end|>"))
    tw.add_uint32("tokenizer.ggml.padding_token_id", tokens.index("<|endoftext|>"))
    tw.add_bool("tokenizer.ggml.normalizer.nfc", True)
    tw.add_string(
        "tokenizer.chat_template",
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n'}}"
        "{% if message['content'] is string %}{{ message['content'] }}{% else %}"
        "{% for item in message['content'] %}{% if item['type'] == 'image' %}{{'<|vision_start|><|image_pad|><|vision_end|>'}}"
        "{% else %}{{ item['text'] }}{% endif %}{% endfor %}{% endif %}{{'<|im_end|>\\n'}}{% endfor %}",
    )

    def add_q8(name: str, out_d: int, in_d: int):
        w = rng.normal(0.0, 0.05, size=(out_d, in_d)).astype(np.float32)
        tw.add_tensor(name, _pack_q8_0(w), raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def add_f32(name: str, arr: np.ndarray):
        tw.add_tensor(name, arr.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    add_q8("token_embd.weight", vocab_size, hidden)
    add_f32("output_norm.weight", np.full((hidden,), 1.5))

    for i in range(n_layers):
        p = f"blk.{i}."
        add_f32(p + "attn_norm.weight", np.full((hidden,), 1.25))
        add_f32(p + "post_attention_norm.weight", np.full((hidden,), 0.75))
        add_q8(p + "ffn_gate.weight", ff, hidden)
        add_q8(p + "ffn_up.weight", ff, hidden)
        add_q8(p + "ffn_down.weight", hidden, ff)
        if recurrent[i]:
            add_q8(p + "attn_qkv.weight", qk_dim + ssm_inner, hidden)
            add_q8(p + "attn_gate.weight", ssm_inner, hidden)
            add_q8(p + "ssm_alpha.weight", ssm_v_heads, hidden)
            add_q8(p + "ssm_beta.weight", ssm_v_heads, hidden)
            add_q8(p + "ssm_out.weight", hidden, ssm_inner)
            add_f32(p + "ssm_conv1d.weight", rng.normal(0.0, 0.1, size=(qk_dim + ssm_inner, conv_k)))
            add_f32(p + "ssm_a", -np.exp(np.array([-0.5, -0.2, -0.7, -0.1], dtype=np.float32)))
            add_f32(p + "ssm_dt.bias", np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
            add_f32(p + "ssm_norm.weight", np.full((ssm_v_dim,), 2.0))
        else:
            add_q8(p + "attn_q.weight", n_heads * head_dim * 2, hidden)
            add_q8(p + "attn_k.weight", n_kv * head_dim, hidden)
            add_q8(p + "attn_v.weight", n_kv * head_dim, hidden)
            add_q8(p + "attn_output.weight", hidden, n_heads * head_dim)
            add_f32(p + "attn_q_norm.weight", np.full((head_dim,), 1.1))
            add_f32(p + "attn_k_norm.weight", np.full((head_dim,), 0.9))

    # Mixer head tensors
    mw, mth, mch = 32, 8, 64
    add_f32("head.input_norm.weight", np.ones((hidden,)))
    add_f32("head.input_norm.bias", np.zeros((hidden,)))
    add_f32("head.projection.weight", rng.normal(0.0, 0.1, size=(mw, hidden)))
    add_f32("head.projection.bias", np.zeros((mw,)))
    add_f32("head.roles", rng.normal(0.0, 0.05, size=(4, mw)))
    for b in range(2):
        add_f32(f"head.blocks.{b}.token_norm.weight", np.ones((mw,)))
        add_f32(f"head.blocks.{b}.token_norm.bias", np.zeros((mw,)))
        add_f32(f"head.blocks.{b}.token_mlp.0.weight", rng.normal(0.0, 0.1, size=(mth, 4)))
        add_f32(f"head.blocks.{b}.token_mlp.0.bias", np.zeros((mth,)))
        add_f32(f"head.blocks.{b}.token_mlp.2.weight", rng.normal(0.0, 0.1, size=(4, mth)))
        add_f32(f"head.blocks.{b}.token_mlp.2.bias", np.zeros((4,)))
        add_f32(f"head.blocks.{b}.channel_norm.weight", np.ones((mw,)))
        add_f32(f"head.blocks.{b}.channel_norm.bias", np.zeros((mw,)))
        add_f32(f"head.blocks.{b}.channel_mlp.0.weight", rng.normal(0.0, 0.1, size=(mch, mw)))
        add_f32(f"head.blocks.{b}.channel_mlp.0.bias", np.zeros((mch,)))
        add_f32(f"head.blocks.{b}.channel_mlp.2.weight", rng.normal(0.0, 0.1, size=(mw, mch)))
        add_f32(f"head.blocks.{b}.channel_mlp.2.bias", np.zeros((mw,)))
    add_f32("head.output.0.weight", np.ones((mw,)))
    add_f32("head.output.0.bias", np.zeros((mw,)))
    # Stored as 1D in Valen GGUF
    add_f32("head.output.1.weight", rng.normal(0.0, 0.1, size=(mw,)))
    add_f32("head.output.1.bias", np.zeros((1,)))
    # Grounding placeholder tensor to ensure unmapped-head accounting passes
    add_f32("grounding.decision_norm.weight", np.ones((hidden,)))

    tw.write_header_to_file()
    tw.write_kv_data_to_file()
    tw.write_tensors_to_file()
    tw.close()

    # --- Vision GGUF ---
    vh, vff, vheads, vblocks = 32, 64, 4, 2
    vw = gguf.GGUFWriter(str(directory / "vision-native-limits-F32.gguf"), "clip")
    vw.add_string("clip.projector_type", "qwen3vl_merger")
    vw.add_uint32("clip.vision.projection_dim", hidden)
    vw.add_uint32("clip.vision.image_size", 64)
    vw.add_uint32("clip.vision.patch_size", 16)
    vw.add_uint32("clip.vision.embedding_length", vh)
    vw.add_uint32("clip.vision.feed_forward_length", vff)
    vw.add_uint32("clip.vision.block_count", vblocks)
    vw.add_uint32("clip.vision.attention.head_count", vheads)
    vw.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    vw.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    vw.add_uint32("clip.vision.spatial_merge_size", 2)
    vw.add_array("clip.vision.is_deepstack_layers", [False] * vblocks)
    vw.add_uint32("clip.vision.image_min_pixels", 4096)

    def vadd(name: str, arr: np.ndarray):
        vw.add_tensor(name, arr.astype(np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

    vadd("v.patch_embd.weight", rng.normal(0.0, 0.05, size=(vh, 3, 16, 16)))
    vadd("v.patch_embd.weight.1", rng.normal(0.0, 0.05, size=(vh, 3, 16, 16)))
    vadd("v.patch_embd.bias", np.zeros((vh,)))
    vadd("v.position_embd.weight", rng.normal(0.0, 0.05, size=(16, vh)))
    vadd("v.post_ln.weight", np.ones((vh,)))
    vadd("v.post_ln.bias", np.zeros((vh,)))
    vadd("mm.0.weight", rng.normal(0.0, 0.05, size=(vh * 4, vh * 4)))
    vadd("mm.0.bias", np.zeros((vh * 4,)))
    vadd("mm.2.weight", rng.normal(0.0, 0.05, size=(hidden, vh * 4)))
    vadd("mm.2.bias", np.zeros((hidden,)))
    for b in range(vblocks):
        p = f"v.blk.{b}."
        vadd(p + "ln1.weight", np.ones((vh,)))
        vadd(p + "ln1.bias", np.zeros((vh,)))
        vadd(p + "ln2.weight", np.ones((vh,)))
        vadd(p + "ln2.bias", np.zeros((vh,)))
        vadd(p + "attn_qkv.weight", rng.normal(0.0, 0.05, size=(vh * 3, vh)))
        vadd(p + "attn_qkv.bias", np.zeros((vh * 3,)))
        vadd(p + "attn_out.weight", rng.normal(0.0, 0.05, size=(vh, vh)))
        vadd(p + "attn_out.bias", np.zeros((vh,)))
        vadd(p + "ffn_up.weight", rng.normal(0.0, 0.05, size=(vff, vh)))
        vadd(p + "ffn_up.bias", np.zeros((vff,)))
        vadd(p + "ffn_down.weight", rng.normal(0.0, 0.05, size=(vh, vff)))
        vadd(p + "ffn_down.bias", np.zeros((vh,)))

    vw.write_header_to_file()
    vw.write_kv_data_to_file()
    vw.write_tensors_to_file()
    vw.close()


def test_synthetic_gguf_loads_and_predicts_single_and_multi_question(tmp_path, monkeypatch):
    _write_synthetic_valen_gguf_pair(tmp_path)
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), "white").save(img_path)
    monkeypatch.setenv("SABER_VALEN_DEVICE", "cpu")

    assert valen_gguf.is_gguf_valen_dir(tmp_path)
    model, processor, info = valen_gguf.load_gguf_model(tmp_path)
    assert info["device"] == "cpu"
    assert "weights=q8_0" in info["precision"]
    assert "head=float32" in info["precision"]

    # Confirm zero meta tensors and exact norm / ssm_norm / A_log transforms.
    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())
    assert torch.allclose(model.backbone.language_model.norm.weight, torch.full((64,), 0.5))
    assert torch.allclose(model.backbone.language_model.layers[0].input_layernorm.weight, torch.full((64,), 0.25))
    assert torch.allclose(model.backbone.language_model.layers[0].linear_attn.norm.weight, torch.full((32,), 2.0))
    # ssm_a was [-0.5, -0.2, -0.7, -0.1] tiled (v0, v2, v1, v3) -> un-reordered (v0, v1, v2, v3) = [-0.5, -0.7, -0.2, -0.1]
    expected_a_log = torch.tensor([-0.5, -0.7, -0.2, -0.1], dtype=torch.float32)
    assert torch.allclose(model.backbone.language_model.layers[0].linear_attn.A_log, expected_a_log, atol=1e-5)
    assert model.backbone.visual.patch_embed.proj.weight.shape == (32, 3, 2, 16, 16)
    assert model.head.output[1].weight.shape == (1, 32)
    assert {p.dtype for p in model.head.parameters()} == {torch.float32}

    single_req = {
        "state": {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Evaluate font."},
            {"type": "image_url", "image_url": {"url": str(img_path)}},
        ]}]},
        "questions": {
            "weight": {"type": "score", "instructions": "Rate weight.", "criteria": ["thin", "regular", "bold"]},
        },
    }
    first = model.predict(single_req, processor=processor)
    second = model.predict(single_req, processor=processor)
    assert first == second
    ans = first["answers"]["weight"]
    assert ans["type"] == "score"
    assert abs(sum(ans["probabilities"].values()) - 1.0) < 1e-6

    multi_req = {
        "state": single_req["state"],
        "questions": {
            "weight": {"type": "score", "instructions": "Rate weight.", "criteria": ["thin", "regular", "bold"]},
            "serif": {"type": "score", "instructions": "Rate serif.", "criteria": ["none", "small", "strong"]},
        },
    }
    multi = model.predict(multi_req, processor=processor)
    assert set(multi["answers"]) == {"weight", "serif"}
    for item in multi["answers"].values():
        assert abs(sum(item["probabilities"].values()) - 1.0) < 1e-6
        assert 0.0 <= item["score"] <= 2.0
