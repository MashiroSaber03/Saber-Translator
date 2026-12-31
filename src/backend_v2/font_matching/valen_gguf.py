"""Pure-PyTorch loader and runtime for Valen-Decision-1.5 GGUF (Q8_0 text + F32 vision).

Runs inside Saber's existing ``--role valen`` subprocess using only ``torch``,
``transformers``, ``tokenizers``, ``gguf`` and ``numpy`` — no external llama.cpp
binary and no ``trust_remote_code`` execution.

The Mixer head, block-attention mask, shared-state compiler and answer decoding
follow the Apache-2.0 Valen-Decision-1.5 reference implementation:
https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import gguf
import numpy as np
from tokenizers import AddedToken, Tokenizer, decoders, models as tok_models, normalizers, pre_tokenizers, processors
import torch
from torch import nn
import torch.nn.functional as F
from transformers import (
    AttentionInterface,
    Qwen2TokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from transformers.masking_utils import AttentionMaskInterface, flash_attention_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Model,
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionRotaryEmbedding,
)

ATTENTION_NAME = "valen_block_bidirectional"
MASKS = ("causal", "block_bidirectional", "prefix_lm", "question_blocks", "bbox_blocks")
PREFIX_SEG, COMMON_SEG, PADDING_SEG = -1, 0, -2
_Q8_BLOCK_ELEMENTS = 32
_Q8_BLOCK_BYTES = 34  # float16 scale (2B) + int8[32] quants (32B)
_QWEN35_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_ATTENTION_REGISTERED = False

# Tokens marked special in the official Qwen3.5 / Valen-Decision-1.5 tokenizer_config.json.
_KNOWN_SPECIAL_TOKENS = frozenset({
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
})

# Fixed text-side candidate strings from Valen-Decision-1.5 schema.py.
_NOUL_TRUE_DESCRIPTION = "True / \u662f\uff1a\u6ee1\u8db3\u95ee\u9898\u4e2d\u7684\u6761\u4ef6\u3002"
_NOUL_FALSE_DESCRIPTION = "False / \u5426\uff1a\u4e0d\u6ee1\u8db3\u95ee\u9898\u4e2d\u7684\u6761\u4ef6\u3002"


def is_gguf_valen_dir(directory: Path | str) -> bool:
    """Return True when ``directory`` contains a Valen GGUF text + vision pair."""
    path = Path(directory)
    if (path / "config.json").is_file():
        return False
    return any(path.glob("*.gguf"))


def _resolve_gguf_pair(directory: Path) -> tuple[Path, Path]:
    vision = directory / "vision-native-limits-F32.gguf"
    if not vision.is_file():
        raise FileNotFoundError(f"Missing vision GGUF file in {directory}")
    texts = sorted(p for p in directory.glob("*.gguf") if p.name != vision.name)
    preferred = [p for p in texts if "Q8_0" in p.name]
    if preferred:
        return preferred[0], vision
    if len(texts) == 1:
        return texts[0], vision
    raise FileNotFoundError(f"Expected one Valen text GGUF file alongside {vision.name} in {directory}")


# ---------------------------------------------------------------------------
# Block attention (Valen-Decision-1.5 full-attention layers only)
# ---------------------------------------------------------------------------

def _register_block_attention() -> None:
    global _ATTENTION_REGISTERED
    if _ATTENTION_REGISTERED:
        return
    AttentionInterface.register(ATTENTION_NAME, _block_attention_forward)
    AttentionMaskInterface.register(ATTENTION_NAME, flash_attention_mask)
    _ATTENTION_REGISTERED = True


def _enable_block_attention(backbone: Qwen3_5Model) -> None:
    _register_block_attention()
    text = backbone.config.text_config
    if text._attn_implementation != ATTENTION_NAME:
        backbone._valen_kernel = text._attn_implementation
        text._attn_implementation = ATTENTION_NAME


def _segment_mask(segments: torch.Tensor, prefix: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Boolean ``[B, 1, L, L]``: prefix sees prefix; a question sees prefix, glue and itself."""
    length = segments.shape[1]
    positions = torch.arange(length, device=segments.device)
    valid_key = positions[None, None, :] < lengths[:, None, None]
    key_prefix = positions[None, None, :] < prefix[:, None, None]
    query_prefix = positions[None, :, None] < prefix[:, None, None]
    sq, sk = segments[:, :, None], segments[:, None, :]
    suffix_rule = key_prefix | (sk == COMMON_SEG) | (sk == sq)
    visible = torch.where(query_prefix, key_prefix, suffix_rule)
    visible = visible & valid_key
    visible[:, :, 0] |= ~visible.any(-1)
    return visible[:, None]


def _block_mask(prefix: torch.Tensor, lengths: torch.Tensor, length: int, causal_suffix: bool) -> torch.Tensor:
    positions = torch.arange(length, device=prefix.device)
    query, key = positions[None, :, None], positions[None, None, :]
    valid_key = key < lengths[:, None, None]
    in_prefix = query < prefix[:, None, None]
    suffix_rule = (key <= query) if causal_suffix else valid_key
    visible = torch.where(in_prefix, key < prefix[:, None, None], suffix_rule)
    return (visible & valid_key)[:, None]


def _dense_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    dropout: float,
    scaling: float | None,
) -> torch.Tensor:
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, 1)
        value = value.repeat_interleave(groups, 1)
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask.to(query.device), dropout_p=dropout, scale=scaling,
    )
    return output.transpose(1, 2).contiguous()


def _block_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    valen_prefix_lengths: torch.Tensor | None = None,
    valen_mask_mode: str = "block_bidirectional",
    valen_segments: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    batch, _, length, _ = query.shape
    if valen_prefix_lengths is None:
        raise ValueError("Block attention requires valen_prefix_lengths")
    prefix = valen_prefix_lengths.to(device=query.device, dtype=torch.long).reshape(-1)
    if prefix.numel() != batch:
        raise ValueError("valen_prefix_lengths must give one prefix length per row")
    if attention_mask is None:
        lengths = torch.full((batch,), length, device=query.device, dtype=torch.long)
    else:
        if attention_mask.ndim != 2:
            raise ValueError("Block attention expects a 2D padding mask")
        lengths = attention_mask.to(query.device).long().sum(-1)
    if bool(((prefix < 1) | (prefix > lengths)).any()):
        raise ValueError("Prefix lengths must lie within each row")
    if valen_mask_mode in ("question_blocks", "bbox_blocks"):
        if valen_segments is None:
            raise ValueError(f"{valen_mask_mode} requires valen_segments")
        segments = valen_segments.to(query.device)[:, :length]
        return _dense_sdpa(query, key, value, _segment_mask(segments, prefix, lengths), dropout, scaling), None
    if valen_mask_mode not in ("block_bidirectional", "prefix_lm"):
        raise ValueError(f"Unknown block mask mode: {valen_mask_mode!r}")
    causal_suffix = valen_mask_mode == "prefix_lm"
    return _dense_sdpa(query, key, value, _block_mask(prefix, lengths, length, causal_suffix), dropout, scaling), None


def _block_forward_kwargs(mask: str, branches: list[Any], device: torch.device) -> dict[str, Any]:
    if mask == "causal":
        return {}
    kwargs: dict[str, Any] = {
        "valen_prefix_lengths": torch.tensor([b.context_span[1] for b in branches], device=device),
        "valen_mask_mode": mask,
    }
    if mask in ("question_blocks", "bbox_blocks"):
        if any(getattr(b, "segments", None) is None for b in branches):
            raise ValueError(f"{mask} requires compiler segment ids (shared_state execution)")
        length = max(b.segments.numel() for b in branches)
        rows = []
        for branch in branches:
            segments = branch.segments
            if mask == "bbox_blocks":
                # Localization questions stay isolated; decision questions share one block.
                bbox = torch.tensor(branch.bbox_segments or (), dtype=segments.dtype)
                suffix = segments > COMMON_SEG
                segments = torch.where(suffix & ~torch.isin(segments, bbox), torch.ones_like(segments), segments)
            rows.append(F.pad(segments, (0, length - segments.numel()), value=PADDING_SEG))
        kwargs["valen_segments"] = torch.stack(rows).to(device)
    return kwargs


# ---------------------------------------------------------------------------
# Quantized Q8_0 layers (on-the-fly per-layer dequantization)
# ---------------------------------------------------------------------------

def unpack_q8_0(raw: np.ndarray, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack GGML Q8_0 raw bytes into ``(quants: int8[out, n_blk, 32], scales: fp16[out, n_blk, 1])``."""
    if in_features % _Q8_BLOCK_ELEMENTS != 0:
        raise ValueError(f"Q8_0 in_features must be divisible by 32, got {in_features}")
    n_blocks = in_features // _Q8_BLOCK_ELEMENTS
    expected = out_features * n_blocks * _Q8_BLOCK_BYTES
    flat = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if flat.size != expected:
        raise ValueError(f"Q8_0 byte size mismatch: got {flat.size}, expected {expected} for {(out_features, in_features)}")
    blocks = flat.reshape(out_features, n_blocks, _Q8_BLOCK_BYTES)
    scales_np = blocks[:, :, :2].copy().view(np.float16).reshape(out_features, n_blocks, 1)
    quants_np = blocks[:, :, 2:].view(np.int8).copy()
    return torch.from_numpy(quants_np), torch.from_numpy(scales_np)


def dequantize_q8_0(quants: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    out_features, n_blocks, block_size = quants.shape
    return (quants.to(dtype) * scales.to(dtype)).reshape(out_features, n_blocks * block_size)


def unreorder_v_heads(
    tensor: torch.Tensor,
    dim: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> torch.Tensor:
    """Invert llama.cpp ``_LinearAttentionVReorderBase._reorder_v_heads``.

    HF stores V heads grouped by K head: ``[num_k, num_v_per_k, head_dim]``.
    GGUF stores them tiled: ``[num_v_per_k, num_k, head_dim]``.
    """
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_v_per_k, num_k_heads, head_dim] + shape[dim + 1 :]
    reshaped = tensor.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return reshaped.permute(*perm).contiguous().reshape(*shape)


def unreorder_q8_rows(
    quants: torch.Tensor,
    scales: torch.Tensor,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-loss inverse V-head reorder along output rows (dim=0) of a Q8_0 matrix."""
    return (
        unreorder_v_heads(quants, 0, num_k_heads, num_v_per_k, head_dim),
        unreorder_v_heads(scales, 0, num_k_heads, num_v_per_k, head_dim),
    )


def unreorder_q8_cols(
    quants: torch.Tensor,
    scales: torch.Tensor,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-loss inverse V-head reorder along input columns (dim=1 blocks) of a Q8_0 matrix."""
    if head_dim % _Q8_BLOCK_ELEMENTS != 0:
        raise ValueError(f"Q8_0 column V-head reorder requires head_dim divisible by 32, got {head_dim}")
    blocks_per_head = head_dim // _Q8_BLOCK_ELEMENTS
    return (
        unreorder_v_heads(quants, 1, num_k_heads, num_v_per_k, blocks_per_head),
        unreorder_v_heads(scales, 1, num_k_heads, num_v_per_k, blocks_per_head),
    )


class Q8Linear(nn.Module):
    """Stores Q8_0 blocks (int8 + fp16 scale) and dequantizes per forward call."""

    def __init__(
        self,
        quants: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        out_features, n_blocks, block_size = quants.shape
        self.out_features = out_features
        self.in_features = n_blocks * block_size
        self.register_buffer("quants", quants.contiguous())
        self.register_buffer("scales", scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = (self.quants.to(x.dtype) * self.scales.to(x.dtype)).reshape(self.out_features, self.in_features)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


class Q8Embedding(nn.Module):
    """Stores Q8_0 token embeddings and dequantizes only the requested rows."""

    def __init__(self, quants: torch.Tensor, scales: torch.Tensor, compute_dtype: torch.dtype) -> None:
        super().__init__()
        vocab_size, n_blocks, block_size = quants.shape
        self.num_embeddings = vocab_size
        self.embedding_dim = n_blocks * block_size
        self.compute_dtype = compute_dtype
        self.register_buffer("quants", quants.contiguous())
        self.register_buffer("scales", scales.contiguous())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = self.quants.index_select(0, input_ids.reshape(-1))
        s = self.scales.index_select(0, input_ids.reshape(-1))
        values = (q.to(self.compute_dtype) * s.to(self.compute_dtype)).reshape(*input_ids.shape, self.embedding_dim)
        return values


# ---------------------------------------------------------------------------
# Decision Mixer head (matches Valen-Decision-1.5 heads.py)
# ---------------------------------------------------------------------------

class _RoleHead(nn.Module):
    def __init__(self, hidden_size: int, width: int) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, width)
        self.roles = nn.Parameter(torch.zeros(1, 4, width))

    def extract_features(self, hidden: torch.Tensor, branch: Any) -> torch.Tensor:
        spans = (getattr(branch, "context_span", None), getattr(branch, "instruction_span", None))
        cand_spans = getattr(branch, "candidate_spans", None)
        if any(s is None for s in spans) or not cand_spans or len(cand_spans) != len(branch.candidate_positions):
            raise ValueError("Role heads require compiler context, instruction and candidate spans")

        def pool(span: tuple[int, int]) -> torch.Tensor:
            start, end = span
            if not 0 <= start < end <= hidden.shape[1]:
                raise ValueError(f"Invalid role span: {span}")
            return hidden[0, start:end].float().mean(0)

        context, instruction = (pool(span) for span in spans)
        decision = hidden[0, branch.decision_position].float()
        return torch.stack([torch.stack((context, instruction, pool(span), decision)) for span in cand_spans])

    def project(self, features: torch.Tensor) -> torch.Tensor:
        return self.projection(self.input_norm(features.float())) + self.roles


class _MixerBlock(nn.Module):
    def __init__(self, width: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(width)
        self.token_mlp = nn.Sequential(nn.Linear(4, token_hidden), nn.GELU(), nn.Linear(token_hidden, 4))
        self.channel_norm = nn.LayerNorm(width)
        self.channel_mlp = nn.Sequential(nn.Linear(width, channel_hidden), nn.GELU(), nn.Linear(channel_hidden, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mlp(self.token_norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mlp(self.channel_norm(x))


class _MixerHead(_RoleHead):
    def __init__(self, hidden_size: int, width: int, layers: int, token_hidden: int, channel_hidden: int) -> None:
        super().__init__(hidden_size, width)
        self.blocks = nn.Sequential(*(_MixerBlock(width, token_hidden, channel_hidden) for _ in range(layers)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def score_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.project(features))[:, 2]).squeeze(-1)


# ---------------------------------------------------------------------------
# Shared-state compiler & response decoding (matches Valen-Decision-1.5)
# ---------------------------------------------------------------------------

def _candidates(question: Mapping[str, Any]) -> list[tuple[str, str]]:
    kind = question.get("type")
    if kind == "noul":
        return [("true", _NOUL_TRUE_DESCRIPTION), ("false", _NOUL_FALSE_DESCRIPTION)]
    if kind == "score":
        criteria = question["criteria"]
        if not isinstance(criteria, (list, tuple)) or not 2 <= len(criteria) <= 255:
            raise ValueError("Score criteria must be an ordered list of 2-255 descriptions")
        result = [(str(i), str(text)) for i, text in enumerate(criteria)]
    elif kind == "choice":
        criteria = question["criteria"]
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("Choice criteria must be a nonempty mapping")
        result = [(str(k), str(v)) for k, v in criteria.items()]
    else:
        raise ValueError(f"Unsupported question type for GGUF Valen runtime: {kind!r}")
    if any(not k or not v.strip() for k, v in result):
        raise ValueError("Candidate names and descriptions must be nonempty strings")
    return result


def _fold_noul_criteria(question: Mapping[str, Any]) -> dict[str, Any]:
    criteria = question.get("criteria")
    if question.get("type") != "noul" or not criteria:
        return dict(question)
    if not isinstance(criteria, dict) or set(criteria) != {"true", "false"}:
        raise ValueError("Noul criteria must define true and false")
    folded = {k: v for k, v in question.items() if k != "criteria"}
    folded["instructions"] = (
        f"{question['instructions']}\nTrue criterion: {criteria['true']}\nFalse criterion: {criteria['false']}"
    )
    return folded


@dataclass
class _Branch:
    inputs: dict[str, Any]
    candidate_positions: list[int]
    decision_position: int
    context_span: tuple[int, int]
    instruction_span: tuple[int, int]
    candidate_spans: list[tuple[int, int]]
    segments: torch.Tensor | None = None
    bbox_segments: tuple[int, ...] = ()
    sequence_length: int | None = None


@dataclass
class _CompiledQuestion:
    qid: str
    kind: str
    keys: list[str]
    descriptions: list[str]
    branches: list[_Branch]


@dataclass
class _CompiledState:
    questions: list[_CompiledQuestion]
    logical_tokens: int
    compute_tokens: int
    inputs: dict[str, Any]


class _SharedStateCompiler:
    def __init__(self, processor: Qwen3VLProcessor, max_length: int, media_kwargs: dict[str, Any]) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.media_kwargs = media_kwargs

    def _messages(self, state: Any) -> list[dict[str, Any]]:
        messages = [{"role": "user", "content": state}] if isinstance(state, str) else deepcopy(state["messages"])
        special_tokens = self.tokenizer.all_special_tokens
        for message in messages:
            if message["role"] not in {"user", "assistant", "system"}:
                raise ValueError("Unsupported state role")
            if isinstance(message["content"], str):
                message["content"] = [{"type": "text", "text": message["content"]}]
            for item in message["content"]:
                kind = item["type"]
                if kind == "text":
                    if any(t in item["text"] for t in special_tokens):
                        raise ValueError("Reserved tokenizer control token in state")
                    continue
                if kind != "image_url":
                    raise ValueError(f"Unsupported content type: {kind}")
                url = item["image_url"]["url"]
                if "://" in url:
                    raise ValueError("Remote media URLs are not supported in offline Valen GGUF inference")
                path = Path(url).resolve(strict=True)
                item.clear()
                item.update(type="image", path=str(path))
        return messages

    def compile(self, request: Mapping[str, Any]) -> _CompiledState:
        selected = []
        for qid, raw_question in request["questions"].items():
            question = _fold_noul_criteria(raw_question)
            pairs = _candidates(question)
            selected.append((qid, question, pairs))
        if not selected:
            raise ValueError("Request must contain at least one question")
        messages = self._messages(request["state"])
        base = dict(self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, return_dict=True,
            return_tensors="pt", processor_kwargs=dict(self.media_kwargs, return_metadata=True),
        ))
        base.pop("video_metadata", None)
        base_length = base["input_ids"].shape[1]
        suffix: list[int] = []
        segments: list[int] = []
        compiled: list[_CompiledQuestion] = []
        special_tokens = self.tokenizer.all_special_tokens

        def append(text: str, span: tuple[int, int] | None = None, segment: int = 0) -> tuple[int, int] | None:
            start = base_length + len(suffix)
            if span is None:
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                suffix.extend(ids)
                segments.extend([segment] * len(ids))
                return None
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            suffix.extend(encoded["input_ids"])
            segments.extend([segment] * len(encoded["input_ids"]))
            indices = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a < span[1] and b > span[0]]
            if not indices:
                raise ValueError("Empty token span for decision role")
            return start + indices[0], start + indices[-1] + 1

        append("<|im_start|>user\n")
        for index, (qid, question, pairs) in enumerate(selected):
            block = index + 1
            for value in [question["instructions"]] + [v for pair in pairs for v in pair]:
                if any(t in value for t in special_tokens):
                    raise ValueError("Reserved tokenizer control token in question/criteria")
            prefix = f"Question {index + 1}\nTask: {question['type']}\nQuestion: "
            instruction = append(
                prefix + question["instructions"] + "\nCandidates:\n",
                (len(prefix), len(prefix) + len(question["instructions"])),
                block,
            )
            positions: list[int] = []
            spans: list[tuple[int, int]] = []
            for key, description in pairs:
                cand_prefix = f"{key}: " if question["type"] != "score" else ""
                cand_span = append(
                    cand_prefix + description,
                    (len(cand_prefix), len(cand_prefix) + len(description)),
                    block,
                )
                assert cand_span is not None
                spans.append(cand_span)
                positions.append(base_length + len(suffix) - 1)
                append("\n", segment=block)
            assert instruction is not None
            branch = _Branch({}, positions, -1, (0, base_length), instruction, spans)
            compiled.append(_CompiledQuestion(
                qid, question["type"], [k for k, _ in pairs], [v for _, v in pairs], [branch],
            ))
        append("<|im_end|>\n<|im_start|>assistant\n")
        for index, question in enumerate(compiled):
            append(f"Question {index + 1} Decision:", segment=index + 1)
            question.branches[0].decision_position = base_length + len(suffix) - 1
            append("\n", segment=index + 1)
        length = base_length + len(suffix)
        if length > self.max_length:
            raise ValueError(f"Shared state: {length} tokens exceed max_length={self.max_length}; no truncation")
        inputs = dict(base)
        inputs["input_ids"] = torch.cat([base["input_ids"], base["input_ids"].new_tensor([suffix])], dim=1)
        inputs["attention_mask"] = torch.cat(
            [base["attention_mask"], base["attention_mask"].new_ones((1, len(suffix)))], dim=1,
        )
        if "mm_token_type_ids" in base:
            inputs["mm_token_type_ids"] = torch.cat(
                [base["mm_token_type_ids"], base["mm_token_type_ids"].new_zeros((1, len(suffix)))], dim=1,
            )
        row_segments = torch.tensor([PREFIX_SEG] * base_length + segments, dtype=torch.long)
        for question in compiled:
            branch = question.branches[0]
            branch.inputs = inputs
            branch.segments = row_segments
            branch.sequence_length = length
            branch.bbox_segments = ()
        return _CompiledState(compiled, length, length, inputs)


def _decode_answer(question: _CompiledQuestion, logits: torch.Tensor, temperature: float = 1.0) -> dict[str, Any]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Calibration temperature must be finite and positive")
    if logits.ndim != 1 or len(logits) != len(question.keys) or not torch.isfinite(logits).all():
        raise ValueError("Expected one finite logit per candidate")
    scores = logits.double()
    probs = ((scores - scores.max()) / temperature).softmax(-1).detach().cpu().tolist()
    total = sum(probs)
    probs = [p / total for p in probs]
    result: dict[str, Any] = {"type": question.kind}
    if question.kind == "noul":
        result["noul"] = probs[question.keys.index("true")]
        return result
    result["probabilities"] = dict(zip(question.keys, probs))
    mode = max(range(len(probs)), key=probs.__getitem__)
    if question.kind == "choice":
        result["choice"] = question.keys[mode]
        result["confidence"] = 1.0 if len(probs) == 1 else max(0.0, (max(probs) - 1 / len(probs)) / (1 - 1 / len(probs)))
    else:
        result["score"] = sum(i * p for i, p in enumerate(probs))
        result["legend"] = dict(zip(question.keys, question.descriptions))
        distance = sum(p * abs(i - mode) for i, p in enumerate(probs))
        uniform_mad = sum(abs(i - (len(probs) - 1) / 2) for i in range(len(probs))) / len(probs)
        result["confidence"] = max(0.0, 1.0 - distance / uniform_mad)
    return result


# ---------------------------------------------------------------------------
# Wrapper model exposing the same .predict() contract as native Valen
# ---------------------------------------------------------------------------

class ValenGGUFModel(nn.Module):
    model_name = "Valen"

    def __init__(
        self,
        backbone: Qwen3_5Model,
        head: _MixerHead,
        *,
        full_attention_mask: str,
        max_length: int,
        media_kwargs: dict[str, Any],
        backbone_autocast_dtype: torch.dtype | None,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head.float()
        self.full_attention_mask = full_attention_mask
        self.valen_max_length = max_length
        self.valen_media_kwargs = media_kwargs
        self.backbone_autocast_dtype = backbone_autocast_dtype
        self.compute_dtype = compute_dtype
        _enable_block_attention(self.backbone)

    @property
    def _device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def _hidden(self, inputs: dict[str, Any], branches: list[_Branch]) -> torch.Tensor:
        device = self._device
        kwargs = _block_forward_kwargs(self.full_attention_mask, branches, device)
        if self.backbone_autocast_dtype is not None and device.type == "cuda":
            context = torch.autocast(device_type="cuda", dtype=self.backbone_autocast_dtype)
        else:
            context = nullcontext()
        with context:
            return self.backbone(return_dict=True, **inputs, **kwargs).last_hidden_state

    def forward_state(self, state: _CompiledState) -> list[torch.Tensor]:
        if not state.questions:
            return []
        device = self._device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in state.inputs.items()}
        hidden = self._hidden(inputs, [state.questions[0].branches[0]])
        return [
            torch.cat([self.head.score_features(self.head.extract_features(hidden, branch)) for branch in q.branches])
            for q in state.questions
        ]

    @torch.inference_mode()
    def predict(self, request: Mapping[str, Any], *, temperature: float = 1.0, processor: Qwen3VLProcessor) -> dict[str, Any]:
        self.eval()
        request = request["request"] if "request" in request else request
        temp = request.get("temperature", temperature)
        compiler = _SharedStateCompiler(processor, self.valen_max_length, self.valen_media_kwargs)
        state = compiler.compile(request)
        logits = self.forward_state(state)
        answers = {
            q.qid: _decode_answer(q, z, temp[q.kind] if isinstance(temp, dict) else temp)
            for q, z in zip(state.questions, logits)
        }
        return {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": state.logical_tokens, "output_tokens": 0},
            "internal_usage": {"compute_tokens": state.compute_tokens},
        }


# ---------------------------------------------------------------------------
# GGUF reading, tokenizer reconstruction & weight loading
# ---------------------------------------------------------------------------

def _kv_contents(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return default
    return field.contents()


def _parse_merges(raw_merges: list[str]) -> list[tuple[str, str]]:
    result = []
    for entry in raw_merges:
        left, sep, right = entry.partition(" ")
        if not sep:
            raise ValueError(f"Malformed BPE merge entry in GGUF: {entry!r}")
        result.append((left, right))
    return result


def build_processor_from_gguf(text_reader: gguf.GGUFReader, vision_reader: gguf.GGUFReader) -> tuple[Qwen3VLProcessor, dict[str, int]]:
    tokens = _kv_contents(text_reader, "tokenizer.ggml.tokens")
    token_types = _kv_contents(text_reader, "tokenizer.ggml.token_type")
    merges_raw = _kv_contents(text_reader, "tokenizer.ggml.merges")
    if not tokens or not token_types or merges_raw is None:
        raise ValueError("GGUF text file is missing tokenizer metadata")
    if len(tokens) != len(token_types):
        raise ValueError("GGUF tokenizer tokens and token_type lengths differ")

    # Separate normal BPE vocabulary from added/control tokens while preserving exact IDs.
    vocab: dict[str, int] = {}
    added: list[tuple[int, str, int]] = []
    first_non_normal = None
    for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
        if ttype == 1 and first_non_normal is None:
            vocab[tok] = idx
        else:
            if first_non_normal is None:
                first_non_normal = idx
            added.append((idx, tok, int(ttype)))

    backend = Tokenizer(tok_models.BPE(
        vocab=vocab,
        merges=_parse_merges(merges_raw),
        dropout=None,
        unk_token=None,
        continuing_subword_prefix="",
        end_of_word_suffix="",
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=False,
    ))
    if _kv_contents(text_reader, "tokenizer.ggml.normalizer.nfc", True):
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=_QWEN35_PRETOKENIZE_REGEX, behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    backend.post_processor = processors.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    backend.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

    # Register every added token in strict ID order so IDs match GGUF verbatim.
    # Unused trailing padding slots (token_type == 5) are skipped once real added tokens end.
    added_objs = []
    expected_next = len(vocab)
    for idx, tok, ttype in added:
        if ttype == 5 and tok.startswith("[PAD"):
            continue
        if idx != expected_next:
            raise ValueError(f"Non-contiguous added token ID in GGUF tokenizer: got {idx} for {tok!r}, expected {expected_next}")
        is_special = (tok in _KNOWN_SPECIAL_TOKENS) or (ttype == 3 and tok.startswith("<|") and tok.endswith("|>"))
        added_objs.append(AddedToken(
            tok, single_word=False, lstrip=False, rstrip=False, normalized=False, special=is_special,
        ))
        expected_next += 1
    if added_objs:
        backend.add_tokens(added_objs)

    chat_template = _kv_contents(text_reader, "tokenizer.chat_template")
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        bos_token=None,
        unk_token=None,
        chat_template=chat_template,
        clean_up_tokenization_spaces=False,
        add_prefix_space=False,
        split_special_tokens=False,
        model_max_length=int(_kv_contents(text_reader, "valen.context_length", 262144)),
    )
    # Match Qwen3.5 / Valen-Decision-1.5 tokenizer_config.json exactly:
    # Qwen2TokenizerFast populates extra special tokens from additional_special_tokens
    # and the modality token attributes (tokenizers' AddedToken.special alone is ignored).
    special_map = {
        "image_token": "<|image_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_token": "<|audio_pad|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
    }
    tokenizer.add_special_tokens({"additional_special_tokens": list(special_map.values())})
    for attr, token in special_map.items():
        setattr(tokenizer, attr, token)

    min_pixels = int(_kv_contents(vision_reader, "clip.vision.image_min_pixels", 65536))
    image_processor = Qwen2VLImageProcessor(
        do_convert_rgb=True,
        do_normalize=True,
        do_rescale=True,
        do_resize=True,
        image_mean=list(_kv_contents(vision_reader, "clip.vision.image_mean", [0.5, 0.5, 0.5])),
        image_std=list(_kv_contents(vision_reader, "clip.vision.image_std", [0.5, 0.5, 0.5])),
        merge_size=int(_kv_contents(vision_reader, "clip.vision.spatial_merge_size", 2)),
        patch_size=int(_kv_contents(vision_reader, "clip.vision.patch_size", 16)),
        resample=3,
        rescale_factor=1.0 / 255.0,
        size={"shortest_edge": min_pixels, "longest_edge": 16777216},
        temporal_patch_size=2,
    )
    video_processor = Qwen3VLVideoProcessor(
        do_convert_rgb=True,
        do_normalize=True,
        do_rescale=True,
        do_resize=True,
        do_sample_frames=True,
        fps=2,
        image_mean=list(_kv_contents(vision_reader, "clip.vision.image_mean", [0.5, 0.5, 0.5])),
        image_std=list(_kv_contents(vision_reader, "clip.vision.image_std", [0.5, 0.5, 0.5])),
        max_frames=768,
        merge_size=int(_kv_contents(vision_reader, "clip.vision.spatial_merge_size", 2)),
        min_frames=4,
        patch_size=int(_kv_contents(vision_reader, "clip.vision.patch_size", 16)),
        resample=3,
        rescale_factor=1.0 / 255.0,
        return_metadata=False,
        size={"longest_edge": 25165824, "shortest_edge": 4096},
        temporal_patch_size=2,
    )
    processor = Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        chat_template=chat_template,
    )
    special_ids = {
        "image_token_id": tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        "video_token_id": tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        "vision_start_token_id": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        "vision_end_token_id": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    }
    return processor, special_ids


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parent_path, _, attr = name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr, module)


def _set_tensor(root: nn.Module, name: str, tensor: torch.Tensor) -> None:
    parent_path, _, attr = name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    current = getattr(parent, attr)
    if isinstance(current, nn.Parameter):
        if tuple(current.shape) != tuple(tensor.shape):
            raise ValueError(f"Shape mismatch for parameter {name}: got {tuple(tensor.shape)}, expected {tuple(current.shape)}")
        setattr(parent, attr, nn.Parameter(tensor.contiguous(), requires_grad=False))
    else:
        if tuple(current.shape) != tuple(tensor.shape):
            raise ValueError(f"Shape mismatch for buffer {name}: got {tuple(tensor.shape)}, expected {tuple(current.shape)}")
        parent.register_buffer(attr, tensor.contiguous())


def _tensor_pt_shape(tensor_info: Any) -> tuple[int, ...]:
    # GGUF stores dimensions in GGML order (innermost first), reversed from PyTorch.
    return tuple(int(d) for d in reversed(tensor_info.shape))


def _tensor_f32(tensor_info: Any) -> torch.Tensor:
    if tensor_info.tensor_type == gguf.GGMLQuantizationType.F32:
        arr = np.array(tensor_info.data, dtype=np.float32, copy=True)
        return torch.from_numpy(arr.reshape(_tensor_pt_shape(tensor_info)))
    if tensor_info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        out_features, in_features = _tensor_pt_shape(tensor_info)
        q, s = unpack_q8_0(tensor_info.data, out_features, in_features)
        return dequantize_q8_0(q, s, torch.float32)
    raise ValueError(f"Unsupported GGUF tensor type {tensor_info.tensor_type} for {tensor_info.name}")


def _tensor_q8(tensor_info: Any) -> tuple[torch.Tensor, torch.Tensor]:
    out_features, in_features = _tensor_pt_shape(tensor_info)
    if tensor_info.tensor_type != gguf.GGMLQuantizationType.Q8_0:
        raise ValueError(f"Expected Q8_0 tensor for {tensor_info.name}, got {tensor_info.tensor_type}")
    return unpack_q8_0(tensor_info.data, out_features, in_features)


def _choose_device(resident_weight_bytes: int) -> tuple[str, torch.dtype]:
    requested = os.environ.get("SABER_VALEN_DEVICE", "auto")
    if requested == "auto":
        if (
            torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            and torch.cuda.mem_get_info()[0] > resident_weight_bytes + 768 * 1024 ** 2
        ):
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested not in ("cuda", "mps", "cpu"):
        raise RuntimeError("invalid Valen device")
    compute_dtype = torch.bfloat16 if requested in ("cuda", "mps") else torch.float32
    return requested, compute_dtype


def load_gguf_model(directory: Path | str, weight_bytes: int = 0) -> tuple[ValenGGUFModel, Qwen3VLProcessor, dict[str, Any]]:
    """Load Valen-Decision-1.5 Q8_0 text GGUF + F32 vision GGUF into pure PyTorch."""
    import transformers

    model_dir = Path(directory)
    text_path, vision_path = _resolve_gguf_pair(model_dir)
    text_reader = None
    vision_reader = None
    text_tensors = None
    vision_tensors = None
    try:
        text_reader = gguf.GGUFReader(str(text_path), mode="r")
        vision_reader = gguf.GGUFReader(str(vision_path), mode="r")
        if _kv_contents(text_reader, "general.architecture") != "valen":
            raise ValueError("Text GGUF general.architecture must be 'valen'")
        if _kv_contents(vision_reader, "general.architecture") != "clip":
            raise ValueError("Vision GGUF general.architecture must be 'clip'")
        if _kv_contents(vision_reader, "clip.projector_type") != "qwen3vl_merger":
            raise ValueError("Vision GGUF clip.projector_type must be 'qwen3vl_merger'")

        processor, special_ids = build_processor_from_gguf(text_reader, vision_reader)
        compiler_cfg_raw = _kv_contents(text_reader, "valen.compiler.config", "{}")
        compiler_cfg = json.loads(compiler_cfg_raw) if isinstance(compiler_cfg_raw, str) else {}
        full_attention_mask = str(
            _kv_contents(text_reader, "valen.attention.mask")
            or compiler_cfg.get("valen_full_attention_mask", "bbox_blocks")
        )

        vocab_size = len(_kv_contents(text_reader, "tokenizer.ggml.tokens"))
        hidden_size = int(_kv_contents(text_reader, "valen.embedding_length"))
        intermediate_size = int(_kv_contents(text_reader, "valen.feed_forward_length"))
        num_layers = int(_kv_contents(text_reader, "valen.block_count"))
        num_heads = int(_kv_contents(text_reader, "valen.attention.head_count"))
        num_kv_heads = int(_kv_contents(text_reader, "valen.attention.head_count_kv"))
        head_dim = int(_kv_contents(text_reader, "valen.attention.key_length"))
        rope_dim = int(_kv_contents(text_reader, "valen.rope.dimension_count"))
        rope_sections = [int(x) for x in _kv_contents(text_reader, "valen.rope.dimension_sections")][:3]
        recurrent_flags = [bool(x) for x in _kv_contents(text_reader, "valen.attention.recurrent_layers")]
        num_k_heads = int(_kv_contents(text_reader, "valen.ssm.group_count"))
        num_v_heads = int(_kv_contents(text_reader, "valen.ssm.time_step_rank"))
        head_k_dim = int(_kv_contents(text_reader, "valen.ssm.state_size"))
        ssm_inner = int(_kv_contents(text_reader, "valen.ssm.inner_size"))
        head_v_dim = ssm_inner // num_v_heads
        num_v_per_k = num_v_heads // num_k_heads

        text_cfg = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": float(_kv_contents(text_reader, "valen.attention.layer_norm_rms_epsilon", 1e-6)),
            "max_position_embeddings": int(_kv_contents(text_reader, "valen.context_length", 262144)),
            "full_attention_interval": int(_kv_contents(text_reader, "valen.full_attention_interval", 4)),
            "layer_types": ["linear_attention" if flag else "full_attention" for flag in recurrent_flags],
            "linear_conv_kernel_dim": int(_kv_contents(text_reader, "valen.ssm.conv_kernel", 4)),
            "linear_key_head_dim": head_k_dim,
            "linear_num_key_heads": num_k_heads,
            "linear_num_value_heads": num_v_heads,
            "linear_value_head_dim": head_v_dim,
            "mamba_ssm_dtype": "float32",
            "attention_bias": False,
            "attn_output_gate": True,
            "hidden_act": "silu",
            "partial_rotary_factor": rope_dim / head_dim,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": rope_sections,
                "partial_rotary_factor": rope_dim / head_dim,
                "rope_theta": float(_kv_contents(text_reader, "valen.rope.freq_base", 10000000.0)),
                "rope_type": "default",
            },
            "tie_word_embeddings": True,
            "use_cache": False,
            "eos_token_id": int(_kv_contents(text_reader, "tokenizer.ggml.eos_token_id", 248046)),
            "pad_token_id": None,
        }

        vision_tensors = {t.name: t for t in vision_reader.tensors}
        pos_shape = _tensor_pt_shape(vision_tensors["v.position_embd.weight"])
        deepstack = [bool(x) for x in _kv_contents(vision_reader, "clip.vision.is_deepstack_layers", [])]
        vision_cfg = {
            "depth": int(_kv_contents(vision_reader, "clip.vision.block_count")),
            "hidden_size": int(_kv_contents(vision_reader, "clip.vision.embedding_length")),
            "intermediate_size": int(_kv_contents(vision_reader, "clip.vision.feed_forward_length")),
            "num_heads": int(_kv_contents(vision_reader, "clip.vision.attention.head_count")),
            "out_hidden_size": int(_kv_contents(vision_reader, "clip.vision.projection_dim")),
            "patch_size": int(_kv_contents(vision_reader, "clip.vision.patch_size")),
            "spatial_merge_size": int(_kv_contents(vision_reader, "clip.vision.spatial_merge_size")),
            "temporal_patch_size": 2,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [i for i, flag in enumerate(deepstack) if flag],
            "num_position_embeddings": pos_shape[0],
        }
        config = Qwen3_5Config(
            text_config=text_cfg,
            vision_config=vision_cfg,
            tie_word_embeddings=True,
            **special_ids,
        )

        # Estimate actual resident bytes (text stays Q8_0; vision is halved to BF16 on CUDA/MPS).
        text_file_bytes = text_path.stat().st_size
        vision_file_bytes = vision_path.stat().st_size
        estimated_cuda_bytes = text_file_bytes + vision_file_bytes // 2 + 64 * 1024 ** 2
        device_str, compute_dtype = _choose_device(estimated_cuda_bytes)
        device = torch.device(device_str)

        with torch.device("meta"):
            backbone = Qwen3_5Model(config)

        # Re-materialize non-persistent rotary buffers directly on CPU before loading.
        backbone.language_model.rotary_emb = Qwen3_5TextRotaryEmbedding(config.text_config)
        backbone.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(config.vision_config)

        # --- Text & Head tensors ---
        text_tensors = {t.name: t for t in text_reader.tensors}
        consumed_text: set[str] = set()

        def take_text(name: str):
            consumed_text.add(name)
            return text_tensors[name]

        # Embeddings (Q8_0 or F32)
        emb_info = take_text("token_embd.weight")
        if emb_info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            q, s = _tensor_q8(emb_info)
            _set_submodule(backbone, "language_model.embed_tokens", Q8Embedding(q, s, compute_dtype))
        else:
            emb = _tensor_f32(emb_info).to(compute_dtype)
            _set_tensor(backbone, "language_model.embed_tokens.weight", emb)

        # Final RMSNorm (Qwen3_5RMSNorm uses 1.0 + weight)
        _set_tensor(
            backbone,
            "language_model.norm.weight",
            (_tensor_f32(take_text("output_norm.weight")) - 1.0).to(compute_dtype),
        )

        # Decoder layers
        qk_dim = head_k_dim * num_k_heads * 2
        for layer_idx in range(num_layers):
            prefix = f"blk.{layer_idx}."
            target = f"language_model.layers.{layer_idx}."
            _set_tensor(
                backbone, target + "input_layernorm.weight",
                (_tensor_f32(take_text(prefix + "attn_norm.weight")) - 1.0).to(compute_dtype),
            )
            _set_tensor(
                backbone, target + "post_attention_layernorm.weight",
                (_tensor_f32(take_text(prefix + "post_attention_norm.weight")) - 1.0).to(compute_dtype),
            )
            for gguf_name, pt_name in (
                ("ffn_gate.weight", "mlp.gate_proj"),
                ("ffn_up.weight", "mlp.up_proj"),
                ("ffn_down.weight", "mlp.down_proj"),
            ):
                info = take_text(prefix + gguf_name)
                if info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                    q, s = _tensor_q8(info)
                    _set_submodule(backbone, target + pt_name, Q8Linear(q, s))
                else:
                    _set_tensor(backbone, target + pt_name + ".weight", _tensor_f32(info).to(compute_dtype))

            if recurrent_flags[layer_idx]:
                # Linear attention (GatedDeltaNet): invert V-head reordering cleanly.
                qkv_info = take_text(prefix + "attn_qkv.weight")
                if qkv_info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                    q, s = _tensor_q8(qkv_info)
                    if num_v_heads != num_k_heads:
                        q = torch.cat([q[:qk_dim], unreorder_v_heads(q[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)], dim=0)
                        s = torch.cat([s[:qk_dim], unreorder_v_heads(s[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)], dim=0)
                    _set_submodule(backbone, target + "linear_attn.in_proj_qkv", Q8Linear(q, s))
                else:
                    w = _tensor_f32(qkv_info)
                    if num_v_heads != num_k_heads:
                        w = torch.cat([w[:qk_dim], unreorder_v_heads(w[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)], dim=0)
                    _set_tensor(backbone, target + "linear_attn.in_proj_qkv.weight", w.to(compute_dtype))

                for gguf_name, pt_name, hdim in (
                    ("attn_gate.weight", "linear_attn.in_proj_z", head_v_dim),
                    ("ssm_alpha.weight", "linear_attn.in_proj_a", 1),
                    ("ssm_beta.weight", "linear_attn.in_proj_b", 1),
                ):
                    info = take_text(prefix + gguf_name)
                    if info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                        q, s = _tensor_q8(info)
                        if num_v_heads != num_k_heads:
                            q, s = unreorder_q8_rows(q, s, num_k_heads, num_v_per_k, hdim)
                        _set_submodule(backbone, target + pt_name, Q8Linear(q, s))
                    else:
                        w = _tensor_f32(info)
                        if num_v_heads != num_k_heads:
                            w = unreorder_v_heads(w, 0, num_k_heads, num_v_per_k, hdim)
                        _set_tensor(backbone, target + pt_name + ".weight", w.to(compute_dtype))

                out_info = take_text(prefix + "ssm_out.weight")
                if out_info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                    q, s = _tensor_q8(out_info)
                    if num_v_heads != num_k_heads:
                        q, s = unreorder_q8_cols(q, s, num_k_heads, num_v_per_k, head_v_dim)
                    _set_submodule(backbone, target + "linear_attn.out_proj", Q8Linear(q, s))
                else:
                    w = _tensor_f32(out_info)
                    if num_v_heads != num_k_heads:
                        w = unreorder_v_heads(w, 1, num_k_heads, num_v_per_k, head_v_dim)
                    _set_tensor(backbone, target + "linear_attn.out_proj.weight", w.to(compute_dtype))

                conv = _tensor_f32(take_text(prefix + "ssm_conv1d.weight"))
                if num_v_heads != num_k_heads:
                    conv = torch.cat([conv[:qk_dim], unreorder_v_heads(conv[qk_dim:], 0, num_k_heads, num_v_per_k, head_v_dim)], dim=0)
                _set_tensor(backbone, target + "linear_attn.conv1d.weight", conv.unsqueeze(1).to(compute_dtype))

                ssm_a = _tensor_f32(take_text(prefix + "ssm_a"))
                if num_v_heads != num_k_heads:
                    ssm_a = unreorder_v_heads(ssm_a, 0, num_k_heads, num_v_per_k, 1)
                # Keep A_log and dt_bias in FP32 to match mamba_ssm_dtype='float32'.
                _set_tensor(backbone, target + "linear_attn.A_log", torch.log(-ssm_a).float())

                dt_bias = _tensor_f32(take_text(prefix + "ssm_dt.bias"))
                if num_v_heads != num_k_heads:
                    dt_bias = unreorder_v_heads(dt_bias, 0, num_k_heads, num_v_per_k, 1)
                _set_tensor(backbone, target + "linear_attn.dt_bias", dt_bias.float())

                # Qwen3_5RMSNormGated uses weight directly (NO -1.0!).
                _set_tensor(
                    backbone, target + "linear_attn.norm.weight",
                    _tensor_f32(take_text(prefix + "ssm_norm.weight")).to(compute_dtype),
                )
            else:
                # Full attention layer (no RoPE permute for Qwen3.5).
                for gguf_name, pt_name in (
                    ("attn_q.weight", "self_attn.q_proj"),
                    ("attn_k.weight", "self_attn.k_proj"),
                    ("attn_v.weight", "self_attn.v_proj"),
                    ("attn_output.weight", "self_attn.o_proj"),
                ):
                    info = take_text(prefix + gguf_name)
                    if info.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                        q, s = _tensor_q8(info)
                        _set_submodule(backbone, target + pt_name, Q8Linear(q, s))
                    else:
                        _set_tensor(backbone, target + pt_name + ".weight", _tensor_f32(info).to(compute_dtype))
                for gguf_name, pt_name in (
                    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
                    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
                ):
                    _set_tensor(
                        backbone, target + pt_name,
                        (_tensor_f32(take_text(prefix + gguf_name)) - 1.0).to(compute_dtype),
                    )

        # Mixer decision head (strictly FP32).
        head = _MixerHead(
            hidden_size=hidden_size,
            width=int(_kv_contents(text_reader, "valen.mixer.width")),
            layers=int(_kv_contents(text_reader, "valen.mixer.layers")),
            token_hidden=int(_kv_contents(text_reader, "valen.mixer.token_hidden")),
            channel_hidden=int(_kv_contents(text_reader, "valen.mixer.channel_hidden")),
        )
        head_state = {}
        for name, info in text_tensors.items():
            if not name.startswith("head."):
                continue
            consumed_text.add(name)
            tensor = _tensor_f32(info).float()
            key = name.removeprefix("head.")
            if key == "roles" and tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            elif key == "output.1.weight" and tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            head_state[key] = tensor
        missing_head, unexpected_head = head.load_state_dict(head_state, strict=True)
        if missing_head or unexpected_head:
            raise ValueError(f"Head tensor mismatch: missing={missing_head}, unexpected={unexpected_head}")

        # Account for grounding.* tensors (bbox head is not used by font matching).
        for name in text_tensors:
            if name.startswith("grounding."):
                consumed_text.add(name)
        unmapped_text = sorted(set(text_tensors) - consumed_text)
        if unmapped_text:
            raise ValueError(f"Unmapped tensors in text GGUF: {unmapped_text[:10]}")

        # --- Vision tensors ---
        consumed_vision: set[str] = set()

        def take_vision(name: str):
            consumed_vision.add(name)
            return vision_tensors[name]

        patch0 = _tensor_f32(take_vision("v.patch_embd.weight"))
        patch1 = _tensor_f32(take_vision("v.patch_embd.weight.1"))
        _set_tensor(backbone, "visual.patch_embed.proj.weight", torch.stack([patch0, patch1], dim=2).to(compute_dtype))
        _set_tensor(backbone, "visual.patch_embed.proj.bias", _tensor_f32(take_vision("v.patch_embd.bias")).to(compute_dtype))
        _set_tensor(backbone, "visual.pos_embed.weight", _tensor_f32(take_vision("v.position_embd.weight")).to(compute_dtype))
        for gguf_name, pt_name in (
            ("v.post_ln.weight", "visual.merger.norm.weight"),
            ("v.post_ln.bias", "visual.merger.norm.bias"),
            ("mm.0.weight", "visual.merger.linear_fc1.weight"),
            ("mm.0.bias", "visual.merger.linear_fc1.bias"),
            ("mm.2.weight", "visual.merger.linear_fc2.weight"),
            ("mm.2.bias", "visual.merger.linear_fc2.bias"),
        ):
            _set_tensor(backbone, pt_name, _tensor_f32(take_vision(gguf_name)).to(compute_dtype))

        vision_blocks = int(_kv_contents(vision_reader, "clip.vision.block_count"))
        for b in range(vision_blocks):
            src = f"v.blk.{b}."
            dst = f"visual.blocks.{b}."
            for gguf_suffix, pt_suffix in (
                ("ln1.weight", "norm1.weight"),
                ("ln1.bias", "norm1.bias"),
                ("ln2.weight", "norm2.weight"),
                ("ln2.bias", "norm2.bias"),
                ("attn_qkv.weight", "attn.qkv.weight"),
                ("attn_qkv.bias", "attn.qkv.bias"),
                ("attn_out.weight", "attn.proj.weight"),
                ("attn_out.bias", "attn.proj.bias"),
                ("ffn_up.weight", "mlp.linear_fc1.weight"),
                ("ffn_up.bias", "mlp.linear_fc1.bias"),
                ("ffn_down.weight", "mlp.linear_fc2.weight"),
                ("ffn_down.bias", "mlp.linear_fc2.bias"),
            ):
                _set_tensor(backbone, dst + pt_suffix, _tensor_f32(take_vision(src + gguf_suffix)).to(compute_dtype))

        unmapped_vision = sorted(set(vision_tensors) - consumed_vision)
        if unmapped_vision:
            raise ValueError(f"Unmapped tensors in vision GGUF: {unmapped_vision[:10]}")
    finally:
        # Release Windows file mappings eagerly once tensors are copied out.
        text_tensors = None
        vision_tensors = None
        if text_reader is not None:
            text_reader.data = None
            del text_reader
        if vision_reader is not None:
            vision_reader.data = None
            del vision_reader
        import gc
        gc.collect()

    # Verify nothing remains on the meta device before moving.
    meta_params = [n for n, p in backbone.named_parameters() if p.is_meta]
    meta_buffers = [n for n, b in backbone.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(f"Unmaterialized meta tensors: params={meta_params[:5]}, buffers={meta_buffers[:5]}")

    backbone.to(device).eval()
    head.to(device).eval()
    if {p.dtype for p in head.parameters()} != {torch.float32}:
        raise RuntimeError("Valen GGUF head did not load in FP32")

    backbone_autocast = torch.bfloat16 if device.type == "cuda" and compute_dtype == torch.bfloat16 else None
    model = ValenGGUFModel(
        backbone,
        head,
        full_attention_mask=full_attention_mask,
        max_length=int(compiler_cfg.get("valen_max_length", 16384)),
        media_kwargs=dict(compiler_cfg.get("valen_media_kwargs") or {}),
        backbone_autocast_dtype=backbone_autocast,
        compute_dtype=compute_dtype,
    ).eval()
    dtype_name = str(compute_dtype).removeprefix("torch.")
    info = {
        "device": str(device),
        "precision": f"weights=q8_0,vision={dtype_name},backbone={dtype_name},head=float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    return model, processor, info
