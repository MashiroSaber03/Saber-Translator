"""Headless FLUX.3 workflow in a Saber child process."""

from hashlib import file_digest, sha256
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from src.shared.model_catalog import FLUX3_MODEL, installed_root


PROMPT = (
    "Remove the printed lettering, captions, reading annotations, and their outlines. "
    "Reconstruct the artwork behind the text by continuing nearby lines, screentone, and textures. "
    "Preserve the original colors or monochrome tones, panel borders, speech balloon outlines, "
    "characters, and objects. Leave the repaired areas free of text."
)
SEED = 42
STEPS = 8
TEXT_ENCODER = "qwen3vl_4b_int8_convrot.safetensors"
CODE_ARCHIVES = tuple(file for file in FLUX3_MODEL.files if file.path.endswith(".zip"))


def inference_device(torch):
    if torch.version.cuda is None:
        return torch.device("cpu")
    if torch.version.cuda != "13.0" or not torch.cuda.is_available():
        raise RuntimeError("FLUX.3 GPU 版需要可用的 CUDA 13.0 PyTorch 和兼容的 NVIDIA 驱动")
    return torch.device("cuda", torch.cuda.current_device())


def extract_code(weights: Path, directory: Path) -> list[Path]:
    directories = []
    for package in CODE_ARCHIVES:
        name = Path(package.path).name
        with (weights / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != package.sha256:
                raise ValueError(f"FLUX.3 {name} 校验不匹配，请在模型管理中修复")
            stream.seek(0)
            with ZipFile(stream) as archive:
                directories.append(directory / archive.infolist()[0].filename.split("/", 1)[0])
                archive.extractall(directory)
    return directories


def load_gguf(directory):
    spec = importlib.util.spec_from_file_location(
        "comfyui_gguf", directory / "__init__.py", submodule_search_locations=[str(directory)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()


def load_text_encoder(path, device, torch, nodes):
    if os.name != "nt":
        clip, = nodes.CLIPLoader().load_clip(path.name, type="flux3", device=device)
        return clip

    import folder_paths
    from comfy import sd, storage, utils
    from comfy_aimdo import control

    # Keep the checkpoint backed by its file on Windows. AIMDO initializes the
    # mapping library separately from its device allocator.
    if not control.init(implementation="cuda"):
        raise RuntimeError("Unable to initialize ComfyUI's read-only model loader")
    state, metadata = utils.load_safetensors(path)
    storage.annotate_state_dict(state, path)
    state, _ = utils.convert_old_quants(state, metadata=metadata)
    cpu = torch.device("cpu")
    model_options = {"load_device": cpu, "offload_device": cpu} if device == "cpu" else {}
    return sd.load_text_encoder_state_dicts(
        [state], embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=sd.CLIPType.FLUX3, model_options=model_options,
    )


def encode_prompt(weights, device, torch, nodes):
    path = weights / TEXT_ENCODER
    encoder = path.stat()
    identity = (
        PROMPT, device, str(torch.__version__), tuple(file.sha256 for file in CODE_ARCHIVES),
        encoder.st_dev, encoder.st_ino, encoder.st_size, encoder.st_mtime_ns,
    )
    fingerprint = sha256(repr(identity).encode("utf-8")).hexdigest()[:20]
    cache = weights / ".cache" / f"prompt-{fingerprint}.pt"
    try:
        return torch.load(cache, map_location="cpu", weights_only=True), True
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError):
        pass

    clip = load_text_encoder(path, device, torch, nodes)
    conditioning, = nodes.CLIPTextEncode().encode(clip, PROMPT)
    try:
        cache.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="prompt-", dir=cache.parent) as temporary:
            output = Path(temporary) / "conditioning.pt"
            torch.save(conditioning, output)
            output.replace(cache)
    except (OSError, RuntimeError):
        logging.debug("Unable to store FLUX.3 prompt conditioning", exc_info=True)
    return conditioning, False


def run_page(directory: Path) -> None:
    booted = perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    device = inference_device(torch)
    use_cuda = device.type == "cuda"
    gib = 1024 ** 3
    total = torch.cuda.get_device_properties(device).total_memory if use_cuda else 0
    weights = installed_root("flux3") / FLUX3_MODEL.directory
    comfy_directory, gguf_directory = extract_code(weights, directory)
    # Use ordinary ComfyUI model management in this headless process. Dynamic
    # VRAM depends on extra initialization in the standalone ComfyUI server.
    sys.argv[1:] = [
        "--disable-dynamic-vram",
        "--disable-async-offload", "--disable-pinned-memory", "--preview-method", "none",
    ]
    if use_cuda:
        sys.argv.extend(("--lowvram", "--disable-smart-memory"))
        if total <= 8 * gib:
            # Leave room for denoising activations before loading quantized weights.
            sys.argv.extend(("--reserve-vram", "1.5"))
    else:
        sys.argv.append("--cpu")
    sys.path.insert(0, str(comfy_directory))
    import comfy.options
    comfy.options.enable_args_parsing()

    import numpy as np
    from PIL import Image
    import comfy.model_base
    from comfy import model_management
    from comfy_extras.nodes_edit_model import ReferenceLatent
    from comfy_extras.nodes_flux import EmptyFlux2LatentImage
    import folder_paths
    import nodes

    loader = load_gguf(gguf_directory)
    for category in ("diffusion_models", "text_encoders", "vae"):
        folder_paths.add_model_folder_path(category, str(weights), is_default=True)

    started = perf_counter()
    text_device = "cpu"
    if use_cuda:
        free, _ = torch.cuda.mem_get_info(device)
        text_device = "cpu" if free < 8 * gib else "default"
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        positive, prompt_cached = encode_prompt(weights, text_device, torch, nodes)
        conditioning_seconds = perf_counter() - started
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        negative, = nodes.ConditioningZeroOut().zero_out(positive)
        vae, = nodes.VAELoader().load_vae("flux2-vae.safetensors")
        with Image.open(directory / "source.png") as source:
            original_size = source.size
            # Bound latent size while retaining the entire page and aspect ratio.
            pixel_limit = 768 ** 2 if total <= 8 * gib else 1024 ** 2
            scale = min(1.0, math.sqrt(pixel_limit / (source.width * source.height)), 1536 / max(source.size))
            width, height = (max(1, round(side * scale)) for side in source.size)
            with source.resize((width, height), Image.Resampling.LANCZOS) as scaled:
                pixels = np.asarray(scaled, dtype=np.float32) / 255.0
        pad_width, pad_height = (-width) % 16, (-height) % 16
        pixels = np.pad(pixels, ((0, pad_height), (0, pad_width), (0, 0)), mode="edge")
        aligned_width, aligned_height = width + pad_width, height + pad_height
        image = torch.from_numpy(pixels).unsqueeze(0)
        # ComfyUI's regular VAE path already falls back to tiles on CUDA OOM.
        reference, = nodes.VAEEncode().encode(vae, image)
        positive, = ReferenceLatent.execute(positive, reference).result
        empty, = EmptyFlux2LatentImage.execute(aligned_width, aligned_height).result
        model_management.unload_all_models()
        model_management.soft_empty_cache()

        model, = loader.load_unet("flux3_image_klein_saber_Q4_K_M.gguf")
        if not isinstance(model.model, comfy.model_base.Flux3) or not model.model.diffusion_model.flow_map:
            raise RuntimeError("GGUF did not load as native Flux3 with flow_map enabled")
        sampling_started = perf_counter()
        latent, = nodes.KSampler().sample(model, SEED, STEPS, 1.0, "euler", "simple", positive, negative, empty, 1.0)
        model_management.synchronize()
        sampling_seconds = perf_counter() - sampling_started
        del model
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        decoded, = nodes.VAEDecode().decode(vae, latent)
        tile = decoded[0, :height, :width].to(dtype=torch.float32, device="cpu")
        output = (tile.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        with Image.fromarray(output) as cropped, cropped.resize(original_size, Image.Resampling.LANCZOS) as restored:
            restored.save(directory / "result.png")
    metrics = {
        "model": "Flux3",
        "flow_map": True,
        "device": torch.cuda.get_device_name(device) if use_cuda else "CPU",
        "encoder": text_device,
        "width": aligned_width,
        "height": aligned_height,
        "initializationSeconds": round(started - booted, 2),
        "conditioningSeconds": round(conditioning_seconds, 2),
        "promptCached": prompt_cached,
        "samplingSteps": STEPS,
        "samplingSeconds": round(sampling_seconds, 2),
        "seconds": round(perf_counter() - started, 2),
    }
    if use_cuda:
        metrics["allocatedMiB"] = round(torch.cuda.max_memory_allocated(device) / 1024 ** 2)
        metrics["reservedMiB"] = round(torch.cuda.max_memory_reserved(device) / 1024 ** 2)
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
