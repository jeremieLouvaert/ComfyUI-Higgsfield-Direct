"""
ComfyUI Higgsfield Direct - Multi-model image & video generation via Higgsfield API.

Direct access to curated Higgsfield generative models (Soul 2.0, Seedream 4, Reve,
Kling 2.1, Seedance, DOP) using your own Higgsfield API key.

Features:
  - Text-to-image generation with multiple models
  - Image-to-image editing (Seedream edit)
  - Image-to-video generation (Kling, Seedance, DOP) with native ComfyUI VIDEO output
  - Reference image upload (Soul ID character consistency)
  - Direct API billing via your own Higgsfield account (no middleman markup)
  - cache_key output for Hash Vault compatibility
"""

import os
import io
import time
import json
import hashlib
import inspect
import tempfile
import threading
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    import higgsfield_client
    HAS_HF = True
except ImportError:
    higgsfield_client = None
    HAS_HF = False

# Native ComfyUI VIDEO type. Prefer comfy_api.latest.InputImpl.VideoFromFile,
# falling back to comfy_api.input_impl.VideoFromFile on older builds.
try:
    from comfy_api.latest import InputImpl as _ComfyInputImpl
    VideoFromFile = _ComfyInputImpl.VideoFromFile
    HAS_VIDEO_TYPE = True
except (ImportError, AttributeError):
    try:
        from comfy_api.input_impl import VideoFromFile
        HAS_VIDEO_TYPE = True
    except ImportError:
        VideoFromFile = None
        HAS_VIDEO_TYPE = False

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

CATEGORY = "AKURATE/Higgsfield"

# Model registry: id -> {name, type, supports}
TEXT_TO_IMAGE_MODELS = {
    "higgsfield-ai/soul/standard": "Soul 2.0 (Photorealistic)",
    "reve/text-to-image": "Reve (Text-to-Image)",
    "bytedance/seedream/v4/text-to-image": "Seedream 4 (ByteDance)",
}

IMAGE_EDIT_MODELS = {
    "bytedance/seedream/v4/edit": "Seedream 4 Edit (ByteDance)",
}

IMAGE_TO_VIDEO_MODELS = {
    "higgsfield-ai/dop/preview": "DOP Preview (Higgsfield)",
    "bytedance/seedance/v1/pro/image-to-video": "Seedance Pro (ByteDance)",
    "kling-video/v2.1/pro/image-to-video": "Kling 2.1 Pro (Video)",
}

ASPECT_RATIOS = [
    "1:1", "2:3", "3:2", "3:4", "4:3",
    "4:5", "5:4", "9:16", "16:9", "21:9",
]

RESOLUTIONS = ["1K", "2K", "4K"]

VIDEO_DURATIONS = ["5", "10", "15"]

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "webm", "mov"}

DEFAULT_IMAGE_TIMEOUT = 300.0
DEFAULT_VIDEO_TIMEOUT = 600.0

_ENV_CREDENTIAL_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# API KEY RESOLUTION
# ---------------------------------------------------------------------------

def _resolve_api_key(api_key_input="", api_secret_input=""):
    """Resolve Higgsfield API credentials.

    Priority:
      1. Direct node input (key:secret or separate fields)
      2. Environment variables (HF_KEY or HF_API_KEY + HF_API_SECRET)
      3. higgsfield_api_key.txt file in ComfyUI root
    """
    # Direct input - combined format
    if api_key_input and ":" in api_key_input:
        return api_key_input.strip()

    # Direct input - separate fields
    if api_key_input and api_secret_input:
        return f"{api_key_input.strip()}:{api_secret_input.strip()}"

    # Env vars (SDK's own format)
    env_combined = os.environ.get("HF_KEY", "").strip()
    if env_combined:
        return env_combined

    env_key = os.environ.get("HF_API_KEY", "").strip()
    env_secret = os.environ.get("HF_API_SECRET", "").strip()
    if env_key and env_secret:
        return f"{env_key}:{env_secret}"

    # File-based key
    if folder_paths is not None:
        root = getattr(folder_paths, "base_path", None) or os.path.dirname(
            folder_paths.get_output_directory()
        )
    else:
        root = os.path.dirname(__file__)
    key_file = os.path.join(root, "higgsfield_api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            file_key = f.read().strip()
        if file_key:
            return file_key

    raise ValueError(
        "[Higgsfield Direct] No API credentials found. Provide via:\n"
        "  1. The api_key input on the node (format: key:secret)\n"
        "  2. HF_KEY environment variable (key:secret)\n"
        "  3. HF_API_KEY + HF_API_SECRET environment variables\n"
        "  4. A higgsfield_api_key.txt file in your ComfyUI root\n\n"
        "Get your key at: https://cloud.higgsfield.ai"
    )


def _check_sdk():
    if not HAS_HF:
        raise ImportError(
            "[Higgsfield Direct] higgsfield-client not installed.\n"
            "Run: pip install higgsfield-client"
        )


def _validate_prompt(prompt):
    """Ensure prompt is a non-empty string before making paid API calls."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("[Higgsfield Direct] Prompt cannot be empty.")
    return prompt.strip()


@contextmanager
def _higgsfield_session(credential_key, timeout=None):
    """Yield a scoped Higgsfield client without permanently mutating os.environ.

    Prefers an explicit higgsfield_client.SyncClient(api_key=...) instance when
    available. Falls back to locking and restoring os.environ["HF_KEY"] if the
    installed SDK only supports module-level functions.
    """
    sync_client_cls = getattr(higgsfield_client, "SyncClient", None)
    if sync_client_cls is not None:
        try:
            sig = inspect.signature(sync_client_cls.__init__)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if "api_key" in params or accepts_var_kw:
                kwargs = {"api_key": credential_key}
                if timeout is not None and ("timeout" in params or accepts_var_kw):
                    kwargs["timeout"] = timeout
                client = sync_client_cls(**kwargs)
                if hasattr(client, "subscribe") and hasattr(client, "upload_image"):
                    yield client
                    return
        except Exception:
            pass

    with _ENV_CREDENTIAL_LOCK:
        previous_key = os.environ.get("HF_KEY")
        os.environ["HF_KEY"] = credential_key
        try:
            yield higgsfield_client
        finally:
            if previous_key is None:
                os.environ.pop("HF_KEY", None)
            else:
                os.environ["HF_KEY"] = previous_key


def _subscribe_with_timeout(client, model, arguments, timeout_seconds=DEFAULT_IMAGE_TIMEOUT):
    """Run client.subscribe with a wall-clock polling guard and SDK timeout when supported."""
    t_start = time.monotonic()

    def _on_queue_update(status):
        print(f"[Higgsfield Direct] Status: {type(status).__name__}")
        if timeout_seconds and (time.monotonic() - t_start) > timeout_seconds:
            raise TimeoutError(
                f"Timed out after {int(timeout_seconds)}s waiting for {model}"
            )

    kwargs = {
        "arguments": arguments,
        "on_queue_update": _on_queue_update,
    }
    try:
        sig = inspect.signature(client.subscribe)
        if "timeout" in sig.parameters:
            kwargs["timeout"] = timeout_seconds
    except (TypeError, ValueError):
        pass

    return client.subscribe(model, **kwargs)


# ---------------------------------------------------------------------------
# IMAGE UTILITIES
# ---------------------------------------------------------------------------

def _tensor_to_pil(image_tensor):
    """Convert ComfyUI image tensor ((B,H,W,C) or (H,W,C) float32 0-1) to RGB PIL Image."""
    if image_tensor is None:
        return None
    if image_tensor.ndim == 4:
        img = image_tensor[0]  # first in batch
    elif image_tensor.ndim == 3:
        img = image_tensor
    else:
        raise ValueError(
            f"[Higgsfield Direct] Expected 3D or 4D image tensor, got shape {tuple(image_tensor.shape)}"
        )
    img_np = (img.detach().cpu().float().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if img_np.ndim == 3 and img_np.shape[-1] == 1:
        img_np = img_np.squeeze(-1)
    return Image.fromarray(img_np).convert("RGB")


def _pil_to_tensor(pil_image):
    """Convert PIL Image to ComfyUI tensor (1,H,W,3 float32 0-1)."""
    img_np = np.array(pil_image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).unsqueeze(0)


def _hash_image_tensor(image_tensor):
    """Return a deterministic SHA-256 hex digest of an image tensor's shape, dtype, and bytes."""
    if image_tensor is None:
        return ""
    t = image_tensor.detach().contiguous().cpu()
    h = hashlib.sha256()
    h.update(f"{t.dtype}:{list(t.shape)}:".encode("utf-8"))
    try:
        h.update(t.numpy().tobytes())
    except Exception:
        h.update(bytes(t.untyped_storage()))
    return h.hexdigest()[:16]


def _download_image(url):
    """Download image from URL and return as PIL Image."""
    if not url:
        raise RuntimeError("[Higgsfield Direct] Cannot download image: URL is empty.")
    import httpx
    try:
        response = httpx.get(url, follow_redirects=True, timeout=60.0)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    except Exception as e:
        raise RuntimeError(f"[Higgsfield Direct] Failed to download image: {e}") from e


def _upload_image(client, pil_image):
    """Upload a PIL image to Higgsfield and return the URL."""
    try:
        return client.upload_image(pil_image.convert("RGB"), format="jpeg")
    except Exception as e:
        raise RuntimeError(f"[Higgsfield Direct] Failed to upload image: {e}") from e


def _download_video(url, dest_path):
    """Stream a generated video to disk.

    Higgsfield retains generated files for a minimum of 7 days, so the returned URL
    is not a durable artifact. Pulling the bytes down is what makes the result survive.
    """
    import httpx
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as response:
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_bytes(chunk_size=1 << 20):
                f.write(chunk)
    return dest_path


def _higgsfield_output_dir():
    """Return the output/higgsfield directory (or temp fallback outside ComfyUI)."""
    if folder_paths is not None:
        output_dir = os.path.join(folder_paths.get_output_directory(), "higgsfield")
    else:
        output_dir = os.path.join(tempfile.gettempdir(), "higgsfield")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _video_output_path(prefix="higgsfield_i2v", ext="mp4", auto_save=True):
    """Build a timestamped video path in ComfyUI output/higgsfield/ or temp."""
    safe_ext = (ext or "").lstrip(".").lower()
    if safe_ext not in ALLOWED_VIDEO_EXTENSIONS:
        safe_ext = "mp4"

    if auto_save:
        output_dir = _higgsfield_output_dir()
    elif folder_paths is not None:
        output_dir = folder_paths.get_temp_directory()
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = os.path.join(tempfile.gettempdir(), "higgsfield")
        os.makedirs(output_dir, exist_ok=True)

    timestamp = int(time.time() * 1000)
    return os.path.join(output_dir, f"{prefix}_{timestamp}.{safe_ext}")


def _save_image(pil_image, prefix="higgsfield"):
    """Save image to ComfyUI output/higgsfield/ directory."""
    if folder_paths is None:
        return None
    output_dir = os.path.join(folder_paths.get_output_directory(), "higgsfield")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = int(time.time() * 1000)
    filename = f"{prefix}_{timestamp}.png"
    filepath = os.path.join(output_dir, filename)
    pil_image.save(filepath)
    return filepath


def _make_cache_key(model, prompt, **kwargs):
    """Generate a deterministic cache key for Hash Vault compatibility."""
    data = {"model": model, "prompt": prompt, **kwargs}
    raw = json.dumps(data, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# NODE: Text-to-Image
# ---------------------------------------------------------------------------

class HiggsFieldTextToImage:
    """Generate images from text prompts using Higgsfield models."""

    @classmethod
    def INPUT_TYPES(cls):
        model_list = list(TEXT_TO_IMAGE_MODELS.keys())
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Describe the image you want to generate..."
                }),
                "model": (model_list, {"default": model_list[0]}),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "2:3"}),
                "resolution": (RESOLUTIONS, {"default": "2K"}),
            },
            "optional": {
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "key:secret (or use env/file)",
                }),
                "reference_image": ("IMAGE",),
                "auto_save": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING",)
    RETURN_NAMES = ("image", "cache_key", "info",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(self, prompt, model, aspect_ratio, resolution,
                 api_key="", reference_image=None, auto_save=True):
        prompt = _validate_prompt(prompt)
        _check_sdk()
        credential_key = _resolve_api_key(api_key)

        t_start = time.time()

        arguments = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        }

        model_name = TEXT_TO_IMAGE_MODELS.get(model, model)

        with _higgsfield_session(credential_key, timeout=DEFAULT_IMAGE_TIMEOUT) as client:
            # Upload reference image if provided (Soul ID / style reference)
            if reference_image is not None:
                ref_pil = _tensor_to_pil(reference_image)
                ref_url = _upload_image(client, ref_pil)
                arguments["image_url"] = ref_url
                print(f"[Higgsfield Direct] Uploaded reference image: {ref_url[:80]}...")

            print(f"[Higgsfield Direct] Generating with {model_name}...")
            print(f"[Higgsfield Direct] Prompt: {prompt[:100]}...")

            try:
                result = _subscribe_with_timeout(
                    client,
                    model,
                    arguments=arguments,
                    timeout_seconds=DEFAULT_IMAGE_TIMEOUT,
                )
            except Exception as e:
                raise RuntimeError(f"[Higgsfield Direct] Generation failed: {e}") from e

        elapsed = time.time() - t_start

        # Extract image from result
        images = result.get("images", []) if isinstance(result, dict) else []
        if not images:
            raise RuntimeError(
                f"[Higgsfield Direct] No images returned. Response: {json.dumps(result, indent=2, default=str)[:500]}"
            )

        image_url = images[0].get("url", "") if isinstance(images[0], dict) else ""
        if not image_url:
            raise RuntimeError("[Higgsfield Direct] Image URL missing from response.")

        pil_image = _download_image(image_url)

        # Auto-save
        saved_path = None
        if auto_save:
            saved_path = _save_image(pil_image, prefix="higgsfield_t2i")

        # Cache key for Hash Vault (include reference_image hash when provided)
        cache_kwargs = {
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
        }
        if reference_image is not None:
            cache_kwargs["reference_image_hash"] = _hash_image_tensor(reference_image)
        cache_key = _make_cache_key(model, prompt, **cache_kwargs)

        # Info string
        info_parts = [
            f"Model: {model_name}",
            f"Resolution: {resolution}",
            f"Aspect: {aspect_ratio}",
            f"Time: {elapsed:.1f}s",
        ]
        if saved_path:
            info_parts.append(f"Saved: {os.path.basename(saved_path)}")
        info = " | ".join(info_parts)
        print(f"[Higgsfield Direct] Done - {info}")

        tensor = _pil_to_tensor(pil_image)
        return (tensor, cache_key, info,)


# ---------------------------------------------------------------------------
# NODE: Image Edit
# ---------------------------------------------------------------------------

class HiggsFieldImageEdit:
    """Edit images using Higgsfield editing models (Seedream Edit)."""

    @classmethod
    def INPUT_TYPES(cls):
        model_list = list(IMAGE_EDIT_MODELS.keys())
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Describe the edit you want to make..."
                }),
                "model": (model_list, {"default": model_list[0]}),
            },
            "optional": {
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "key:secret (or use env/file)",
                }),
                "auto_save": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING",)
    RETURN_NAMES = ("image", "cache_key", "info",)
    FUNCTION = "edit"
    CATEGORY = CATEGORY

    def edit(self, image, prompt, model, api_key="", auto_save=True):
        prompt = _validate_prompt(prompt)
        _check_sdk()
        credential_key = _resolve_api_key(api_key)

        t_start = time.time()

        pil_image = _tensor_to_pil(image)
        model_name = IMAGE_EDIT_MODELS.get(model, model)

        with _higgsfield_session(credential_key, timeout=DEFAULT_IMAGE_TIMEOUT) as client:
            image_url = _upload_image(client, pil_image)
            print("[Higgsfield Direct] Uploaded source image for editing")

            print(f"[Higgsfield Direct] Editing with {model_name}...")
            print(f"[Higgsfield Direct] Edit prompt: {prompt[:100]}...")

            arguments = {
                "prompt": prompt,
                "image_url": image_url,
            }

            try:
                result = _subscribe_with_timeout(
                    client,
                    model,
                    arguments=arguments,
                    timeout_seconds=DEFAULT_IMAGE_TIMEOUT,
                )
            except Exception as e:
                raise RuntimeError(f"[Higgsfield Direct] Edit failed: {e}") from e

        elapsed = time.time() - t_start

        images = result.get("images", []) if isinstance(result, dict) else []
        if not images:
            raise RuntimeError(
                f"[Higgsfield Direct] No images returned. Response: {json.dumps(result, indent=2, default=str)[:500]}"
            )

        result_url = images[0].get("url", "") if isinstance(images[0], dict) else ""
        if not result_url:
            raise RuntimeError("[Higgsfield Direct] Edited image URL missing from response.")

        result_pil = _download_image(result_url)

        saved_path = None
        if auto_save:
            saved_path = _save_image(result_pil, prefix="higgsfield_edit")

        cache_key = _make_cache_key(
            model,
            prompt,
            source="edit",
            image_hash=_hash_image_tensor(image),
        )

        info_parts = [
            f"Model: {model_name}",
            f"Time: {elapsed:.1f}s",
        ]
        if saved_path:
            info_parts.append(f"Saved: {os.path.basename(saved_path)}")
        info = " | ".join(info_parts)
        print(f"[Higgsfield Direct] Edit done - {info}")

        tensor = _pil_to_tensor(result_pil)
        return (tensor, cache_key, info,)


# ---------------------------------------------------------------------------
# NODE: Image-to-Video
# ---------------------------------------------------------------------------

class HiggsFieldImageToVideo:
    """Generate video from a source image using Higgsfield video models."""

    @classmethod
    def INPUT_TYPES(cls):
        model_list = list(IMAGE_TO_VIDEO_MODELS.keys())
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Describe the motion / action..."
                }),
                "model": (model_list, {"default": model_list[0]}),
                "duration": (VIDEO_DURATIONS, {"default": "5"}),
            },
            "optional": {
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "key:secret (or use env/file)",
                }),
                "auto_save": ("BOOLEAN", {"default": True}),
            }
        }

    # VIDEO is appended, not prepended, so existing workflow wiring keeps its slot indices.
    RETURN_TYPES = ("STRING", "STRING", "STRING", "VIDEO",)
    RETURN_NAMES = ("video_url", "cache_key", "info", "video",)
    FUNCTION = "generate_video"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def generate_video(self, image, prompt, model, duration, api_key="", auto_save=True):
        prompt = _validate_prompt(prompt)
        _check_sdk()
        credential_key = _resolve_api_key(api_key)

        t_start = time.time()

        pil_image = _tensor_to_pil(image)
        model_name = IMAGE_TO_VIDEO_MODELS.get(model, model)

        with _higgsfield_session(credential_key, timeout=DEFAULT_VIDEO_TIMEOUT) as client:
            image_url = _upload_image(client, pil_image)
            print("[Higgsfield Direct] Uploaded source image for video generation")

            print(f"[Higgsfield Direct] Generating video with {model_name}...")
            print(f"[Higgsfield Direct] Motion prompt: {prompt[:100]}...")

            arguments = {
                "prompt": prompt,
                "image_url": image_url,
                "duration": int(duration),
            }

            try:
                result = _subscribe_with_timeout(
                    client,
                    model,
                    arguments=arguments,
                    timeout_seconds=DEFAULT_VIDEO_TIMEOUT,
                )
            except Exception as e:
                raise RuntimeError(f"[Higgsfield Direct] Video generation failed: {e}") from e

        elapsed = time.time() - t_start

        # Extract video URL
        video_url = ""
        if isinstance(result, dict):
            video_entry = result.get("video")
            if isinstance(video_entry, dict):
                video_url = video_entry.get("url", "")
            if not video_url:
                videos = result.get("videos", [])
                if videos and isinstance(videos[0], dict):
                    video_url = videos[0].get("url", "")

        if not video_url:
            raise RuntimeError(
                f"[Higgsfield Direct] No video URL returned. Response: {json.dumps(result, indent=2, default=str)[:500]}"
            )

        cache_key = _make_cache_key(
            model,
            prompt,
            duration=duration,
            image_hash=_hash_image_tensor(image),
        )

        # The remote URL expires (Higgsfield keeps files a minimum of 7 days), so pull the
        # bytes down before handing anything back. auto_save decides whether the file lands
        # in output/higgsfield/ (kept) or temp/ (cleared with the session).
        raw_ext = os.path.splitext(video_url.split("?")[0])[1].lstrip(".").lower()
        ext = raw_ext if raw_ext in ALLOWED_VIDEO_EXTENSIONS else "mp4"
        local_path = _video_output_path(prefix="higgsfield_i2v", ext=ext, auto_save=auto_save)

        video_obj = None
        try:
            _download_video(video_url, local_path)
            size_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f"[Higgsfield Direct] Downloaded video ({size_mb:.1f} MB): {local_path}")
            if HAS_VIDEO_TYPE:
                video_obj = VideoFromFile(local_path)
            else:
                print(
                    "[Higgsfield Direct] comfy_api VIDEO type unavailable on this ComfyUI build - "
                    "the video output slot will be empty. The file on disk is still valid."
                )
        except Exception as e:
            # A download failure must not throw away a generation that was already paid for.
            print(f"[Higgsfield Direct] WARNING: could not download the video ({e}).")
            print("[Higgsfield Direct] The URL below is still live, but expires in ~7 days.")
            local_path = None

        info_parts = [
            f"Model: {model_name}",
            f"Duration: {duration}s",
            f"Time: {elapsed:.1f}s",
        ]
        if local_path:
            info_parts.append(f"Saved: {os.path.basename(local_path)}")
        info = " | ".join(info_parts)
        print(f"[Higgsfield Direct] Video done - {info}")
        print(f"[Higgsfield Direct] Video URL: {video_url}")

        return (video_url, cache_key, info, video_obj,)


# ---------------------------------------------------------------------------
# NODE: Model Explorer (utility - lists available models)
# ---------------------------------------------------------------------------

class HiggsFieldModelInfo:
    """Display available Higgsfield models and their capabilities."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "category": (["text-to-image", "image-edit", "image-to-video", "all"],
                             {"default": "all"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model_info",)
    FUNCTION = "list_models"
    CATEGORY = CATEGORY

    def list_models(self, category):
        lines = ["=== Higgsfield Available Models ===", ""]

        if category in ("text-to-image", "all"):
            lines.append("--- Text-to-Image ---")
            for model_id, name in TEXT_TO_IMAGE_MODELS.items():
                lines.append(f"  {name}: {model_id}")
            lines.append("")

        if category in ("image-edit", "all"):
            lines.append("--- Image Edit ---")
            for model_id, name in IMAGE_EDIT_MODELS.items():
                lines.append(f"  {name}: {model_id}")
            lines.append("")

        if category in ("image-to-video", "all"):
            lines.append("--- Image-to-Video ---")
            for model_id, name in IMAGE_TO_VIDEO_MODELS.items():
                lines.append(f"  {name}: {model_id}")
            lines.append("")

        return ("\n".join(lines),)


# ---------------------------------------------------------------------------
# MAPPINGS
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "HiggsFieldTextToImage": HiggsFieldTextToImage,
    "HiggsFieldImageEdit": HiggsFieldImageEdit,
    "HiggsFieldImageToVideo": HiggsFieldImageToVideo,
    "HiggsFieldModelInfo": HiggsFieldModelInfo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HiggsFieldTextToImage": "Higgsfield Text-to-Image (Direct API)",
    "HiggsFieldImageEdit": "Higgsfield Image Edit (Direct API)",
    "HiggsFieldImageToVideo": "Higgsfield Image-to-Video (Direct API)",
    "HiggsFieldModelInfo": "Higgsfield Model Info",
}
