"""RIFE model registry, discovery, atomic download, and cached loader."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import time
import urllib.error
import urllib.request

_CHUNK_BYTES = 1 << 20
_PACK_DIR = os.path.dirname(os.path.abspath(__file__))
_DOWNLOAD_TIMEOUT = 30
_DOWNLOAD_MAX_RETRIES = 5
_DOWNLOAD_MAX_REQUESTS = 12
_DOWNLOAD_RETRY_DELAY = 1.5


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a supported Practical-RIFE checkpoint."""

    key: str
    save_name: str
    aliases: tuple[str, ...]
    arch: str
    modulo: int
    base_scales: tuple[int, ...]
    urls: tuple[str, ...]
    size_hint: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "rife425_heavy": ModelSpec(
        key="rife425_heavy",
        save_name="rife425_heavy.pth",
        aliases=("rife425_heavy.pth", "flownet_v4.25.heavy.pkl"),
        arch="4.25_heavy",
        modulo=64,
        base_scales=(16, 8, 4, 2, 1),
        urls=("https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.heavy.pkl",),
        size_hint="88.4 MB",
    ),
    "rife425": ModelSpec(
        key="rife425",
        save_name="rife425.pth",
        aliases=("rife425.pth", "flownet_v4.25.pkl"),
        arch="4.25",
        modulo=64,
        base_scales=(16, 8, 4, 2, 1),
        urls=("https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",),
        size_hint="24.6 MB",
    ),
    "rife425_lite": ModelSpec(
        key="rife425_lite",
        save_name="rife425_lite.pth",
        aliases=("rife425_lite.pth", "flownet_v4.25.lite.pkl"),
        arch="4.25_lite",
        modulo=128,
        base_scales=(32, 16, 8, 4, 1),
        urls=("https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.lite.pkl",),
        size_hint="24.5 MB",
    ),
    "rife49": ModelSpec(
        key="rife49",
        save_name="rife49.pth",
        aliases=("rife49.pth", "flownet_v4.9.pkl"),
        arch="4.9",
        modulo=32,
        base_scales=(8, 4, 2, 1),
        urls=(
            "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife49.pth",
            "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.9.pkl",
        ),
        size_hint="21.3 MB",
    ),
    "rife426": ModelSpec(
        key="rife426",
        save_name="rife426.pth",
        aliases=("rife426.pth", "flownet_v4.26.pkl"),
        arch="4.25",
        modulo=64,
        base_scales=(16, 8, 4, 2, 1),
        urls=(
            "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife426.pth",
            "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.pkl",
        ),
        size_hint="24.6 MB",
    ),
}

MODEL_NAMES: list[str] = list(MODEL_SPECS.keys())
DEFAULT_MODEL: str = "rife425_heavy"

_MODEL_CACHE: dict[str, object] = {}


def get_model_spec(model_key: str) -> ModelSpec:
    """Return the ModelSpec for a model key or raise ValueError if unknown."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"[DreamFlow RIFE] Unknown model '{model_key}'. Expected one of: {MODEL_NAMES}")
    return MODEL_SPECS[model_key]


def search_dirs() -> list[str]:
    """Return ordered directories searched for local RIFE checkpoints."""
    dirs: list[str] = []
    try:
        import folder_paths

        dirs.append(os.path.join(folder_paths.models_dir, "rife"))
    except Exception:
        pass

    custom_nodes_parent = os.path.dirname(_PACK_DIR)
    dirs.append(os.path.join(custom_nodes_parent, "ComfyUI-Frame-Interpolation", "ckpts", "rife"))
    dirs.append(os.path.join(_PACK_DIR, "weights"))

    deduped: list[str] = []
    for d in dirs:
        norm = os.path.normpath(d)
        if norm not in deduped:
            deduped.append(norm)
    return deduped


def find_model_path(model_key: str) -> str | None:
    """Locate an existing checkpoint on disk across search_dirs(), or return None."""
    spec = get_model_spec(model_key)
    for folder in search_dirs():
        for alias in spec.aliases:
            candidate = os.path.join(folder, alias)
            if os.path.isfile(candidate):
                return candidate
    return None


def _default_download_dest(model_key: str) -> str:
    spec = get_model_spec(model_key)
    return os.path.join(search_dirs()[0], spec.save_name)


def _check_interrupted() -> None:
    try:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        return


def _make_progress_bar(total: int):
    if total <= 0:
        return None
    try:
        import comfy.utils

        return comfy.utils.ProgressBar(total)
    except Exception:
        return None


def _parse_content_range(header: str | None) -> tuple[int | None, int | None]:
    """Parse HTTP Content-Range into (start_byte, total_bytes)."""
    if not header:
        return None, None
    m = re.match(r"^\s*bytes\s+(?:(\d+)-(\d+)|\*)/(\d+|\*)\s*$", header, re.IGNORECASE)
    if not m:
        return None, None
    start = int(m.group(1)) if m.group(1) is not None else None
    total = int(m.group(3)) if m.group(3) != "*" else None
    return start, total


def _remove_part(part: str) -> None:
    try:
        if os.path.exists(part):
            os.remove(part)
    except OSError:
        pass


def download_model(model_key: str, dest_path: str | None = None) -> str:
    """Atomically download a RIFE checkpoint with HTTP Range resume, retries, and mirror fallback."""
    spec = get_model_spec(model_key)
    target = dest_path or _default_download_dest(model_key)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    part = target + ".part"

    last_error: Exception | None = None
    for url_idx, url in enumerate(spec.urls):
        if url_idx > 0:
            _remove_part(part)
        consecutive_failures = 0
        requests_made = 0
        expected_total = 0

        while requests_made < _DOWNLOAD_MAX_REQUESTS:
            _check_interrupted()
            requests_made += 1
            existing = os.path.getsize(part) if os.path.isfile(part) else 0
            if expected_total > 0 and existing > expected_total:
                _remove_part(part)
                existing = 0

            headers = {"User-Agent": "ComfyUI-DreamFlow-RIFE"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=_DOWNLOAD_TIMEOUT) as resp:
                    status = getattr(resp, "status", None) or resp.getcode() or 200
                    content_len = int(resp.headers.get("Content-Length") or 0)
                    if existing > 0 and status == 206:
                        cr_start, cr_total = _parse_content_range(resp.headers.get("Content-Range"))
                        if cr_start is not None and cr_start != existing:
                            _remove_part(part)
                            raise IOError(
                                f"misaligned Content-Range start {cr_start} (expected {existing})"
                            )
                        total = cr_total or (existing + content_len if content_len > 0 else 0)
                        mode = "ab"
                        got = existing
                        print(
                            f"[DreamFlow RIFE] Resuming {model_key} from {existing} bytes -> {target}"
                        )
                    else:
                        total = content_len
                        mode = "wb"
                        got = 0
                        print(
                            f"[DreamFlow RIFE] Downloading {model_key} ({spec.size_hint}) -> {target}"
                        )

                    if total > 0:
                        expected_total = total
                    bar = _make_progress_bar(total)
                    if bar is not None and got > 0:
                        bar.update_absolute(min(got, total), total)

                    with open(part, mode) as fh:
                        while True:
                            _check_interrupted()
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            fh.write(chunk)
                            got += len(chunk)
                            if bar is not None:
                                bar.update_absolute(min(got, total), total)

                if got == 0:
                    raise IOError("empty download")
                if total and got != total:
                    raise IOError(f"incomplete download ({got} of {total} bytes)")

                os.replace(part, target)
                print(f"[DreamFlow RIFE] Downloaded {model_key} -> {target}")
                return target
            except BaseException as exc:
                # Propagate cancellation/interrupts immediately without retrying or resuming.
                if not isinstance(exc, Exception) or type(exc).__name__ == "InterruptProcessingException":
                    _remove_part(part)
                    raise

                if isinstance(exc, urllib.error.HTTPError):
                    if exc.code == 416:
                        _, cr_total = _parse_content_range(
                            exc.headers.get("Content-Range") if exc.headers else None
                        )
                        if cr_total is not None and existing == cr_total and existing > 0:
                            os.replace(part, target)
                            print(f"[DreamFlow RIFE] Downloaded {model_key} -> {target}")
                            return target
                        _remove_part(part)
                        expected_total = 0
                    elif 400 <= exc.code < 500 and exc.code not in (408, 429):
                        _remove_part(part)
                        last_error = exc
                        print(f"[DreamFlow RIFE] Download attempt failed for {url}: {exc}")
                        break

                new_size = os.path.getsize(part) if os.path.isfile(part) else 0
                if new_size > existing:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1

                last_error = exc
                print(
                    f"[DreamFlow RIFE] Download attempt {requests_made} failed for {url}: {exc}"
                )
                if (
                    consecutive_failures >= _DOWNLOAD_MAX_RETRIES
                    or requests_made >= _DOWNLOAD_MAX_REQUESTS
                ):
                    _remove_part(part)
                    break

                if _DOWNLOAD_RETRY_DELAY > 0:
                    _check_interrupted()
                    time.sleep(min(_DOWNLOAD_RETRY_DELAY * max(1, consecutive_failures), 5.0))

    _remove_part(part)
    raise RuntimeError(
        f"[DreamFlow RIFE] Failed to download {model_key} from all sources: {last_error}"
    ) from last_error


def _build_ifnet(arch: str):
    if arch == "4.25_heavy":
        from .rife.ifnet_v4_25_heavy import IFNet
    elif arch == "4.25_lite":
        from .rife.ifnet_v4_25_lite import IFNet
    elif arch == "4.9":
        from .rife.ifnet_v4_9 import IFNet
    elif arch == "4.25":
        from .rife.ifnet_v4_25 import IFNet
    else:
        raise ValueError(f"[DreamFlow RIFE] Unsupported architecture: {arch}")
    return IFNet()


def _clean_state_dict(state_dict: dict) -> dict:
    """Unwrap nested checkpoints, strip DDP 'module.' prefix, and drop training-only keys."""
    if isinstance(state_dict, dict):
        if isinstance(state_dict.get("state_dict"), dict):
            state_dict = state_dict["state_dict"]
        elif isinstance(state_dict.get("model"), dict):
            state_dict = state_dict["model"]
    cleaned = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        if name.startswith(("teacher.", "caltime.")):
            continue
        cleaned[name] = v
    return cleaned


def load_model(model_key: str):
    """Load and cache the RIFE IFNet model on CPU in eval mode."""
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    import torch

    spec = get_model_spec(model_key)
    path = find_model_path(model_key)
    if path is None:
        path = download_model(model_key)

    net = _build_ifnet(spec.arch)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(_clean_state_dict(state_dict), strict=True)
    net.eval()

    _MODEL_CACHE.clear()
    _MODEL_CACHE[model_key] = net
    return net


def clear_model_cache() -> None:
    """Clear the cached CPU RIFE model instance."""
    _MODEL_CACHE.clear()
