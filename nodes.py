"""ComfyUI node definition for DreamFlow streaming RIFE frame interpolation."""

from __future__ import annotations

import os
import tempfile
import uuid

from .engine import interpolate_images_to_mp4, interpolate_video_to_mp4
from .models import DEFAULT_MODEL, MODEL_NAMES


def _get_temp_dir() -> str:
    try:
        import folder_paths

        return folder_paths.get_temp_directory()
    except Exception:
        return tempfile.gettempdir()


def _wrap_video_output(path: str):
    """Wrap an MP4 file path into ComfyUI's native VIDEO object."""
    try:
        from comfy_api.latest._input_impl.video_types import VideoFromFile

        return VideoFromFile(path)
    except Exception:
        pass
    try:
        from comfy_api.input_impl import VideoFromFile

        return VideoFromFile(path)
    except Exception:
        pass
    try:
        from comfy_api.latest import InputImpl

        return InputImpl.VideoFromFile(path)
    except Exception as exc:
        raise RuntimeError(
            "[DreamFlow RIFE] ComfyUI VideoFromFile API is unavailable. Requires ComfyUI >= 0.3.48 / 0.45.x."
        ) from exc


def _extract_video_path(video_input, tmp_dir: str) -> tuple[str, bool]:
    """Return (file_path, is_temp_copy) from a ComfyUI VIDEO object or string path."""
    if isinstance(video_input, (str, os.PathLike)):
        return os.fspath(video_input), False

    if hasattr(video_input, "get_stream_source"):
        src = video_input.get_stream_source()
        if isinstance(src, (str, os.PathLike)) and os.path.isfile(os.fspath(src)):
            return os.fspath(src), False

    if hasattr(video_input, "save_to"):
        tmp_in = os.path.join(tmp_dir, f"dreamflow_rife_in_{uuid.uuid4().hex[:8]}.mp4")
        video_input.save_to(tmp_in)
        return tmp_in, True

    raise ValueError(
        "[DreamFlow RIFE] Unsupported VIDEO input object; expected VideoFromFile, VideoInput, or file path."
    )


class DreamFlowRIFEInterpolate:
    """Streaming RIFE frame interpolation node outputting native ComfyUI VIDEO directly via FFmpeg."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 0.001,
                        "tooltip": "Source frame rate when using IMAGE input (e.g. MiniMax H3 is 24 fps).",
                    },
                ),
                "target_fps": (
                    "FLOAT",
                    {
                        "default": 48.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 0.001,
                        "tooltip": "Target frame rate (48, 60, 30, etc.).",
                    },
                ),
                "model": (
                    MODEL_NAMES,
                    {
                        "default": DEFAULT_MODEL,
                        "tooltip": "rife425_heavy (highest quality, 2x channels), rife425 (most stable HD), rife425_lite (fast modern), rife49 (classic fast), rife426 (latest).",
                    },
                ),
                "scale": (
                    ["auto", "1.0", "0.5"],
                    {
                        "default": "auto",
                        "tooltip": "Optical flow resolution scale. 'auto' uses 0.5 on >=1200p / >2048px frames for 2-3x speedup.",
                    },
                ),
                "scene_cut": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Mean RGB thumbnail delta threshold to hold hard scene cuts instead of morphing (0 = off).",
                    },
                ),
                "encoder": (
                    ["auto", "h264_nvenc", "libx264"],
                    {
                        "default": "auto",
                        "tooltip": "'auto' uses GPU h264_nvenc when available and falls back to libx264.",
                    },
                ),
                "crf": (
                    "INT",
                    {
                        "default": 17,
                        "min": 0,
                        "max": 51,
                        "tooltip": "Quality factor (lower = higher quality; 17 is visually near-lossless).",
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 32,
                        "tooltip": "Interpolated frames computed per GPU batch.",
                    },
                ),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Source image batch [N, H, W, C]."}),
                "video": ("VIDEO", {"tooltip": "Optional native VIDEO input (streams decode->RIFE->encode without loading all frames to RAM)."}),
                "audio": ("AUDIO", {"tooltip": "Optional audio track to mux into the output MP4."}),
                "match_audio_duration": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "When AUDIO is provided, match output video length to the audio duration.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "FLOAT", "STRING")
    RETURN_NAMES = ("video", "fps", "info")
    OUTPUT_TOOLTIPS = (
        "Encoded MP4 wrapped as native ComfyUI VIDEO (wire directly to SaveVideo).",
        "Output frame rate.",
        "Summary of frames, model, encoder, and held scene cuts.",
    )
    FUNCTION = "interpolate"
    CATEGORY = "DreamFlow/video"
    DESCRIPTION = (
        "High-speed streaming RIFE frame interpolation with GPU frame/feature caching, "
        "modern RIFE models (4.25-heavy / 4.25 / 4.25-lite / 4.9 / 4.26), and direct FFmpeg NVENC/libx264 MP4 output."
    )

    def interpolate(
        self,
        source_fps: float,
        target_fps: float,
        model: str,
        scale: str,
        scene_cut: float,
        encoder: str,
        crf: int,
        batch_size: int,
        images=None,
        video=None,
        audio=None,
        match_audio_duration: bool = True,
    ):
        if images is None and video is None:
            raise ValueError("[DreamFlow RIFE] Connect either 'images' (IMAGE) or 'video' (VIDEO).")

        temp_dir = _get_temp_dir()
        os.makedirs(temp_dir, exist_ok=True)
        out_path = os.path.join(temp_dir, f"dreamflow_rife_{uuid.uuid4().hex[:10]}.mp4")

        pbar_state = {"bar": None, "done": 0}

        def on_progress(delta: int, total: int | None) -> None:
            try:
                import comfy.utils

                if pbar_state["bar"] is None:
                    pbar_state["bar"] = comfy.utils.ProgressBar(max(1, int(total or 1)))
                pbar_state["done"] += int(delta)
                if total and total > 0:
                    pbar_state["bar"].update_absolute(min(pbar_state["done"], int(total)), int(total))
                else:
                    pbar_state["bar"].update(int(delta))
            except Exception:
                pass

        if images is not None:
            stats = interpolate_images_to_mp4(
                images=images,
                output_path=out_path,
                source_fps=float(source_fps),
                target_fps=float(target_fps),
                model_key=model,
                scale_mode=scale,
                scene_cut=float(scene_cut),
                encoder_pref=encoder,
                crf=int(crf),
                batch_size=int(batch_size),
                audio=audio,
                match_audio_duration=bool(match_audio_duration),
                progress_cb=on_progress,
            )
        else:
            in_path, cleanup_in = _extract_video_path(video, temp_dir)
            try:
                stats = interpolate_video_to_mp4(
                    video_path=in_path,
                    output_path=out_path,
                    source_fps_fallback=float(source_fps),
                    target_fps=float(target_fps),
                    model_key=model,
                    scale_mode=scale,
                    scene_cut=float(scene_cut),
                    encoder_pref=encoder,
                    crf=int(crf),
                    batch_size=int(batch_size),
                    audio=audio,
                    match_audio_duration=bool(match_audio_duration),
                    progress_cb=on_progress,
                )
            finally:
                if cleanup_in and os.path.isfile(in_path):
                    try:
                        os.remove(in_path)
                    except OSError:
                        pass

        info = (
            f"{stats['input_frames']} frames @ {stats['source_fps']:g} fps -> "
            f"{stats['output_frames']} frames @ {stats['target_fps']:g} fps "
            f"({stats['duration']:.3f}s{', audio-matched' if stats['audio_matched'] else ''}) | "
            f"{stats['generated_frames']} RIFE ({stats['model']}, scale={stats['scale']:g}), "
            f"{stats['held_cuts']} cuts held, encoder={stats['encoder']}."
        )
        print(f"[DreamFlow RIFE] {info}")
        return (_wrap_video_output(out_path), float(stats["target_fps"]), info)


NODE_CLASS_MAPPINGS = {
    "DreamFlowRIFEInterpolate": DreamFlowRIFEInterpolate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DreamFlowRIFEInterpolate": "DreamFlow RIFE Interpolate",
}
