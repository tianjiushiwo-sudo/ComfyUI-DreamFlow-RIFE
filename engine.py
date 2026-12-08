"""Streaming FFmpeg + sliding-window GPU RIFE interpolation engine."""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import wave

from .models import get_model_spec, load_model

_NVENC_PROBE_CACHE: dict[str, str] = {}
_VALID_SCALE_MODES = ("auto", "1.0", "0.5")
_VALID_ENCODERS = ("auto", "h264_nvenc", "libx264")


def resolve_scale(h: int, w: int, scale_mode: str = "auto") -> float:
    """Resolve RIFE optical-flow scale factor ('auto' halves flow resolution on >=1200p or >2048px)."""
    if scale_mode not in _VALID_SCALE_MODES:
        raise ValueError(f"[DreamFlow RIFE] Invalid scale '{scale_mode}'. Expected one of {_VALID_SCALE_MODES}.")
    if scale_mode == "0.5":
        return 0.5
    if scale_mode == "1.0":
        return 1.0
    return 0.5 if (min(h, w) >= 1200 or max(h, w) > 2048) else 1.0


def compute_padding(h: int, w: int, modulo: int, scale: float) -> tuple[int, int, int]:
    """Compute bottom/right padding matching HolyWu/vs-rife alignment rules."""
    if h <= 0 or w <= 0:
        raise ValueError(f"[DreamFlow RIFE] Frame dimensions must be positive, got {w}x{h}.")
    if modulo <= 0 or scale <= 0:
        raise ValueError(f"[DreamFlow RIFE] modulo and scale must be positive, got modulo={modulo}, scale={scale}.")
    align = max(modulo, int(round(modulo / scale)))
    ph = (align - h % align) % align
    pw = (align - w % align) % align
    return ph, pw, align


def plan_frames(n: int, src_fps: float, dst_fps: float, out_count: int) -> list[tuple[int, float]]:
    """Map each output frame index k to (source_index, timestep) with tail clamping."""
    if n <= 0:
        raise ValueError("[DreamFlow RIFE] Cannot plan frames for an empty clip (n <= 0).")
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError(f"[DreamFlow RIFE] Frame rates must be positive, got {src_fps} -> {dst_fps}.")
    if out_count <= 0:
        return []
    ratio = src_fps / dst_fps
    out: list[tuple[int, float]] = []
    for k in range(out_count):
        pos = min(k * ratio, n - 1)
        i = min(int(math.floor(pos + 1e-6)), n - 1)
        t = pos - i
        out.append((i, 0.0 if (t < 1e-3 or i >= n - 1) else float(t)))
    return out


def find_ffmpeg() -> str:
    """Locate an ffmpeg executable via PATH or imageio_ffmpeg fallback."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    raise RuntimeError(
        "[DreamFlow RIFE] FFmpeg executable not found. Install FFmpeg on PATH or install imageio-ffmpeg."
    )


def find_ffprobe(ffmpeg_bin: str | None = None) -> str | None:
    """Locate ffprobe via PATH or next to the resolved ffmpeg binary."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    if ffmpeg_bin:
        sibling = os.path.join(os.path.dirname(ffmpeg_bin), "ffprobe.exe" if os.name == "nt" else "ffprobe")
        if os.path.isfile(sibling):
            return sibling
    return None


def detect_encoder(encoder_pref: str, ffmpeg_bin: str) -> str:
    """Select 'h264_nvenc' or 'libx264', probing NVENC once when encoder_pref == 'auto'."""
    if encoder_pref not in _VALID_ENCODERS:
        raise ValueError(f"[DreamFlow RIFE] Invalid encoder '{encoder_pref}'. Expected one of {_VALID_ENCODERS}.")
    if encoder_pref != "auto":
        return encoder_pref
    if ffmpeg_bin in _NVENC_PROBE_CACHE:
        return _NVENC_PROBE_CACHE[ffmpeg_bin]

    selected = "libx264"
    try:
        probe = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if probe.returncode == 0:
            selected = "h264_nvenc"
    except Exception:
        selected = "libx264"

    _NVENC_PROBE_CACHE[ffmpeg_bin] = selected
    return selected


def resolve_color_meta(h: int, color_meta: dict | None = None) -> tuple[str, str, list[str]]:
    """Resolve FFmpeg color matrix, range, and stream color tags from source metadata."""
    meta = color_meta or {}
    colors = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt2020nc": "bt2020"}
    matrix = colors.get(meta.get("color_space"), "bt709" if h >= 720 else "bt601")
    source_range = "pc" if meta.get("color_range") == "pc" else "tv"
    color_args: list[str] = []
    for tag, key in (("colorspace", "color_space"), ("color_trc", "color_transfer"), ("color_primaries", "color_primaries")):
        val = meta.get(key)
        if val not in (None, "unknown", "reserved", "unspecified", ""):
            color_args.extend([f"-{tag}", str(val)])
    return matrix, source_range, color_args


def build_encode_args(
    ffmpeg_bin: str,
    output_path: str,
    w: int,
    h: int,
    target_fps: float | Fraction,
    encoder: str,
    crf: int,
    audio_wav_path: str | None = None,
    source_video_path: str | None = None,
    color_meta: dict | None = None,
) -> list[str]:
    """Build the FFmpeg command line for raw rgb24 stdin streaming into MP4."""
    matrix, source_range, color_args = resolve_color_meta(h, color_meta)
    pix_fmt = "yuv420p" if (w % 2 == 0 and h % 2 == 0) else "yuv444p"

    args = [
        ffmpeg_bin,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{w}x{h}",
        "-r",
        str(target_fps),
        "-i",
        "pipe:0",
    ]

    if audio_wav_path:
        args.extend(["-i", str(audio_wav_path), "-map", "0:v:0", "-map", "1:a:0"])
        audio_args = ["-c:a", "aac", "-b:a", "192k"]
    elif source_video_path:
        args.extend(["-i", str(source_video_path), "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1"])
        audio_args = ["-c:a", "copy"]
    else:
        args.extend(["-map", "0:v:0"])
        audio_args = []

    if encoder == "h264_nvenc" and pix_fmt == "yuv420p":
        codec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(int(crf)), "-b:v", "0"]
    else:
        codec_args = ["-c:v", "libx264", "-preset", "fast", "-crf", str(int(crf))]

    args.extend(
        [
            "-vf",
            f"scale=in_range=pc:out_color_matrix={matrix}:out_range={source_range}",
            *codec_args,
            "-pix_fmt",
            pix_fmt,
            "-color_range",
            source_range,
            *color_args,
            *audio_args,
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return args


def write_audio_wav(audio: dict, wav_path: str) -> float:
    """Write a ComfyUI AUDIO dict to a 16-bit PCM WAV file and return its duration in seconds."""
    if not isinstance(audio, dict):
        raise ValueError("[DreamFlow RIFE] Audio input must be a ComfyUI AUDIO dict.")
    sr = int(audio.get("sample_rate") or 0)
    waveform = audio.get("waveform")
    if sr <= 0 or waveform is None:
        raise ValueError("[DreamFlow RIFE] Audio input is missing a valid sample_rate or waveform.")

    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().float().numpy()

    try:
        import numpy as np

        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim != 2:
            raise ValueError(f"[DreamFlow RIFE] Unsupported audio waveform shape: {arr.shape}")
        if arr.shape[1] == 0:
            raise ValueError("[DreamFlow RIFE] Audio waveform has 0 samples.")
        channels, num_samples = arr.shape
        pcm = np.clip(arr.T, -1.0, 1.0)
        pcm_bytes = np.rint(pcm * 32767.0).astype("<i2").tobytes()
    except ImportError:
        # Pure-Python fallback for environments without numpy.
        data = waveform[0] if isinstance(waveform, list) and waveform and isinstance(waveform[0], list) and waveform[0] and isinstance(waveform[0][0], list) else waveform
        if isinstance(data, list) and data and not isinstance(data[0], list):
            data = [data]
        if not isinstance(data, list) or not data or not data[0]:
            raise ValueError("[DreamFlow RIFE] Audio waveform has 0 samples.")
        channels = len(data)
        num_samples = len(data[0])
        flat_i16 = []
        for s_idx in range(num_samples):
            for ch in range(channels):
                v = max(-1.0, min(1.0, float(data[ch][s_idx])))
                flat_i16.append(int(round(v * 32767.0)))
        pcm_bytes = struct.pack(f"<{len(flat_i16)}h", *flat_i16)

    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(int(channels))
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)

    return float(num_samples) / float(sr)


def _valid_audio(audio: dict | None) -> bool:
    if not isinstance(audio, dict):
        return False
    sr = float(audio.get("sample_rate") or 0)
    wf = audio.get("waveform")
    if sr <= 0 or wf is None:
        return False
    return int(wf.shape[-1]) > 0


class AsyncPipeWriter:
    """Background daemon writer streaming raw frame bytes into an FFmpeg stdin pipe."""

    def __init__(self, pipe, max_queue: int = 8) -> None:
        self._pipe = pipe
        self._queue: queue.Queue[bytes | object] = queue.Queue(maxsize=max_queue)
        self._sentinel = object()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="DreamFlowPipeWriter", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is self._sentinel:
                    break
                self._pipe.write(item)
            self._pipe.flush()
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def write(self, data: bytes) -> None:
        """Enqueue a frame buffer, raising immediately if the pipe writer failed."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed AsyncPipeWriter.")
        while True:
            if self._error is not None:
                raise self._error
            try:
                self._queue.put(data, timeout=0.05)
                return
            except queue.Full:
                if self._stop.is_set() or self._error is not None:
                    raise (self._error or BrokenPipeError("Pipe writer stopped unexpectedly."))

    def close(self, abort: bool = False) -> None:
        """Flush pending frames, join the writer thread, and close the underlying pipe."""
        if self._closed:
            return
        self._closed = True
        if abort:
            self._stop.set()
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        while self._thread.is_alive():
            try:
                self._queue.put(self._sentinel, timeout=0.05)
                break
            except queue.Full:
                if abort:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                elif self._stop.is_set():
                    break
        self._thread.join(timeout=10.0)
        try:
            self._pipe.close()
        except Exception:
            pass
        if not abort and self._error is not None:
            raise self._error


class GPUFrameCache:
    """Sliding-window GPU cache storing padded frame tensors, encoded features, and raw RGB24 bytes."""

    def __init__(self, net, dev, dtype, ph: int, pw: int) -> None:
        self._net = net
        self._dev = dev
        self._dtype = dtype
        self._ph = ph
        self._pw = pw
        self._items: dict[int, tuple[object, object, bytes]] = {}

    def _prepare(self, idx: int, frame_rgb_u8=None, frame_tensor_hwc=None) -> tuple[object, object, bytes]:
        import numpy as np
        import torch
        import torch.nn.functional as F

        if frame_rgb_u8 is not None:
            writable_u8 = np.array(frame_rgb_u8, dtype=np.uint8, copy=True, order="C")
            raw_bytes = writable_u8.tobytes()
            t = torch.from_numpy(writable_u8).to(self._dev, dtype=self._dtype)
            t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        elif frame_tensor_hwc is not None:
            rgb_hwc = frame_tensor_hwc[..., :3]
            raw_u8 = (
                rgb_hwc.detach()
                .float()
                .clamp(0.0, 1.0)
                .mul(255.0)
                .round()
                .byte()
                .contiguous()
                .cpu()
                .numpy()
            )
            raw_bytes = raw_u8.tobytes()
            t = rgb_hwc.permute(2, 0, 1).unsqueeze(0).to(self._dev, dtype=self._dtype).clamp(0.0, 1.0)
        else:
            raise ValueError(f"[DreamFlow RIFE] Frame {idx} has neither uint8 array nor tensor.")

        if self._ph or self._pw:
            t = F.pad(t, (0, self._pw, 0, self._ph), mode="replicate")
        feat = self._net.encode(t)
        return (t, feat, raw_bytes)

    def ensure_from_tensor(self, idx: int, images) -> tuple[object, object, bytes]:
        if idx not in self._items:
            self._items[idx] = self._prepare(idx, None, images[idx])
        return self._items[idx]

    def put_uint8(self, idx: int, frame_rgb_u8) -> tuple[object, object, bytes]:
        if idx not in self._items:
            self._items[idx] = self._prepare(idx, frame_rgb_u8, None)
        return self._items[idx]

    def get(self, idx: int) -> tuple[object, object, bytes]:
        return self._items[idx]

    def evict_before(self, min_idx: int) -> None:
        stale = [k for k in self._items if k < min_idx]
        for k in stale:
            del self._items[k]

    def clear(self) -> None:
        self._items.clear()


def _warp_grid(h: int, w: int, device):
    import torch

    div = torch.tensor([(w - 1.0) / 2.0, (h - 1.0) / 2.0], dtype=torch.float32, device=device)
    gx = torch.linspace(-1.0, 1.0, w, dtype=torch.float32, device=device).view(1, 1, 1, w).expand(-1, -1, h, -1)
    gy = torch.linspace(-1.0, 1.0, h, dtype=torch.float32, device=device).view(1, 1, h, 1).expand(-1, -1, -1, w)
    return div, torch.cat([gx, gy], 1)


def _compute_scene_cuts_tensor(images, threshold: float) -> set[int]:
    """Vectorized scene-cut detection over an [N, H, W, C] float tensor."""
    import torch
    import torch.nn.functional as F

    n = int(images.shape[0])
    if threshold <= 0.0 or n <= 1:
        return set()

    thumbs = []
    chunk = 64
    with torch.inference_mode():
        for start in range(0, n, chunk):
            part = images[start : start + chunk, ..., :3].float().permute(0, 3, 1, 2)
            thumbs.append(F.interpolate(part, size=(45, 80), mode="area"))
        all_thumbs = torch.cat(thumbs, dim=0)
        diffs = (all_thumbs[1:] - all_thumbs[:-1]).abs().mean(dim=(1, 2, 3))
    return {int(i) for i in torch.nonzero(diffs >= threshold, as_tuple=False).flatten().tolist()}


def _box_thumb_u8(frame_u8):
    """Compute a normalized 80x45 float32 RGB thumbnail for streaming cut detection."""
    import numpy as np

    try:
        from PIL import Image

        small = Image.fromarray(frame_u8).resize((80, 45), Image.Resampling.BOX)
        return np.asarray(small, dtype=np.float32) / 255.0
    except Exception:
        h, w, _ = frame_u8.shape
        ys = np.linspace(0, h - 1, 45, dtype=np.intp)
        xs = np.linspace(0, w - 1, 80, dtype=np.intp)
        return frame_u8[np.ix_(ys, xs)].astype(np.float32) / 255.0


def _check_interrupted() -> None:
    try:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        return


def _get_torch_device():
    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except ImportError:
        import torch

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _soft_empty_cache() -> None:
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
    except ImportError:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_rife_batch(net, cache: GPUFrameCache, pair_items: list[tuple[int, float]], div, grid, h: int, w: int, dev, dtype):
    """Run one batched IFNet pass and return contiguous uint8 [B, H, W, 3] numpy array."""
    import torch

    a_list = []
    b_list = []
    f0_list = []
    f1_list = []
    t_list = []
    for i, t in pair_items:
        ta, fa, _ = cache.get(i)
        tb, fb, _ = cache.get(i + 1)
        a_list.append(ta)
        b_list.append(tb)
        f0_list.append(fa)
        f1_list.append(fb)
        t_list.append(t)

    a = torch.cat(a_list, dim=0)
    b = torch.cat(b_list, dim=0)
    f0 = torch.cat(f0_list, dim=0)
    f1 = torch.cat(f1_list, dim=0)
    padded_h, padded_w = a.shape[2], a.shape[3]
    ts = torch.tensor(t_list, device=dev, dtype=dtype).view(-1, 1, 1, 1).expand(-1, 1, padded_h, padded_w)

    mid = net(a, b, ts, div, grid, f0, f1)[:, :, :h, :w]
    return mid.clamp(0.0, 1.0).mul(255.0).round().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()


def _probe_video(ffmpeg_bin: str, video_path: str) -> tuple[dict, bool]:
    """Read primary video stream metadata and audio presence using ffprobe."""
    ffprobe_bin = find_ffprobe(ffmpeg_bin)
    if not ffprobe_bin:
        return {}, False
    out = subprocess.check_output(
        [ffprobe_bin, "-v", "error", "-show_streams", "-of", "json", str(video_path)],
        text=True,
    )
    streams = json.loads(out).get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"[DreamFlow RIFE] No video stream found in {video_path}.")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return video_stream, has_audio


def interpolate_images_to_mp4(
    images,
    output_path: str,
    source_fps: float,
    target_fps: float,
    model_key: str,
    scale_mode: str = "auto",
    scene_cut: float = 0.15,
    encoder_pref: str = "auto",
    crf: int = 17,
    batch_size: int = 8,
    audio: dict | None = None,
    match_audio_duration: bool = True,
    progress_cb=None,
) -> dict:
    """Stream ComfyUI IMAGE frames through GPU RIFE directly into an MP4 file."""
    import torch
    from tqdm import tqdm

    n, h, w, _ = images.shape
    if n == 0:
        raise ValueError("[DreamFlow RIFE] Input image batch is empty (0 frames).")

    src_fps = float(source_fps)
    dst_fps = float(target_fps)
    has_audio = _valid_audio(audio)

    ffmpeg_bin = find_ffmpeg()
    encoder = detect_encoder(encoder_pref, ffmpeg_bin)
    spec = get_model_spec(model_key)
    scale = resolve_scale(h, w, scale_mode)
    ph, pw, _ = compute_padding(h, w, spec.modulo, scale)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dreamflow_rife_") as tmp_dir:
        wav_path: str | None = None
        audio_dur: float | None = None
        if has_audio:
            wav_path = os.path.join(tmp_dir, "audio.wav")
            audio_dur = write_audio_wav(audio, wav_path)

        dur = audio_dur if (has_audio and match_audio_duration and audio_dur is not None) else (n / src_fps)
        out_count = max(1, int(round(dur * dst_fps)))
        steps = plan_frames(n, src_fps, dst_fps, out_count)
        cuts = _compute_scene_cuts_tensor(images, float(scene_cut))

        dev = _get_torch_device()
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        _soft_empty_cache()
        net = load_model(model_key).to(dev, dtype)
        net.scale_list = [s / scale for s in spec.base_scales]
        div, grid = _warp_grid(h + ph, w + pw, dev)
        cache = GPUFrameCache(net, dev, dtype, ph, pw)

        enc_args = build_encode_args(
            ffmpeg_bin=ffmpeg_bin,
            output_path=output_path,
            w=w,
            h=h,
            target_fps=dst_fps,
            encoder=encoder,
            crf=crf,
            audio_wav_path=wav_path,
        )

        log_path = os.path.join(tmp_dir, "ffmpeg.log")
        enc = None
        writer = None
        abort = False
        generated_frames = 0
        held_cuts = 0
        bar = tqdm(total=out_count, desc=f"DreamFlow RIFE ({model_key})", unit="frame")

        try:
            with open(log_path, "wb") as log_fh:
                enc = subprocess.Popen(enc_args, stdin=subprocess.PIPE, stderr=log_fh)
                writer = AsyncPipeWriter(enc.stdin)

                with torch.inference_mode():
                    cursor = 0
                    while cursor < out_count:
                        _check_interrupted()
                        batch_jobs: list[tuple[int, float]] = []
                        batch_start = cursor
                        max_window = max(batch_size * 2, 16)
                        while (
                            cursor < out_count
                            and len(batch_jobs) < batch_size
                            and (cursor - batch_start) < max_window
                        ):
                            i, t = steps[cursor]
                            if t > 0.0 and i not in cuts:
                                batch_jobs.append((i, t))
                            cursor += 1

                        if batch_jobs:
                            for i, _ in batch_jobs:
                                cache.ensure_from_tensor(i, images)
                                cache.ensure_from_tensor(i + 1, images)
                            synth_u8 = _run_rife_batch(net, cache, batch_jobs, div, grid, h, w, dev, dtype)
                        else:
                            synth_u8 = None

                        synth_pos = 0
                        for k in range(batch_start, cursor):
                            i, t = steps[k]
                            if t == 0.0:
                                _, _, raw_bytes = cache.ensure_from_tensor(i, images)
                                writer.write(raw_bytes)
                            elif i in cuts:
                                pick = i if t < 0.5 else min(i + 1, n - 1)
                                _, _, raw_bytes = cache.ensure_from_tensor(pick, images)
                                writer.write(raw_bytes)
                                held_cuts += 1
                            else:
                                writer.write(synth_u8[synth_pos].tobytes())
                                synth_pos += 1
                                generated_frames += 1

                        min_keep = steps[cursor][0] if cursor < out_count else n
                        cache.evict_before(min_keep)

                        step_n = cursor - batch_start
                        bar.update(step_n)
                        if progress_cb is not None:
                            progress_cb(step_n, out_count)

                writer.close(abort=False)
                if enc.wait() != 0:
                    raise RuntimeError(f"FFmpeg exited with code {enc.returncode}.")
        except BaseException as exc:
            abort = True
            if writer is not None:
                writer.close(abort=True)
            if enc is not None and enc.poll() is None:
                enc.kill()
                enc.wait()
            if isinstance(exc, (BrokenPipeError, RuntimeError, OSError)):
                detail = ""
                if os.path.isfile(log_path):
                    with open(log_path, "r", errors="replace") as lf:
                        detail = lf.read()[-2500:]
                raise RuntimeError(f"[DreamFlow RIFE] Streaming encode failed: {exc}\n{detail}") from exc
            raise
        finally:
            bar.close()
            cache.clear()
            net.to("cpu")
            _soft_empty_cache()

    return {
        "input_frames": int(n),
        "output_frames": int(out_count),
        "generated_frames": int(generated_frames),
        "held_cuts": int(held_cuts),
        "source_fps": src_fps,
        "target_fps": dst_fps,
        "duration": float(out_count) / dst_fps,
        "encoder": encoder,
        "scale": scale,
        "model": model_key,
        "audio_matched": bool(has_audio and match_audio_duration),
        "output_path": output_path,
    }


def interpolate_video_to_mp4(
    video_path: str,
    output_path: str,
    source_fps_fallback: float,
    target_fps: float,
    model_key: str,
    scale_mode: str = "auto",
    scene_cut: float = 0.15,
    encoder_pref: str = "auto",
    crf: int = 17,
    batch_size: int = 8,
    audio: dict | None = None,
    match_audio_duration: bool = False,
    progress_cb=None,
) -> dict:
    """Dual-pipe Colab-style FFmpeg streaming RIFE directly from an input video file to MP4."""
    import numpy as np
    import torch
    from tqdm import tqdm

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"[DreamFlow RIFE] Input video file not found: {video_path}")

    ffmpeg_bin = find_ffmpeg()
    encoder = detect_encoder(encoder_pref, ffmpeg_bin)
    stream_meta, has_src_audio = _probe_video(ffmpeg_bin, video_path)
    if not stream_meta or not stream_meta.get("width") or not stream_meta.get("height"):
        raise RuntimeError(
            "[DreamFlow RIFE] ffprobe is required to inspect VIDEO inputs (width/height/fps). "
            "Install ffprobe or pass IMAGE frames instead."
        )

    w = int(stream_meta["width"])
    h = int(stream_meta["height"])
    rate_str = stream_meta.get("avg_frame_rate") or stream_meta.get("r_frame_rate") or ""
    src_fps_frac = Fraction(rate_str) if rate_str and rate_str != "0/0" else Fraction(str(float(source_fps_fallback)))
    src_fps = float(src_fps_frac)
    dst_fps = float(target_fps)

    nb_frames_raw = stream_meta.get("nb_frames")
    estimated_in = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else 0

    spec = get_model_spec(model_key)
    scale = resolve_scale(h, w, scale_mode)
    ph, pw, _ = compute_padding(h, w, spec.modulo, scale)
    matrix, source_range, _ = resolve_color_meta(h, stream_meta)

    has_override_audio = _valid_audio(audio)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="dreamflow_rife_vid_") as tmp_dir:
        wav_path: str | None = None
        audio_dur: float | None = None
        if has_override_audio:
            wav_path = os.path.join(tmp_dir, "audio.wav")
            audio_dur = write_audio_wav(audio, wav_path)

        dec_args = [
            ffmpeg_bin,
            "-v",
            "error",
            "-nostdin",
            "-noautorotate",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-vf",
            f"scale=in_color_matrix={matrix}:in_range={source_range}:out_range=pc",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        enc_args = build_encode_args(
            ffmpeg_bin=ffmpeg_bin,
            output_path=output_path,
            w=w,
            h=h,
            target_fps=dst_fps,
            encoder=encoder,
            crf=crf,
            audio_wav_path=wav_path,
            source_video_path=(video_path if (has_src_audio and not wav_path) else None),
            color_meta=stream_meta,
        )

        dev = _get_torch_device()
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        _soft_empty_cache()
        net = load_model(model_key).to(dev, dtype)
        net.scale_list = [s / scale for s in spec.base_scales]
        div, grid = _warp_grid(h + ph, w + pw, dev)
        cache = GPUFrameCache(net, dev, dtype, ph, pw)

        frame_bytes = w * h * 3
        log_path = os.path.join(tmp_dir, "ffmpeg.log")
        dec = None
        enc = None
        writer = None
        decoded_frames: int = 0
        total_source_frames: int | None = None
        thumbs: dict[int, object] = {}
        cuts: set[int] = set()
        cut_thresh = float(scene_cut)
        generated_frames = 0
        held_cuts = 0
        out_frames_written = 0

        est_out = max(1, int(round((estimated_in / src_fps) * dst_fps))) if estimated_in > 0 else None
        bar = tqdm(total=est_out, desc=f"DreamFlow RIFE ({model_key})", unit="frame")

        def read_next_source() -> bool:
            nonlocal decoded_frames, total_source_frames
            if total_source_frames is not None:
                return False
            raw = dec.stdout.read(frame_bytes)
            if not raw:
                total_source_frames = decoded_frames
                return False
            if len(raw) != frame_bytes:
                raise RuntimeError(f"[DreamFlow RIFE] Incomplete frame read from FFmpeg ({len(raw)} != {frame_bytes}).")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            idx = decoded_frames
            cache.put_uint8(idx, arr)
            if cut_thresh > 0.0:
                thumb = _box_thumb_u8(arr)
                thumbs[idx] = thumb
                if idx - 1 in thumbs and float(np.abs(thumbs[idx - 1] - thumb).mean()) >= cut_thresh:
                    cuts.add(idx - 1)
            decoded_frames += 1
            return True

        def ensure_decoded_through(target_idx: int) -> bool:
            while decoded_frames <= target_idx:
                if not read_next_source():
                    return False
            return True

        try:
            with open(log_path, "wb") as log_fh:
                dec = subprocess.Popen(dec_args, stdout=subprocess.PIPE, stderr=log_fh)
                enc = subprocess.Popen(enc_args, stdin=subprocess.PIPE, stderr=log_fh)
                writer = AsyncPipeWriter(enc.stdin)

                if not ensure_decoded_through(0):
                    raise RuntimeError("[DreamFlow RIFE] Source video contains 0 decodable frames.")

                ratio = src_fps / dst_fps
                target_out_count: int | None = None
                if has_override_audio and match_audio_duration and audio_dur is not None:
                    target_out_count = max(1, int(round(audio_dur * dst_fps)))

                k = 0
                with torch.inference_mode():
                    while True:
                        _check_interrupted()
                        if target_out_count is not None and k >= target_out_count:
                            break

                        batch_plan: list[tuple[int, int, float]] = []
                        while len(batch_plan) < batch_size:
                            if target_out_count is not None and k >= target_out_count:
                                break
                            pos = k * ratio
                            i = int(math.floor(pos + 1e-6))
                            if total_source_frames is not None:
                                i = min(i, total_source_frames - 1)
                                pos = min(pos, total_source_frames - 1)
                            else:
                                if not ensure_decoded_through(i):
                                    # Just hit EOF at total_source_frames.
                                    if target_out_count is None:
                                        target_out_count = max(1, int(round((total_source_frames / src_fps) * dst_fps)))
                                    if k >= target_out_count:
                                        break
                                    i = total_source_frames - 1
                                    pos = float(i)

                            t = pos - i
                            if t < 1e-3 or (total_source_frames is not None and i >= total_source_frames - 1):
                                t = 0.0
                            else:
                                # Need frame i + 1 to interpolate; check if i is actually the last frame.
                                if not ensure_decoded_through(i + 1):
                                    if target_out_count is None:
                                        target_out_count = max(1, int(round((total_source_frames / src_fps) * dst_fps)))
                                    t = 0.0

                            batch_plan.append((k, i, float(t)))
                            k += 1

                        if not batch_plan:
                            break

                        rife_jobs = [(i, t) for _, i, t in batch_plan if t > 0.0 and i not in cuts]
                        synth_u8 = _run_rife_batch(net, cache, rife_jobs, div, grid, h, w, dev, dtype) if rife_jobs else None

                        synth_pos = 0
                        for _, i, t in batch_plan:
                            if t == 0.0:
                                _, _, raw_bytes = cache.get(i)
                                writer.write(raw_bytes)
                            elif i in cuts:
                                pick = i if (t < 0.5 or total_source_frames is not None and i >= total_source_frames - 1) else (i + 1)
                                _, _, raw_bytes = cache.get(pick)
                                writer.write(raw_bytes)
                                held_cuts += 1
                            else:
                                writer.write(synth_u8[synth_pos].tobytes())
                                synth_pos += 1
                                generated_frames += 1
                            out_frames_written += 1

                        next_pos = k * ratio
                        min_keep = int(math.floor(next_pos + 1e-6))
                        if total_source_frames is not None:
                            min_keep = min(min_keep, total_source_frames - 1)
                        cache.evict_before(min_keep)
                        for stale_t in [tid for tid in thumbs if tid < min_keep - 1]:
                            del thumbs[stale_t]

                        bar.update(len(batch_plan))
                        if progress_cb is not None:
                            progress_cb(len(batch_plan), target_out_count or est_out or out_frames_written)

                early_stop = total_source_frames is None
                if dec.stdout is not None:
                    dec.stdout.close()
                writer.close(abort=False)
                if early_stop:
                    if dec.poll() is None:
                        dec.terminate()
                        try:
                            dec.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            dec.kill()
                            dec.wait()
                    else:
                        dec.wait()
                    dec_ok = True
                else:
                    dec_ok = dec.wait() == 0
                enc_ok = enc.wait() == 0
                if not dec_ok or not enc_ok:
                    raise RuntimeError(
                        f"FFmpeg process failed (decode={dec.returncode}, encode={enc.returncode})."
                    )
        except BaseException as exc:
            if writer is not None:
                writer.close(abort=True)
            for proc in (dec, enc):
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if isinstance(exc, (BrokenPipeError, RuntimeError, OSError)):
                detail = ""
                if os.path.isfile(log_path):
                    with open(log_path, "r", errors="replace") as lf:
                        detail = lf.read()[-2500:]
                raise RuntimeError(f"[DreamFlow RIFE] Video streaming failed: {exc}\n{detail}") from exc
            raise
        finally:
            bar.close()
            cache.clear()
            net.to("cpu")
            _soft_empty_cache()

    n_in = total_source_frames if total_source_frames is not None else decoded_frames
    return {
        "input_frames": int(n_in),
        "output_frames": int(out_frames_written),
        "generated_frames": int(generated_frames),
        "held_cuts": int(held_cuts),
        "source_fps": src_fps,
        "target_fps": dst_fps,
        "duration": float(out_frames_written) / dst_fps,
        "encoder": encoder,
        "scale": scale,
        "model": model_key,
        "audio_matched": bool(has_override_audio and match_audio_duration),
        "output_path": output_path,
    }
