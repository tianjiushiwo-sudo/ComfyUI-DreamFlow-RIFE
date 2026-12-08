"""Unit tests for ComfyUI-DreamFlow-RIFE pure-Python and FFmpeg-command logic."""

from __future__ import annotations

import importlib.util
import io
import math
import os
import sys
import tempfile
import types
import unittest
import urllib.error
import wave

PACK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "dreamflow_rife_testpkg"


def _load_package():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    init_path = os.path.join(PACK_ROOT, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        init_path,
        submodule_search_locations=[PACK_ROOT],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


PKG = _load_package()
models = sys.modules[f"{PKG_NAME}.models"]
engine = sys.modules[f"{PKG_NAME}.engine"]
nodes = sys.modules[f"{PKG_NAME}.nodes"]


class TestModelsRegistry(unittest.TestCase):
    def test_curated_modern_models(self):
        self.assertEqual(models.DEFAULT_MODEL, "rife425_heavy")
        self.assertEqual(
            models.MODEL_NAMES,
            ["rife425_heavy", "rife425", "rife425_lite", "rife49", "rife426"],
        )

        heavy = models.get_model_spec("rife425_heavy")
        self.assertEqual(heavy.arch, "4.25_heavy")
        self.assertEqual(heavy.modulo, 64)
        self.assertEqual(heavy.base_scales, (16, 8, 4, 2, 1))
        self.assertIn("flownet_v4.25.heavy.pkl", heavy.aliases)

        lite = models.get_model_spec("rife425_lite")
        self.assertEqual(lite.modulo, 128)
        self.assertEqual(lite.base_scales, (32, 16, 8, 4, 1))
        self.assertIn("flownet_v4.25.lite.pkl", lite.aliases)

        r49 = models.get_model_spec("rife49")
        self.assertEqual(r49.modulo, 32)
        self.assertEqual(r49.base_scales, (8, 4, 2, 1))
        self.assertIn("rife49.pth", r49.aliases)
        self.assertEqual(len(r49.urls), 2)

        r425 = models.get_model_spec("rife425")
        r426 = models.get_model_spec("rife426")
        self.assertEqual(r425.arch, "4.25")
        self.assertEqual(r426.arch, "4.25")
        self.assertEqual(r425.modulo, 64)
        self.assertEqual(r426.modulo, 64)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            models.get_model_spec("rife36_hd")

    def test_find_model_path_in_weights_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_weights = os.path.join(tmp, "rife49.pth")
            with open(fake_weights, "wb") as f:
                f.write(b"dummy")
            orig_search = models.search_dirs
            try:
                models.search_dirs = lambda: [tmp]
                self.assertEqual(models.find_model_path("rife49"), fake_weights)
                self.assertIsNone(models.find_model_path("rife425"))
            finally:
                models.search_dirs = orig_search

    def test_clean_state_dict_strips_module_before_filtering(self):
        raw = {
            "module.block0.conv0.0.weight": 1,
            "encode.cnn0.weight": 2,
            "module.teacher.conv0.0.0.weight": 3,
            "module.caltime.0.weight": 4,
            "teacher.lastconv.0.bias": 5,
            "caltime.8.bias": 6,
        }
        cleaned = models._clean_state_dict(raw)
        self.assertEqual(
            cleaned,
            {
                "block0.conv0.0.weight": 1,
                "encode.cnn0.weight": 2,
            },
        )
        wrapped = {"state_dict": raw}
        self.assertEqual(models._clean_state_dict(wrapped), cleaned)


class TestEngineHelpers(unittest.TestCase):
    def test_resolve_scale(self):
        self.assertEqual(engine.resolve_scale(768, 1344, "auto"), 1.0)
        self.assertEqual(engine.resolve_scale(1536, 2688, "auto"), 0.5)
        self.assertEqual(engine.resolve_scale(1200, 1200, "auto"), 0.5)
        self.assertEqual(engine.resolve_scale(768, 2100, "auto"), 0.5)
        self.assertEqual(engine.resolve_scale(1536, 2688, "1.0"), 1.0)
        self.assertEqual(engine.resolve_scale(768, 1344, "0.5"), 0.5)
        with self.assertRaises(ValueError):
            engine.resolve_scale(768, 1344, "2.0")

    def test_compute_padding_matches_vs_rife(self):
        # 1344x768 at scale=1.0 -> exact zero padding for 4.9 (mod 32) and 4.25/4.26 (mod 64)
        self.assertEqual(engine.compute_padding(768, 1344, 32, 1.0), (0, 0, 32))
        self.assertEqual(engine.compute_padding(768, 1344, 64, 1.0), (0, 0, 64))
        # 2688x1536 (RelayVSR 2x of 1344x768) at scale=0.5 -> align=128 -> exact zero padding!
        self.assertEqual(engine.compute_padding(1536, 2688, 64, 0.5), (0, 0, 128))
        self.assertEqual(engine.compute_padding(1536, 2688, 32, 0.5), (0, 0, 64))
        # 2112x1216 at scale=0.5 with mod 64 (align=128) -> pads cleanly to 1280x2176
        self.assertEqual(engine.compute_padding(1216, 2112, 64, 0.5), (64, 64, 128))

    def test_plan_frames(self):
        # Exact 2x: 4 frames @ 24fps -> 8 frames @ 48fps
        steps_2x = engine.plan_frames(4, 24.0, 48.0, 8)
        self.assertEqual(
            steps_2x,
            [(0, 0.0), (0, 0.5), (1, 0.0), (1, 0.5), (2, 0.0), (2, 0.5), (3, 0.0), (3, 0.0)],
        )
        # 24 -> 60 fps (ratio = 0.4): 2 frames -> 5 frames
        steps_60 = engine.plan_frames(2, 24.0, 60.0, 5)
        self.assertEqual(steps_60[0], (0, 0.0))
        self.assertAlmostEqual(steps_60[1][1], 0.4, places=5)
        self.assertAlmostEqual(steps_60[2][1], 0.8, places=5)
        self.assertEqual(steps_60[3], (1, 0.0))
        self.assertEqual(steps_60[4], (1, 0.0))
        # 1-frame edge case
        self.assertEqual(engine.plan_frames(1, 24.0, 48.0, 3), [(0, 0.0), (0, 0.0), (0, 0.0)])

    def test_build_encode_args(self):
        nvenc_args = engine.build_encode_args(
            ffmpeg_bin="ffmpeg",
            output_path="out.mp4",
            w=2688,
            h=1536,
            target_fps=60.0,
            encoder="h264_nvenc",
            crf=17,
            audio_wav_path="aud.wav",
        )
        self.assertIn("h264_nvenc", nvenc_args)
        self.assertIn("yuv420p", nvenc_args)
        self.assertIn("aac", nvenc_args)
        self.assertIn("+faststart", nvenc_args)
        self.assertIn("scale=in_range=pc:out_color_matrix=bt709:out_range=tv", nvenc_args)

        odd_nvenc_args = engine.build_encode_args(
            ffmpeg_bin="ffmpeg",
            output_path="out3.mp4",
            w=641,
            h=480,
            target_fps=48.0,
            encoder="h264_nvenc",
            crf=18,
        )
        self.assertIn("yuv444p", odd_nvenc_args)
        self.assertIn("libx264", odd_nvenc_args)
        self.assertNotIn("h264_nvenc", odd_nvenc_args)

        odd_x264_args = engine.build_encode_args(
            ffmpeg_bin="ffmpeg",
            output_path="out2.mp4",
            w=641,
            h=480,
            target_fps=48.0,
            encoder="libx264",
            crf=18,
            source_video_path="src.mp4",
            color_meta={"color_space": "smpte170m", "color_range": "pc"},
        )
        self.assertIn("libx264", odd_x264_args)
        self.assertIn("yuv444p", odd_x264_args)
        self.assertIn("copy", odd_x264_args)
        self.assertIn("scale=in_range=pc:out_color_matrix=bt601:out_range=pc", odd_x264_args)

    def test_write_audio_wav(self):
        sr = 16000
        num_samples = sr // 4
        ch0 = [math.sin(2 * math.pi * 440.0 * k / sr) for k in range(num_samples)]
        ch1 = [math.cos(2 * math.pi * 440.0 * k / sr) for k in range(num_samples)]
        wf = [[ch0, ch1]]
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "test.wav")
            dur = engine.write_audio_wav({"waveform": wf, "sample_rate": sr}, wav_path)
            self.assertAlmostEqual(dur, 0.25, places=4)
            with wave.open(wav_path, "rb") as w:
                self.assertEqual(w.getnchannels(), 2)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getframerate(), sr)
                self.assertEqual(w.getnframes(), num_samples)

    def test_async_pipe_writer_flush_and_error_propagation(self):
        buf = io.BytesIO()
        writer = engine.AsyncPipeWriter(buf, max_queue=2)
        writer.write(b"abc")
        writer.write(b"12345")
        writer.close()
        self.assertTrue(buf.closed)

        class BrokenPipe:
            def write(self, data):
                raise BrokenPipeError("pipe closed")

            def flush(self):
                pass

            def close(self):
                pass

        bad_writer = engine.AsyncPipeWriter(BrokenPipe(), max_queue=2)
        with self.assertRaises((BrokenPipeError, RuntimeError)):
            for _ in range(10):
                bad_writer.write(b"x" * 16)
            bad_writer.close()


class TestNodeDefinition(unittest.TestCase):
    def test_node_mappings_and_schema(self):
        self.assertIn("DreamFlowRIFEInterpolate", PKG.NODE_CLASS_MAPPINGS)
        self.assertIn("DreamFlowRIFEInterpolate", PKG.NODE_DISPLAY_NAME_MAPPINGS)
        cls = PKG.NODE_CLASS_MAPPINGS["DreamFlowRIFEInterpolate"]
        schema = cls.INPUT_TYPES()
        self.assertEqual(
            schema["required"]["model"][0],
            ["rife425_heavy", "rife425", "rife425_lite", "rife49", "rife426"],
        )
        self.assertEqual(schema["required"]["model"][1]["default"], "rife425_heavy")
        self.assertEqual(schema["required"]["batch_size"][1]["default"], 4)
        self.assertIn("images", schema["optional"])
        self.assertIn("video", schema["optional"])
        self.assertIn("audio", schema["optional"])
        self.assertEqual(cls.RETURN_TYPES, ("VIDEO", "FLOAT", "STRING"))
        self.assertEqual(cls.CATEGORY, "DreamFlow/video")

    def test_wrap_video_output_uses_comfy_api(self):
        fake_mod = types.ModuleType("comfy_api.latest._input_impl.video_types")

        class FakeVideoFromFile:
            def __init__(self, path):
                self.path = path

        fake_mod.VideoFromFile = FakeVideoFromFile
        saved = {
            name: sys.modules.get(name)
            for name in ("comfy_api", "comfy_api.latest", "comfy_api.latest._input_impl", "comfy_api.latest._input_impl.video_types")
        }
        try:
            sys.modules["comfy_api"] = types.ModuleType("comfy_api")
            sys.modules["comfy_api.latest"] = types.ModuleType("comfy_api.latest")
            sys.modules["comfy_api.latest._input_impl"] = types.ModuleType("comfy_api.latest._input_impl")
            sys.modules["comfy_api.latest._input_impl.video_types"] = fake_mod
            wrapped = nodes._wrap_video_output("/tmp/demo.mp4")
            self.assertIsInstance(wrapped, FakeVideoFromFile)
            self.assertEqual(wrapped.path, "/tmp/demo.mp4")
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestModelDownload(unittest.TestCase):
    def setUp(self):
        self._orig_delay = models._DOWNLOAD_RETRY_DELAY
        self._orig_urlopen = models.urllib.request.urlopen
        models._DOWNLOAD_RETRY_DELAY = 0.0

    def tearDown(self):
        models._DOWNLOAD_RETRY_DELAY = self._orig_delay
        models.urllib.request.urlopen = self._orig_urlopen

    def test_download_resumes_after_incomplete_stream(self):
        payload = bytes((i % 251) for i in range(1000))
        seen_ranges: list[str | None] = []

        def fake_urlopen(req, timeout=30):
            seen_ranges.append(req.headers.get("Range"))
            if len(seen_ranges) == 1:
                return _FakeHttpResponse(
                    payload[:600],
                    status=200,
                    headers={"Content-Length": str(len(payload))},
                )
            self.assertEqual(req.headers.get("Range"), "bytes=600-")
            return _FakeHttpResponse(
                payload[600:],
                status=206,
                headers={
                    "Content-Length": str(len(payload) - 600),
                    "Content-Range": f"bytes 600-{len(payload) - 1}/{len(payload)}",
                },
            )

        models.urllib.request.urlopen = fake_urlopen
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "rife425_heavy.pth")
            out = models.download_model("rife425_heavy", dest_path=dest)
            self.assertEqual(out, dest)
            self.assertFalse(os.path.exists(dest + ".part"))
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            self.assertEqual(seen_ranges, [None, "bytes=600-"])

    def test_download_handles_200_when_server_ignores_range(self):
        payload = bytes((i % 199) for i in range(1000))
        calls = {"n": 0}

        def fake_urlopen(req, timeout=30):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeHttpResponse(
                    payload[:400],
                    status=200,
                    headers={"Content-Length": str(len(payload))},
                )
            self.assertEqual(req.headers.get("Range"), "bytes=400-")
            return _FakeHttpResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        models.urllib.request.urlopen = fake_urlopen
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "rife425.pth")
            models.download_model("rife425", dest_path=dest)
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            self.assertEqual(calls["n"], 2)

    def test_download_recovers_from_416_stale_part(self):
        payload = b"valid-rife-checkpoint-" * 50
        seen_ranges: list[str | None] = []

        def fake_urlopen(req, timeout=30):
            seen_ranges.append(req.headers.get("Range"))
            if len(seen_ranges) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    416,
                    "Range Not Satisfiable",
                    {"Content-Range": f"bytes */{len(payload)}"},
                    io.BytesIO(b""),
                )
            return _FakeHttpResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        models.urllib.request.urlopen = fake_urlopen
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "rife425_lite.pth")
            with open(dest + ".part", "wb") as fh:
                fh.write(b"stale-" * 500)
            models.download_model("rife425_lite", dest_path=dest)
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            self.assertEqual(len(seen_ranges), 2)
            self.assertIsNone(seen_ranges[1])

    def test_download_falls_back_immediately_on_404(self):
        payload = b"mirror-rife49-bytes-" * 40
        urls_called: list[str] = []

        def fake_urlopen(req, timeout=30):
            urls_called.append(req.full_url)
            if len(urls_called) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", {}, io.BytesIO(b"")
                )
            return _FakeHttpResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        models.urllib.request.urlopen = fake_urlopen
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "rife49.pth")
            models.download_model("rife49", dest_path=dest)
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            spec = models.get_model_spec("rife49")
            self.assertEqual(urls_called, [spec.urls[0], spec.urls[1]])


if __name__ == "__main__":
    unittest.main()
