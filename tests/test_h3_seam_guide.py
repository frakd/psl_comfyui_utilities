# -*- coding: utf-8 -*-
"""验证 H3 接缝引导节点：latent 尾部切片、锚点放置、音频末端对齐与错误分支。"""
import importlib.util
import sys
import types
from pathlib import Path

NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"
FAIL = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + (f"  <- {detail}" if detail and not condition else ""))
    if not condition:
        FAIL.append(name)


try:
    import torch
except ImportError:
    print("SKIP  需要 torch")
    raise SystemExit(0)

_STUB_NAMES = ("comfy_api", "comfy_api.latest")
_PREVIOUS = {name: sys.modules.get(name) for name in _STUB_NAMES}


def _restore_modules():
    for name, previous in _PREVIOUS.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class _Anything:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


_io_stub = types.SimpleNamespace(
    ComfyNode=object,
    Schema=_Anything,
    NodeOutput=lambda *args, **kwargs: args,
    Conditioning=types.SimpleNamespace(Input=_Anything, Output=_Anything),
    Latent=types.SimpleNamespace(Input=_Anything, Output=_Anything),
    Int=types.SimpleNamespace(Input=_Anything, Output=_Anything),
    Combo=types.SimpleNamespace(Input=_Anything, Output=_Anything),
)

_comfy_api = types.ModuleType("comfy_api")
_comfy_api.__path__ = []
sys.modules["comfy_api"] = _comfy_api

_latest = types.ModuleType("comfy_api.latest")
_latest.io = _io_stub
sys.modules["comfy_api.latest"] = _latest
_comfy_api.latest = _latest

_spec = importlib.util.spec_from_file_location("h3_seam_guide", NODES_DIR / "h3_seam_guide.py")
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)


class FakeNested:
    """Stand-in for comfy.nested_tensor.NestedTensor."""

    def __init__(self, *tensors):
        self._tensors = tensors

    def unbind(self):
        return self._tensors


def video_latent(steps, h=2, w=3, channels=24):
    values = torch.arange(steps, dtype=torch.float32).view(1, 1, steps, 1, 1)
    return values.expand(1, channels, steps, h, w).clone()


def audio_latent(steps):
    values = torch.arange(steps, dtype=torch.float32).view(1, 1, 1, steps)
    return values.expand(1, 32, 2, steps).clone()


def empty_positive():
    return [["embedding", {}]]


def keyframes_of(conditioning):
    return conditioning[0][1]["minimax_keyframes"]


check("math: 2 steps cover 5 frames", module._pixel_frames(2) == 5)
check("math: 7 steps cover 22 frames", module._pixel_frames(7) == 22)
check("math: 5 frames is 2 steps", module._steps_for_frames(5) == 2)
check("math: 3 frames is not whole steps", module._steps_for_frames(3) is None)
check("math: step offsets", module._step_offsets(7) == [0, 1, 5, 9, 13, 17, 18])

# 37 steps == 124 frames, the stock 5s clip; 207 audio steps is its exact grid.
src_video = video_latent(37)
src_audio = audio_latent(207)
src = {"samples": [src_video, src_audio]}
target = {"samples": [video_latent(37)]}

out = module.build_guide(empty_positive(), target, src, 17, 5, 0)
kfs = keyframes_of(out)
check("video: two cond blocks", len(kfs) == 2, f"got {len(kfs)}")
check("video: indices follow frame_idx", [k["resolved_frame_index"] for k in kfs] == [17, 18])
check("video: one latent step per block",
      all(tuple(k["latent"].shape) == (1, 24, 1, 2, 3) for k in kfs))
check("video: block 0 is source step 35", torch.equal(kfs[0]["latent"][:, :, 0], src_video[:, :, 35]))
check("video: block 1 is source step 36", torch.equal(kfs[1]["latent"][:, :, 0], src_video[:, :, 36]))
check("video: conditioning embedding untouched", out[0][0] == "embedding")

out = module.build_guide(empty_positive(), target, src, 17, 5, 18)
kfs = keyframes_of(out)
audio_kf = [k for k in kfs if "audio_latent" in k]
check("audio: one audio block", len(audio_kf) == 1)
audio_kf = audio_kf[0]
check("audio: 18 frames is 30 steps", audio_kf["audio_latent"].shape[-1] == 30)
check("audio: tail content", torch.equal(audio_kf["audio_latent"], src_audio[..., 207 - 30:]))
expected_index = 37 / module.FRAME_RESCALE - 30 / module.FRAME_RESCALE
check("audio: end-aligned index", abs(audio_kf["resolved_frame_index"] - expected_index) < 1e-9,
      f"got {audio_kf['resolved_frame_index']}, want {expected_index}")
end_coord = (audio_kf["resolved_frame_index"] + 30 / module.FRAME_RESCALE) * module.FRAME_RESCALE
check("audio: end lands on the integer audio grid at the guide end",
      abs(end_coord - round(end_coord)) < 1e-6 and round(end_coord) == round(module.FRAME_RESCALE * 22),
      f"end coord {end_coord}")

out = module.build_guide(empty_positive(), target, src, -107, 5, 0)
check("frame_idx: negative counts from the end",
      [k["resolved_frame_index"] for k in keyframes_of(out)] == [17, 18])

out = module.build_guide(empty_positive(), target, src, 119, 5, 0)
check("frame_idx: window may end on the last frame",
      [k["resolved_frame_index"] for k in keyframes_of(out)] == [119, 120])

prior = [["embedding", {"minimax_keyframes": [
    {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 2, 3)},
    {"resolved_frame_index": 17, "latent": torch.zeros(1, 24, 1, 2, 3)},
    {"resolved_frame_index": 123, "latent": torch.zeros(1, 24, 1, 2, 3)},
]}]]
out = module.build_guide(prior, target, src, 17, 5, 0)
check("merge: anchors outside the window kept, inside dropped",
      [k["resolved_frame_index"] for k in keyframes_of(out)] == [0, 123, 17, 18])

nested = {"samples": FakeNested(src_video, src_audio)}
out = module.build_guide(empty_positive(), nested, nested, 17, 5, 18)
kfs = keyframes_of(out)
check("nested: NestedTensor source accepted",
      len(kfs) == 3 and any("audio_latent" in k for k in kfs))

unbatched = {"samples": [src_video[0], src_audio[0]]}
out = module.build_guide(empty_positive(), unbatched, unbatched, 17, 5, 18)
check("unbatched: [C,T,H,W] streams accepted", len(keyframes_of(out)) == 3)


def expect_error(name, exc_type, fn):
    try:
        fn()
    except exc_type as exc:
        check(name, True, str(exc))
    except Exception as exc:  # 非预期异常也要计入失败
        check(name, False, f"raised {type(exc).__name__}: {exc}")
    else:
        check(name, False, "did not raise")


expect_error("error: 22 frame guide overruns the clip", ValueError,
             lambda: module.build_guide(empty_positive(), target, src, 110, 22, 0))
expect_error("error: frame_idx outside the clip", ValueError,
             lambda: module.build_guide(empty_positive(), target, src, 124, 5, 0))
expect_error("error: negative frame_idx outside the clip", ValueError,
             lambda: module.build_guide(empty_positive(), target, src, -200, 5, 0))
expect_error("error: resolution mismatch", ValueError,
             lambda: module.build_guide(empty_positive(), {"samples": [video_latent(37, w=4)]}, src, 17, 5, 0))
expect_error("error: channel mismatch", ValueError,
             lambda: module.build_guide(empty_positive(), {"samples": [video_latent(37, channels=16)]}, src, 17, 5, 0))
expect_error("error: source tail does not start at cycle 0", RuntimeError,
             lambda: module.build_guide(empty_positive(), {"samples": [video_latent(35)]},
                                        {"samples": [video_latent(35)]}, 17, 5, 0))
expect_error("error: source too short for the window", ValueError,
             lambda: module.build_guide(empty_positive(), target, {"samples": [video_latent(2)]}, 0, 22, 0))
expect_error("error: audio requested without an audio stream", ValueError,
             lambda: module.build_guide(empty_positive(), target, {"samples": [src_video]}, 17, 5, 18))
expect_error("error: unknown guide length", ValueError,
             lambda: module.build_guide(empty_positive(), target, src, 17, 17, 0))
expect_error("error: anchor past the clip in the incoming conditioning", ValueError,
             lambda: module.build_guide([["e", {"minimax_keyframes": [
                 {"resolved_frame_index": 124, "latent": torch.zeros(1, 24, 1, 2, 3)}]}]],
                 target, src, 17, 5, 0))

_restore_modules()

if FAIL:
    print(f"\n{len(FAIL)} check(s) failed")
    raise SystemExit(1)
print("\nall H3 seam guide checks passed")