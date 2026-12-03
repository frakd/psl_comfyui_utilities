"""Unit tests for PSLRtxChunkedVideoCombine frame scheduling, no GPU or nvvfx needed.

    cd ComfyUI
    python custom_nodes/psl_comfyui_utilities/tests/test_rtx_chunked_combine.py
"""

import importlib.util
import inspect
import sys
import types
from pathlib import Path
from unittest import mock

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

# 节点模块用相对导入取 psl_video_memory，这里给它挂一个只含 nodes/ 的壳包，
# 避免为了测试加载整个包的 __init__（会实例化全部节点）。
PKG_NAME = "psl_nodes_under_test"
package = types.ModuleType(PKG_NAME)
package.__path__ = [str(REPO_ROOT / "nodes")]
sys.modules[PKG_NAME] = package

MODULE_PATH = REPO_ROOT / "nodes" / "psl_rtx_chunked_combine.py"
spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.psl_rtx_chunked_combine", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

RGB8 = module._ENCODING_RGB8
RGB10A2 = module._ENCODING_RGB10A2
MULTIPLIER = module._FG_TYPE_MULTIPLIER
TIMESTEP = module._FG_TYPE_TIMESTEP
H = W = 4
FRAME_BYTES = H * W * 3


def _tag_of(frame):
    """SDK 编码的单帧 → 它携带的 (a, b, c) 标签。"""
    if frame.dim() == 2:
        value = module._unpack_rgb10a2(frame)
    else:
        value = frame.movedim(0, -1)
    return tuple(int(v * 255.0 + 0.5) for v in value[0, 0].tolist())


def _tagged(a, b, c, encoding):
    value = torch.tensor([a, b, c], dtype=torch.float32) / 255.0
    frame = value.view(1, 1, 3).expand(H, W, 3).contiguous()
    if encoding == RGB10A2:
        return module._pack_rgb10a2(frame)
    return frame.movedim(-1, 0).contiguous()


class FakeVSR:
    """直通：输出即输入，标签原样进入量化。"""

    def __init__(self):
        self.calls = 0

    def run(self, frame):
        self.calls += 1
        return types.SimpleNamespace(image=frame)


class FakeFrameGen:
    """输出帧的像素写入 (上一帧标签, 当前帧标签, 步号或时间点)，并记录每次调用。"""

    def __init__(self, encoding):
        self.encoding = encoding
        self.calls = []

    def run(self, previous_frame, current_frame, *, frame_index=1, shot_change=False):
        self.calls.append((_tag_of(previous_frame), _tag_of(current_frame), frame_index, shot_change))
        prev_tag, cur_tag = _tag_of(previous_frame), _tag_of(current_frame)
        return types.SimpleNamespace(image=_tagged(prev_tag[0], cur_tag[0], frame_index, self.encoding))

    def run_at_timestep(self, previous_frame, current_frame, timestep, *, shot_change=False):
        self.calls.append((_tag_of(previous_frame), _tag_of(current_frame), timestep, shot_change))
        prev_tag, cur_tag = _tag_of(previous_frame), _tag_of(current_frame)
        return types.SimpleNamespace(
            image=_tagged(prev_tag[0], cur_tag[0], int(timestep * 255.0 + 0.5), self.encoding)
        )


class Writer:
    def __init__(self):
        self.buf = bytearray()
        self.writes = 0

    def write(self, data):
        self.writes += 1
        self.buf += memoryview(data).cast("B")


class ProgressBar:
    def __init__(self):
        self.total = 0

    def update(self, n):
        self.total += n


def _source_frames(n, encoding):
    images = torch.empty(n, H, W, 3)
    for i in range(n):
        images[i] = i / 255.0
    return images


def _reference(n, generated, timestep=None):
    """原插帧节点的输出结构：f0, g(f0,f1,1..k), f1, g(f1,f2,1..k), f2, ..."""
    sequence = []
    for i in range(n):
        sequence.append((i, i, i))
        if i + 1 < n:
            for step in range(1, generated + 1):
                third = int(timestep * 255.0 + 0.5) if timestep is not None else step
                sequence.append((i, i + 1, third))
    return sequence


def _run(n, frames_per_chunk, hop_frames, encoding, generated, timestep=None, shot_change=False,
         upscale=True):
    images = _source_frames(n, encoding)
    original = images.clone()
    vsr = FakeVSR() if upscale else None
    frame_gen = FakeFrameGen(encoding) if generated else None
    writer, pbar = Writer(), ProgressBar()
    gc_collect, empty_cache = mock.Mock(), mock.Mock()
    with mock.patch.object(module.gc, "collect", gc_collect), \
            mock.patch.object(module.torch.cuda, "empty_cache", empty_cache), \
            mock.patch.object(module.torch.cuda, "is_available", lambda: True):
        module._encode_frames(
            images, frames_per_chunk, hop_frames, torch.device("cpu"), encoding, vsr, frame_gen,
            generated, timestep, shot_change, writer.write, pbar,
        )
    assert torch.equal(images, original), "输入帧在处理中被改写（跳过放大时必须非原地量化）"
    return vsr, frame_gen, writer, pbar, empty_cache.call_count, gc_collect.call_count


def _decoded(writer):
    assert len(writer.buf) % FRAME_BYTES == 0, "写出的字节数不是整帧"
    raw = writer.buf
    return [tuple(raw[i:i + 3]) for i in range(0, len(raw), FRAME_BYTES)]


def test_output_order_is_chunk_invariant():
    """判决性检查：任何分片/批次切法、放大或不放大下，输出帧序都与不分片的参考序列逐帧相同。"""
    cases = 0
    for encoding in (RGB8, RGB10A2):
        for n in (1, 2, 5, 13):
            for frames_per_chunk in (1, 2, 3, 16):
                for hop_frames in (1, 2, 5):
                    for generated in (0, 1, 2, 4):
                        for upscale in (True, False):
                            vsr, frame_gen, writer, pbar, releases, gc_calls = _run(
                                n, frames_per_chunk, hop_frames, encoding, generated, upscale=upscale
                            )
                            expected = _reference(n, generated)
                            context = (encoding, n, frames_per_chunk, hop_frames, generated, upscale)
                            assert _decoded(writer) == expected, (context, _decoded(writer))
                            assert writer.writes == len(expected) and pbar.total == len(expected), context
                            assert releases == (n + frames_per_chunk - 1) // frames_per_chunk, context
                            assert gc_calls == 0, "分片末尾不应再调用 gc.collect"
                            if upscale:
                                assert vsr.calls == len(expected), context
                            else:
                                assert vsr is None, context
                            if generated:
                                pairs = [
                                    ((i, i, i), (i + 1, i + 1, i + 1), step, False)
                                    for i in range(n - 1)
                                    for step in range(1, generated + 1)
                                ]
                                assert frame_gen.calls == pairs, (context, frame_gen.calls)
                            else:
                                assert frame_gen is None
                            cases += 1
    print("output order checked in %d configurations" % cases)


def test_boundary_pair_is_interpolated_once_per_chunk_seam():
    """每个分片接缝 (上一片末帧, 本片首帧) 必须恰好生成 generated 帧，不多不少。"""
    n, frames_per_chunk, generated = 9, 2, 3
    _, frame_gen, writer, _, _, _ = _run(n, frames_per_chunk, 1, RGB8, generated)
    for seam in range(frames_per_chunk, n, frames_per_chunk):
        seam_calls = [c for c in frame_gen.calls if c[0][0] == seam - 1 and c[1][0] == seam]
        assert [c[2] for c in seam_calls] == [1, 2, generated], seam
    assert len(_decoded(writer)) == n + (n - 1) * generated


def test_timestep_mode_and_shot_change_flag():
    n, frames_per_chunk = 7, 3
    _, frame_gen, writer, _, _, _ = _run(n, frames_per_chunk, 2, RGB10A2, 1, timestep=0.25, shot_change=True)
    assert _decoded(writer) == _reference(n, 1, timestep=0.25)
    assert [c[2] for c in frame_gen.calls] == [0.25] * (n - 1)
    assert all(c[3] is True for c in frame_gen.calls), "shot_change 没有透传给插帧引擎"


def test_resolve_generation():
    multiplier = {"generation_type": MULTIPLIER, "multiplier": 1}
    assert module._resolve_generation(multiplier) == (0, 1, None)
    assert module._resolve_generation({"generation_type": MULTIPLIER, "multiplier": 4}) == (3, 4, None)
    assert module._resolve_generation({"generation_type": TIMESTEP, "timestep": 0.25}) == (1, 2, 0.25)
    for bad in (
        {"generation_type": MULTIPLIER, "multiplier": 0},
        {"generation_type": MULTIPLIER, "multiplier": 17},
        {"generation_type": TIMESTEP, "timestep": 0.0},
        {"generation_type": TIMESTEP, "timestep": 1.0},
        {"generation_type": "bogus", "multiplier": 2},
    ):
        try:
            module._resolve_generation(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应当报错：{bad}")


def test_scale_one_bypass_rules():
    assert module._bypasses_upscale(1.0, "ULTRA") is True
    assert module._bypasses_upscale(1.5, "ULTRA") is False
    # 这两档本身就是在原分辨率上做处理，是功能本身，不能被 scale=1 跳过
    assert module._bypasses_upscale(1.0, "DENOISE_ULTRA") is False
    assert module._bypasses_upscale(1.0, "DEBLUR_HIGH") is False


def test_rgb24_quantization_matches_original_formula():
    """原地量化必须与旧写法逐字节一致，且返回连续的 HWC uint8。"""
    generator = torch.Generator().manual_seed(0)
    for encoding in (RGB8, RGB10A2):
        raw = torch.rand(3, 64, 96, generator=generator) * 1.2 - 0.1
        frame = module._pack_rgb10a2(raw.movedim(0, -1)) if encoding == RGB10A2 else raw
        passthrough = types.SimpleNamespace(image=frame)

        class _Effect:
            def run(self, _frame):
                return passthrough

        got = module._effect_frame_rgb24(_Effect(), frame, encoding)
        source = module._unpack_rgb10a2(frame) if encoding == RGB10A2 else frame.movedim(0, -1)
        expected = (source * 255.0 + 0.5).clamp_(0, 255).to(torch.uint8).contiguous().numpy()
        assert got.shape == expected.shape and got.dtype == expected.dtype
        assert got.flags["C_CONTIGUOUS"], "回传前必须是连续内存"
        assert (got == expected).all(), encoding


def test_frame_slicer_keeps_only_the_trimmed_window():
    """丢头/丢尾只裁剪首尾窗口，帧序其余部分原样通过。"""
    for total in (1, 5, 10):
        for drop in (0, 2, -2):
            if abs(drop) >= total:
                continue
            reference = list(range(total))
            seen = []
            slicer = module._FrameSlicer(seen.append, total, drop)
            for frame in reference:
                slicer(frame)
            expected = reference[max(0, drop):] if drop >= 0 else reference[:total + drop]
            assert seen == expected, (total, drop, seen)
            assert slicer.written == len(expected), (total, drop, slicer.written)
            assert slicer.dropped == abs(drop), (total, drop, slicer.dropped)


def test_resolve_drop_frames_bounds():
    """绝对值超过单片输出帧数、或会把输出丢空时必须报错。"""
    assert module._resolve_drop_frames(0, 199, 16, 2) == 199
    assert module._resolve_drop_frames(32, 199, 16, 2) == 167
    assert module._resolve_drop_frames(-32, 199, 16, 2) == 167
    for bad in ((33, 199, 16, 2), (-33, 199, 16, 2), (5, 3, 16, 2), (1, 1, 16, 2)):
        try:
            module._resolve_drop_frames(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应当报错：{bad}")


def test_drop_frames_trims_output_stream_head_and_tail():
    """丢帧作用在插帧后的输出帧序上，与分片、批次切法无关。"""
    cases = 0
    for encoding in (RGB8, RGB10A2):
        for generated in (0, 1, 3):
            reference = _reference(9, generated)
            for drop in (0, 2, -2):
                for hop in (1, 4):
                    images = _source_frames(9, encoding)
                    vsr = FakeVSR()
                    frame_gen = FakeFrameGen(encoding) if generated else None
                    writer, pbar = Writer(), ProgressBar()
                    slicer = module._FrameSlicer(writer.write, len(reference), drop)
                    with mock.patch.object(module.torch.cuda, "empty_cache", mock.Mock()), \
                            mock.patch.object(module.torch.cuda, "is_available", lambda: True):
                        module._encode_frames(
                            images, 2, hop, torch.device("cpu"), encoding, vsr, frame_gen,
                            generated, None, False, slicer, pbar,
                        )
                    expected = reference[drop:] if drop >= 0 else reference[:len(reference) + drop]
                    context = (encoding, generated, drop, hop)
                    assert _decoded(writer) == expected, context
                    assert writer.writes == len(expected) == slicer.written, context
                    assert slicer.dropped == abs(drop), context
                    assert pbar.total == len(reference), "进度条应按丢帧前的处理量推进"
                    cases += 1
    print("drop_frames checked in %d configurations" % cases)


def test_schema_appends_drop_frames_as_last_input():
    inputs = {entry.id: entry for entry in module.PSLRtxChunkedVideoCombine.GET_SCHEMA().inputs}
    names = list(inputs)
    assert names[-1] == "drop_frames", names
    drop = inputs["drop_frames"]
    assert drop.default == 0, drop.default
    assert drop.min < 0 and drop.max >= 65536, (drop.min, drop.max)
    assert drop.step == 1, drop.step


def test_execute_accepts_every_schema_input():
    """schema 里声明的每个顶层输入都必须是 execute 的关键字参数（含新增的 drop_frames）。"""
    node = module.PSLRtxChunkedVideoCombine
    params = set(inspect.signature(node.execute).parameters) - {"cls"}
    inputs = {entry.id for entry in node.GET_SCHEMA().inputs}
    assert inputs <= params, inputs - params
    assert "drop_frames" in params


def test_schema_puts_interpolation_inputs_first():
    inputs = {entry.id: entry for entry in module.PSLRtxChunkedVideoCombine.GET_SCHEMA().inputs}
    names = list(inputs)
    assert names[:5] == ["images", "audio", "generation_type", "mode", "automatic_shot_change_detection"], names
    assert names.index("image_encoding") > names.index("strength")
    assert names.count("image_encoding") == 1, "插帧与放大应共用同一个 image_encoding"
    multiplier_option = next(o for o in inputs["generation_type"].options if o.key == MULTIPLIER)
    multiplier = next(i for i in multiplier_option.inputs if i.id == "multiplier")
    assert multiplier.min == 1 and multiplier.default == 2
    assert inputs["mode"].default == "HIGH"


if __name__ == "__main__":
    test_output_order_is_chunk_invariant()
    test_boundary_pair_is_interpolated_once_per_chunk_seam()
    test_timestep_mode_and_shot_change_flag()
    test_resolve_generation()
    test_scale_one_bypass_rules()
    test_rgb24_quantization_matches_original_formula()
    test_frame_slicer_keeps_only_the_trimmed_window()
    test_resolve_drop_frames_bounds()
    test_drop_frames_trims_output_stream_head_and_tail()
    test_schema_appends_drop_frames_as_last_input()
    test_schema_puts_interpolation_inputs_first()
    test_execute_accepts_every_schema_input()
    print("rtx chunked combine tests passed")
