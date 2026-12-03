"""ffmpeg 解析顺序测试：节点自定义路径 → PATH → imageio-ffmpeg 内置，不依赖 GPU/nvvfx。

    cd ComfyUI
    python custom_nodes/psl_comfyui_utilities/tests/test_ffmpeg_resolution.py
"""

import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

PKG_NAME = "psl_nodes_under_test"
if PKG_NAME not in sys.modules:
    package = types.ModuleType(PKG_NAME)
    package.__path__ = [str(REPO_ROOT / "nodes")]
    sys.modules[PKG_NAME] = package


def _load(name):
    full_name = f"{PKG_NAME}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, REPO_ROOT / "nodes" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


video_memory = _load("psl_video_memory")
rtx_module = _load("psl_rtx_chunked_combine")


def _reset():
    video_memory._FFMPEG_CACHE.clear()


def test_custom_wins_over_path_and_imageio():
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, exe_name)
        Path(exe).write_text("")
        _reset()
        with mock.patch.object(video_memory.shutil, "which", return_value="/tools/ffmpeg") as which, \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg") as imageio:
            assert video_memory._ffmpeg(tmp) == exe
            which.assert_not_called()
            imageio.assert_not_called()
    _reset()


def test_invalid_custom_falls_back_to_path():
    _reset()
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(video_memory.shutil, "which", return_value="/tools/ffmpeg"), \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg") as imageio:
            assert video_memory._ffmpeg(os.path.join(tmp, "missing_ffmpeg")) == "/tools/ffmpeg"
            imageio.assert_not_called()
    _reset()


def test_falls_back_to_imageio_when_path_missing():
    _reset()
    imageio_exe = "/pkg/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.1"
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(video_memory.shutil, "which", return_value=None), \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg", return_value=imageio_exe):
            assert video_memory._ffmpeg(os.path.join(tmp, "missing_ffmpeg")) == imageio_exe
    _reset()


def test_custom_path_accepts_dir_file_and_quotes():
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, exe_name)
        Path(exe).write_text("")
        with mock.patch.object(video_memory.shutil, "which", side_effect=AssertionError("不应查 PATH")), \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg", side_effect=AssertionError("不应查 imageio")):
            _reset()
            assert video_memory._ffmpeg(tmp) == exe
            _reset()
            assert video_memory._ffmpeg(f'"{exe}"') == exe
    _reset()


def test_custom_dir_without_exe_falls_through_to_error():
    _reset()
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(video_memory.shutil, "which", return_value=None), \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg", return_value=None):
            try:
                video_memory._ffmpeg(tmp)
            except RuntimeError as exc:
                assert tmp in str(exc), str(exc)
            else:
                raise AssertionError("目录下没有 ffmpeg 时应当报错")
    _reset()


def test_all_missing_reports_custom_path():
    _reset()
    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "no_such_ffmpeg")
        with mock.patch.object(video_memory.shutil, "which", return_value=None), \
                mock.patch.object(video_memory, "_find_imageio_ffmpeg", return_value=None):
            try:
                video_memory._ffmpeg(missing)
            except RuntimeError as exc:
                message = str(exc)
                assert missing in message and "PATH" in message and "imageio-ffmpeg" in message, message
            else:
                raise AssertionError("全部候选都缺失时应当报错")
    _reset()


def test_resolution_is_cached_per_custom_path():
    _reset()
    with mock.patch.object(video_memory.shutil, "which", return_value="/tools/ffmpeg") as which:
        assert video_memory._ffmpeg("   ") == "/tools/ffmpeg"
        assert video_memory._ffmpeg("") == "/tools/ffmpeg"
        assert which.call_count == 1, "同一自定义路径（含空白）应命中缓存"
    _reset()


def test_imageio_probe_reads_binaries_dir_and_picks_newest():
    suffix = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory() as tmp:
        binaries = Path(tmp) / "imageio_ffmpeg" / "binaries"
        binaries.mkdir(parents=True)
        (binaries / "README.md").write_text("")
        for name in (f"ffmpeg-test-x86_64-v7.1{suffix}", f"ffmpeg-test-x86_64-v10.3{suffix}"):
            (binaries / name).write_text("")
        fake_spec = types.SimpleNamespace(origin=str(binaries.parent / "__init__.py"))
        with mock.patch.object(video_memory.importlib.util, "find_spec", return_value=fake_spec):
            found = video_memory._find_imageio_ffmpeg()
        assert found == str(binaries / f"ffmpeg-test-x86_64-v10.3{suffix}"), found

        with mock.patch.object(video_memory.importlib.util, "find_spec", return_value=None):
            assert video_memory._find_imageio_ffmpeg() is None


def test_build_input_args_forwards_custom_path():
    with mock.patch.object(video_memory, "_ffmpeg", return_value="FFMPEG") as resolver:
        args = video_memory._build_input_args(64, 48, 30.0, 3, "/custom/ffmpeg")
    resolver.assert_called_once_with("/custom/ffmpeg")
    assert args[0] == "FFMPEG" and args[-2:] == ["-i", "-"], args


def test_ffmpeg_path_defaults_empty_and_trim_control_follows_it():
    """PSLVideoCombineMemory 仍以 ffmpeg_path 收尾；RTX 节点把新增的丢帧参数追加在它之后。"""
    memory_inputs = list(video_memory.PSLVideoCombineMemory.GET_SCHEMA().inputs)
    assert memory_inputs[-1].id == "ffmpeg_path", [i.id for i in memory_inputs]
    assert memory_inputs[-1].default == ""

    rtx_inputs = list(rtx_module.PSLRtxChunkedVideoCombine.GET_SCHEMA().inputs)
    names = [i.id for i in rtx_inputs]
    assert names[-2:] == ["ffmpeg_path", "drop_frames"], names
    assert rtx_inputs[-2].default == "", rtx_inputs[-2].default
    assert rtx_inputs[-1].default == 0, rtx_inputs[-1].default


if __name__ == "__main__":
    test_custom_wins_over_path_and_imageio()
    test_invalid_custom_falls_back_to_path()
    test_falls_back_to_imageio_when_path_missing()
    test_custom_path_accepts_dir_file_and_quotes()
    test_custom_dir_without_exe_falls_through_to_error()
    test_all_missing_reports_custom_path()
    test_resolution_is_cached_per_custom_path()
    test_imageio_probe_reads_binaries_dir_and_picks_newest()
    test_build_input_args_forwards_custom_path()
    test_ffmpeg_path_defaults_empty_and_trim_control_follows_it()
    print("ffmpeg resolution tests passed")