"""AudioStyler DSP / node smoke tests，不依赖 GPU（CPU 即可）。

    cd ComfyUI
    python custom_nodes/psl_comfyui_utilities/tests/test_audio_styler.py
"""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

PKG_NAME = "psl_nodes_under_test"
if PKG_NAME not in sys.modules:
    package = types.ModuleType(PKG_NAME)
    package.__path__ = [str(REPO_ROOT / "nodes")]
    sys.modules[PKG_NAME] = package


def _load_subpackage(rel_name: str):
    """把 nodes/audio_styler 作为子包装进 shim，再按文件加载指定模块。"""
    pkg_dir = REPO_ROOT / "nodes" / rel_name
    pkg_name = f"{PKG_NAME}.{rel_name}"
    if pkg_name not in sys.modules:
        package = types.ModuleType(pkg_name)
        package.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = package
        init = pkg_dir / "__init__.py"
        spec = importlib.util.spec_from_file_location(pkg_name, init, submodule_search_locations=[str(pkg_dir)])
        spec.loader.exec_module(sys.modules[pkg_name])
    return sys.modules[pkg_name]


def _load_module(rel_name: str, module: str):
    full = f"{PKG_NAME}.{rel_name}.{module}"
    if full in sys.modules:
        return sys.modules[full]
    path = REPO_ROOT / "nodes" / rel_name / f"{module}.py"
    spec = importlib.util.spec_from_file_location(full, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


_load_subpackage("audio_styler")
dsp = _load_module("audio_styler", "dsp")


def _tone(seconds: float = 0.3, sample_rate: int = 16000, channels: int = 2, batch: int = 1) -> torch.Tensor:
    t = torch.arange(int(seconds * sample_rate), dtype=torch.float32) / sample_rate
    wave = 0.3 * torch.sin(2 * math.pi * 440 * t) + 0.1 * torch.sin(2 * math.pi * 1320 * t)
    return wave.repeat(batch, channels, 1)


def test_shapes_dtype_and_finite():
    audio = _tone()
    out = dsp.apply_style(audio, 16000, preset="cinematic")
    assert out.shape == audio.shape
    assert out.dtype == audio.dtype
    assert torch.isfinite(out).all()
    assert float(out.abs().max()) <= 1.001


def test_mix_zero_passes_dry_through():
    audio = _tone()
    out = dsp.apply_style(audio, 16000, preset="lofi", intensity=1.0, reverb=1.0, mix=0.0)
    assert torch.equal(out, audio)


def test_silence_stays_silent():
    silence = torch.zeros(1, 2, 4800)
    out = dsp.apply_style(silence, 16000, preset="lofi", intensity=1.0, reverb=1.0, saturation=1.0)
    assert torch.isfinite(out).all()
    assert float(out.abs().max()) == 0.0


def test_all_presets_run():
    audio = _tone()
    for preset in dsp.PRESETS:
        out = dsp.apply_style(audio, 16000, preset=preset, intensity=0.7,
                              reverb=0.5, saturation=0.5, tone=0.3, loudness_db=-16.0)
        assert out.shape == audio.shape, preset
        assert torch.isfinite(out).all(), preset


def test_derive_params_neutral_at_zero_intensity():
    params = dsp.derive_params("telephone", intensity=0.0)
    assert abs(params["hp"] - 20.0) < 1e-6
    assert abs(params["lp"] - 20000.0) < 1e-6
    assert abs(params["comp_ratio"] - 1.0) < 1e-9
    assert params["bits"] == 16
    assert all(abs(gain) < 1e-9 for _, _, gain in params["eq"])


def test_derive_params_full_intensity():
    params = dsp.derive_params("telephone", intensity=1.0)
    assert abs(params["hp"] - 300.0) < 1e-3
    assert abs(params["lp"] - 3400.0) < 1e-3
    lofi = dsp.derive_params("lofi", intensity=1.0)
    assert lofi["bits"] == 8
    assert lofi["hiss"] > 0.0


def test_derive_params_extended_intensity():
    phone = dsp.derive_params("telephone", intensity=1.5)
    assert 300.0 < phone["hp"] <= 1500.0
    assert 2000.0 <= phone["lp"] < 3400.0
    assert phone["comp_thr"] >= -32.0
    assert phone["comp_ratio"] <= 8.0
    lofi = dsp.derive_params("lofi", intensity=1.5)
    assert lofi["bits"] == 4
    assert lofi["hiss"] <= 0.3


def test_extended_saturation_stays_unity_gain():
    x = torch.tensor([[[0.01, -0.01, 0.05, -0.05]]])
    y = dsp._saturate(x, 1.5)
    assert torch.allclose(y, x, atol=2.5e-3)


def test_all_presets_run_at_extended_intensity():
    audio = _tone()
    for preset in dsp.PRESETS:
        out = dsp.apply_style(audio, 16000, preset=preset, intensity=1.5,
                              reverb=1.5, saturation=1.5, tone=1.5, loudness_db=-16.0)
        assert out.shape == audio.shape, preset
        assert torch.isfinite(out).all(), preset


def test_reverb_changes_output():
    audio = _tone()
    dry = dsp.apply_style(audio, 16000, preset="cinematic", reverb=0.0,
                          saturation=0.0, loudness_db=-18.0)
    wet = dsp.apply_style(audio, 16000, preset="cinematic", reverb=1.0,
                          saturation=0.0, loudness_db=-18.0)
    assert not torch.allclose(dry, wet)


def test_batch_and_mono():
    audio = _tone(batch=2, channels=1)
    out = dsp.apply_style(audio, 16000, preset="realism", intensity=0.6)
    assert out.shape == audio.shape
    assert torch.isfinite(out).all()


def test_saturation_preserves_small_signals():
    x = torch.tensor([[[0.01, -0.01, 0.05, -0.05, 0.9, -0.9]]])
    y = dsp._saturate(x, 1.0)
    assert torch.allclose(y[..., :4], x[..., :4], atol=2e-3)
    assert float(y[..., 4].abs().max()) < 0.4


def test_output_peak_is_soft_limited():
    x = torch.zeros(1, 1, 100)
    x[0, 0, 0] = 2.0
    y = dsp._normalize_rms(x, -18.0)
    assert float(y.abs().max()) <= 0.9501


def test_waveform_peaks_json_ready():
    peaks = dsp.waveform_peaks(_tone(seconds=0.5))
    assert len(peaks) == 2
    for mins, maxs in peaks:
        assert len(mins) == len(maxs) == 512
        assert all(-1.0 <= v <= 1.0 for v in mins)
        assert all(-1.0 <= v <= 1.0 for v in maxs)
    json.dumps(peaks)


def test_node_schema_and_execute():
    nodes = _load_module("audio_styler", "nodes")
    schema = nodes.AudioStyler.GET_SCHEMA()
    ids = [i.id for i in schema.inputs]
    assert ids == ["audio", "preset", "intensity", "reverb", "saturation", "tone", "loudness_db", "mix"], ids

    # 真实执行器会克隆节点类并注入 HiddenHolder，独立测试里手动补一份。
    nodes.AudioStyler.hidden = types.SimpleNamespace(prompt=None, extra_pnginfo=None)

    audio = {"waveform": _tone(seconds=0.2), "sample_rate": 16000}
    result = nodes.AudioStyler.execute(audio, "cinematic", 60.0, 40.0, 30.0, 0.0, -18.0, 100.0)
    out = result.args[0]
    assert out["sample_rate"] == 16000
    assert out["waveform"].shape == audio["waveform"].shape
    ui = result.ui
    # ui 值必须是列表：ComfyUI 执行器会把每个 key 的值扁平化（execution.py:422）。
    payload = ui["psl_audio_styler"][0]
    assert payload["input"]["filename"] and payload["output"]["filename"]
    assert payload["duration"] > 0 and payload["sample_rate"] == 16000
    assert len(payload["peaks_in"]) == 2
    json.dumps(ui["audio"])


if __name__ == "__main__":
    test_shapes_dtype_and_finite()
    test_mix_zero_passes_dry_through()
    test_silence_stays_silent()
    test_all_presets_run()
    test_derive_params_neutral_at_zero_intensity()
    test_derive_params_full_intensity()
    test_derive_params_extended_intensity()
    test_extended_saturation_stays_unity_gain()
    test_all_presets_run_at_extended_intensity()
    test_reverb_changes_output()
    test_batch_and_mono()
    test_saturation_preserves_small_signals()
    test_output_peak_is_soft_limited()
    test_waveform_peaks_json_ready()
    test_node_schema_and_execute()
    print("audio styler tests passed")