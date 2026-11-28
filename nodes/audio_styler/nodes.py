import logging
import time

from comfy_api.latest import io, UI

from .dsp import PRESETS, apply_style, waveform_peaks

logger = logging.getLogger(__name__)


class AudioStyler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AudioStyler",
            search_aliases=[
                "style", "audio style", "cinematic", "reverb", "eq",
                "电影感", "空间感", "立体感", "调音", "音效", "风格化", "混响",
            ],
            display_name="Audio Styler",
            category="audio/style",
            description=(
                "Preset-based audio styling: pick a character (cinematic / realism / retro tape / "
                "telephone / lo-fi), then scale it with sliders — intensity, reverb, saturation, "
                "tone tilt, target loudness and dry/wet mix. The node also saves a temp preview and "
                "sends waveform peaks for the in-node panel (waveform display, playback and "
                "live Web-Audio audition while dragging sliders)."
            ),
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            inputs=[
                io.Audio.Input(
                    "audio",
                    tooltip="Audio to style. Stereo in gives stereo out; the chain never collapses channels.",
                ),
                io.Combo.Input(
                    "preset",
                    display_name="预设 Preset",
                    options=list(PRESETS),
                    default="cinematic",
                    tooltip=(
                        "Character. Intensity interpolates from neutral (20 Hz/20 kHz, no compression, "
                        "no artefacts) up to this preset's full band edges, EQ, compression and artefacts."
                    ),
                ),
                io.Float.Input(
                    "intensity",
                    default=60.0,
                    min=0.0,
                    max=150.0,
                    step=1.0,
                    display_name="强度 Intensity",
                    tooltip=(
                        "0-100 goes from neutral to the preset's full strength; 100-150 is the boost zone that "
                        "continues scaling EQ depth, compression, wobble, bitcrush and hiss (band edges and "
                        "compression are clamped for stability: HP <= 1500 Hz, LP >= 2000 Hz, threshold >= -32 dB, ratio <= 8)."
                    ),
                ),
                io.Float.Input(
                    "reverb",
                    default=40.0,
                    min=0.0,
                    max=150.0,
                    step=1.0,
                    display_name="混响 Reverb",
                    tooltip=(
                        "Reverb send level. Decay length and colour come from the preset (cinematic 1.8 s tail, "
                        "telephone 60 ms). Values above 100 keep deepening the wet level."
                    ),
                ),
                io.Float.Input(
                    "saturation",
                    default=30.0,
                    min=0.0,
                    max=150.0,
                    step=1.0,
                    display_name="饱和 Saturation",
                    tooltip=(
                        "Unity-gain tanh soft saturation, independent of the preset. 0-100 blends dry into the "
                        "curve; 100-150 keeps the blend full and hardens the knee (k 4 to 5.5)."
                    ),
                ),
                io.Float.Input(
                    "tone",
                    default=0.0,
                    min=-150.0,
                    max=150.0,
                    step=1.0,
                    display_name="明暗 Tone",
                    tooltip="Tilt EQ: positive is brighter (highs up / lows down), negative is warmer. +/-100 is +/-6 dB, +/-150 is +/-9 dB.",
                ),
                io.Float.Input(
                    "loudness_db",
                    default=-18.0,
                    min=-30.0,
                    max=-10.0,
                    step=0.5,
                    display_name="响度 Loudness (RMS dBFS)",
                    tooltip="Target RMS of the processed signal, applied before the dry/wet blend. Peaks are backed off to avoid clipping.",
                ),
                io.Float.Input(
                    "mix",
                    default=100.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    display_name="干湿比 Mix",
                    tooltip="Dry/wet blend of the whole chain. 0 passes the original audio through untouched.",
                ),
                ],
            outputs=[io.Audio.Output(display_name="处理后音频")],
        )

    @classmethod
    def execute(
        cls,
        audio,
        preset,
        intensity,
        reverb,
        saturation,
        tone,
        loudness_db,
        mix,
    ) -> io.NodeOutput:
        if audio is None:
            raise ValueError("AudioStyler: input audio is None (source video may have no audio track).")

        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])

        started = time.perf_counter()
        styled = apply_style(
            waveform,
            sample_rate,
            preset=preset,
            intensity=intensity / 100.0,
            reverb=reverb / 100.0,
            saturation=saturation / 100.0,
            tone=tone / 100.0,
            loudness_db=loudness_db,
            mix=mix / 100.0,
        )
        elapsed = time.perf_counter() - started

        duration = float(waveform.shape[-1]) / sample_rate if waveform.numel() else 0.0
        logger.info(
            "AudioStyler: preset=%s intensity=%.0f%% reverb=%.0f%% saturation=%.0f%% tone=%.0f "
            "loudness=%.1f dBFS mix=%.0f%% -> %.2fs audio processed in %.2fs",
            preset, intensity, reverb, saturation, tone, loudness_db, mix, duration, elapsed,
        )

        out = {"waveform": styled, "sample_rate": sample_rate}

        # 两份 temp 预览：output 走标准 audio 预览，input 只给面板播放/实时试听取 URL。
        preview_in = UI.PreviewAudio(audio, cls=cls)
        preview_out = UI.PreviewAudio(out, cls=cls)
        # execution.py 会把每个 ui key 的值按键扁平化成列表（line ~422：按 x[k] 迭代），
        # 值必须是 list/tuple；直接放 dict 会被拆成它的 values 数组。外层再包一层单元素列表。
        ui_payload = {
            "audio": preview_out.values,
            "psl_audio_styler": [
                {
                    "input": preview_in.values[0],
                    "output": preview_out.values[0],
                    "sample_rate": sample_rate,
                    "duration": duration,
                    "channels": int(waveform.shape[1]),
                    "peaks_in": waveform_peaks(waveform),
                    "peaks_out": waveform_peaks(styled),
                }
            ],
        }
        return io.NodeOutput(out, ui=ui_payload)