"""Preset-driven audio styling in plain PyTorch.

Each preset is a character (EQ curve, compression, reverb colour, artefacts),
while four sliders scale it: `intensity` interpolates the character from a
neutral setting up to the preset's full strength, `reverb` / `saturation`
are absolute amounts, `tone` tilts the spectrum, `mix` blends dry/wet.

The mapping formulas in `derive_params` are mirrored one-to-one by the
Web-Audio preview in `ui/audio_styler.js`; change both together.

Processing chain per batch item:
    EQ (STFT masks) -> tape wobble -> saturation -> compression ->
    bitcrush -> hiss -> reverb (FFT convolution) -> loudness -> mix
"""

import logging
import math

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

_N_FFT = 2048
_HOP = 512
_CHUNK = 1 << 18  # samples per FFT-convolution chunk (bounds memory on long audio)

# hp / lp: target corner at full intensity (intensity 0 == 20 Hz / 20 kHz).
# eq: (kind, center_hz, gain_db_at_full_intensity), kind in low_shelf / high_shelf / peak.
# comp: (threshold_dbfs, ratio) at full intensity; intensity 0 == (-6 dB, 1.0:1).
# reverb: (decay_seconds, ir_lowpass_hz).
# bits / wobble_ms / hiss: values at full intensity; hiss is relative to signal RMS.
PRESETS = {
    "cinematic": dict(
        hp=35.0,
        lp=None,
        eq=[("high_shelf", 8000.0, 2.5), ("peak", 900.0, -1.8)],
        comp=(-20.0, 2.8),
        reverb=(1.8, 6500.0),
        bits=16,
        wobble_ms=0.0,
        hiss=0.0,
    ),
    "realism": dict(
        hp=45.0,
        lp=None,
        eq=[("low_shelf", 130.0, 1.5), ("high_shelf", 9000.0, 0.8)],
        comp=(-22.0, 1.8),
        reverb=(0.18, 11000.0),
        bits=16,
        wobble_ms=0.0,
        hiss=0.0,
    ),
    "retro_tape": dict(
        hp=50.0,
        lp=9000.0,
        eq=[("high_shelf", 10000.0, -2.0)],
        comp=(-18.0, 2.0),
        reverb=(0.35, 3800.0),
        bits=16,
        wobble_ms=0.18,
        hiss=0.0,
    ),
    "telephone": dict(
        hp=300.0,
        lp=3400.0,
        eq=[("peak", 1600.0, 2.5)],
        comp=(-26.0, 4.0),
        reverb=(0.06, 3500.0),
        bits=16,
        wobble_ms=0.0,
        hiss=0.0,
    ),
    "lofi": dict(
        hp=60.0,
        lp=5000.0,
        eq=[("peak", 2000.0, 1.5)],
        comp=(-20.0, 2.0),
        reverb=(0.25, 4200.0),
        bits=8,
        wobble_ms=0.0,
        hiss=0.25,
    ),
}

_TILT_LOW_HZ = 250.0
_TILT_HIGH_HZ = 4000.0
_TILT_MAX_DB = 6.0

# 滑条 100% 恰好等于预设定义的全强度；100-150% 是"强化区"：
# intensity 继续缩放 EQ/压缩/伪影（频带与压缩参数有安全钳制），
# reverb/saturation/tone 也允许超到 150%。t<=1 时所有公式与旧版逐位一致。
_RANGE_MAX = 1.5
_HP_CAP_HZ = 1500.0
_LP_FLOOR_HZ = 2000.0
_COMP_THR_FLOOR_DB = -32.0
_COMP_RATIO_CAP = 8.0
_BITS_FLOOR = 4
_HISS_CAP = 0.3


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _log_interp(neutral: float, target: float, t: float) -> float:
    """Log-domain interpolation so band edges move musically across octaves."""
    return math.exp(math.log(neutral) + (math.log(target) - math.log(neutral)) * t)


def derive_params(
    preset: str,
    intensity: float = 0.6,
    reverb: float = 0.4,
    saturation: float = 0.3,
    tone: float = 0.0,
) -> dict:
    """Slider values (0..1.5, tone -1.5..1.5) -> concrete DSP parameters.

    1.0 equals the preset's full strength; 1.0-1.5 pushes past it (band edges
    and compression are clamped for stability). Mirrored by `derive()` in
    ui/audio_styler.js — keep them in sync.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    p = PRESETS[preset]
    t = min(max(float(intensity), 0.0), _RANGE_MAX)

    hp = min(_log_interp(20.0, p["hp"], t), _HP_CAP_HZ)
    lp = max(_log_interp(20000.0, p["lp"], t), _LP_FLOOR_HZ) if p["lp"] else None

    thr_full, ratio_full = p["comp"]
    comp_thr = max(-6.0 + (thr_full + 6.0) * t, _COMP_THR_FLOOR_DB)
    comp_ratio = min(1.0 + (ratio_full - 1.0) * t, _COMP_RATIO_CAP)

    rev_len, rev_tone = p["reverb"]

    return {
        "hp": hp,
        "lp": lp,
        "eq": [(kind, f0, gain * t) for kind, f0, gain in p["eq"]],
        "tilt_db": min(max(float(tone), -_RANGE_MAX), _RANGE_MAX) * _TILT_MAX_DB,
        "comp_thr": comp_thr,
        "comp_ratio": comp_ratio,
        "reverb_amount": min(max(float(reverb), 0.0), _RANGE_MAX),
        "reverb_len": rev_len,
        "reverb_tone": rev_tone,
        "drive": min(max(float(saturation), 0.0), _RANGE_MAX),
        "bits": min(16, max(_BITS_FLOOR, int(round(16 - (16 - p["bits"]) * t)))),
        "wobble_ms": p["wobble_ms"] * t,
        "hiss": min(p["hiss"] * t, _HISS_CAP),
    }


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _eq_response_db(freqs: torch.Tensor, params: dict) -> torch.Tensor:
    """Magnitude response in dB of the whole preset EQ at the given frequencies."""
    db = torch.zeros_like(freqs)
    log2_f = torch.log2(freqs.clamp(min=1.0))

    hp = params["hp"]
    if hp > 20.5:
        db = db - 10.0 * torch.log10(1.0 + (hp / freqs.clamp(min=1e-3)) ** 4.0)
    lp = params["lp"]
    if lp is not None and lp < 19500.0:
        db = db - 10.0 * torch.log10(1.0 + (freqs / lp) ** 4.0)

    for kind, f0, gain in params["eq"]:
        if abs(gain) < 0.01:
            continue
        d = log2_f - math.log2(f0)
        if kind == "high_shelf":
            db = db + gain * _smoothstep(d / 1.5 + 0.5)
        elif kind == "low_shelf":
            db = db + gain * _smoothstep(-d / 1.5 + 0.5)
        elif kind == "peak":
            db = db + gain * torch.exp(-0.5 * (d / 0.9) ** 2.0)

    tilt = params["tilt_db"]
    if abs(tilt) > 0.01:
        low = _smoothstep((math.log2(_TILT_LOW_HZ) - log2_f) / 1.5 + 0.5)
        high = _smoothstep((log2_f - math.log2(_TILT_HIGH_HZ)) / 1.5 + 0.5)
        db = db - (tilt / 2.0) * low + (tilt / 2.0) * high

    return db


def _apply_eq(x: torch.Tensor, sample_rate: int, response_db: torch.Tensor) -> torch.Tensor:
    """Zero-phase static EQ via STFT magnitude masks, like audio_filter/dsp.py."""
    channels, length = x.shape
    window = torch.hann_window(_N_FFT, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x,
        _N_FFT,
        _HOP,
        window=window,
        center=True,
        pad_mode="reflect" if length > _N_FFT // 2 else "constant",
        return_complex=True,
    )
    gain = torch.pow(10.0, response_db / 20.0).to(spec.real.dtype)
    spec = spec * gain[None, :, None]
    return torch.istft(spec, _N_FFT, _HOP, window=window, center=True, length=length)


def _wobble(x: torch.Tensor, sample_rate: int, depth_ms: float, rate_hz: float = 0.9, base_ms: float = 14.0) -> torch.Tensor:
    """Tape-style pitch wobble: modulated fractional delay with linear interp."""
    if depth_ms <= 1e-4:
        return x
    length = x.shape[-1]
    idx = torch.arange(length, device=x.device, dtype=torch.float32)
    delay = (base_ms + depth_ms * torch.sin(idx * (2.0 * math.pi * rate_hz / sample_rate))) * (sample_rate / 1000.0)
    src = (idx - delay).clamp(min=0.0)
    i0 = src.floor()
    frac = (src - i0).clamp(0.0, 1.0)
    i1 = (i0 + 1.0).clamp(max=length - 1)
    i0 = i0.to(torch.long)
    i1 = i1.to(torch.long)
    return x[:, i0] * (1.0 - frac) + x[:, i1] * frac


def _saturate(x: torch.Tensor, amount: float) -> torch.Tensor:
    """Unity-gain tanh saturation: only peaks bend, quiet parts keep their level.

    The earlier tanh(k*x)/tanh(k) form boosted small signals by k/tanh(k)
    (up to about +11 dB at the default slider); the loudness normaliser then
    squashed that inflated signal back down, which sounded progressively more
    "broken" as the dry/wet mix rose. tanh(k*x)/k has unity small-signal gain,
    so the saturation character no longer scales with program level.
    """
    amount = min(max(amount, 0.0), _RANGE_MAX)
    if amount <= 0.005:
        return x
    # 0-1：干声→全曲线混合；1-1.5：混合已满，膝点继续变硬（k 1→5.5）。
    blend = min(1.0, amount)
    k = 1.0 + 3.0 * amount
    shaped = torch.tanh(x * k) / k
    return x + (shaped - x) * blend


def _compress(x: torch.Tensor, sample_rate: int, threshold_db: float, ratio: float, hop: int = 256) -> torch.Tensor:
    """Broadband compressor with a stereo-linked gain curve at frame rate."""
    if ratio <= 1.01:
        return x
    channels, length = x.shape
    pad = (-length) % hop
    if pad:
        x = F.pad(x, (0, pad))
    frames = x.reshape(channels, -1, hop)
    padded_length = x.shape[-1]
    rms = frames.pow(2.0).mean(dim=(0, 2)).sqrt()
    level_db = 20.0 * torch.log10(rms.clamp(min=1e-6))
    over = (level_db - threshold_db).clamp(min=0.0)
    gain_db = -over * (1.0 - 1.0 / ratio)
    if gain_db.numel() < 2:
        return x[:, :length]
    attack = math.exp(-1.0 / (0.012 * sample_rate / hop))
    release = math.exp(-1.0 / (0.18 * sample_rate / hop))
    smoothed = torch.empty_like(gain_db)
    prev = gain_db[0]
    for i in range(gain_db.shape[0]):
        cur = gain_db[i]
        beta = attack if cur < prev else release
        prev = cur + (prev - cur) * beta
        smoothed[i] = prev
    curve = F.interpolate(smoothed.view(1, 1, -1), size=padded_length, mode="linear", align_corners=True).view(1, -1)
    return (x * torch.pow(10.0, curve / 20.0).to(x.device))[:, :length]


def _bitcrush(x: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 15:
        return x
    levels = float(2 ** (bits - 1))
    return (x.clamp(-1.0, 1.0) * levels).round().div(levels)


def _make_ir(sample_rate: int, length_sec: float, tone_hz: float, generator: torch.Generator,
             device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Synthetic stereo reverb IR: decaying noise, low-passed, energy-normalised."""
    length = max(int(length_sec * sample_rate), max(int(0.02 * sample_rate), 16))
    t = torch.arange(length, dtype=torch.float32) / sample_rate
    decay = torch.exp(-6.9 * t / max(length_sec, 0.02))
    noise = torch.randn(2, length, generator=generator) * decay
    freqs = torch.fft.rfftfreq(length, d=1.0 / sample_rate)
    response = -10.0 * torch.log10(1.0 + (freqs / tone_hz) ** 4.0)
    spec = torch.fft.rfft(noise, dim=-1) * torch.pow(10.0, response / 20.0)
    ir = torch.fft.irfft(spec, n=length, dim=-1)
    energy = ir.pow(2.0).sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-9)
    return (ir / energy).to(device=device, dtype=dtype)


def _ir_for_channels(ir: torch.Tensor, channels: int) -> torch.Tensor:
    if channels == 1:
        return ir.mean(dim=0, keepdim=True)
    if channels == 2:
        return ir
    return ir.mean(dim=0, keepdim=True).repeat(channels, 1)


def _convolve_chunked(x: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
    """Linear convolution via overlap-add, chunked to bound FFT memory."""
    channels, length = x.shape
    ir_len = ir.shape[-1]
    nfft = 1 << (min(_CHUNK, length) + ir_len - 1).bit_length()
    ir_spec = torch.fft.rfft(ir, n=nfft, dim=-1)
    out = torch.zeros(channels, length + ir_len - 1, device=x.device, dtype=x.dtype)
    pos = 0
    while pos < length:
        end = min(pos + _CHUNK, length)
        seg_spec = torch.fft.rfft(x[:, pos:end], n=nfft, dim=-1)
        conv = torch.fft.irfft(seg_spec * ir_spec, n=nfft, dim=-1)
        take = (end - pos) + ir_len - 1
        out[:, pos:pos + take] += conv[:, :take]
        pos = end
    return out[:, :length]


def _add_hiss(x: torch.Tensor, sample_rate: int, ratio: float, generator: torch.Generator,
              freqs: torch.Tensor) -> torch.Tensor:
    """Vinyl-style surface noise, band-limited to 500-5500 Hz, scaled to the signal RMS."""
    if ratio <= 1e-4:
        return x
    rms = x.pow(2.0).mean().sqrt()
    if float(rms) < 1e-6:
        return x
    noise = torch.randn(x.shape, generator=generator, dtype=torch.float32).to(x.device)
    band = {"hp": 500.0, "lp": 5500.0, "eq": [], "tilt_db": 0.0}
    noise = _apply_eq(noise, sample_rate, _eq_response_db(freqs, band).to(x.device))
    noise_rms = noise.pow(2.0).mean().sqrt().clamp(min=1e-9)
    return x + noise * (rms * ratio / noise_rms)


_PEAK_CEILING = 0.95  # ≈ -0.45 dBFS


def _normalize_rms(x: torch.Tensor, target_db: float, ceiling: float = _PEAK_CEILING) -> torch.Tensor:
    """Scale to a target RMS, then soft-limit the peaks instead of hard-rescaling.

    tanh(y / ceiling) * ceiling is ~linear below the ceiling and asymptotically
    bounded by it, so the loudest transients round off instead of the whole
    signal being scaled back (which used to flatten the crest factor).
    """
    rms = x.pow(2.0).mean().sqrt()
    if float(rms) < 1e-7:
        return x
    gain = float(10.0 ** ((target_db - 20.0 * math.log10(float(rms))) / 20.0))
    y = x * gain
    if float(y.abs().amax()) > ceiling:
        y = ceiling * torch.tanh(y / ceiling)
    return y


def apply_style(
    waveform: torch.Tensor,
    sample_rate: int,
    preset: str = "cinematic",
    intensity: float = 0.6,
    reverb: float = 0.4,
    saturation: float = 0.3,
    tone: float = 0.0,
    loudness_db: float = -18.0,
    mix: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """Style [batch, channels, samples] audio; returns the same shape and dtype.

    intensity / reverb / saturation are 0..1.5 (1.0 = preset full strength),
    mix is 0..1, tone is -1.5..1.5, and loudness_db is the target RMS level of
    the processed (wet) signal.
    """
    if waveform.dim() != 3:
        raise ValueError(f"apply_style: expected [batch, channels, samples], got {tuple(waveform.shape)}")
    if sample_rate <= 0:
        raise ValueError(f"apply_style: sample rate must be positive, got {sample_rate}")

    params = derive_params(preset, intensity, reverb, saturation, tone)
    mix = _clamp01(mix)

    freqs = torch.fft.rfftfreq(_N_FFT, d=1.0 / sample_rate)
    response_db = _eq_response_db(freqs, params)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    origin_dtype = waveform.dtype
    output = []
    for b in range(waveform.shape[0]):
        dry = waveform[b]
        if not dry.is_floating_point():
            dry = dry.float()
        dry = dry.to(torch.float32)
        x = _apply_eq(dry, sample_rate, response_db.to(dry.device))
        x = _wobble(x, sample_rate, params["wobble_ms"])
        x = _saturate(x, params["drive"])
        x = _compress(x, sample_rate, params["comp_thr"], params["comp_ratio"])
        x = _bitcrush(x, params["bits"])
        x = _add_hiss(x, sample_rate, params["hiss"], generator, freqs)

        if float(params["reverb_amount"]) > 1e-4:
            ir = _make_ir(sample_rate, params["reverb_len"], params["reverb_tone"],
                          generator, x.device, x.dtype)
            wet_tail = _convolve_chunked(x, _ir_for_channels(ir, x.shape[0]))
            x = x + wet_tail * (0.6 * params["reverb_amount"])

        x = _normalize_rms(x, loudness_db)
        output.append(dry + (x - dry) * mix)

    return torch.stack(output).to(dtype=origin_dtype).to(waveform.device)


def waveform_peaks(waveform: torch.Tensor, buckets: int = 512) -> list:
    """Per-channel [min, max] envelope for the UI waveform, rounded for JSON."""
    x = waveform[0].detach().to(torch.float32).cpu()
    channels, length = x.shape
    buckets = max(16, min(int(buckets), length))
    seg = max(1, length // buckets)
    trim = seg * buckets
    frames = x[:, :trim].reshape(channels, buckets, seg)
    mins = frames.min(dim=-1).values
    maxs = frames.max(dim=-1).values

    def rounded(row: torch.Tensor) -> list:
        return [round(float(v), 4) for v in row]

    return [[rounded(mins[c]), rounded(maxs[c])] for c in range(channels)]