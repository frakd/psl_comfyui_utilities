import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

// ============================================================
//  Audio Styler — 节点内完整控制面板
//
//  原生 widget（预设/六个滑条）被隐藏，全部控件由本面板的 DOM 实现；
//  控件值仍写回原生 widget，所以 prompt 签名与 ComfyUI 缓存行为完全不变
//  （参数不变 = 缓存命中 = 本节点不重跑）。
//  后端每次执行把输入/输出 temp flac 与波形峰值塞进 ui 负载
//  （psl_audio_styler），面板显示波形、支持 A/B 播放；
//  「实时试听」用 Web Audio 以当前参数处理原声并循环播放，拖滑条即时生效，
//  这是浏览器近似实现，最终音频以节点输出为准。
//  由于参数不变时命中缓存不会再发 ui 负载，最近一次结果会存 localStorage
//  以便刷新页面后恢复波形（参数变化会标注"排队后更新"）。
//  参数映射镜像 dsp.py 的 derive_params，改动时两边同步。
// ============================================================

const NODE_ID = 'AudioStyler';
const PANEL_MIN_H = 330;
const MIN_NODE_W = 372;
const TILT_LOW_HZ = 250;
const TILT_HIGH_HZ = 4000;
const TILT_MAX_DB = 6;
// 与 dsp.py 的强化区参数一致：100% = 预设全强度，150% = 强化上限。
const RANGE_MAX = 1.5;
const HP_CAP_HZ = 1500;
const LP_FLOOR_HZ = 2000;
const COMP_THR_FLOOR_DB = -32;
const COMP_RATIO_CAP = 8;
const BITS_FLOOR = 4;
const HISS_CAP = 0.3;
const STORAGE_PREFIX = 'psl_audio_styler:';

// 与 dsp.py PRESETS 保持一致（intensity 插值的全强度目标值）。
const PRESETS = {
    cinematic: {
        hp: 35, lp: null,
        eq: [{ kind: 'high_shelf', f: 8000, g: 2.5 }, { kind: 'peak', f: 900, g: -1.8 }],
        compThr: -20, compRatio: 2.8, revLen: 1.8, revTone: 6500, bits: 16, wobbleMs: 0, hiss: 0,
    },
    realism: {
        hp: 45, lp: null,
        eq: [{ kind: 'low_shelf', f: 130, g: 1.5 }, { kind: 'high_shelf', f: 9000, g: 0.8 }],
        compThr: -22, compRatio: 1.8, revLen: 0.18, revTone: 11000, bits: 16, wobbleMs: 0, hiss: 0,
    },
    retro_tape: {
        hp: 50, lp: 9000,
        eq: [{ kind: 'high_shelf', f: 10000, g: -2 }],
        compThr: -18, compRatio: 2.0, revLen: 0.35, revTone: 3800, bits: 16, wobbleMs: 0.18, hiss: 0,
    },
    telephone: {
        hp: 300, lp: 3400,
        eq: [{ kind: 'peak', f: 1600, g: 2.5 }],
        compThr: -26, compRatio: 4.0, revLen: 0.06, revTone: 3500, bits: 16, wobbleMs: 0, hiss: 0,
    },
    lofi: {
        hp: 60, lp: 5000,
        eq: [{ kind: 'peak', f: 2000, g: 1.5 }],
        compThr: -20, compRatio: 2.0, revLen: 0.25, revTone: 4200, bits: 8, wobbleMs: 0, hiss: 0.25,
    },
};

const PRESET_META = [
    { value: 'cinematic', label: '电影', title: 'Cinematic · 电影感（大厅尾音 + 空气感）' },
    { value: 'realism', label: '写实', title: 'Realism · 现实感（短房间反射 + 轻微低频）' },
    { value: 'retro_tape', label: '磁带', title: 'Retro Tape · 磁带（饱和 + 抖晃 + 高频收敛）' },
    { value: 'telephone', label: '电话', title: 'Telephone · 电话（300–3400Hz + 压缩）' },
    { value: 'lofi', label: 'Lo-Fi', title: 'Lo-Fi（8bit + 低通 + 黑胶底噪）' },
];

const SLIDERS = [
    { name: 'intensity', label: '强度', min: 0, max: 150, step: 1, format: (v) => String(Math.round(v)) },
    { name: 'reverb', label: '混响', min: 0, max: 150, step: 1, format: (v) => String(Math.round(v)) },
    { name: 'saturation', label: '饱和', min: 0, max: 150, step: 1, format: (v) => String(Math.round(v)) },
    { name: 'tone', label: '明暗', min: -150, max: 150, step: 1, format: (v) => String(Math.round(v)) },
    { name: 'loudness_db', label: '响度', min: -30, max: -10, step: 0.5, format: (v) => Number(v).toFixed(1) },
    { name: 'mix', label: '干湿', min: 0, max: 100, step: 1, format: (v) => String(Math.round(v)) },
];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, Number.isFinite(v) ? v : lo));
const clamp01 = (v) => clamp(v, 0, 1);
const logInterp = (a, b, t) => Math.exp(Math.log(a) + (Math.log(b) - Math.log(a)) * t);

let stylesInjected = false;

function injectStyles() {
    if (stylesInjected || document.getElementById('psl-as-styles')) return;
    stylesInjected = true;
    const style = document.createElement('style');
    style.id = 'psl-as-styles';
    style.textContent = `
        .psl-as-root {
            display: flex;
            flex-direction: column;
            gap: 7px;
            padding: 8px 9px 7px;
            box-sizing: border-box;
            width: 100%;
            height: 100%;
            font: 11px/1.3 "Segoe UI", system-ui, sans-serif;
            color: #d7dde6;
            --as-accent: #e0a44a;
            --as-accent-dim: rgba(224, 164, 74, 0.16);
            --as-line: #30353f;
            --as-chip: #22262e;
        }
        .psl-as-presets {
            display: flex;
            gap: 4px;
            flex: 0 0 auto;
        }
        .psl-as-pill {
            flex: 1 1 0;
            min-width: 0;
            padding: 4px 2px;
            border-radius: 999px;
            border: 1px solid var(--as-line);
            background: #1b1e24;
            color: #9aa3b1;
            font: 11px/1.2 "Segoe UI", system-ui, sans-serif;
            cursor: pointer;
            transition: background 0.12s, color 0.12s, border-color 0.12s;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .psl-as-pill:hover { border-color: #4a5160; color: #c9d1dc; }
        .psl-as-pill.active {
            background: linear-gradient(180deg, rgba(224,164,74,0.28), rgba(224,164,74,0.14));
            border-color: rgba(224, 164, 74, 0.75);
            color: #ffd99a;
            font-weight: 600;
        }
        .psl-as-sliders {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 4px 12px;
            flex: 0 0 auto;
        }
        .psl-as-slider {
            display: flex;
            align-items: center;
            gap: 6px;
            min-width: 0;
        }
        .psl-as-slider-label {
            flex: 0 0 26px;
            color: #8b93a1;
            font-size: 10.5px;
            text-align: right;
        }
        .psl-as-slider input[type="range"] {
            flex: 1 1 auto;
            min-width: 40px;
            height: 14px;
            margin: 0;
            appearance: none;
            -webkit-appearance: none;
            background: transparent;
            cursor: pointer;
        }
        .psl-as-slider input[type="range"]::-webkit-slider-runnable-track {
            height: 4px;
            border-radius: 2px;
            background: linear-gradient(to right, var(--as-accent) 0%, var(--as-accent) var(--fill, 50%), #3a3f4a var(--fill, 50%), #3a3f4a 100%);
        }
        .psl-as-slider input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 11px;
            height: 11px;
            margin-top: -3.5px;
            border-radius: 50%;
            background: #f4f6f9;
            border: 2px solid var(--as-accent);
            box-shadow: 0 0 4px rgba(0, 0, 0, 0.6);
        }
        .psl-as-slider input[type="range"]::-moz-range-track {
            height: 4px;
            border-radius: 2px;
            background: #3a3f4a;
        }
        .psl-as-slider input[type="range"]::-moz-range-progress {
            height: 4px;
            border-radius: 2px;
            background: var(--as-accent);
        }
        .psl-as-slider input[type="range"]::-moz-range-thumb {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #f4f6f9;
            border: 2px solid var(--as-accent);
        }
        .psl-as-slider-value {
            flex: 0 0 34px;
            text-align: right;
            font: 10.5px/1.2 Consolas, monospace;
            color: #cfd6e0;
            background: var(--as-chip);
            border: 1px solid var(--as-line);
            border-radius: 4px;
            padding: 1px 3px;
            box-sizing: border-box;
        }
        .psl-as-transport {
            display: flex;
            align-items: center;
            gap: 5px;
            flex: 0 0 auto;
        }
        .psl-as-btn {
            background: #242832;
            color: #cdd4de;
            border: 1px solid var(--as-line);
            border-radius: 5px;
            font: 10.5px/1.2 "Segoe UI", system-ui, sans-serif;
            padding: 3px 7px;
            cursor: pointer;
            transition: background 0.12s, border-color 0.12s, color 0.12s;
            white-space: nowrap;
        }
        .psl-as-btn:hover:not(:disabled) { border-color: #4a5160; background: #2b303b; color: #eef2f7; }
        .psl-as-btn:active:not(:disabled) { transform: translateY(1px); }
        .psl-as-btn:disabled { opacity: 0.42; cursor: default; }
        .psl-as-btn.live.on {
            background: linear-gradient(180deg, rgba(224,164,74,0.30), rgba(224,164,74,0.16));
            border-color: rgba(224, 164, 74, 0.8);
            color: #ffd99a;
        }
        .psl-as-status {
            flex: 1 1 auto;
            min-width: 0;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            text-align: right;
            color: #7f8794;
            font-size: 10px;
        }
        .psl-as-canvas {
            flex: 1 1 auto;
            min-height: 96px;
            width: 100%;
            display: block;
            background: radial-gradient(120% 90% at 50% 0%, #191c22 0%, #121418 70%);
            border: 1px solid var(--as-line);
            border-radius: 7px;
            box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.35);
        }
        .psl-as-hint {
            flex: 0 0 auto;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            color: #5f6672;
            font-size: 9.5px;
        }
    `;
    document.head.appendChild(style);
}

function readWidgetValues(node) {
    const get = (name) => node.widgets?.find((w) => w.name === name)?.value;
    return {
        preset: String(get('preset') ?? 'cinematic'),
        intensity: Number(get('intensity') ?? 60),
        reverb: Number(get('reverb') ?? 40),
        saturation: Number(get('saturation') ?? 30),
        tone: Number(get('tone') ?? 0),
        loudness_db: Number(get('loudness_db') ?? -18),
        mix: Number(get('mix') ?? 100),
    };
}

// 镜像 dsp.derive_params；两边必须同步修改。
function derive(v) {
    const preset = PRESETS[v.preset] || PRESETS.cinematic;
    const t = clamp(v.intensity / 100, 0, RANGE_MAX);
    return {
        hp: Math.min(logInterp(20, preset.hp, t), HP_CAP_HZ),
        lp: preset.lp ? Math.max(logInterp(20000, preset.lp, t), LP_FLOOR_HZ) : null,
        eq: preset.eq.map(({ kind, f, g }) => ({ kind, f, g: g * t })),
        tiltDb: clamp(v.tone / 100, -RANGE_MAX, RANGE_MAX) * TILT_MAX_DB,
        compThr: Math.max(-6 + (preset.compThr + 6) * t, COMP_THR_FLOOR_DB),
        compRatio: Math.min(1 + (preset.compRatio - 1) * t, COMP_RATIO_CAP),
        revAmount: clamp(v.reverb / 100, 0, RANGE_MAX),
        revLen: preset.revLen,
        revTone: preset.revTone,
        drive: clamp(v.saturation / 100, 0, RANGE_MAX),
        bits: Math.max(BITS_FLOOR, Math.min(16, Math.round(16 - (16 - preset.bits) * t))),
        wobbleMs: preset.wobbleMs * t,
        hiss: Math.min(preset.hiss * t, HISS_CAP),
        mix: clamp01(v.mix / 100),
        loudness: Number.isFinite(v.loudness_db) ? v.loudness_db : -18,
    };
}

// 与 dsp._saturate 相同的单位增益 tanh：小信号保持原电平，只弯峰值。
// 0-1 干声→全曲线混合；1-1.5 混合已满，膝点继续变硬（k 4→5.5）。
function makeSatCurve(amount) {
    const curve = new Float32Array(2048);
    const a = clamp(amount, 0, RANGE_MAX);
    const blend = Math.min(1, a);
    const k = 1 + 3 * a;
    for (let i = 0; i < curve.length; i += 1) {
        const x = (i / (curve.length - 1)) * 2 - 1;
        const shaped = Math.tanh(k * x) / k;
        curve[i] = x + (shaped - x) * blend;
    }
    return curve;
}

// 输出软限幅（≈ -0.5 dBFS），代替浏览器 destination 的硬削波；与后端 _PEAK_CEILING 一致。
// WaveShaper 的曲线域只有 [-1,1]，用 4x 预衰减 + 后补偿把可处理输入扩展到 ±4，
// 这样湿声按目标 RMS 归一化后即使峰值越界也不会被曲线端点硬压。
const PEAK_CEILING = 0.95;
const LIMIT_HEADROOM = 4;

function makeLimiterCurve(ceiling = PEAK_CEILING, headroom = LIMIT_HEADROOM) {
    const curve = new Float32Array(4096);
    for (let i = 0; i < curve.length; i += 1) {
        const x = (i / (curve.length - 1)) * 2 - 1;
        curve[i] = (ceiling / headroom) * Math.tanh((headroom * x) / ceiling);
    }
    return curve;
}

function makeCrushCurve(bits) {
    const curve = new Float32Array(2048);
    const levels = bits < 15 ? 2 ** (bits - 1) : 0;
    for (let i = 0; i < curve.length; i += 1) {
        const x = (i / (curve.length - 1)) * 2 - 1;
        curve[i] = levels ? Math.round(x * levels) / levels : x;
    }
    return curve;
}

function makeNoiseBuffer(ctx, seconds = 2) {
    const len = Math.max(64, Math.round(seconds * ctx.sampleRate));
    const buffer = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < len; i += 1) data[i] = Math.random() * 2 - 1;
    return buffer;
}

// 与 dsp._make_ir 同一构造：指数衰减噪声 + 一阶低通 + 能量归一。
function makeReverbBuffer(ctx, lenSec, toneHz) {
    const sr = ctx.sampleRate;
    const len = Math.max(16, Math.round(lenSec * sr));
    const buffer = ctx.createBuffer(2, len, sr);
    const alpha = clamp((2 * Math.PI * toneHz) / sr, 0.001, 0.99);
    for (let ch = 0; ch < 2; ch += 1) {
        const data = buffer.getChannelData(ch);
        let lp = 0;
        let energy = 0;
        for (let i = 0; i < len; i += 1) {
            const env = Math.exp((-6.9 * i) / len);
            const n = (Math.random() * 2 - 1) * env;
            lp += alpha * (n - lp);
            data[i] = lp;
            energy += lp * lp;
        }
        const norm = 1 / Math.sqrt(energy || 1);
        for (let i = 0; i < len; i += 1) data[i] *= norm;
    }
    return buffer;
}

class LivePreview {
    constructor(node, onStateChange) {
        this.node = node;
        this.onStateChange = onStateChange;
        this.onGain = null;      // 实测响度增益回调（调试/验证用）
        this.ctx = null;
        this.buffer = null;
        this.bufferUrl = null;
        this.fx = null;          // 播放用效果链
        this.wetNorm = null;     // 湿声响度增益（由离线测量得出）
        this.wetMix = null;
        this.dryMix = null;
        this.sum = null;
        this.limiter = null;
        this.source = null;
        this.drySend = null;
        this.playing = false;
        this.startedAt = 0;
        this.dryRms = 0;
        this.measureTimer = null;
        this.measureToken = 0;
    }

    async ensureBuffer(url) {
        if (this.buffer && this.bufferUrl === url) return;
        if (!this.ctx) this.ctx = new AudioContext();
        const response = await fetch(url);
        if (!response.ok) throw new Error(`加载原声失败: HTTP ${response.status}`);
        const data = await response.arrayBuffer();
        this.buffer = await this.ctx.decodeAudioData(data);
        this.bufferUrl = url;
        const channel = this.buffer.getChannelData(0);
        let sum = 0;
        const step = Math.max(1, Math.floor(channel.length / 200000));
        let count = 0;
        for (let i = 0; i < channel.length; i += step) {
            sum += channel[i] * channel[i];
            count += 1;
        }
        this.dryRms = Math.sqrt(sum / Math.max(1, count));
    }

    // 与后端拓扑一致的效果链：input → EQ → 抖晃 → 饱和 → 压缩 → 混响 → wetBus。
    _createFxNodes(ctx) {
        const biquad = (type) => {
            const f = ctx.createBiquadFilter();
            f.type = type;
            f.frequency.value = 1000;
            f.Q.value = 0.707;
            f.gain.value = 0;
            return f;
        };
        const nodes = {
            input: ctx.createGain(),
            hp: biquad('highpass'),
            eqShelves: [biquad('lowshelf'), biquad('highshelf')],
            eqPeaks: [biquad('peaking'), biquad('peaking')],
            lp: biquad('lowpass'),
            tiltLow: biquad('lowshelf'),
            tiltHigh: biquad('highshelf'),
            wobbleDelay: ctx.createDelay(0.1),
            wobbleOsc: ctx.createOscillator(),
            wobbleGain: ctx.createGain(),
            sat: ctx.createWaveShaper(),
            crush: ctx.createWaveShaper(),
            comp: ctx.createDynamicsCompressor(),
            revDry: ctx.createGain(),
            convolver: ctx.createConvolver(),
            revGain: ctx.createGain(),
            wetBus: ctx.createGain(),
            hissSrc: ctx.createBufferSource(),
            hissHP: biquad('highpass'),
            hissLP: biquad('lowpass'),
            hissGain: ctx.createGain(),
            revKey: '',
            started: false,
        };
        nodes.hp.frequency.value = 20;
        nodes.lp.frequency.value = 20000;
        nodes.tiltLow.frequency.value = TILT_LOW_HZ;
        nodes.tiltHigh.frequency.value = TILT_HIGH_HZ;
        nodes.hissHP.frequency.value = 500;
        nodes.hissLP.frequency.value = 5500;
        nodes.wobbleDelay.delayTime.value = 0.014;
        nodes.wobbleOsc.frequency.value = 0.9;
        nodes.wobbleGain.gain.value = 0;
        nodes.wobbleOsc.connect(nodes.wobbleGain);
        nodes.wobbleGain.connect(nodes.wobbleDelay.delayTime);
        nodes.hissSrc.buffer = makeNoiseBuffer(ctx);
        nodes.hissSrc.loop = true;

        nodes.input
            .connect(nodes.hp)
            .connect(nodes.eqShelves[0])
            .connect(nodes.eqPeaks[0])
            .connect(nodes.eqShelves[1])
            .connect(nodes.eqPeaks[1])
            .connect(nodes.lp)
            .connect(nodes.tiltLow)
            .connect(nodes.tiltHigh)
            .connect(nodes.wobbleDelay)
            .connect(nodes.sat)
            .connect(nodes.crush)
            .connect(nodes.comp);
        nodes.comp.connect(nodes.revDry).connect(nodes.wetBus);
        nodes.comp.connect(nodes.convolver).connect(nodes.revGain).connect(nodes.wetBus);
        nodes.hissSrc.connect(nodes.hissHP).connect(nodes.hissLP).connect(nodes.hissGain).connect(nodes.wetBus);
        return nodes;
    }

    _startFxSources(nodes) {
        if (nodes.started) return;
        nodes.started = true;
        nodes.hissSrc.start();
        nodes.wobbleOsc.start();
    }

    _stopFxSources(nodes) {
        try {
            nodes.hissSrc.stop();
            nodes.wobbleOsc.stop();
        } catch (error) {
            console.warn('[AudioStyler] 停止噪声/振荡器失败', error);
        }
    }

    _applyFxParams(nodes, d, ctx) {
        const eqAll = [...nodes.eqShelves, ...nodes.eqPeaks];
        for (const band of eqAll) {
            band.frequency.value = 1000;
            band.gain.value = 0;
        }
        for (const entry of d.eq) {
            let band;
            if (entry.kind === 'low_shelf') band = nodes.eqShelves[0];
            else if (entry.kind === 'high_shelf') band = nodes.eqShelves[1];
            else band = nodes.eqPeaks[0].gain.value === 0 ? nodes.eqPeaks[0] : nodes.eqPeaks[1];
            band.frequency.value = entry.f;
            band.gain.value = entry.g;
        }

        nodes.hp.frequency.value = d.hp;
        nodes.lp.frequency.value = d.lp ?? 20000;
        nodes.tiltLow.gain.value = -d.tiltDb / 2;
        nodes.tiltHigh.gain.value = d.tiltDb / 2;
        nodes.wobbleGain.gain.value = d.wobbleMs / 1000;
        nodes.sat.curve = makeSatCurve(d.drive);
        nodes.crush.curve = makeCrushCurve(d.bits);

        const ratio = d.compRatio > 1.01 ? d.compRatio : 1;
        nodes.comp.ratio.value = ratio;
        nodes.comp.threshold.value = ratio > 1 ? d.compThr : 0;
        nodes.comp.knee.value = 8;
        nodes.comp.attack.value = 0.012;
        nodes.comp.release.value = 0.18;

        const revKey = `${d.revLen.toFixed(3)}:${d.revTone.toFixed(0)}`;
        if (revKey !== nodes.revKey) {
            nodes.convolver.buffer = makeReverbBuffer(ctx, d.revLen, d.revTone);
            nodes.revKey = revKey;
        }
        nodes.revGain.gain.value = 0.6 * d.revAmount;
        nodes.hissGain.gain.value = d.hiss > 0 ? this.dryRms * d.hiss : 0;
    }

    buildGraph() {
        const ctx = this.ctx;
        this.fx = this._createFxNodes(ctx);
        this.wetNorm = ctx.createGain();
        this.wetMix = ctx.createGain();
        this.dryMix = ctx.createGain();
        this.sum = ctx.createGain();
        this.limiter = ctx.createWaveShaper();
        this.limiter.curve = makeLimiterCurve();
        this.fx.wetBus.connect(this.wetNorm).connect(this.wetMix).connect(this.sum);
        // dry 发送口常驻连接；每次播放只把 source 接进来，避免重复 connect 叠音量。
        this.drySend = ctx.createGain();
        this.drySend.connect(this.dryMix).connect(this.sum);
        this.limitPre = ctx.createGain();
        this.limitPre.gain.value = 1 / LIMIT_HEADROOM;
        this.limitPost = ctx.createGain();
        this.limitPost.gain.value = LIMIT_HEADROOM;
        this.limiter.oversample = '2x';
        this.sum.connect(this.limitPre).connect(this.limiter).connect(this.limitPost).connect(ctx.destination);
    }

    applyParams() {
        if (!this.fx) return;
        const d = derive(readWidgetValues(this.node));
        this._applyFxParams(this.fx, d, this.ctx);
        this.wetMix.gain.value = d.mix;
        this.dryMix.gain.value = 1 - d.mix;
        this._scheduleMeasure();
    }

    // 离线渲染整条湿声链，按后端同样的规则对齐响度：湿声 RMS → 目标 dBFS，
    // 峰值留 0.9 余量（对应后端软限幅），干声不参与响度缩放。
    _scheduleMeasure(delay = 300) {
        const token = ++this.measureToken;
        if (this.measureTimer) clearTimeout(this.measureTimer);
        this.measureTimer = setTimeout(() => {
            this.measureTimer = null;
            this._measureAndApply(token).catch((error) => {
                console.warn('[AudioStyler] 实时试听响度校准失败', error);
            });
        }, delay);
    }

    async _measureAndApply(token) {
        if (!this.ctx || !this.buffer) return;
        const d = derive(readWidgetValues(this.node));
        const sr = this.ctx.sampleRate;
        const frames = Math.min(this.buffer.length, Math.ceil(30 * sr));
        const offline = new OfflineAudioContext(2, frames, sr);
        const fx = this._createFxNodes(offline);
        this._applyFxParams(fx, d, offline);
        // 播放图里由 wetNorm 接出去，离线测量必须自己把湿声总线接到 destination。
        fx.wetBus.connect(offline.destination);
        const src = offline.createBufferSource();
        src.buffer = this.buffer;
        src.connect(fx.input);
        src.start();
        this._startFxSources(fx);
        const rendered = await offline.startRendering();
        if (token !== this.measureToken) return; // 期间参数又变了，丢弃这次结果

        let sum = 0;
        let count = 0;
        let peak = 0;
        for (let ch = 0; ch < rendered.numberOfChannels; ch += 1) {
            const data = rendered.getChannelData(ch);
            const step = Math.max(1, Math.floor(data.length / 300000));
            for (let i = 0; i < data.length; i += step) {
                const v = data[i];
                sum += v * v;
                count += 1;
                const a = Math.abs(v);
                if (a > peak) peak = a;
            }
        }
        const rms = Math.sqrt(sum / Math.max(1, count));
        if (!(rms > 1e-6)) {
            console.warn('[AudioStyler] 离线响度测量得到静音，保留当前试听增益', { rms, peak });
            return;
        }
        const target = 10 ** (d.loudness / 20);
        // 与后端一致：按 RMS 归一化，峰值交给末端软限幅处理（不做峰值上限，否则高响度目标达不到）。
        const gain = clamp(target / rms, 0.02, 32);
        this.wetNorm.gain.setTargetAtTime(gain, this.ctx.currentTime, 0.05);
        this.onGain?.(gain, { rms, peak, target });
    }

    async start(url) {
        await this.ensureBuffer(url);
        if (this.ctx.state === 'suspended') await this.ctx.resume();
        if (!this.fx) this.buildGraph();
        const d = derive(readWidgetValues(this.node));
        this._applyFxParams(this.fx, d, this.ctx);
        this.wetMix.gain.value = d.mix;
        this.dryMix.gain.value = 1 - d.mix;
        // 首播先校准一次，避免试听与成片响度脱节；失败时退回 1.0 增益继续播。
        if (this.measureTimer) {
            clearTimeout(this.measureTimer);
            this.measureTimer = null;
        }
        try {
            this.measureToken += 1;
            await this._measureAndApply(this.measureToken);
        } catch (error) {
            console.warn('[AudioStyler] 启动响度校准失败，使用默认增益', error);
        }
        this._startFxSources(this.fx);
        this.source = this.ctx.createBufferSource();
        this.source.buffer = this.buffer;
        this.source.loop = true;
        this.source.connect(this.fx.input);
        this.source.connect(this.drySend);
        this.source.start();
        this.playing = true;
        this.startedAt = this.ctx.currentTime;
        this.onStateChange?.();
    }

    stop() {
        if (this.source) {
            try {
                this.source.stop();
            } catch (error) {
                console.warn('[AudioStyler] source.stop 失败', error);
            }
            this.source.disconnect();
            this.source = null;
        }
        if (this.fx) this.fx.hissGain.gain.value = 0;
        this.playing = false;
        this.onStateChange?.();
    }

    onWidgetChanged() {
        if (this.playing) this.applyParams();
    }

    position() {
        if (!this.playing || !this.buffer) return null;
        return (this.ctx.currentTime - this.startedAt) % this.buffer.duration;
    }

    dispose() {
        this.stop();
        if (this.measureTimer) {
            clearTimeout(this.measureTimer);
            this.measureTimer = null;
        }
        if (this.fx) {
            this._stopFxSources(this.fx);
            this.fx = null;
        }
        if (this.ctx) {
            this.ctx.close().catch(() => {});
            this.ctx = null;
        }
    }
}

app.registerExtension({
    name: 'Comfy.PersonalUtilities.AudioStyler',

    async nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;
        injectStyles();

        const required = ['preset', 'intensity', 'reverb', 'saturation', 'tone', 'loudness_db', 'mix'];
        const widgets = {};
        const missing = [];
        for (const name of required) {
            const w = node.widgets?.find((x) => x.name === name);
            if (w) widgets[name] = w;
            else missing.push(name);
        }
        if (missing.length) {
            console.error('[AudioStyler] 缺少 widget:', missing.join(', '), '；请重启 ComfyUI 后端并强制刷新页面。');
            return;
        }
        // 原生控件全部隐藏，由本面板接管；值仍写回原生 widget，prompt 与缓存行为不变。
        for (const name of required) widgets[name].hidden = true;

        if ((node.size?.[0] || 0) < MIN_NODE_W) node.size = [MIN_NODE_W, node.size?.[1] || 200];

        const root = document.createElement('div');
        root.className = 'psl-as-root';

        const el = (tag, cls, text) => {
            const e = document.createElement(tag);
            if (cls) e.className = cls;
            if (text !== undefined) e.textContent = text;
            return e;
        };

        // ---- 预设 ----
        const presetRow = el('div', 'psl-as-presets');
        const presetButtons = new Map();
        for (const meta of PRESET_META) {
            const btn = el('button', 'psl-as-pill', meta.label);
            btn.type = 'button';
            btn.title = meta.title;
            btn.addEventListener('click', () => {
                setWidgetValue('preset', meta.value);
                syncControls();
                live.onWidgetChanged();
            });
            presetRow.appendChild(btn);
            presetButtons.set(meta.value, btn);
        }

        // ---- 滑条 ----
        const sliderRow = el('div', 'psl-as-sliders');
        const sliderEls = new Map();
        for (const cfg of SLIDERS) {
            const row = el('div', 'psl-as-slider');
            const label = el('span', 'psl-as-slider-label', cfg.label);
            const input = document.createElement('input');
            input.type = 'range';
            input.min = String(cfg.min);
            input.max = String(cfg.max);
            input.step = String(cfg.step);
            const valueEl = el('span', 'psl-as-slider-value', '');
            const paint = () => {
                const min = cfg.min;
                const max = cfg.max;
                const v = Number(input.value);
                input.style.setProperty('--fill', `${((v - min) / (max - min)) * 100}%`);
                valueEl.textContent = cfg.format(v);
            };
            input.addEventListener('input', () => {
                const v = Number(input.value);
                setWidgetValue(cfg.name, v);
                paint();
                live.onWidgetChanged();
            });
            row.append(label, input, valueEl);
            sliderRow.appendChild(row);
            sliderEls.set(cfg.name, { cfg, input, paint });
        }

        // ---- 传输与状态 ----
        const transport = el('div', 'psl-as-transport');
        const playInBtn = el('button', 'psl-as-btn', '▶ 原声');
        const playOutBtn = el('button', 'psl-as-btn', '▶ 处理后');
        const stopBtn = el('button', 'psl-as-btn', '⏹');
        const liveBtn = el('button', 'psl-as-btn live', '● 实时试听');
        playInBtn.type = playOutBtn.type = stopBtn.type = liveBtn.type = 'button';
        liveBtn.title = '用当前参数在浏览器里实时处理原声并循环播放（近似实现）';
        const statusEl = el('span', 'psl-as-status', '运行一次后显示波形');
        playInBtn.disabled = playOutBtn.disabled = liveBtn.disabled = true;
        transport.append(playInBtn, playOutBtn, stopBtn, liveBtn, statusEl);

        const canvas = el('canvas', 'psl-as-canvas');
        const hint = el('div', 'psl-as-hint',
            '波形上=原声 / 下=处理后 · 实时试听已实测对齐响度（音色细节为近似）· 参数不变时命中 ComfyUI 缓存');
        root.append(presetRow, sliderRow, transport, canvas, hint);

        node.addDOMWidget('psl_audio_styler_panel', 'PSL_AUDIO_STYLER', root, {
            serialize: false,
            hideOnZoom: false,
            margin: 6,
            getMinHeight: () => PANEL_MIN_H,
        });

        const ctx2d = canvas.getContext('2d');
        const state = {
            peaksIn: null,
            peaksOut: null,
            duration: 0,
            sampleRate: 0,
            channels: 0,
            urlIn: null,
            urlOut: null,
            fileIn: null,
            fileOut: null,
            activeFile: null,
            restored: false,
            hasFresh: false,
        };

        const live = new LivePreview(node, () => {
            liveBtn.classList.toggle('on', live.playing);
            requestDraw();
        });
        // 实测响度增益暴露在 dataset 上，方便排查试听/成片响度差异。
        live.onGain = (gain, info) => {
            root.dataset.previewGain = gain.toFixed(3);
            if (info) {
                root.dataset.previewRms = info.rms.toFixed(4);
                root.dataset.previewPeak = info.peak.toFixed(4);
            }
        };

        // ---- 原生 widget 绑定 ----
        function setWidgetValue(name, value) {
            const w = widgets[name];
            if (!w) return;
            w.value = value;
            try {
                w.callback?.(value, app.canvas, node);
            } catch (error) {
                console.error('[AudioStyler] widget callback 失败', error);
            }
            node.setDirtyCanvas?.(true, true);
        }

        function syncControls() {
            const v = readWidgetValues(node);
            for (const [value, btn] of presetButtons) btn.classList.toggle('active', value === v.preset);
            for (const { cfg, input, paint } of sliderEls.values()) {
                input.value = String(v[cfg.name]);
                paint();
            }
        }

        // ---- 本地缓存恢复（参数不变命中缓存时，页面刷新后仍能看到上次波形）----
        function storageKey() {
            return `${STORAGE_PREFIX}${node.id}`;
        }

        function persistLocal(payload) {
            try {
                localStorage.setItem(storageKey(), JSON.stringify({
                    input: payload.input,
                    output: payload.output,
                    sample_rate: payload.sample_rate,
                    duration: payload.duration,
                    channels: payload.channels,
                    peaks_in: payload.peaks_in,
                    peaks_out: payload.peaks_out,
                    params: readWidgetValues(node),
                }));
            } catch (error) {
                console.warn('[AudioStyler] 本地缓存写入失败', error);
            }
        }

        function restoreLocal() {
            // 已经收到本次会话的新结果就不再回填旧数据，避免覆盖。
            if (state.hasFresh) return false;
            let saved = null;
            try {
                const raw = localStorage.getItem(storageKey());
                if (raw) saved = JSON.parse(raw);
            } catch (error) {
                console.warn('[AudioStyler] 本地缓存读取失败', error);
            }
            if (!saved || !saved.peaks_in) return false;
            applyPayload(saved, { restored: true });
            return true;
        }

        // ---- 播放 ----
        function fileUrl(ref) {
            const params = new URLSearchParams({
                filename: ref.filename,
                subfolder: ref.subfolder || '',
                type: ref.type || 'temp',
            });
            return api.apiURL(`/view?${params.toString()}`);
        }

        function ensureFileAudio(which) {
            const url = which === 'in' ? state.urlIn : state.urlOut;
            if (!url) return null;
            const key = which === 'in' ? 'fileIn' : 'fileOut';
            if (!state[key]) {
                const el2 = new Audio(url);
                el2.preload = 'auto';
                el2.addEventListener('ended', () => {
                    if (state.activeFile === which) state.activeFile = null;
                    requestDraw();
                });
                el2.addEventListener('pause', () => {
                    if (state.activeFile === which) state.activeFile = null;
                    requestDraw();
                });
                el2.addEventListener('error', () => {
                    statusEl.textContent = '文件已失效（temp 可能被清理），请重新运行本节点';
                });
                state[key] = el2;
            } else if (state[key].src !== new URL(url, window.location.href).href) {
                state[key].src = url;
            }
            return state[key];
        }

        function stopAll() {
            if (state.fileIn) state.fileIn.pause();
            if (state.fileOut) state.fileOut.pause();
            state.activeFile = null;
            live.stop();
            requestDraw();
        }

        function playFile(which) {
            live.stop();
            const audio = ensureFileAudio(which);
            if (!audio) {
                statusEl.textContent = '还没有可播放的文件，先运行一次';
                return;
            }
            if (state.fileIn) state.fileIn.pause();
            if (state.fileOut) state.fileOut.pause();
            state.activeFile = which;
            audio.currentTime = 0;
            audio.play().catch((error) => {
                statusEl.textContent = `播放失败：${error?.message || error}`;
            });
            requestDraw();
        }

        liveBtn.addEventListener('click', async () => {
            if (live.playing) {
                live.stop();
                return;
            }
            if (!state.urlIn) {
                statusEl.textContent = '还没有原声文件，先运行一次';
                return;
            }
            if (state.fileIn) state.fileIn.pause();
            if (state.fileOut) state.fileOut.pause();
            state.activeFile = null;
            try {
                await live.start(state.urlIn);
                statusEl.textContent = '实时试听中（响度已对齐）';
            } catch (error) {
                console.error('[AudioStyler] 实时试听失败', error);
                statusEl.textContent = `实时试听失败：${error?.message || error}`;
            }
            requestDraw();
        });

        playInBtn.addEventListener('click', () => playFile('in'));
        playOutBtn.addEventListener('click', () => playFile('out'));
        stopBtn.addEventListener('click', () => stopAll());

        // ---- 执行结果 ----
        function statusLine() {
            const seconds = state.duration ? state.duration.toFixed(1) : '?';
            const rate = state.sampleRate ? `${(state.sampleRate / 1000).toFixed(1)} kHz` : '?';
            return `${seconds}s · ${rate} · ${state.channels}ch`;
        }

        function paramsMatch(payload) {
            const now = readWidgetValues(node);
            const then = payload.params || {};
            return required.every((k) => Number(now[k] ?? NaN) === Number(then[k] ?? NaN) || String(now[k]) === String(then[k]));
        }

        function applyPayload(payload, { restored = false } = {}) {
            state.peaksIn = payload.peaks_in || null;
            state.peaksOut = payload.peaks_out || null;
            state.duration = Number(payload.duration) || 0;
            state.sampleRate = Number(payload.sample_rate) || 0;
            state.channels = Number(payload.channels) || 0;
            state.urlIn = payload.input ? fileUrl(payload.input) : null;
            state.urlOut = payload.output ? fileUrl(payload.output) : null;
            state.restored = restored;
            if (state.fileIn) {
                state.fileIn.pause();
                state.fileIn = null;
            }
            if (state.fileOut) {
                state.fileOut.pause();
                state.fileOut = null;
            }
            state.activeFile = null;
            live.stop();
            live.buffer = null;
            live.bufferUrl = null;
            playInBtn.disabled = !state.urlIn;
            playOutBtn.disabled = !state.urlOut;
            liveBtn.disabled = !state.urlIn;
            if (restored) {
                const suffix = paramsMatch(payload) ? '参数未变' : '参数已变，排队后更新';
                statusEl.textContent = `上次结果 · ${suffix} · ${statusLine()}`;
            } else {
                state.hasFresh = true;
                statusEl.textContent = `已生成 · ${statusLine()}`;
                persistLocal(payload);
            }
            requestAnimationFrame(fitNodeHeight);
            requestDraw();
        }

        const onExecuted = ({ detail }) => {
            if (!detail?.output) return;
            const nodeId = detail.display_node ?? detail.node;
            if (String(nodeId) !== String(node.id) && String(detail.node) !== String(node.id)) return;
            // 后端把 ui 值统一扁平化成列表，实际负载在第一个元素里。
            const raw = detail.output.psl_audio_styler;
            const payload = Array.isArray(raw) ? raw[0] : raw;
            if (payload) applyPayload(payload);
        };
        api.addEventListener('executed', onExecuted);

        // ---- 绘制 ----
        function geometry() {
            const width = Math.max(1, canvas.clientWidth);
            const height = Math.max(1, canvas.clientHeight);
            const labelW = 40;
            const top = 6;
            const bottomPad = 14;
            const laneH = Math.max(18, (height - top - bottomPad - 8) / 2);
            return { width, height, labelW, top, bottomPad, laneH };
        }

        function envelope(peaks) {
            if (!peaks || !peaks.length) return null;
            const maxsAll = peaks.map((p) => p[1]);
            const minsAll = peaks.map((p) => p[0]);
            const count = maxsAll[0].length;
            const lo = new Array(count);
            const hi = new Array(count);
            for (let i = 0; i < count; i += 1) {
                lo[i] = Math.min(...minsAll.map((row) => row[i]));
                hi[i] = Math.max(...maxsAll.map((row) => row[i]));
            }
            return { lo, hi };
        }

        function drawLane(env, x0, y0, w, h, colorLine, colorFillTop, colorFillBottom, label, ratioLine, colorMarker) {
            ctx2d.save();
            ctx2d.font = '10px "Segoe UI", monospace';
            ctx2d.textBaseline = 'middle';
            ctx2d.textAlign = 'left';
            ctx2d.fillStyle = '#66707e';
            ctx2d.fillText(label, 3, y0 + h / 2);

            // 中线与 25/50/75% 网格
            ctx2d.strokeStyle = 'rgba(255,255,255,0.05)';
            ctx2d.lineWidth = 1;
            for (let i = 1; i < 4; i += 1) {
                const x = x0 + (i / 4) * w;
                ctx2d.beginPath();
                ctx2d.moveTo(x, y0);
                ctx2d.lineTo(x, y0 + h);
                ctx2d.stroke();
            }
            ctx2d.strokeStyle = 'rgba(255,255,255,0.10)';
            ctx2d.beginPath();
            ctx2d.moveTo(x0, y0 + h / 2);
            ctx2d.lineTo(x0 + w, y0 + h / 2);
            ctx2d.stroke();

            if (!env) {
                ctx2d.fillStyle = '#4a4a4a';
                ctx2d.textAlign = 'center';
                ctx2d.fillText('等待运行', x0 + w / 2, y0 + h / 2);
                ctx2d.restore();
                return;
            }

            const count = env.hi.length;
            const mid = y0 + h / 2;
            const scale = h / 2 - 1;
            ctx2d.beginPath();
            for (let i = 0; i < count; i += 1) {
                const x = x0 + (i / (count - 1 || 1)) * w;
                const y = mid - env.hi[i] * scale;
                if (i === 0) ctx2d.moveTo(x, y);
                else ctx2d.lineTo(x, y);
            }
            for (let i = count - 1; i >= 0; i -= 1) {
                const x = x0 + (i / (count - 1 || 1)) * w;
                const y = mid - env.lo[i] * scale;
                ctx2d.lineTo(x, y);
            }
            ctx2d.closePath();
            const gradient = ctx2d.createLinearGradient(0, y0, 0, y0 + h);
            gradient.addColorStop(0, colorFillTop);
            gradient.addColorStop(1, colorFillBottom);
            ctx2d.fillStyle = gradient;
            ctx2d.fill();
            ctx2d.strokeStyle = colorLine;
            ctx2d.lineWidth = 1;
            ctx2d.stroke();

            if (ratioLine !== null && ratioLine !== undefined) {
                const x = x0 + clamp01(ratioLine) * w;
                ctx2d.save();
                ctx2d.shadowColor = colorMarker;
                ctx2d.shadowBlur = 4;
                ctx2d.beginPath();
                ctx2d.moveTo(x, y0);
                ctx2d.lineTo(x, y0 + h);
                ctx2d.strokeStyle = colorMarker;
                ctx2d.lineWidth = 1.5;
                ctx2d.stroke();
                ctx2d.restore();
            }
            ctx2d.restore();
        }

        let drawScheduled = false;
        function requestDraw() {
            if (drawScheduled) return;
            drawScheduled = true;
            requestAnimationFrame(draw);
        }

        function activeRatio() {
            if (state.activeFile === 'in' && state.fileIn && state.duration) {
                return state.fileIn.currentTime / state.duration;
            }
            if (state.activeFile === 'out' && state.fileOut && state.duration) {
                return state.fileOut.currentTime / state.duration;
            }
            if (live.playing && state.duration) {
                const pos = live.position();
                return pos === null ? null : pos / state.duration;
            }
            return null;
        }

        function draw() {
            drawScheduled = false;
            if (!node.graph) return;
            const geo = geometry();
            if (geo.width <= 1 || geo.height <= 1) return;
            const dpr = window.devicePixelRatio || 1;
            const pixelW = Math.max(1, Math.round(geo.width * dpr));
            const pixelH = Math.max(1, Math.round(geo.height * dpr));
            if (canvas.width !== pixelW || canvas.height !== pixelH) {
                canvas.width = pixelW;
                canvas.height = pixelH;
            }
            ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx2d.clearRect(0, 0, geo.width, geo.height);

            const plotX = geo.labelW;
            const plotW = Math.max(1, geo.width - geo.labelW - 6);
            const lane1Y = geo.top;
            const lane2Y = geo.top + geo.laneH + 8;
            const ratio = activeRatio();

            drawLane(envelope(state.peaksIn), plotX, lane1Y, plotW, geo.laneH,
                'rgba(106,169,216,0.85)', 'rgba(106,169,216,0.30)', 'rgba(106,169,216,0.05)', '原声',
                state.activeFile === 'in' ? ratio : null, '#d9e6f2');
            drawLane(envelope(state.peaksOut), plotX, lane2Y, plotW, geo.laneH,
                'rgba(224,164,74,0.9)', 'rgba(224,164,74,0.32)', 'rgba(224,164,74,0.05)', '处理后',
                (state.activeFile === 'out' || live.playing) ? ratio : null, '#ffe0a8');

            if (state.duration) {
                ctx2d.font = '10px Consolas, monospace';
                ctx2d.fillStyle = '#5f6672';
                ctx2d.textAlign = 'right';
                ctx2d.textBaseline = 'bottom';
                ctx2d.fillText(`${state.duration.toFixed(1)}s`, geo.width - 5, geo.height - 2);
            }

            if (state.activeFile || live.playing) requestDraw();
        }

        // ---- 尺寸 ----
        function fitNodeHeight() {
            if (!node.graph) return;
            const width = node.size?.[0];
            if (!Number.isFinite(width) || width <= 0) return;
            let total = null;
            try {
                total = node.computeSize?.([width, 0]);
            } catch (error) {
                console.warn('[AudioStyler] computeSize 失败', error);
                return;
            }
            const height = Array.isArray(total) ? total[1] : null;
            if (!Number.isFinite(height) || height <= 0) return;
            if (height <= (node.size?.[1] || 0)) return;
            node.size = [width, height];
            node.graph.setDirtyCanvas(true, true);
            requestDraw();
        }

        const previousConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = previousConfigure?.apply(this, args);
            requestAnimationFrame(() => {
                syncControls();
                restoreLocal();
                fitNodeHeight();
                requestDraw();
            });
            return result;
        };

        const previousResize = node.onResize;
        node.onResize = function (...args) {
            const result = previousResize?.apply(this, args);
            requestDraw();
            return result;
        };

        let observer = null;
        if (typeof ResizeObserver !== 'undefined') {
            observer = new ResizeObserver(() => {
                if (canvas.clientWidth === 0) fitNodeHeight();
                requestDraw();
            });
            observer.observe(canvas);
        }

        const previousRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            observer?.disconnect();
            observer = null;
            api.removeEventListener('executed', onExecuted);
            if (state.fileIn) state.fileIn.pause();
            if (state.fileOut) state.fileOut.pause();
            live.dispose();
            return previousRemoved?.apply(this, args);
        };

        // 交互控件与画布都吞掉画布拖动/缩放事件，避免误触节点。
        for (const target of [root, ...presetButtons.values(), ...Array.from(sliderEls.values()).map((s) => s.input), transport, canvas]) {
            for (const eventName of ['pointerdown', 'pointermove', 'pointerup', 'mouseup', 'dblclick', 'contextmenu']) {
                target.addEventListener(eventName, (event) => event.stopPropagation());
            }
            target.addEventListener('wheel', (event) => {
                event.stopPropagation();
                if (target === canvas) event.preventDefault();
                if (target.tagName === 'INPUT' && event.deltaY !== 0) {
                    event.preventDefault();
                    const step = Number(target.step) || 1;
                    const dir = event.deltaY < 0 ? 1 : -1;
                    target.value = String(clamp(Number(target.value) + dir * step, Number(target.min), Number(target.max)));
                    target.dispatchEvent(new Event('input', { bubbles: true }));
                }
            }, { passive: false });
        }

        // 原生滑条仍可能在别处被修改（如工作流加载、脚本），同步一次面板
        for (const name of required) {
            const widget = widgets[name];
            const previous = widget.callback;
            widget.callback = function (...args) {
                let result;
                if (previous) {
                    try {
                        result = previous.apply(this, args);
                    } catch (error) {
                        console.error('[AudioStyler] widget callback 失败', error);
                    }
                }
                syncControls();
                live.onWidgetChanged();
                return result;
            };
        }

        syncControls();
        requestAnimationFrame(() => {
            fitNodeHeight();
            requestDraw();
        });
        // nodeCreated 时节点 id 可能还没分配（-1），等 add 之后再按真实 id 恢复。
        setTimeout(() => {
            syncControls();
            restoreLocal();
            fitNodeHeight();
            requestDraw();
        }, 80);
        setTimeout(fitNodeHeight, 300);
    },
});