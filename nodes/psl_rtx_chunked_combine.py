"""PSL RTX 分片插帧放大视频合成节点。

PSLRtxChunkedVideoCombine（RTX Chunked Upscale Video Combine (Memory)）：
    IMAGE batch + 可选整段音频 → 按帧数分片 → 每片先在源分辨率做 RTX Video Frame
    Generation 插帧，再用 RTX Video Super Resolution 的等比模式（scale by
    multiplier）放大每一个输出帧 → 顺序写入同一条内存 fragmented MP4 → 输出
    官方 VIDEO。视频帧全程不落盘。

与「RTXVideoFrameGeneration → RTXVideoSuperResolution → PSLVideoCombineMemory」
三节点串联的区别：
  1. 插帧结果只存在于 GPU 上并立即送进放大，不回写 IMAGE batch：插帧后的整段
     视频（帧数 × multiplier）既不进内存，也不会被 ComfyUI 输出缓存持有；
  2. 两个引擎各 load 一次并跨分片复用，避免每个分片重复初始化；
  3. 每片写完立即释放该片的 GPU 中转张量，并 empty_cache，长视频的瞬时内存
     只与 frames_per_chunk 相关；
  5. 所有分片写入同一个 ffmpeg 进程（同一编码会话、同一条 stdin），输出
     天然连续，不需要把分段 MP4 再拼接（无时间戳/extradata 兼容问题）。

跳过放大：scale=1（且质量档不是 DENOISE/DEBLUR）时不加载 VSR，帧按输入分辨率
原样量化编码，输出尺寸与输入完全一致；此时若也不插帧，则完全不依赖 nvvfx。
分片末尾只做 empty_cache，不调 gc.collect()：张量靠引用计数即时释放，而一次
全量 gc 要几百毫秒，分片小的时候比处理本身还贵。

丢帧（drop_frames）：插帧放大完成、写入编码器之前，可丢掉若干输出帧。正值从
第一个分片的开头丢，负值从最后一个分片的末尾丢，0 表示不丢；|drop_frames| 不得
超过单个分片的输出帧数（frames_per_chunk × 倍数），否则直接报错。

分片边界：帧对定义在输入帧序列上而不是分片上。若把每个分片独立插帧，会丢掉
「上一片末帧 → 本片首帧」这一对之间的全部中间帧；这里跨分片保留上一帧的 GPU
张量（仅一帧），输出帧序与不分片时完全一致：
    f0, g(f0,f1,1..m-1), f1, g(f1,f2,1..m-1), f2, ...

已知限制：上游 IMAGE batch 本体由 ComfyUI 缓存持有，节点内无法释放；
本节点能省的是插帧结果、放大结果、编码缓冲与显存。音频与 PSLVideoCombineMemory
相同：ffmpeg 只有一条 stdin 被视频帧占用，整段音频写成临时 f32le 裸流
文件后与视频同一条命令 mux（apad + shortest 对齐），该文件在同一次
execute 内删除；视频本身全程走内存。
"""

import contextlib
import gc
import logging
import os
import subprocess
import threading
import time
from io import BytesIO

import torch

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io, InputImpl

from .psl_video_memory import (
    ENCODE_ARGS,
    _NVENC_FORMATS,
    _PRESET_CHOICES,
    _build_input_args,
    _build_output_args,
    _terminate,
    _write_audio_raw,
)

try:
    import nvvfx

    _VSR_QUALITY_OPTIONS = list(nvvfx.QualityLevel.__members__)
    _FG_MODE_OPTIONS = list(nvvfx.VideoFrameGeneration.Mode.__members__)
    _VSR_IMPORT_ERROR = None
except ImportError as exc:  # 未装 nvvfx 时本包其余节点仍可正常加载
    nvvfx = None
    _VSR_QUALITY_OPTIONS = ["ULTRA"]
    _FG_MODE_OPTIONS = ["LOW", "MEDIUM", "HIGH"]
    _VSR_IMPORT_ERROR = str(exc)

logger = logging.getLogger("psl.rtx_chunked")

# 与 RTXVideoSuperResolution 一致：单次 H2D 中转的像素预算（按输出分辨率计）。
_MAX_BATCH_PIXELS = 1024 * 1024 * 16

_ENCODING_RGB8 = "8-bit RGB"
_ENCODING_RGB10A2 = "10-bit RGB (RGB10A2)"
_IMAGE_ENCODINGS = (_ENCODING_RGB8, _ENCODING_RGB10A2)

# 与 RTXVideoFrameGeneration 的 generation_type 取值一致。
_FG_TYPE_MULTIPLIER = "frame rate multiplier"
_FG_TYPE_TIMESTEP = "specific timestep"


def _pack_rgb10a2(image: torch.Tensor) -> torch.Tensor:
    rgb = image.clamp(0.0, 1.0).mul(1023.0).round().to(torch.int32)
    packed = rgb[..., 0] | (rgb[..., 1] << 10) | (rgb[..., 2] << 20) | -1073741824
    return packed.view(torch.uint32).contiguous()


def _unpack_rgb10a2(packed: torch.Tensor) -> torch.Tensor:
    packed = packed.view(torch.int32)
    red = packed.bitwise_and(0x3FF)
    green = packed.bitwise_right_shift(10).bitwise_and(0x3FF)
    blue = packed.bitwise_right_shift(20).bitwise_and(0x3FF)
    return torch.stack((red, green, blue), dim=-1).to(torch.float32).div_(1023.0)


def _effect_device() -> tuple[torch.device, int]:
    device = comfy.model_management.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("RTX Video Super Resolution 需要 CUDA 设备，当前设备为 %s" % device)
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    return device, device_index


def _drain_pipe(pipe, sink: BytesIO) -> None:
    try:
        while True:
            chunk = pipe.read(1 << 20)
            if not chunk:
                break
            sink.write(chunk)
    except Exception:
        pass  # 失败判定以 returncode + stderr 为准，这里不吞主错误


def _start_encoder(args: list):
    """启动 ffmpeg 子进程并挂 stdout/stderr 排水线程（防止管道写满卡死）。"""
    proc = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    out_buf = BytesIO()
    err_buf = BytesIO()
    reader_out = threading.Thread(target=_drain_pipe, args=(proc.stdout, out_buf), name="psl-rtx-ffmpeg-stdout", daemon=True)
    reader_err = threading.Thread(target=_drain_pipe, args=(proc.stderr, err_buf), name="psl-rtx-ffmpeg-stderr", daemon=True)
    reader_out.start()
    reader_err.start()
    return proc, (reader_out, reader_err), out_buf, err_buf


def _finish_encoder(proc, readers, out_buf: BytesIO, err_buf: BytesIO, args: list) -> BytesIO:
    for reader in readers:
        reader.join(timeout=30)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired as exc:
        _terminate(proc, *readers)
        raise RuntimeError(f"ffmpeg 编码超时未退出，参数：{' '.join(args)}") from exc
    stderr_tail = err_buf.getvalue().decode(*ENCODE_ARGS)
    if proc.returncode != 0 or out_buf.tell() == 0:
        raise RuntimeError(
            f"ffmpeg 编码失败 (exit={proc.returncode})，参数：{' '.join(args)}\n{stderr_tail}"
        )
    if stderr_tail:
        logger.warning("ffmpeg 输出了一些诊断信息：\n%s", stderr_tail)
    out_buf.seek(0)
    return out_buf


def _quantize_rgb24(frame: torch.Tensor, image_encoding: str, *, inplace: bool):
    """SDK 编码的单帧（RGB8 [3,H,W] float 或 RGB10A2 [H,W] uint32）→ HWC uint8 主机数组。"""
    if image_encoding == _ENCODING_RGB10A2:
        output = _unpack_rgb10a2(frame)
    else:
        output = frame.movedim(0, -1)
    if inplace:
        # 输出是本节点独占的 clone：原地乘加省掉两个同尺寸 float 中间张量
        output.mul_(255.0).add_(0.5).clamp_(0.0, 255.0)
    else:
        # 源帧之后还要作为帧对输入交给插帧引擎，不能原地改写
        output = output.mul(255.0).add_(0.5).clamp_(0.0, 255.0)
    quantized = output.to(torch.uint8)
    if not quantized.is_contiguous():
        quantized = quantized.contiguous()
    return quantized.cpu().numpy()


def _effect_frame_rgb24(effect, frame: torch.Tensor, image_encoding: str):
    """单帧送进 SDK 效果，输出量化为 HWC uint8：处理与量化都在 GPU，只回传 uint8。"""
    output = torch.from_dlpack(effect.run(frame).image).clone()
    return _quantize_rgb24(output, image_encoding, inplace=True)


def _resolve_generation(generation_type: dict) -> tuple:
    """generation_type → (每对输入帧生成的中间帧数, 输出帧率倍数, timestep 或 None)。"""
    selected = generation_type["generation_type"]
    if selected == _FG_TYPE_MULTIPLIER:
        multiplier = int(generation_type["multiplier"])
        if not 1 <= multiplier <= 16:
            raise ValueError(f"multiplier 应为 [1, 16] 内的整数，实际为 {multiplier}")
        return multiplier - 1, multiplier, None
    if selected == _FG_TYPE_TIMESTEP:
        timestep = float(generation_type["timestep"])
        if not 0.0 < timestep < 1.0:
            raise ValueError(f"timestep 应在 (0, 1) 内，实际为 {timestep}")
        return 1, 2, timestep
    raise ValueError(
        f"未知 generation_type：{selected}，可选：[{_FG_TYPE_MULTIPLIER}, {_FG_TYPE_TIMESTEP}]"
    )


def _bypasses_upscale(scale: float, quality: str) -> bool:
    """scale=1 时跳过放大；DENOISE/DEBLUR 档本身就是在原分辨率处理，不跳过。"""
    return scale == 1.0 and not quality.startswith(("DENOISE_", "DEBLUR_"))


def _resolve_drop_frames(drop_frames: int, out_frames: int, frames_per_chunk: int,
                         frame_multiplier: int) -> int:
    """校验丢帧参数，返回实际写入编码器的输出帧数。

    drop_frames 以「插帧放大后」的输出帧为单位：正值从第一个分片头部丢，负值从
    最后一个分片尾部丢，0 不丢。绝对值不得超过单个分片的输出帧数
    （frames_per_chunk × frame_multiplier），也不允许把整段输出丢空。
    """
    chunk_out_frames = frames_per_chunk * frame_multiplier
    if abs(drop_frames) > chunk_out_frames:
        raise ValueError(
            f"drop_frames 的绝对值不能超过单个分片的输出帧数（frames_per_chunk="
            f"{frames_per_chunk} × 倍数={frame_multiplier} = {chunk_out_frames} 帧），"
            f"实际为 {drop_frames}"
        )
    encoded_frames = out_frames - abs(drop_frames)
    if encoded_frames < 1:
        raise ValueError(
            f"drop_frames={drop_frames} 会把 {out_frames} 个输出帧全部丢掉，至少要保留 1 帧"
        )
    return encoded_frames


def _generate_frame(frame_gen, previous: torch.Tensor, current: torch.Tensor,
                    step: int, timestep, shot_change: bool) -> torch.Tensor:
    if timestep is None:
        result = frame_gen.run(previous, current, frame_index=step, shot_change=shot_change)
    else:
        result = frame_gen.run_at_timestep(previous, current, timestep, shot_change=shot_change)
    return torch.from_dlpack(result.image).clone()


class _FrameSlicer:
    """把插帧放大后的完整输出帧序列按「丢头/丢尾」裁剪后交给编码器。

    drop_frames > 0：跳过第一个分片头部的 drop_frames 帧；
    drop_frames < 0：跳过最后一个分片尾部的 -drop_frames 帧；
    0：全部写入。帧序本身不变，只是少写首/尾若干帧。
    """

    def __init__(self, write, total_frames: int, drop_frames: int):
        self._write = write
        self._first = max(0, drop_frames)
        self._end = total_frames + min(0, drop_frames)
        self._index = 0
        self.written = 0
        self.dropped = 0

    def __call__(self, frame) -> None:
        index = self._index
        self._index += 1
        if self._first <= index < self._end:
            self._write(frame)
            self.written += 1
        else:
            self.dropped += 1


def _encode_frames(images: torch.Tensor, frames_per_chunk: int, hop_frames: int, device: torch.device,
                   image_encoding: str, vsr, frame_gen, generated_per_pair: int, timestep,
                   shot_change: bool, write, pbar) -> None:
    """按分片把「插帧 → 放大 → 量化」后的帧依次交给 write。

    插帧在源分辨率上做，再放大每一个输出帧：输出与「先插帧后放大」串联一致，
    而插帧模型只需处理低分辨率输入。frame_gen 为 None 时不插帧；vsr 为 None 时
    跳过放大，帧按输入分辨率原样量化编码。
    分片边界靠 previous 跨分片留存上一帧（仅一帧）来衔接，见模块说明。
    """
    n_frames = images.shape[0]
    interpolate = frame_gen is not None
    upscale = vsr is not None
    # 两个引擎都不用时没有 SDK 调用，不必做 10-bit 打包
    packed = image_encoding == _ENCODING_RGB10A2 and (upscale or interpolate)
    frame_encoding = _ENCODING_RGB10A2 if packed else _ENCODING_RGB8
    if upscale:
        encode = lambda frame: _effect_frame_rgb24(vsr, frame, frame_encoding)
    else:
        encode = lambda frame: _quantize_rgb24(frame, frame_encoding, inplace=False)
    previous = None
    n_chunks = (n_frames + frames_per_chunk - 1) // frames_per_chunk
    for chunk_index, chunk_start in enumerate(range(0, n_frames, frames_per_chunk), start=1):
        chunk_end = min(chunk_start + frames_per_chunk, n_frames)
        comfy.model_management.throw_exception_if_processing_interrupted()
        for hop_start in range(chunk_start, chunk_end, hop_frames):
            batch = images[hop_start:min(hop_start + hop_frames, chunk_end)].to(
                device=device, dtype=torch.float32
            )
            if packed:
                prepared = _pack_rgb10a2(batch)  # [b,H,W] uint32
            else:
                prepared = batch.movedim(-1, 1).contiguous()  # [b,3,H,W]
            del batch
            for offset in range(prepared.shape[0]):
                input_index = hop_start + offset
                frame = prepared[offset]
                if interpolate and input_index > 0:
                    for step in range(1, generated_per_pair + 1):
                        generated = _generate_frame(frame_gen, previous, frame, step, timestep, shot_change)
                        write(encode(generated))
                        pbar.update(1)
                write(encode(frame))
                pbar.update(1)
                if interpolate:
                    previous = frame
        # 该分片已全部编码进同一条 ffmpeg 管道：把本片的显存块还给驱动
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug(
            "分片 %d/%d 完成：输入帧 %d-%d", chunk_index, n_chunks, chunk_start, chunk_end - 1
        )


class PSLRtxChunkedVideoCombine(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PSLRtxChunkedVideoCombine",
            display_name="RTX Chunked Upscale Video Combine (Memory)",
            category="video/psl",
            description=(
                "图片 batch 按帧数分片，每片先用 RTX Video Frame Generation 在源分辨率插帧，"
                "再用 RTX Video Super Resolution 等比放大（scale by multiplier），逐片写入"
                "同一条内存 MP4；全部分片完成后可选封装整段音轨，输出官方 VIDEO。插帧结果"
                "不落地、每片结束立即释放该片缓存与显存，适合长视频低内存插帧放大。"
                "插帧放大后、写入视频前可从头或尾丢弃若干输出帧再编码（drop_frames）。"
            ),
            inputs=[
                io.Image.Input("images", tooltip="视频帧 [N,H,W,C]，float32 [0,1]。4 通道时 alpha 会被丢弃（H.264 不支持透明）。"),
                io.Audio.Input("audio", optional=True, tooltip="可选整段音轨：全部分片合成后统一编码为 AAC 封装（apad + shortest 对齐）。"),
                io.DynamicCombo.Input(
                    "generation_type",
                    tooltip="插帧方式：按倍数均匀插帧，或在每对相邻帧之间的指定时间点插一帧。",
                    options=[
                        io.DynamicCombo.Option(_FG_TYPE_MULTIPLIER, [
                            io.Int.Input("multiplier", default=2, min=1, max=16, step=1, tooltip="输出帧率倍数。1 = 不插帧（跳过插帧步骤）。"),
                        ]),
                        io.DynamicCombo.Option(_FG_TYPE_TIMESTEP, [
                            io.Float.Input("timestep", default=0.5, min=0.01, max=0.99, step=0.01, tooltip="生成帧在每对相邻输入帧之间的位置（输出帧率 ×2）。"),
                        ]),
                    ],
                ),
                io.Combo.Input("mode", options=_FG_MODE_OPTIONS, default="HIGH", tooltip="插帧质量档位。"),
                io.Boolean.Input("automatic_shot_change_detection", default=True, tooltip="自动检测镜头切换。"),
                io.Boolean.Input("shot_change", default=False, tooltip="把每一对输入都当作镜头切换。只处理单独一对帧时有用。"),
                io.Float.Input("fps", default=30.0, min=1.0, max=240.0, step=0.01, tooltip="输入帧率。输出帧率 = fps × 倍数（specific timestep 固定 ×2）。"),
                io.Int.Input("frames_per_chunk", default=16, min=1, max=4096, step=1, tooltip="每片的输入帧数：越小瞬时内存/显存越低；每片处理完即释放该片缓存。分片边界的帧对照常插帧，不会丢帧。"),
                io.Float.Input("scale", default=1.5, min=1.0, max=4.0, step=0.01, tooltip="等比放大倍数。取 1 时跳过放大：不加载 VSR，帧原样编码，输出尺寸与输入一致。DENOISE/DEBLUR 质量档在原分辨率处理、忽略此值。"),
                io.Combo.Input(
                    "quality",
                    options=_VSR_QUALITY_OPTIONS,
                    default="ULTRA",
                    tooltip="VSR 模型档位；DENOISE/DEBLUR 档在原分辨率处理。",
                ),
                io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="放大效果强度。"),
                io.Combo.Input(
                    "image_encoding",
                    options=list(_IMAGE_ENCODINGS),
                    default=_ENCODING_RGB8,
                    tooltip="SDK 像素编码，插帧与放大共用：10-bit 保留更高精度（不负责 SDR→HDR 转换）。",
                ),
                io.Combo.Input(
                    "format",
                    options=["nvenc_h264-mp4", "nvenc_hevc-mp4", "h264-mp4"],
                    default="nvenc_h264-mp4",
                    tooltip="nvenc_* 为 NVIDIA 硬件编码（最快，推荐）；h264-mp4 为 libx264 软编（用 crf/preset）。",
                ),
                io.Combo.Input(
                    "pix_fmt",
                    options=["yuv420p", "yuv420p10le", "p010le"],
                    default="yuv420p",
                    tooltip="像素格式。10-bit：软编选 yuv420p10le，nvenc 选 p010le。",
                ),
                io.Int.Input("bitrate", default=15, min=1, max=999, step=1, tooltip="视频码率数值，仅 nvenc 格式使用。"),
                io.Boolean.Input("megabit", default=True, tooltip="True 时码率单位为 Mbps，False 为 Kbps；仅 nvenc 格式使用。"),
                io.Int.Input("crf", default=19, min=0, max=51, step=1, tooltip="恒定质量因子，仅 h264-mp4 软编使用。"),
                io.Combo.Input("preset", options=_PRESET_CHOICES, default="medium", tooltip="x264 速度/压缩比预设，仅 h264-mp4 软编使用。"),
                io.String.Input(
                    "ffmpeg_path", default="",
                    tooltip="自定义 ffmpeg 可执行文件或其所在目录，可留空。填写后优先使用；留空或不可用时依次回退 PATH、imageio-ffmpeg 内置二进制。",
                ),
                io.Int.Input(
                    "drop_frames", default=0, min=-65536, max=65536, step=1,
                    tooltip=(
                        "插帧放大完成、写入视频前丢弃的输出帧数（按插帧放大后的帧计）。正数从第一个分片开头丢，"
                        "负数从最后一个分片末尾丢（如 -2 丢掉最后 2 帧），0 不丢。绝对值不能超过单个分片的输出"
                        "帧数（frames_per_chunk × 倍数，超出直接报错）。"
                    ),
                ),
            ],
            outputs=[
                io.Video.Output(display_name="video", tooltip="内存中的 MP4 视频（fragmented 容器，PyAV/官方节点完全兼容）。"),
            ],
        )

    @classmethod
    def execute(cls, images: torch.Tensor, generation_type: dict, mode: str,
                automatic_shot_change_detection: bool, shot_change: bool,
                fps: float, frames_per_chunk: int, scale: float, quality: str, strength: float,
                image_encoding: str, format: str, pix_fmt: str, bitrate: int, megabit: bool,
                crf: int, preset: str, audio: dict = None,
                ffmpeg_path: str = "", drop_frames: int = 0) -> io.NodeOutput:
        if images.dim() != 4 or images.shape[0] == 0:
            raise ValueError(f"images 应为非空 [N,H,W,C] 张量，实际 shape={tuple(images.shape)}")
        n_frames, height, width, channels = images.shape
        if channels not in (3, 4):
            raise ValueError(f"帧通道数应为 3(RGB) 或 4(RGBA)，实际为 {channels}")
        if channels == 4:
            images = images[..., :3]  # H.264 不承载 alpha，与 PSLVideoCombineMemory 行为一致
        if fps <= 0:
            raise ValueError(f"fps 必须为正数，实际为 {fps}")
        if frames_per_chunk < 1:
            raise ValueError(f"frames_per_chunk 必须 >= 1，实际为 {frames_per_chunk}")
        if not 1.0 <= scale <= 4.0:
            raise ValueError(f"scale 应在 [1.0, 4.0] 内，实际为 {scale}")
        if quality not in _VSR_QUALITY_OPTIONS:
            raise ValueError(f"未知 quality：{quality}，可选：{_VSR_QUALITY_OPTIONS}")
        if mode not in _FG_MODE_OPTIONS:
            raise ValueError(f"未知 mode：{mode}，可选：{_FG_MODE_OPTIONS}")
        if image_encoding not in _IMAGE_ENCODINGS:
            raise ValueError(f"未知 image_encoding：{image_encoding}，可选：{list(_IMAGE_ENCODINGS)}")
        generated_per_pair, frame_multiplier, timestep = _resolve_generation(generation_type)
        # 单帧没有可插的帧对；与 RTXVideoFrameGeneration 一致，直接原样输出
        interpolate = generated_per_pair > 0 and n_frames > 1
        out_fps = fps * frame_multiplier
        out_frames = n_frames + (n_frames - 1) * generated_per_pair if interpolate else n_frames
        bypass_upscale = _bypasses_upscale(scale, quality)
        encoded_frames = _resolve_drop_frames(
            drop_frames, out_frames, frames_per_chunk, frame_multiplier
        )
        if nvvfx is None and (interpolate or not bypass_upscale):
            raise RuntimeError(
                f"nvvfx 未安装（{_VSR_IMPORT_ERROR}）：RTX Video Effects 需要 nvvfx 与 NVIDIA RTX GPU"
            )

        if bypass_upscale or quality.startswith(("DENOISE_", "DEBLUR_")):
            out_w, out_h = width, height
        else:
            out_w = max(8, round(int(width * scale) / 8) * 8)
            out_h = max(8, round(int(height * scale) / 8) * 8)
        if format in _NVENC_FORMATS and (out_w % 2 or out_h % 2):
            raise ValueError(f"NVENC 要求偶数分辨率，当前输出 {out_w}x{out_h}")

        args = []
        proc = None
        readers = ()
        out_buf = err_buf = None
        tmp_audio = None
        started = time.perf_counter()
        try:
            args = _build_input_args(out_w, out_h, out_fps, 3, ffmpeg_path)
            if audio is not None:
                tmp_audio, sample_rate, n_channels = _write_audio_raw(
                    audio, folder_paths.get_temp_directory()
                )
                args += [
                    "-f", "f32le", "-ar", str(sample_rate), "-ac", str(n_channels), "-i", tmp_audio,
                    "-map", "0:v", "-map", "1:a",
                ]
            args += _build_output_args(format, pix_fmt, bitrate, megabit, crf, preset)
            if audio is not None:
                args += [
                    "-c:a", "aac",
                    # 丢帧后视频更短：按实际写入的帧数补齐音轨再交给 -shortest 截断
                    "-af", f"apad=whole_dur={encoded_frames / out_fps + 1}",
                    "-shortest",
                ]
            args += ["-movflags", "+frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"]

            proc, readers, out_buf, err_buf = _start_encoder(args)
            # 进度条按「插帧后的全部输出帧」计：丢帧发生在写入编码器那一刻，处理量不变
            pbar = comfy.utils.ProgressBar(out_frames)
            device, device_index = _effect_device()
            hop_frames = max(1, _MAX_BATCH_PIXELS // (out_w * out_h))
            sdk_encoding = nvvfx.ImageEncoding.RGB10A2 if image_encoding == _ENCODING_RGB10A2 else nvvfx.ImageEncoding.RGB8
            trim_info = ""
            if drop_frames:
                side = "头部" if drop_frames > 0 else "尾部"
                trim_info = f"，丢帧 {abs(drop_frames)}（{side}），实际编码 {encoded_frames} 帧"
            logger.info(
                "RTX 分片插帧放大开始：%d 帧 %dx%d → %d 帧 %dx%d @ %.2g fps，每片 %d 输入帧（共 %d 片），"
                "插帧=%s，放大=%s，quality=%s，scale=%.2f%s",
                n_frames, width, height, out_frames, out_w, out_h, out_fps, frames_per_chunk,
                (n_frames + frames_per_chunk - 1) // frames_per_chunk,
                "x%d (%s)" % (frame_multiplier, mode) if interpolate else "关闭",
                "跳过" if bypass_upscale else "开启",
                quality, scale, trim_info,
            )

            with torch.cuda.device(device), contextlib.ExitStack() as effects:
                vsr = None
                if not bypass_upscale:
                    vsr = effects.enter_context(nvvfx.VideoSuperRes(
                        quality=nvvfx.QualityLevel[quality],
                        strength=strength,
                        device=device_index,
                        image_encoding=sdk_encoding,
                    ))
                    vsr.output_width = out_w
                    vsr.output_height = out_h
                    vsr.load()

                frame_gen = None
                if interpolate:
                    frame_gen = effects.enter_context(nvvfx.VideoFrameGeneration(
                        mode=nvvfx.VideoFrameGeneration.Mode[mode],
                        automatic_shot_change_detection_enabled=automatic_shot_change_detection,
                        device=device_index,
                        image_encoding=sdk_encoding,
                    ))
                    frame_gen.input_width = width
                    frame_gen.input_height = height
                    frame_gen.frame_multiplier = frame_multiplier
                    frame_gen.load()

                slicer = _FrameSlicer(proc.stdin.write, out_frames, drop_frames)
                _encode_frames(
                    images, frames_per_chunk, hop_frames, device, image_encoding, vsr, frame_gen,
                    generated_per_pair, timestep, shot_change, slicer, pbar,
                )
                if slicer.written != encoded_frames or slicer.dropped != abs(drop_frames):
                    raise RuntimeError(
                        f"丢帧调度异常：输出 {out_frames} 帧、计划写入 {encoded_frames} 帧、"
                        f"计划丢 {abs(drop_frames)} 帧，实际写入 {slicer.written} 帧、"
                        f"丢弃 {slicer.dropped} 帧"
                    )

            proc.stdin.flush()
            proc.stdin.close()
            out_buf = _finish_encoder(proc, readers, out_buf, err_buf, args)
            logger.info(
                "RTX 分片插帧放大完成：%d 帧 → %d 帧 %dx%d%s，用时 %.1fs，视频 %.1f MB",
                n_frames, out_frames, out_w, out_h, trim_info, time.perf_counter() - started,
                out_buf.getbuffer().nbytes / 1e6,
            )
            return io.NodeOutput(InputImpl.VideoFromFile(out_buf))
        except BrokenPipeError as exc:
            if proc is not None:
                _terminate(proc, *readers)
            stderr_tail = err_buf.getvalue().decode(*ENCODE_ARGS) if err_buf is not None else ""
            raise RuntimeError(
                f"ffmpeg 提前退出（BrokenPipe），参数：{' '.join(args)}\n{stderr_tail}"
            ) from exc
        finally:
            if proc is not None:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass
                if proc.poll() is None:
                    _terminate(proc, *readers)
                for reader in readers:
                    if reader.is_alive():
                        reader.join(timeout=5)
            if tmp_audio is not None:
                try:
                    os.remove(tmp_audio)
                except OSError as exc:
                    logger.warning("临时音频文件删除失败：%s（%s）", tmp_audio, exc)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()