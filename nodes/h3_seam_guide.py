# -*- coding: utf-8 -*-
"""Anchor the previous clip's latent tail at any frame of a MiniMax H3 clip.

The pass-2 companion to H3 Motion Context. After a low-denoise refinement pass
has fixed the motion, only the few frames touching the join still need to be
pinned; the earlier part of the pass-1 context head can be left free. This node
slices the tail straight out of the previous clip's sampler-output latent and
writes it as never-denoised conditioning rows at `frame_idx`, using the same
`minimax_keyframes` contract as the stock Add Guide for MiniMax H3 node. No
h264 decode and no VAE encode sits between the two clips, so the pinned rows
are bit-identical to what the model produced.

`frame_idx` has Add Guide semantics: the guide's first pixel frame lands there,
negative values count from the end of the target clip, and the window must fit.
Audio is optional; when requested, its tail is placed so it ENDS at the guide's
last frame, which is what makes the soundtrack continue across the join instead
of restarting at it.
"""

import logging

from comfy_api.latest import io

_NODE = "MiniMaxH3SeamGuide"
_LOG = logging.getLogger(f"psl.{_NODE}")

# H3 video VAE steps alternate 1,4,4,4,4 pixel frames; audio runs at 40 Hz on
# the same time axis with FRAME_RESCALE audio steps per pixel frame.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
FPS = 24.0
AUDIO_HZ = 40.0

# Windows that are a whole number of latent steps: 5 -> 2, 22 -> 7, 39 -> 12,
# 56 -> 17 steps. Any other length cannot be sliced from a latent.
GUIDE_FRAMES = ("5", "22", "39", "56")


def _pixel_frames(steps):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(steps))


def _step_offsets(steps):
    """Pixel-frame offset at which each latent step of the slice begins."""
    out, acc = [], 0
    for k in range(steps):
        out.append(acc)
        acc += FRAME_PER_TOKEN[k % 5]
    return out


def _steps_for_frames(n):
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def _streams(latent, role):
    """Unpack an H3 AV latent into its streams.

    Accepts both the stock NestedTensor and the plain [video, audio] list that
    H3 Motion Context Load Latent emits by default. NestedTensor.__getitem__
    broadcasts the index into every contained tensor, so unbind() is the way to
    get the pair.
    """
    samples = latent["samples"] if isinstance(latent, dict) else latent
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            f"{_NODE}: expected a MiniMax H3 AV latent (a nested video/audio "
            f"pair) for {role}, got {type(samples).__name__}")
    if not parts:
        raise ValueError(f"{_NODE}: {role} latent contains no streams")
    return parts


def _video(parts, role):
    video = parts[0]
    if video.ndim == 4:  # unbatched [C,T,H,W]
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(
            f"{_NODE}: {role} video stream must be [B,C,T,H,W], got "
            f"{tuple(video.shape)}")
    if int(video.shape[0]) != 1:
        raise ValueError(
            f"{_NODE}: {role} has batch {int(video.shape[0])}; H3 samples one "
            f"clip at a time")
    return video


def _tail_blocks(video, n):
    """Slice the last n pixel frames of a generated H3 latent.

    Only sound because the tail window starts at cycle position 0: a clip is
    17g+5 frames (5g+2 steps), the windows are 2/7/12/17 steps, and 5g+2 minus
    any of those is a multiple of 5, so the run keeps the same 1,4,4,4,4 phase
    a freshly encoded run would have. Asserted rather than assumed.
    """
    total = int(video.shape[2])
    steps = _steps_for_frames(n)
    if steps is None:
        raise ValueError(
            f"{_NODE}: a {n} frame window is not a whole number of latent "
            f"steps. Use 5, 22, 39 or 56.")
    if steps > total:
        raise ValueError(
            f"{_NODE}: asked for {steps} latent steps but context_latent has "
            f"{total}.")
    start = total - steps
    if start % 5 != 0:
        raise RuntimeError(
            f"{_NODE}: the {steps} step tail of a {total} step latent starts "
            f"at cycle position {start % 5}, not 0, so its frame spans would "
            f"not match the positions written for them. The source clip is "
            f"not a 17g+5 frame H3 clip; refusing rather than rendering a "
            f"shifted join.")
    covered = _pixel_frames(steps)
    if covered != n:
        raise RuntimeError(
            f"{_NODE}: {steps} steps cover {covered} frames, expected {n}.")
    blocks = [video[:1, :, start + k:start + k + 1].clone()
              for k in range(steps)]
    return blocks, _step_offsets(steps)


def _audio_plan(audio, src_frames, seam_frame, a_frames):
    """End-align the previous clip's audio tail with the guide's last frame.

    H3 rounds its audio grid to the NEAREST step, so the source clip's audio
    ends up to a third of a step past or short of its last pixel frame; the
    signed `overhang` shifts the window so the content lands where it actually
    sits. The window then snaps onto the target's integer audio coordinates so
    the pinned rows share the grid of the sound being generated from them.
    """
    total_t = int(audio.shape[-1])
    overhang = total_t - FRAME_RESCALE * src_frames
    if not (-0.5 < overhang < 0.5):
        _LOG.warning(
            "%s: context_latent audio grid is unexpected (%d steps for %d "
            "frames); assuming no overhang.", _NODE, total_t, src_frames)
        overhang = 0.0
    rt = int(round(a_frames * AUDIO_HZ / FPS))
    if rt > total_t:
        _LOG.warning(
            "%s: asked for %d audio steps, context_latent has %d. Pinning all "
            "of it.", _NODE, rt, total_t)
        rt = total_t
    if rt < 1:
        raise ValueError(f"{_NODE}: audio window is empty")
    end_frame = float(seam_frame) + overhang / FRAME_RESCALE
    end_coord = round(FRAME_RESCALE * end_frame)
    end_frame = end_coord / FRAME_RESCALE
    index = end_frame - rt / FRAME_RESCALE
    return audio[:1, ..., total_t - rt:].clone(), index, rt, overhang


def build_guide(positive, latent, context_latent, frame_idx, guide_frames,
                audio_frames=0):
    """Append the latent tail guide to the conditioning's minimax_keyframes."""
    if context_latent is None:
        raise ValueError(
            f"{_NODE}: context_latent is required. Wire the previous clip's "
            f"sampler-output latent (H3 Motion Context Load Latent outputs the "
            f"accepted format directly).")
    n = int(guide_frames)
    if n not in (int(g) for g in GUIDE_FRAMES):
        raise ValueError(
            f"{_NODE}: guide_frames must be one of {', '.join(GUIDE_FRAMES)}; "
            f"got {n}.")

    target_parts = _streams(latent, "latent")
    target_video = _video(target_parts, "latent")
    frame_count = _pixel_frames(int(target_video.shape[2]))

    ctx_parts = _streams(context_latent, "context_latent")
    src_video = _video(ctx_parts, "context_latent")
    if int(src_video.shape[1]) != int(target_video.shape[1]):
        raise ValueError(
            f"{_NODE}: context_latent has {int(src_video.shape[1])} channels, "
            f"this clip has {int(target_video.shape[1])}. That is not an H3 "
            f"video latent from the same model.")
    src_w = int(src_video.shape[4]) * 16
    src_h = int(src_video.shape[3]) * 16
    width = int(target_video.shape[4]) * 16
    height = int(target_video.shape[3]) * 16
    if src_w != width or src_h != height:
        # a latent cannot be resized, and silently pinning the wrong grid would
        # shift the join, so refuse and say why
        raise ValueError(
            f"{_NODE}: context_latent is {src_w}x{src_h} but this clip is "
            f"{width}x{height}. A latent cannot be resized; save the previous "
            f"clip's latent at this resolution instead.")
    src_frames = _pixel_frames(int(src_video.shape[2]))

    resolved = int(frame_idx)
    if resolved < 0:
        resolved = frame_count + resolved
    if resolved < 0 or resolved + n > frame_count:
        if resolved < 0 or resolved >= frame_count:
            raise ValueError(
                f"{_NODE}: frame_idx {frame_idx} is outside the video's "
                f"{frame_count} frames")
        raise ValueError(
            f"{_NODE}: a {n} frame guide at frame_idx {frame_idx} does not "
            f"fit in the video's {frame_count} frames")

    blocks, offsets = _tail_blocks(src_video, n)
    keyframes = [
        {"resolved_frame_index": resolved + off, "latent": blk}
        for off, blk in zip(offsets, blocks)
    ]

    audio_info = None
    if int(audio_frames) > 0:
        if len(ctx_parts) < 2:
            raise ValueError(
                f"{_NODE}: context_latent has no audio stream. Wire the "
                f"sampler output of an H3 AV graph, or set audio_frames to 0.")
        audio = ctx_parts[1]
        if audio.ndim == 3:  # unbatched [C,2,T]
            audio = audio.unsqueeze(0)
        if audio.ndim != 4:
            raise ValueError(
                f"{_NODE}: context_latent audio stream must be [B,C,2,T], got "
                f"{tuple(audio.shape)}")
        audio_latent, audio_index, rt, overhang = _audio_plan(
            audio, src_frames, resolved + n, int(audio_frames))
        keyframes.append(
            {"resolved_frame_index": audio_index, "audio_latent": audio_latent})
        audio_info = (rt, audio_index, overhang)

    # Keep every pre-existing anchor except the ones inside the guide window:
    # those coordinates are decided by the pinned run, and a second cond block
    # at the same spot would fight it. last_frame / first_frame anchors are
    # legitimate companions and stay.
    lo, hi = resolved, resolved + n
    out, dropped = [], []
    for emb, extra in positive:
        d = extra.copy()
        kept = []
        for kf in d.get("minimax_keyframes") or []:
            p = kf.get("resolved_frame_index", 0)
            if p >= frame_count:
                raise ValueError(
                    f"{_NODE}: the conditioning carries a keyframe anchored at "
                    f"frame {p}, but this clip is only {frame_count} frames. "
                    f"Wire the conditioning and the latent from the same node.")
            if lo <= p < hi:
                dropped.append(p)
                continue
            kept.append(dict(kf))
        d["minimax_keyframes"] = kept + keyframes
        out.append([emb, d])
    if dropped:
        _LOG.warning(
            "%s: dropped %d keyframe anchor(s) at frame(s) %s: the guide "
            "window already decides frames %d..%d.", _NODE, len(dropped),
            sorted(set(dropped)), lo, hi - 1)

    _LOG.info(
        "%s: %d frame latent guide from %d frames of context at frames "
        "%d..%d (%d cond blocks), %d frame clip at %dx%d%s",
        _NODE, n, src_frames, lo, hi - 1, len(blocks), frame_count, width,
        height,
        ", audio %d steps ending at frame %.3f" % (audio_info[0], hi)
        if audio_info is not None else ", audio off")
    return out


class MiniMaxH3SeamGuide(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=_NODE,
            display_name="MiniMax H3 Seam Guide",
            category="MiniMax-H3/conditioning",
            search_aliases=["seam guide", "latent guide", "motion context",
                            "h3 guide", "minimax"],
            description=(
                "Anchor the tail of the previous clip's latent at any frame of a "
                "MiniMax H3 clip, without a decode/re-encode round trip. Intended "
                "for the low-denoise second pass: feed the base H3 conditioning "
                "(before H3 Motion Context), the pass-2 latent, and the previous "
                "clip's saved latent. frame_idx has the same semantics as Add Guide "
                "for MiniMax H3. Audio is optional and ends at the guide's last "
                "frame, so the soundtrack continues across the join."
            ),
            inputs=[
                io.Conditioning.Input(
                    "positive",
                    tooltip="Base H3 conditioning for this clip. Feed the "
                            "conditioning before H3 Motion Context in a pass-2 "
                            "graph, otherwise the pass-1 head anchors come back."),
                io.Latent.Input(
                    "latent",
                    tooltip="The AV latent this pass samples. Decides the frame "
                            "count and resolution the guide is placed in."),
                io.Latent.Input(
                    "context_latent",
                    tooltip="The previous clip's sampler-output latent, at this "
                            "pass's resolution. H3 Motion Context Load Latent's "
                            "default output is accepted directly."),
                io.Int.Input(
                    "frame_idx",
                    default=0, min=-9999, max=9999,
                    tooltip="Pixel frame where the guide's first frame lands. "
                            "Negative values count from the end of the clip. "
                            "Same semantics as Add Guide for MiniMax H3."),
                io.Combo.Input(
                    "guide_frames",
                    options=list(GUIDE_FRAMES),
                    default="5",
                    tooltip="Frames of the previous clip's tail to pin. Only "
                            "whole latent-step windows are offered. 5 keeps the "
                            "motion and rhythm at the join; longer windows pin "
                            "more of the pass-1 context head."),
                io.Int.Input(
                    "audio_frames",
                    default=0, min=0, max=240, optional=True,
                    tooltip="Frames of the previous clip's tail audio to pin, "
                            "ending at the guide's last frame (0 = off). 18 is "
                            "the recommended reach-back for a continuous "
                            "soundtrack; the window starts before the video "
                            "guide and plays into the join."),
            ],
            outputs=[io.Conditioning.Output("positive", display_name="positive")],
        )

    @classmethod
    def execute(cls, positive, latent, context_latent, frame_idx,
                guide_frames="5", audio_frames=0):
        return io.NodeOutput(
            build_guide(positive, latent, context_latent, int(frame_idx),
                        int(guide_frames), int(audio_frames)))