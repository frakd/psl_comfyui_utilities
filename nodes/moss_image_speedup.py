"""MOSS-Image sampling accelerator.

Step-level output caching (TeaCache-style) with sigma-space extrapolation
(TaylorCache-style) and an error-feedback controller. While the accumulated
drift of the model's timestep embedding stays under the threshold, the whole
MOSS-Image forward is replaced by the cached output delta.

Works on both loaded forms of the model: the node library's transformer (HF
sharded weights) and ComfyUI's own (single file / repacked) MOSS-Image.

The cache rides on ``BaseModel.apply_model`` instead of on a DIFFUSION_MODEL
wrapper, because the node library's transformer never builds a WrapperExecutor.
apply_model returns the x0 prediction (``x - sigma * v``) the sampler consumes,
so the cached delta ``out - x`` equals ``-sigma * v``: it is linear in sigma,
and extrapolating it in sigma space replays the last measured velocity scaled
to the current sigma.

Moved here from the moss-image pack; the node type ID ``MOSSImageSpeedup`` and
the display name are unchanged, so existing workflows load as-is. This pack
registers V3 nodes through ``NODE_CLASS_MAPPINGS``, hence no ``comfy_entrypoint``
in this module: ``nodes/__init__.py`` imports the class and builds the mappings.
"""

import logging

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
from comfy.ldm.flux.layers import timestep_embedding
from comfy_api.latest import io

_MIB = 1024 * 1024
_PATCH_KEY = "moss_image_speedup"
# node library transformer, ComfyUI's own transformer
_MODEL_NAMES = ("MOSSImageTransformer", "MOSSImage")


class _StreamState:
    def __init__(self):
        self.deltas = []  # newest-first [(sigma, tensor)], up to 2 for the sigma-space secant
        self.prev_indicator = None
        self.last_sigma = None
        self.last_replay = None
        self.patches_uuid = None
        self.threshold_eff = None
        self.starve_count = 0
        self.accumulated = 0.0
        self.consecutive_skips = 0
        self.full_steps = 0
        self.cache_hits = 0
        self.drift_sum = 0.0
        self.drift_max = 0.0
        self.drift_count = 0
        self.error_sum = 0.0
        self.error_max = 0.0
        self.error_count = 0

    def clear_tensors(self):
        self.deltas = []
        self.prev_indicator = None
        self.last_replay = None

    def invalidate(self):
        # measured deltas of the previous weights, reusing them would denoise in
        # the old branch's direction until the next full step
        self.clear_tensors()
        self.last_sigma = None
        self.accumulated = 0.0
        self.consecutive_skips = 0


class _SpeedupCache:
    """Caches the output delta of the whole forward per conditioning stream and
    replays it while the accumulated drift of the timestep embedding stays
    under the threshold. The replayed delta is extrapolated in sigma space from
    the last two measured deltas, so a cached step reuses the previous velocity
    at the current sigma. With a target error set, the measured replay error of
    every cached run steers the effective threshold."""

    _MAX_EXTRAPOLATE = 1.5
    _HISTORY = 2

    def __init__(self, threshold, start_percent, end_percent, max_consecutive_skips, cache_device,
                 target_error=0.0, debug=False):
        self.threshold = threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.max_consecutive_skips = max_consecutive_skips
        self.cache_device = cache_device
        self.target_error = target_error
        self.debug = debug
        self.streams = {}

    def reset(self):
        self.streams = {}

    def finish(self):
        full = sum(s.full_steps for s in self.streams.values())
        hits = sum(s.cache_hits for s in self.streams.values())
        drift_count = sum(s.drift_count for s in self.streams.values())
        if full + hits > 0:
            logging.info(
                "MOSSImageSpeedup: %d cached of %d model forwards (%.1f%% skipped)",
                hits, full + hits, hits / (full + hits) * 100)
        if drift_count > 0 and (self.debug or hits == 0):
            drift_sum = sum(s.drift_sum for s in self.streams.values())
            drift_max = max(s.drift_max for s in self.streams.values())
            logging.info(
                "MOSSImageSpeedup: per-step embedding drift mean %.4f, max %.4f over %d steps "
                "(a useful cache_threshold must exceed the mean; current %.3f)",
                drift_sum / drift_count, drift_max, drift_count, self.threshold)
        error_count = sum(s.error_count for s in self.streams.values())
        if error_count > 0 and (self.debug or self.target_error > 0):
            error_sum = sum(s.error_sum for s in self.streams.values())
            error_max = max(s.error_max for s in self.streams.values())
            eff = [s.threshold_eff for s in self.streams.values() if s.threshold_eff is not None]
            logging.info(
                "MOSSImageSpeedup: replayed delta error vs actual forward mean %.4f, max %.4f over %d checks%s",
                error_sum / error_count, error_max, error_count,
                f", final effective threshold {sum(eff) / len(eff):.3f}" if eff else "")
        for s in self.streams.values():
            s.clear_tensors()
        self.streams = {}

    @staticmethod
    def _stream_key(x, context, transformer_options):
        uuids = transformer_options.get("uuids")
        stream = tuple(str(u) for u in uuids) if uuids else ("default",)
        text = tuple(context.shape) if context is not None else ()
        return (stream, tuple(x.shape), str(x.dtype), text)

    @staticmethod
    def _step_info(sigma, transformer_options):
        schedule = transformer_options.get("sample_sigmas")
        if sigma is None or schedule is None:
            return None
        sigma = float(sigma.reshape(-1)[0])
        schedule = [float(s) for s in schedule]
        step = min(range(len(schedule)), key=lambda i: abs(schedule[i] - sigma))
        return sigma, min(1.0, step / max(1, len(schedule) - 2))

    @staticmethod
    def _indicator(model, sigma, device):
        # both implementations drive their shared modulation with
        # timestep_embedding(1000 * sigma): the node library scales inside
        # model_sampling, ComfyUI's embedding applies the factor itself
        embedder = model.diffusion_model.time_embedding
        timestep = sigma.reshape(-1)[:1].to(device=device, dtype=torch.float32)
        embedding = timestep_embedding(timestep, embedder[0].in_features)
        return embedder(embedding.to(embedder[0].weight.dtype)).float().flatten().detach()

    def _store_delta(self, state, delta, sigma):
        # the cache outlives the forward, keep it out of the malloc graph
        with comfy.model_prefetch.pause_malloc_graph():
            delta = delta.detach()
            location = self.cache_device
            if delta.device.type == "cpu":
                location = "cpu"
            elif location == "auto":
                free = comfy.model_management.get_free_memory(delta.device)
                location = "gpu" if free > 10 * delta.numel() * delta.element_size() + 256 * _MIB else "cpu"
            if location == "gpu":
                stored = delta.clone()
            else:
                stored = torch.empty(delta.shape, dtype=delta.dtype, device="cpu",
                                     pin_memory=torch.cuda.is_available())
                stored.copy_(delta, non_blocking=False)
            state.deltas.insert(0, (sigma, stored))
            del state.deltas[self._HISTORY:]

    def _replay(self, state, x, sigma):
        """Delta for a cached step: the secant of the last two measured deltas
        continued to the current sigma, clamped to _MAX_EXTRAPOLATE measured
        intervals."""
        hist = state.deltas
        latest = hist[0][1].to(device=x.device, dtype=x.dtype)
        f = 0.0
        if sigma is not None and len(hist) > 1:
            s1, s0 = hist[0][0], hist[1][0]
            if s1 is not None and s0 is not None and abs(s1 - s0) > 1e-8:
                f = min(max((sigma - s1) / (s1 - s0), 0.0), self._MAX_EXTRAPOLATE)
        if f > 0.0:
            previous = hist[1][1].to(device=x.device, dtype=x.dtype)
            latest = torch.lerp(previous, latest, 1.0 + f)
        if self.debug or self.target_error > 0:
            with comfy.model_prefetch.pause_malloc_graph():
                state.last_replay = latest.detach().clone()
        if self.debug:
            logging.info("MOSSImageSpeedup: replayed output delta, extrapolation factor %.2f", f)
        return x + latest

    def __call__(self, executor, x, t, c_concat=None, c_crossattn=None, control=None,
                 transformer_options=None, **kwargs):
        transformer_options = transformer_options or {}
        state = self.streams.setdefault(
            self._stream_key(x, c_crossattn, transformer_options), _StreamState())
        step_info = self._step_info(t, transformer_options)
        model = executor.class_obj
        patcher = model.current_patcher
        patches_uuid = patcher.patches_uuid if patcher is not None else None
        if state.patches_uuid is None:
            state.patches_uuid = patches_uuid
        elif patches_uuid is not None and patches_uuid != state.patches_uuid:
            # the live weights changed under the cache (a step LoRA switch, a
            # compute dtype change, newly registered hook patches)
            state.invalidate()
            state.patches_uuid = patches_uuid
            if self.debug:
                logging.info("MOSSImageSpeedup: model weight patches changed, cached deltas dropped")

        with comfy.model_prefetch.pause_malloc_graph():
            indicator = self._indicator(model, t, x.device)
            drift = None
            if state.prev_indicator is not None:
                drift = float((indicator - state.prev_indicator).abs().mean()
                              / state.prev_indicator.abs().mean().clamp_min(1e-6))

        sigma = step_info[0] if step_info is not None else None
        eligible = False
        reason = "no cached output delta yet"
        if step_info is not None and state.deltas and drift is not None:
            if state.last_sigma is not None and sigma > state.last_sigma + 1e-6:
                reason = "sigma moved backwards (new run), forcing full"
            else:
                threshold = state.threshold_eff if state.threshold_eff is not None else self.threshold
                percent = step_info[1]
                state.accumulated += drift
                state.drift_sum += drift
                state.drift_max = max(state.drift_max, drift)
                state.drift_count += 1
                if not (self.start_percent <= percent <= self.end_percent):
                    reason = f"outside window ({percent:.2f})"
                elif state.accumulated >= threshold:
                    reason = f"accumulated drift {state.accumulated:.4f} >= threshold {threshold:.3f}"
                    if self.target_error > 0:
                        # starvation recovery: without skips there are no error
                        # measurements, so a shrunk threshold could never climb back
                        state.starve_count += 1
                        if state.starve_count >= 3:
                            state.threshold_eff = min(threshold * 1.5, 2.0)
                            state.starve_count = 0
                            reason += f"; no skips for 3 steps, effective threshold raised to {state.threshold_eff:.3f}"
                elif state.consecutive_skips >= self.max_consecutive_skips:
                    reason = "max consecutive skips reached"
                else:
                    eligible = True
                    state.starve_count = 0
                if self.debug:
                    logging.info(
                        "MOSSImageSpeedup: sigma %.4f, percent %.2f, drift %.4f, accumulated %.4f -> %s",
                        sigma, percent, drift, state.accumulated, "cached" if eligible else f"full ({reason})")

        if eligible:
            out = self._replay(state, x, sigma)
            state.cache_hits += 1
            state.consecutive_skips += 1
        else:
            out = executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            delta = out - x
            if state.last_replay is not None:
                # measured error of the last replay, the feedback signal for adaptive mode
                error = float((delta - state.last_replay).abs().mean() / out.abs().mean().clamp_min(1e-6))
                state.error_sum += error
                state.error_max = max(state.error_max, error)
                state.error_count += 1
                state.last_replay = None
                if self.target_error > 0:
                    base = state.threshold_eff if state.threshold_eff is not None else self.threshold
                    ratio = min(max(self.target_error / max(error, 1e-4), 0.7), 1.3)
                    state.threshold_eff = min(max(base * ratio, 0.05), 2.0)
                if self.debug:
                    logging.info(
                        "MOSSImageSpeedup: actual forward vs last replayed delta, relative error %.4f%s",
                        error, f", effective threshold -> {state.threshold_eff:.3f}"
                        if state.threshold_eff is not None else "")
            self._store_delta(state, delta, sigma)
            state.full_steps += 1
            state.consecutive_skips = 0
            state.accumulated = 0.0

        with comfy.model_prefetch.pause_malloc_graph():
            state.prev_indicator = indicator
        if step_info is not None:
            state.last_sigma = sigma
        return out


class _SamplingScope:
    def __init__(self, cache):
        self.cache = cache

    def __call__(self, executor, *args, **kwargs):
        self.cache.reset()
        try:
            return executor(*args, **kwargs)
        finally:
            self.cache.finish()


class MOSSImageSpeedup(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MOSSImageSpeedup",
            display_name="MOSS-Image Speedup",
            category="MOSS-Image/speedup",
            description="Sampling accelerator for MOSS-Image: replays the cached output delta on low-drift steps "
                        "(TeaCache-style) with sigma-space extrapolation (TaylorCache-style) and an error-feedback "
                        "controller. Pairs with any sampler; the model is passed through unchanged when disabled.",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enable_cache", default=True,
                                 tooltip="Skip whole model forwards by replaying the cached output delta while the "
                                         "accumulated timestep-embedding drift stays under the threshold."),
                io.Float.Input("cache_threshold", default=0.30, min=0.0, max=2.0, step=0.01,
                               tooltip="Accumulated relative drift of the timestep embedding allowed before forcing "
                                       "a full forward; the adaptive controller's starting point. The drift per step "
                                       "depends on the model and the sigma schedule, so run once with debug_log to "
                                       "see the measured mean: a useful threshold exceeds it (roughly the mean x the "
                                       "skip run length)."),
                io.Float.Input("target_error", default=0.05, min=0.0, max=1.0, step=0.005,
                               tooltip="Adaptive mode: the effective threshold is adjusted after every measured "
                                       "replay error to hold the error near this target (multiplicative feedback, "
                                       "0.7x-1.3x per correction). 0 uses the fixed cache_threshold."),
                io.Float.Input("cache_start_percent", default=0.15, min=0.0, max=1.0, step=0.01,
                               tooltip="Caching only kicks in after this point of the sigma schedule; the start is "
                                       "where a replayed delta is least accurate."),
                io.Float.Input("cache_end_percent", default=0.90, min=0.0, max=1.0, step=0.01,
                               tooltip="Caching stops after this point; the tail always runs full forwards."),
                io.Int.Input("max_consecutive_skips", default=3, min=1, max=10, step=1,
                             tooltip="Upper bound on cached forwards in a row before a full refresh."),
                io.Combo.Input("cache_device", options=["auto", "gpu", "cpu"], default="auto",
                               tooltip="Where the cached output delta lives. auto uses spare VRAM, else pinned RAM."),
                io.Boolean.Input("debug_log", default=False,
                                 tooltip="Log per-step sigma, drift and cache decisions to the console."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, enable_cache, cache_threshold, target_error, cache_start_percent,
                cache_end_percent, max_consecutive_skips, cache_device, debug_log=False):
        diffusion_model = model.get_model_object("diffusion_model")
        if type(diffusion_model).__name__ not in _MODEL_NAMES:
            raise ValueError(f"MOSSImageSpeedup only supports MOSS-Image ({' or '.join(_MODEL_NAMES)}), "
                             f"got {type(diffusion_model).__name__}")
        if not enable_cache:
            logging.info("MOSSImageSpeedup: cache disabled, model passed through unchanged")
            return io.NodeOutput(model)

        m = model.clone()
        cache = _SpeedupCache(cache_threshold, cache_start_percent, cache_end_percent,
                              max_consecutive_skips, cache_device,
                              target_error=target_error, debug=debug_log)
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, _PATCH_KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, _PATCH_KEY, cache)
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PATCH_KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _PATCH_KEY, _SamplingScope(cache))
        return io.NodeOutput(m)
