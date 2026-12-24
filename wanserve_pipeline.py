"""Single-GPU TI2V step execution for the vLLM-Omni v0.20.0 overlay."""

import os
from pathlib import Path

import torch
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.platforms import current_omni_platform

from wan_cfg_batched import pack_branches


def mixed_benchmark_enabled():
    return os.getenv("WANSERVE_MIXED") == "1"


def first_frame_mask(latents):
    mask = latents.new_ones((1, 1, *latents.shape[2:]))
    mask[:, :, 0] = 0
    return mask


def audit(request_id, name, **tensors):
    root = os.getenv("WANSERVE_AUDIT")
    if root and request_id != "dummy_req_id":
        target = Path(root) / request_id
        target.mkdir(exist_ok=True)
        torch.save({key: value.detach().cpu() for key, value in tensors.items()}, target / f"{name}.pt")


class WanStepExecution:
    supports_step_execution = True

    def prepare_encode(self, state):
        if not self.expand_timesteps or self.transformer_2 is not None:
            raise ValueError("WanServe step execution requires single-transformer TI2V")
        if self.od_config.parallel_config.cfg_parallel_size != 1:
            raise ValueError("WanServe step execution requires one CFG rank")
        if state.sampling.num_outputs_per_prompt not in (None, 1):
            raise ValueError("WanServe step execution supports one output per request")
        if os.getenv("VLLM_BATCH_INVARIANT") == "1" and not getattr(self, "_wanserve_invariant", False):
            from vllm.model_executor.layers.batch_invariant import enable_batch_invariant_mode

            enable_batch_invariant_mode()
            self._wanserve_invariant = True
        request = OmniDiffusionRequest(
            prompts=state.prompts, sampling_params=state.sampling, request_ids=[state.req_id]
        )
        inputs, state.scheduler = self.forward(request, _stepwise_prepare=True)
        state.latents = inputs["latents"]
        state.timesteps = inputs["timesteps"]
        state.prompt_embeds = inputs["prompt_embeds"]
        state.negative_prompt_embeds = inputs["negative_prompt_embeds"]
        state.sampling.image_latent = inputs["latent_condition"]
        state.sampling.true_cfg_scale = inputs["guidance_low"]
        state.do_true_cfg = inputs["guidance_low"] > 1 and state.negative_prompt_embeds is not None
        state.extra["first_frame_mask"] = inputs["first_frame_mask"]
        audit(state.req_id, "encode", latent=state.latents, timesteps=state.timesteps)
        return state

    def denoise_step(self, batch):
        if batch.num_reqs != 1:
            raise ValueError("WanServe advances one request per tick")
        request_id = batch.req_ids[0]
        t = batch.timesteps[0]
        condition = batch.image_latents

        def predict_cfg(do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize):
            return self.wanserve_predict_cfg(
                do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize, request_id, t
            )

        return self._predict_wan_step(
            t=t,
            latents=batch.latents,
            prompt_embeds=batch.prompt_embeds,
            negative_prompt_embeds=batch.negative_prompt_embeds,
            guidance_low=batch.true_cfg_scale,
            guidance_high=batch.true_cfg_scale,
            boundary_timestep=None,
            dtype=self.transformer.dtype,
            attention_kwargs={},
            latent_condition=condition,
            first_frame_mask=first_frame_mask(batch.latents) if condition is not None else None,
            cfg_predictor=predict_cfg,
        )[0]

    def wanserve_predict_cfg(
        self, do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize,
        request_id=None, timestep=None,
    ):
        if not do_true_cfg:
            return self.predict_noise(**positive_kwargs)
        packed, size, reason = pack_branches(positive_kwargs, negative_kwargs)
        if reason:
            raise ValueError(f"Cannot batch the two CFG branches: {reason}")
        prediction = self.predict_noise(**packed)
        cond, uncond = prediction.split(size, dim=0)
        guided = self.combine_cfg_noise(cond, uncond, true_cfg_scale, cfg_normalize)
        if request_id and os.getenv("WANSERVE_AUDIT") and request_id != "dummy_req_id":
            audit(request_id, f"prediction-{int(timestep.item())}", cond=cond, uncond=uncond, guided=guided)
        return guided

    def step_scheduler(self, state, noise_pred):
        timestep = state.current_timestep
        state.latents = self.scheduler_step_maybe_with_cfg(
            noise_pred, timestep, state.latents, state.do_true_cfg, per_request_scheduler=state.scheduler
        )
        state.step_index += 1
        if os.getenv("WANSERVE_AUDIT") and state.req_id != "dummy_req_id":
            audit(state.req_id, f"step-{state.step_index:02d}", latent=state.latents, timestep=timestep)

    def post_decode(self, state):
        current_omni_platform.empty_cache()
        output = self._decode_wan_latents(
            state.latents, state.sampling.image_latent, state.extra["first_frame_mask"], "np"
        )
        return DiffusionOutput(output=output)
