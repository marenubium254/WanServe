"""Timing and deterministic inputs for the isolated sync API benchmark."""

import json
import os
import time

import torch


def emit(event, request_id, **fields):
    if not request_id.startswith("video_sync-"):
        return
    row = {"event": event, "id": request_id, "time_s": time.monotonic(), **fields}
    with open(os.environ["WANSERVE_API_EVENTS"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def prioritize_waiting_preview(scheduler):
    """Apply the same one-overtake rule as WanStepScheduler at request boundaries."""
    if os.environ.get("WANSERVE_API_POLICY") != "short-first" or scheduler._running:
        return
    if scheduler.max_num_running_reqs != 1:
        raise ValueError("API priority benchmark requires a single running request")
    bypassed = scheduler.__dict__.setdefault("_wanserve_api_bypassed", set())
    earlier = []
    for req_id in scheduler._waiting:
        params = scheduler._request_states[req_id].req.sampling_params
        shape = (params.width, params.height)
        if shape == (320, 192):
            if earlier:
                scheduler._waiting.remove(req_id)
                scheduler._waiting.appendleft(req_id)
                bypassed.update(earlier)
                emit("promote", req_id, overtaken=earlier)
            return
        if shape != (1248, 704) or req_id in bypassed:
            return
        earlier.append(req_id)


def forget_bypass(scheduler, req_id):
    bypassed = getattr(scheduler, "_wanserve_api_bypassed", None)
    if bypassed is not None:
        bypassed.discard(req_id)


def measure_forward(pipeline, request):
    if not getattr(pipeline, "_wanserve_invariant", False):
        from vllm.model_executor.layers.batch_invariant import enable_batch_invariant_mode

        enable_batch_invariant_mode()
        pipeline._wanserve_invariant = True
    request_id = request.request_ids[0]
    if not request_id.startswith("video_sync-"):
        return pipeline.forward(request)
    params = request.sampling_params
    expected_seeds = {(320, 192): 177, (1248, 704): 42}
    width, height = params.width, params.height
    if (
        expected_seeds.get((width, height)) != params.seed or params.num_frames != 17
        or params.num_inference_steps != 8 or params.guidance_scale != 5.0
        or (params.extra_args or {}).get("sample_solver") != "unipc"
        or str(pipeline.transformer.dtype) != "torch.bfloat16"
    ):
        raise ValueError("Sync API sampling parameters differ from the FIFO baseline")
    # Match bench.make_request, which creates the initial noise on the CPU.
    generator = torch.Generator(device="cpu").manual_seed(params.seed)
    params.latents = torch.randn(1, 48, 5, height // 16, width // 16, generator=generator, dtype=torch.float32)
    original = pipeline.wanserve_predict_cfg
    hits = 0

    def predict(do_true_cfg, *args, **kwargs):
        nonlocal hits
        hits += int(do_true_cfg)
        return original(do_true_cfg, *args, **kwargs)

    pipeline.wanserve_predict_cfg = predict
    emit("model_start", request_id)
    try:
        output = pipeline.forward(request)
        torch.cuda.synchronize()
        if hits != 8:
            raise RuntimeError(f"Expected 8 batched CFG calls, got {hits}")
        return output
    finally:
        emit("model_end", request_id, cfg_hits=hits)
        del pipeline.wanserve_predict_cfg
