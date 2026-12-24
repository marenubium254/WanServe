"""Run WanServe correctness or timed arrival tests through DiffusionEngine."""

import argparse
import asyncio
import hashlib
import json
import multiprocessing
import subprocess
import time
from pathlib import Path

import torch
from PIL import Image
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from wanserve_scheduler import WanStepScheduler


SHAPES = {"A": (320, 192), "C": (1248, 704)}
STEPS = 8
FRAMES = 17
SEEDS = {"A": 177, "C": 42}


def make_request(reference, case, request_id):
    fixed = json.loads((reference / "case.json").read_text(encoding="utf-8"))
    width, height = SHAPES[case]
    seed = SEEDS[case]
    noise = torch.randn(1, 48, 5, height // 16, width // 16, generator=torch.Generator().manual_seed(seed))
    with Image.open(reference / "input.png") as source:
        image = source.convert("RGB")
    prompt = fixed["prompt"] if case == "C" else "A slow camera pan reveals the bridge and the river beneath it."
    params = OmniDiffusionSamplingParams(
        width=width, height=height, num_frames=FRAMES, num_inference_steps=STEPS,
        num_outputs_per_prompt=1, frame_rate=24.0, guidance_scale=5.0, latents=noise, seed=seed,
        extra_args={"sample_solver": "unipc", "flow_shift": 5.0,
                    "wanserve_class": "large" if case == "C" else "preview"},
    )
    return OmniDiffusionRequest(
        prompts=[{"prompt": prompt, "negative_prompt": fixed["negative_prompt"],
                  "multi_modal_data": {"image": image}}],
        request_ids=[request_id], sampling_params=params,
    )


def submit(engine, request):
    if engine.pre_process_func is not None:
        request = engine.pre_process_func(request)
    with engine._cv:
        req_id = engine.add_request(request)
        return engine._out_queue[req_id]


async def receive(future):
    result = await future
    returned_s = time.monotonic()
    if result.error or result.aborted or not isinstance(result.output, torch.Tensor):
        raise RuntimeError(f"Invalid worker output: {result.error or result.abort_message}")
    return result.output.cpu(), returned_s


def compare_tensors(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError(f"Tensor metadata differs: {expected.shape}/{actual.shape}")
    if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
        raise AssertionError("Non-finite tensor")
    delta = expected.double() - actual.double()
    return {
        "exact": torch.equal(expected, actual),
        "max_abs": delta.abs().max().item(),
        "relative_l2": (delta.norm() / expected.double().norm().clamp_min(1e-12)).item(),
    }


def audit_tensors(root, first, second):
    left = {path.name for path in (root / first).glob("*.pt")}
    right = {path.name for path in (root / second).glob("*.pt")}
    steps = {f"step-{step:02d}.pt" for step in range(1, STEPS + 1)}
    if left != right or not steps <= left or len(left) != 1 + 2 * STEPS:
        raise AssertionError(f"Missing audit tensors: {left}, {right}")
    comparisons = {}
    for name in sorted(left):
        ref = torch.load(root / first / name, weights_only=True)
        actual = torch.load(root / second / name, weights_only=True)
        comparisons[name] = {key: compare_tensors(ref[key], actual[key]) for key in ref}
    return comparisons


def verify_schedule(rows, prefix, after=None):
    events = [event for event in rows if event.get("request_id", "").startswith(prefix + "-")]
    dispatches = [event for event in events if event["event"] == "dispatch"]
    for case in "CA":
        route = [row for row in dispatches if row["request_id"] == f"{prefix}-{case}"]
        assert [row["step"] for row in route] == list(range(1, STEPS + 1)), route
        assert [row["new"] for row in route] == [True] + [False] * (STEPS - 1), route
    order = [row["request_id"].split("-")[-1] for row in dispatches]
    pauses = [event for event in events if event["event"] == "pause"]
    resumes = [event for event in events if event["event"] == "resume"]
    if after is None:
        assert not pauses and not resumes and order == ["C"] * STEPS + ["A"] * STEPS, events
    else:
        assert len(pauses) == len(resumes) == 1, events
        paused_after = pauses[0]["after_step"]
        assert 2 <= paused_after <= STEPS - 2, pauses
        if after == 2:
            assert paused_after == 2, pauses
        assert resumes[0]["after_step"] == paused_after, resumes
        assert order == ["C"] * paused_after + ["A"] * STEPS + ["C"] * (STEPS - paused_after), order
    return order


def export_video(tensor, case, target):
    width, height = SHAPES[case]
    assert tuple(tensor.shape) == (1, 3, FRAMES, height, width), tensor.shape
    assert torch.isfinite(tensor).all()
    frames = tensor[0].permute(1, 2, 3, 0).float().clamp(-1, 1)
    pixels = ((frames + 1) * 127.5).round().to(torch.uint8).contiguous().numpy()
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", "24", "-i", "pipe:0",
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(target),
    ], input=pixels.tobytes(), check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(target), "-f", "null", "-"], check=True)
    count = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(target),
    ], text=True).strip()
    assert int(count) == FRAMES, count


async def run(engine, scheduler, reference, root, timed):
    await engine._check_and_start_background_loop()
    make = lambda case, prefix: make_request(reference, case, f"{prefix}-{case}")
    events_path = scheduler.events_path
    if timed:
        for case in "AC":
            await receive(submit(engine, make(case, "warm")))
        results = {}
        for prefix, preempt in (("fifo", False), ("preempt", True)):
            scheduler.allow_preemption = preempt
            c_request, a_request = make("C", prefix), make("A", prefix)
            c_task = asyncio.create_task(receive(submit(engine, c_request)))
            await asyncio.sleep(4.0)
            a_task = asyncio.create_task(receive(submit(engine, a_request)))
            c, a = await asyncio.gather(c_task, a_task)
            rows = [json.loads(line) for line in events_path.read_text().splitlines()]
            order = verify_schedule(rows, prefix, after=True if preempt else None)
            submitted = {r["request_id"]: r["time_s"] for r in rows if r["event"] == "arrival"}
            results[prefix] = {
                "dispatch_order": order,
                "preview_latency_s": a[1] - submitted[f"{prefix}-A"],
                "large_latency_s": c[1] - submitted[f"{prefix}-C"],
                "a_after_c_s": submitted[f"{prefix}-A"] - submitted[f"{prefix}-C"],
            }
        return results

    expected = {}
    for case in "AC":
        await receive(submit(engine, make(case, "warm")))
        expected[case], _ = await receive(submit(engine, make(case, "reference")))
    # Admit both requests atomically. The policy picks C first and pauses after step 2.
    scheduler.allow_preemption = True
    with engine._cv:
        c_future = submit(engine, make("C", "interleaved"))
        a_future = submit(engine, make("A", "interleaved"))
    (c, _), (a, _) = await asyncio.gather(receive(c_future), receive(a_future))
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    order = verify_schedule(rows, "interleaved", after=2)
    comparisons = {
        case: {"video": compare_tensors(expected[case], actual),
               "tensors": audit_tensors(root / "tensors", f"reference-{case}", f"interleaved-{case}")}
        for case, actual in (("A", a), ("C", c))
    }
    for case, actual in (("A", a), ("C", c)):
        export_video(actual, case, root / f"interleaved-{case}.mp4")
    return {"dispatch_order": order, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    model = args.wan_root / "converted"
    cfg = OmniDiffusionConfig(
        model=str(model), model_class_name="WanPipeline", dtype=torch.bfloat16,
        enable_cpu_offload=True, enforce_eager=True, flow_shift=5.0, step_execution=True, max_num_seqs=1,
    )
    cfg.enrich_config()
    reference = args.wan_root / "compare-320x192-17f-8step"
    manifest = {
        "input_sha256": hashlib.sha256((reference / "input.png").read_bytes()).hexdigest(),
        "reference_case_sha256": hashlib.sha256((reference / "case.json").read_bytes()).hexdigest(),
        "frames": FRAMES, "steps": STEPS, "shapes_wh": SHAPES, "seeds": SEEDS,
        "model": str(model), "dtype": str(cfg.dtype), "cpu_offload": True, "cfg": 5.0, "solver": "unipc",
    }
    (args.out / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    scheduler = WanStepScheduler(args.out / "events.jsonl")
    engine = DiffusionEngine(cfg, scheduler=scheduler)
    try:
        result = asyncio.run(run(engine, scheduler, reference, args.out, args.timed))
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        if not args.timed:
            for case, report in result["comparisons"].items():
                records = [report["video"], *(r for step in report["tensors"].values() for r in step.values())]
                if any(not row["exact"] for row in records):
                    raise AssertionError(f"{case} tensor mismatch. Inspect summary.json")
        print(f"PASS {args.out}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
