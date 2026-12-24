"""Replay identical open-loop Wan requests against four single-GPU policies."""

import argparse
import asyncio
import csv
import json
import math
import multiprocessing
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

from bench import FRAMES, SHAPES, STEPS, make_request, receive
from wanserve_scheduler import WanRequestFIFO, WanStepScheduler


POLICIES = ("request-fifo", "step-fifo", "short-first", "preempt")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def switch_policy(engine, policy, path):
    with engine._cv:
        if engine.scheduler.has_requests() or engine._out_queue:
            raise RuntimeError("Wait until the prior workload has drained")
        if policy == "request-fifo":
            scheduler = WanRequestFIFO(path)
            engine.execute_fn = engine.executor.execute_request
        else:
            scheduler = WanStepScheduler(path)
            scheduler.prioritize_short = policy in ("short-first", "preempt")
            scheduler.allow_preemption = policy == "preempt"
            engine.execute_fn = engine.executor.execute_step
        scheduler.initialize(engine.od_config)
        engine.scheduler = scheduler


def prepared(engine, reference, case, req_id):
    request = make_request(reference, case, req_id)
    return engine.pre_process_func(request) if engine.pre_process_func else request


def submit(engine, request):
    with engine._cv:
        req_id = engine.add_request(request)
        return engine._out_queue[req_id]


async def warm_and_calibrate(engine, reference, root):
    reference_outputs = {}
    service = {"A": [], "C": []}
    shapes = {"A": (1, 3, FRAMES, SHAPES["A"][1], SHAPES["A"][0]),
              "C": (1, 3, FRAMES, SHAPES["C"][1], SHAPES["C"][0])}
    for policy in ("request-fifo", "step-fifo"):
        switch_policy(engine, policy, root / "calibration-events.jsonl")
        for case in "AC":
            count = 4 if policy == "request-fifo" else 2
            for repeat in range(count):
                req = prepared(engine, reference, case, f"cal-{policy}-{case}-{repeat}")
                before = time.monotonic()
                video, returned = await receive(submit(engine, req))
                if tuple(video.shape) != shapes[case] or not torch.isfinite(video).all():
                    raise AssertionError(f"Bad output for {policy} {case}")
                if policy == "request-fifo":
                    if repeat:
                        service[case].append(returned - before)
                    reference_outputs[case] = video
                elif not torch.equal(reference_outputs[case], video):
                    error = (reference_outputs[case].float() - video.float()).abs().max().item()
                    raise AssertionError(f"Whole/step output mismatch for {case}: max abs {error}")
    return service


def workload(count, seed, load, mean_service):
    rng = random.Random(seed)
    short_count = round(count * 0.7)
    cases = ["A"] * short_count + ["C"] * (count - short_count)
    rng.shuffle(cases)
    elapsed = 0.0
    trace = []
    for index, case in enumerate(cases):
        if index:
            elapsed += rng.expovariate(load / mean_service)
        trace.append({"index": index, "case": case, "offset_s": elapsed})
    return trace


async def collect(future, case, row, timeline_start):
    try:
        video, finished = await receive(future)
        width, height = SHAPES[case]
        if tuple(video.shape) != (1, 3, FRAMES, height, width):
            raise ValueError(f"Invalid output shape {tuple(video.shape)}")
        row.update(finished_s=finished, status="ok")
    except Exception as error:
        row.update(finished_s=time.monotonic(), status="failed", error=str(error))
    row["send_lag_s"] = row["submitted_s"] - timeline_start - row["offset_s"]
    return row


def times(rows):
    latencies = sorted(row["latency_s"] for row in rows if row["status"] == "ok")
    if not latencies:
        return {"n": 0, "p50_s": None, "p95_s": None}
    return {
        "n": len(latencies), "p50_s": statistics.median(latencies),
        "p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1],
    }


async def replay(engine, reference, root, policy, trace):
    root.mkdir()
    events_path = root / "events.jsonl"
    switch_policy(engine, policy, events_path)
    prefix = f"{root.parent.name}-{policy}"
    requests = [prepared(engine, reference, row["case"], f"{prefix}-{row['index']:04d}") for row in trace]
    tasks = []
    start = time.monotonic()
    for source, request in zip(trace, requests):
        await asyncio.sleep(max(0, start + source["offset_s"] - time.monotonic()))
        submitted_s = time.monotonic()
        row = dict(source, id=request.request_ids[0], submitted_s=submitted_s)
        tasks.append(asyncio.create_task(collect(submit(engine, request), source["case"], row, start)))
    rows = await asyncio.gather(*tasks)
    events = read_rows(events_path)
    arrivals = {row["request_id"]: row["time_s"] for row in events if row["event"] == "arrival"}
    first_dispatch = {}
    dispatch_counts = Counter()
    for event in events:
        if event["event"] == "dispatch":
            req_id = event["request_id"]
            first_dispatch.setdefault(req_id, event["time_s"])
            dispatch_counts[req_id] += 1
    for row in rows:
        row["arrival_s"] = arrivals[row["id"]]
        row["latency_s"] = row["finished_s"] - row["arrival_s"]
        row["queue_s"] = first_dispatch[row["id"]] - row["arrival_s"]
        if row["status"] == "ok":
            assert dispatch_counts[row["id"]] == (1 if policy == "request-fifo" else STEPS)
    success = sum(row["status"] == "ok" for row in rows)
    wall = max(row["finished_s"] for row in rows) - min(arrivals.values())
    memory = [row for row in read_rows(root.parent.parent / "memory.jsonl")
              if any(req_id.startswith(prefix + "-") for req_id in row["ids"])]
    if sum(dispatch_counts.values()) != len(memory):
        raise AssertionError(f"Incomplete memory probe for {prefix}")
    overtakes = Counter(req_id for event in events if event["event"] == "promote" for req_id in event["overtaken"])
    assert all(count == 1 for count in overtakes.values())
    pauses = [event for event in events if event["event"] == "pause"]
    assert (policy == "preempt" or not pauses)
    assert len(pauses) == sum(event["event"] == "resume" for event in events)
    if policy.endswith("fifo"):
        assert list(first_dispatch) == list(arrivals)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "requests.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "memory.json", memory)
    result = {
        "policy": policy, "requests": len(rows), "failures": len(rows) - success,
        "A": times([row for row in rows if row["case"] == "A"]),
        "C": times([row for row in rows if row["case"] == "C"]),
        "wall_s": wall, "requests_per_min": success * 60 / wall,
        "peak_allocated_gib": max(row["allocated_bytes"] for row in memory) / 2**30,
        "peak_reserved_gib": max(row["reserved_bytes"] for row in memory) / 2**30,
        "max_send_lag_s": max(row["send_lag_s"] for row in rows),
        "pauses": len(pauses),
        "queue_overtakes": sum(event["event"] == "promote" and not any(
            pause["preview"] == event["request_id"] for pause in pauses) for event in events),
    }
    write_json(root / "summary.json", result)
    print(json.dumps(result), flush=True)
    return result


async def run(engine, reference, args):
    await engine._check_and_start_background_loop()
    service = await warm_and_calibrate(engine, reference, args.out)
    mean_service = 0.7 * statistics.mean(service["A"]) + 0.3 * statistics.mean(service["C"])
    write_json(args.out / "calibration.json", {
        "samples_s": service, "mean_service_s": mean_service, "whole_step_video_exact": True,
    })
    summary = []
    for load_index, load in enumerate(args.loads):
        for index, seed in enumerate(args.seeds):
            block = args.out / f"load-{load:g}-seed-{seed}"
            block.mkdir()
            trace = workload(args.count, seed, load, mean_service)
            offset = (load_index * len(args.seeds) + index + args.rotation) % len(POLICIES)
            policies = POLICIES[offset:] + POLICIES[:offset]
            write_json(block / "trace.json", {
                "nominal_load": load, "seed": seed, "policy_order": policies, "requests": trace,
            })
            for policy in policies:
                result = await replay(engine, reference, block / policy, policy, trace)
                summary.append({"nominal_load": load, "seed": seed, **result})
                write_json(args.out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--loads", nargs="+", type=float, default=[0.8])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--rotation", type=int, default=0)
    args = parser.parse_args()
    if args.count < 4 or any(load <= 0 for load in args.loads):
        parser.error("Use at least four requests and positive offered loads")
    cfg = OmniDiffusionConfig(
        model=str(args.wan_root / "converted"), model_class_name="WanPipeline",
        dtype=torch.bfloat16, enable_cpu_offload=True, enforce_eager=True,
        flow_shift=5.0, step_execution=True, max_num_seqs=1,
    )
    cfg.enrich_config()
    engine = DiffusionEngine(cfg)
    try:
        asyncio.run(run(engine, args.wan_root / "compare-320x192-17f-8step", args))
        print(f"PASS {args.out}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
