"""Replay a fixed Wan request trace through the official synchronous videos API."""

import argparse
import asyncio
import csv
import io
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path

import aiohttp
from PIL import Image


SHAPES = {"A": (320, 192), "C": (1248, 704)}
SEEDS = {"A": 177, "C": 42}
STAGES = (
    ("before_queue_s", "submitted_s", "queued"),
    ("queue_s", "queued", "dispatch"),
    ("dispatch_to_model_s", "dispatch", "model_start"),
    ("model_s", "model_start", "model_end"),
    ("model_to_encode_s", "model_end", "encode_start"),
    ("mp4_encode_s", "encode_start", "encode_end"),
    ("encode_to_headers_s", "encode_end", "headers_s"),
    ("receive_body_s", "headers_s", "finished_s"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_inputs(reference):
    case = read_json(reference / "case.json")
    with Image.open(reference / "input.png") as source:
        rgb = source.convert("RGB")
    image = io.BytesIO()
    rgb.save(image, format="PNG")
    prompts = {"A": "A slow camera pan reveals the bridge and the river beneath it.", "C": case["prompt"]}
    inputs = {}
    for kind, (width, height) in SHAPES.items():
        inputs[kind] = {
            "model": "wan-bench", "prompt": prompts[kind], "negative_prompt": case["negative_prompt"],
            "width": width, "height": height, "num_frames": 17, "fps": 24, "num_inference_steps": 8,
            "guidance_scale": 5, "flow_shift": 5, "seed": SEEDS[kind],
            "extra_params": json.dumps({"sample_solver": "unipc"}),
        }
    return inputs, image.getvalue()


async def invoke(session, item, inputs, image, start, output=None):
    case = item["case"]
    form = aiohttp.FormData()
    for key, value in inputs[case].items():
        form.add_field(key, str(value))
    form.add_field("input_reference", image, filename="input.png", content_type="image/png")
    target = start + item["offset_s"]
    await asyncio.sleep(max(0, target - time.monotonic()))
    submitted = time.monotonic()
    row = dict(item, submitted_s=submitted, send_lag_s=submitted - target)
    try:
        async with session.post("/v1/videos/sync", data=form) as response:
            headers = time.monotonic()
            body = await response.read()
            done = time.monotonic()
            if response.status != 200 or response.content_type != "video/mp4" or body[4:8] != b"ftyp":
                raise RuntimeError(f"HTTP {response.status}: {body[:512]!r}")
            row.update(
                id=response.headers["X-Request-Id"], headers_s=headers, finished_s=done,
                status="ok", bytes=len(body), latency_s=done - submitted,
                server_inference_header_s=float(response.headers["X-Inference-Time-S"]),
            )
        if output:
            output.write_bytes(body)
    except Exception as error:
        row.update(status="failed", finished_s=time.monotonic(), error=str(error))
    return row


def events_by_request(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        records.setdefault(row["id"], {}).setdefault(row["event"], []).append(row)
    return records


def join_timing(rows, path):
    events = events_by_request(path)
    for row in rows:
        if row["status"] != "ok":
            continue
        trace = events.get(row["id"], {})
        for name in ("queued", "dispatch", "model_start", "model_end", "encode_start", "encode_end"):
            samples = trace.get(name, [])
            if len(samples) != 1:
                raise ValueError(f"{row['id']} expected one {name}, found {len(samples)}")
            row[name] = samples[0]["time_s"]
        if trace["model_end"][0]["cfg_hits"] != 8:
            raise ValueError(f"Wrong CFG path on {row['id']}")
        for label, first, last in STAGES:
            row[label] = row[last] - row[first]
            if row[label] < 0:
                raise ValueError(f"Out of sequence timing: {label} {row['id']}")
        row["engine_to_mp4_s"] = row["encode_end"] - row["queued"]
        if not math.isclose(sum(row[name] for name, *_ in STAGES), row["latency_s"], abs_tol=1e-6):
            raise ValueError(f"Timing breakdown does not sum to e2e: {row['id']}")


def check_video(case, path):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(path),
    ]
    stream, = json.loads(subprocess.check_output(command))["streams"]
    if (stream["width"], stream["height"]) != SHAPES[case] or int(stream["nb_read_frames"]) != 17:
        raise ValueError(f"Unexpected output video: {stream}")


def verify_dispatch(rows, events_path, policy):
    successful = {row["id"]: row for row in rows if row["status"] == "ok"}
    events = events_by_request(events_path)
    waiting = []
    bypassed = Counter()
    timeline = sorted(
        (row["time_s"], row)
        for req_id in successful
        for name in ("queued", "promote", "dispatch")
        for row in events[req_id].get(name, [])
    )
    promotions = 0
    last_model_end = 0
    for _, event in timeline:
        request_id = event["id"]
        if event["event"] == "queued":
            waiting.append(request_id)
        elif event["event"] == "promote":
            index = waiting.index(request_id)
            earlier = waiting[:index]
            if (
                policy != "short-first" or not earlier or earlier != event["overtaken"]
                or successful[request_id]["case"] != "A"
                or any(successful[item]["case"] != "C" or bypassed[item] for item in earlier)
            ):
                raise ValueError(f"Invalid preview promotion: {event}")
            waiting.insert(0, waiting.pop(index))
            bypassed.update(earlier)
            promotions += 1
        else:
            if not waiting or waiting.pop(0) != request_id:
                raise ValueError(f"Unexpected dispatch: {event}")
            if successful[request_id]["model_start"] < last_model_end:
                raise ValueError("Overlapping model execution")
            last_model_end = successful[request_id]["model_end"]
    if waiting:
        raise ValueError("Undispatched requests remain")
    if policy == "short-first" and not promotions:
        raise ValueError("No promotion observed in the priority run")
    return {"promotions": promotions, "overtaken_large_requests": len(bypassed)}


async def replay(root, reference, port, smoke_only, policy):
    inputs, image = prepare_inputs(reference)
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{port}", connector=connector, timeout=timeout,
    ) as session:
        for index, case in enumerate(("A", "C", "A", "C") if not smoke_only else ("A", "C")):
            path = root / f"warm-{case}.mp4"
            row = await invoke(
                session, {"case": case, "offset_s": 0, "index": index}, inputs, image, time.monotonic(), path
            )
            if row["status"] != "ok":
                raise RuntimeError(f"Warm-up failed: {row}")
            join_timing([row], root / "server-events.jsonl")
            check_video(case, path)
            print(f"WARM {case} ok {row['latency_s']:.3f}s", flush=True)
        if smoke_only:
            return
        trace = read_json(root / "trace.json")
        assert trace["nominal_load"] == 0.8 and trace["seed"] == 42 and len(trace["requests"]) == 100
        start = time.monotonic()
        rows = await asyncio.gather(*(invoke(session, item, inputs, image, start) for item in trace["requests"]))
        join_timing(rows, root / "server-events.jsonl")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (root / "api-requests.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        failures = sum(row["status"] != "ok" for row in rows)
        if failures:
            raise RuntimeError(f"{failures} failed requests; see api-requests.csv")
        evidence = verify_dispatch(rows, root / "server-events.jsonl", policy)
        (root / "policy.json").write_text(json.dumps(dict(policy=policy, **evidence), indent=2) + "\n")
        print(f"PASS 100 sync API requests, {policy} and timing validated {evidence}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--policy", choices=("request-fifo", "short-first"), default="request-fifo")
    args = parser.parse_args()
    asyncio.run(replay(args.root, args.reference, args.port, args.smoke_only, args.policy))
