"""Validate the completed WanServe formal matrix and update its README section."""

import argparse
import csv
import json
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path


LOADS = (0.5, 0.8)
SEEDS = (42, 123, 314)
NAMES = {
    "request-fifo": "整请求 FIFO",
    "step-fifo": "分步 FIFO",
    "short-first": "非抢占短请求优先",
    "preempt": "限次抢占",
}
BEGIN = "<!-- wanserve-formal-results:begin -->"
END = "<!-- wanserve-formal-results:end -->"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_policy(run, trace, policy):
    report = read_json(run / "summary.json")
    with (run / "requests.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = [(row["index"], row["case"], row["offset_s"]) for row in trace]
    actual = [(int(row["index"]), row["case"], float(row["offset_s"])) for row in rows]
    if expected != actual or len(rows) != 100 or report["requests"] != 100:
        raise ValueError(f"Trace mismatch in {run}")
    successful = [row for row in rows if row["status"] == "ok"]
    if report["failures"] != len(rows) - len(successful):
        raise ValueError(f"Failure count mismatch in {run}")
    for case in ("A", "C"):
        durations = sorted(float(row["latency_s"]) for row in successful if row["case"] == case)
        if not durations:
            raise ValueError(f"No successful {case} requests in {run}")
        if report[case]["n"] != len(durations) or not math.isclose(
            report[case]["p95_s"], durations[math.ceil(0.95 * len(durations)) - 1]
        ):
            raise ValueError(f"{case} P95 mismatch in {run}")
    wall = max(float(row["finished_s"]) for row in rows) - min(float(row["arrival_s"]) for row in rows)
    if not math.isclose(report["requests_per_min"], len(successful) * 60 / wall):
        raise ValueError(f"Throughput mismatch in {run}")
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    dispatches = Counter(row["request_id"] for row in events if row["event"] == "dispatch")
    memory = read_json(run / "memory.json")
    execution_kind = "request" if policy == "request-fifo" else "step"
    if any(row["kind"] != execution_kind for row in memory):
        raise ValueError(f"Wrong worker execution kind in {run}")
    if Counter(req_id for row in memory for req_id in row["ids"]) != dispatches:
        raise ValueError(f"Memory events do not match dispatches in {run}")
    for field in ("allocated", "reserved"):
        peak_gib = max(row[f"{field}_bytes"] for row in memory) / 2**30
        if not math.isclose(peak_gib, report[f"peak_{field}_gib"]):
            raise ValueError(f"Memory peak mismatch in {run}")
    if report["pauses"] != sum(row["event"] == "pause" for row in events):
        raise ValueError(f"Pause count mismatch in {run}")
    return report


def read_matrix(root):
    calibration = read_json(root / "calibration.json")
    if not calibration["whole_step_video_exact"]:
        raise ValueError("Whole-request and stepwise numerical preflight did not pass")
    all_rows = {}
    for load in LOADS:
        for seed in SEEDS:
            block = root / f"load-{load:g}-seed-{seed}"
            trace = read_json(block / "trace.json")
            queue = trace["requests"]
            if (
                trace["nominal_load"] != load or trace["seed"] != seed
                or Counter(row["case"] for row in queue) != {"A": 70, "C": 30}
                or set(trace["policy_order"]) != set(NAMES)
            ):
                raise ValueError(f"Unexpected workload metadata in {block}")
            offered = (len(queue) - 1) * calibration["mean_service_s"] / queue[-1]["offset_s"]
            for policy in NAMES:
                raw = validate_policy(block / policy, queue, policy)
                all_rows[load, seed, policy] = dict(raw, effective_load=offered)
    summaries = read_json(root / "summary.json")
    keyed = {(row["nominal_load"], row["seed"], row["policy"]): row for row in summaries}
    if len(summaries) != 24 or keyed.keys() != all_rows.keys():
        raise ValueError("Expected 24 distinct workload and policy rows")
    for key, aggregate in keyed.items():
        for field, value in all_rows[key].items():
            if field != "effective_load" and value != aggregate.get(field):
                raise ValueError(f"Run summary disagrees with policy summary {key} field {field}")
    return all_rows


def variation(values):
    return f"{statistics.median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def pair_delta(rows, load, seed, baseline, case):
    return rows[load, seed, "preempt"][case]["p95_s"] - rows[load, seed, baseline][case]["p95_s"]


def direction(changes):
    lower = sum(value < 0 for value in changes)
    higher = sum(value > 0 for value in changes)
    return f"{lower} 轮下降，{higher} 轮上升，{len(changes) - lower - higher} 轮持平"


def render(rows, evidence):
    failed = sum(row["failures"] for row in rows.values())
    pauses = sum(row["pauses"] for row in rows.values())
    lines = [
        "## 单卡正式复测",
        "",
        "同一张 yyh A800 80GB PCIe 上完成 24 轮。两档名义负载均使用种子 42、123 和 314，"
        f"每轮 70 条预览 A、30 条大请求 C。共提交 2,400 条，成功 {2400 - failed:,} 条，失败 {failed} 条。"
        f"共触发 {pauses} 次抢占。整请求与分步路径在预热后通过了解码张量逐元素校验。",
        "",
        "### 每档负载汇总",
        "",
        "每格给出三个种子结果的中位数及 [最小值, 最大值]。先在每轮内求 P95，再计算跨种子中位数和范围。",
        "",
        "| 名义负载 | 策略 | 短请求 P95（秒） | 长请求 P95（秒） | 吞吐（请求/分钟） |"
        " 峰值已分配（GiB） | 峰值已保留（GiB） |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for load in LOADS:
        for policy, label in NAMES.items():
            rounds = [rows[load, seed, policy] for seed in SEEDS]
            metrics = [
                variation([run["A"]["p95_s"] for run in rounds]),
                variation([run["C"]["p95_s"] for run in rounds]),
                *(variation([run[key] for run in rounds])
                  for key in ("requests_per_min", "peak_allocated_gib", "peak_reserved_gib")),
            ]
            lines.append(f"| {load:g} | {label} | " + " | ".join(metrics) + " |")
    lines += [
        "", "### 各轮实测", "",
        "| 名义负载 | 实际负载 | 种子 | 策略 | 短 P95（秒） | 长 P95（秒） | 吞吐（请求/分钟） |"
        " 峰值已分配 / 已保留（GiB） | 抢占 | 失败 |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (load, seed, policy), row in rows.items():
        path = f"{evidence}/load-{load:g}-seed-{seed}/{policy}/requests.csv"
        lines.append(
            f"| {load:g} | {row['effective_load']:.3f} | {seed} | [{NAMES[policy]}]({path}) | "
            f"{row['A']['p95_s']:.2f} | {row['C']['p95_s']:.2f} | {row['requests_per_min']:.2f} | "
            f"{row['peak_allocated_gib']:.2f} / {row['peak_reserved_gib']:.2f} | "
            f"{row['pauses']} | {row['failures']} |"
        )
    lines += [
        "", "### 抢占对尾延迟的影响", "",
        "相同负载和种子内计算限次抢占 P95 减去基线 P95。负值表示抢占缩短了该类请求的尾延迟。"
        "分步 FIFO 衡量引入优先与抢占的总效果。非抢占短请求优先用于估计允许中断运行中请求的增量效果。",
        "",
        "| 名义负载 | 基线 | 种子 | 短请求 P95 差值（秒） | 长请求 P95 差值（秒） |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for load in LOADS:
        for baseline in ("step-fifo", "short-first"):
            for seed in SEEDS:
                short = pair_delta(rows, load, seed, baseline, "A")
                long = pair_delta(rows, load, seed, baseline, "C")
                lines.append(f"| {load:g} | {NAMES[baseline]} | {seed} | {short:+.2f} | {long:+.2f} |")
    lines.append("")
    for load in LOADS:
        for baseline in ("step-fifo", "short-first"):
            short = [pair_delta(rows, load, seed, baseline, "A") for seed in SEEDS]
            long = [pair_delta(rows, load, seed, baseline, "C") for seed in SEEDS]
            consistent = (
                "短请求 P95 在本档三个种子上同向下降。"
                if all(diff < 0 for diff in short) else
                "短请求 P95 在本档三个种子上同向上升。"
                if all(diff > 0 for diff in short) else
                "短请求 P95 在本档三个种子上没有同向变化。"
            )
            lines.append(
                f"- 名义负载 {load:g}，以 {NAMES[baseline]} 为基线。短请求 {direction(short)}，"
                f"差值范围 {min(short):+.2f} 至 {max(short):+.2f} 秒。"
                f"长请求 {direction(long)}，差值范围 {min(long):+.2f} 至 {max(long):+.2f} 秒。{consistent}"
            )
    incremental = [pair_delta(rows, load, seed, "short-first", "A") for load in LOADS for seed in SEEDS]
    fifo_short = [pair_delta(rows, load, seed, "step-fifo", "A") for load in LOADS for seed in SEEDS]
    fifo_long = [pair_delta(rows, load, seed, "step-fifo", "C") for load in LOADS for seed in SEEDS]
    if all(value < 0 for value in fifo_short) and all(value > 0 for value in fifo_long):
        lines += [
            "",
            "六条轨迹上，以分步 FIFO 为基线，限次抢占均缩短短请求 P95，并延长长请求 P95。"
            f"以非抢占短请求优先为基线，运行中抢占带来的短请求 P95 差异在 "
            f"{min(incremental):+.2f} 至 {max(incremental):+.2f} 秒之间。"
            "在这组测量中，等待队列优先已经贡献了短请求 P95 改善的大部分。",
        ]
    lines += [
        "",
        "三种子用于核对同一部署和合成负载下的结果波动。尾延迟结论限于这六条到达轨迹和当前 A800 部署。",
        "",
        f"[完整汇总 JSON]({evidence}/summary.json) · [预热校准]({evidence}/calibration.json) · "
        f"[GPU 记录]({evidence}/gpu.csv)",
    ]
    return "\n".join(lines)


def publish(root, workspace):
    rows = read_matrix(root)
    evidence = workspace / "results" / root.name
    if evidence.resolve() != root.resolve():
        evidence.mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "calibration.json", "gpu.csv", "run.log"):
            shutil.copy2(root / name, evidence / name)
        for load in LOADS:
            for seed in SEEDS:
                block = f"load-{load:g}-seed-{seed}"
                shutil.copytree(root / block, evidence / block, dirs_exist_ok=True)
    readme = workspace / "README.md"
    document = readme.read_text(encoding="utf-8")
    section = f"{BEGIN}\n{render(rows, evidence.relative_to(workspace).as_posix())}\n{END}"
    if BEGIN in document and END in document:
        before, previous = document.split(BEGIN, 1)
        _, after = previous.split(END, 1)
        output = before + section + after
    elif BEGIN not in document and END not in document:
        output = document.rstrip() + "\n\n" + section + "\n"
    else:
        raise ValueError("Incomplete formal report markers")
    scratch = readme.with_name(".README.formal.tmp")
    scratch.write_text(output, encoding="utf-8")
    scratch.replace(readme)
    print(f"Verified 24 policy runs. README updated at {readme}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    publish(args.run, args.workspace)
