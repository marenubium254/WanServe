"""Compare short-priority and FIFO on the original short/large request trace."""

import argparse
import json
import math
from pathlib import Path

from report import analyze, read_csv, signature, stats


BEGIN = "<!-- wanserve-sync-api-priority:begin -->"
END = "<!-- wanserve-sync-api-priority:end -->"


def verify_policy(root):
    """Check each dispatch against the policy using independent queue reconstruction."""
    rows = sorted(read_csv(root / "api-requests.csv"), key=lambda row: float(row["queued"]))
    scheduled = sorted(rows, key=lambda row: float(row["dispatch"]))
    waiting = []
    bypassed = set()
    next_arrival = 0
    swaps = 0
    preceding_end = 0
    for actual in scheduled:
        when = float(actual["dispatch"])
        while next_arrival < len(rows) and float(rows[next_arrival]["queued"]) <= when:
            waiting.append(rows[next_arrival])
            next_arrival += 1
        if not waiting:
            raise ValueError(f"Dispatch before admission: {actual['id']}")
        selected = 0
        for index, item in enumerate(waiting):
            if item["case"] == "A":
                selected = index
                break
            if item["id"] in bypassed:
                break
        if selected:
            bypassed.update(item["id"] for item in waiting[:selected])
            swaps += 1
        if waiting.pop(selected)["id"] != actual["id"] or float(actual["model_start"]) < preceding_end:
            raise ValueError(f"Wrong non-preemptive priority dispatch: {actual['id']}")
        preceding_end = float(actual["model_end"])
    metadata = json.loads((root / "policy.json").read_text())
    if metadata != {
        "policy": "short-first", "promotions": swaps, "overtaken_large_requests": len(bypassed),
    }:
        raise ValueError("Priority counts disagree with admission and dispatch timestamps")
    return metadata


def engine_run(block, policy, expected):
    rows = read_csv(block / policy / "requests.csv")
    report = json.loads((block / policy / "summary.json").read_text())
    if signature(rows) != expected or any(row["status"] != "ok" for row in rows):
        raise ValueError(f"Different engine trace or failed engine requests: {policy}")
    metrics = {"requests_per_min": report["requests_per_min"], "promotions": report["queue_overtakes"]}
    for case in "AC":
        subset = [row for row in rows if row["case"] == case]
        metrics[case] = {key: stats([float(row[key]) for row in subset]) for key in ("latency_s", "queue_s")}
        if not math.isclose(metrics[case]["latency_s"]["p95_s"], report[case]["p95_s"]):
            raise ValueError(f"Wrong baseline P95: {policy}/{case}")
    return metrics


def comparison(fifo, priority, engine_fifo, engine_priority):
    values = {}
    for case in "AC":
        values[case] = {}
        for metric in ("latency_s", "queue_s"):
            for stat in ("p50_s", "p95_s"):
                values[case][f"{metric}_{stat}"] = {
                    "api_fifo": fifo[case][metric][stat], "api_priority": priority[case][metric][stat],
                    "engine_fifo": engine_fifo[case][metric][stat], "engine_priority": engine_priority[case][metric][stat],
                }
    values["throughput"] = {
        "api_fifo": fifo["api_requests_per_min"], "api_priority": priority["api_requests_per_min"],
        "engine_fifo": engine_fifo["requests_per_min"], "engine_priority": engine_priority["requests_per_min"],
    }
    return values


def table_values(row):
    a, b = row["api_fifo"], row["api_priority"]
    c, d = row["engine_fifo"], row["engine_priority"]
    return f"{a:.2f} → {b:.2f} | {b-a:+.2f} | {c:.2f} → {d:.2f} | {d-c:+.2f}"


def render(fifo, priority, result, prefix, fifo_prefix, engine_prefix):
    raw = result["comparison"]["A"]["latency_s_p95_s"]
    engine_gain = raw["engine_fifo"] - raw["engine_priority"]
    api_gain = raw["api_fifo"] - raw["api_priority"]
    count = result["priority_evidence"]
    lines = [
        "## 同步 API 非抢占短请求优先",
        "",
        "在 yyh 的同一张 A800 上，使用相同 vLLM-Omni 同步视频 API 重放名义负载 0.8、种子 42 的原轨迹。"
        "两轮各 100 个请求，70 个 A、30 个 C，全部成功。两轮均以整请求执行，仅在空闲时改变队列选择。"
        f"短请求优先触发 {count['promotions']} 次等待队列提升，共有 {count['overtaken_large_requests']} 个长请求被超越，"
        "逐条验证了每个长请求最多被超越一次，执行中的请求持续到模型完成。",
        "",
        "| 指标 | 同步 API，FIFO → 优先 | API 差值 | 引擎级，分步 FIFO → 优先 | 引擎级差值 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case, label in (("A", "短"), ("C", "长")):
        for metric, desc in (
            ("latency_s_p95_s", "端到端 P95"), ("queue_s_p50_s", "排队 P50"), ("queue_s_p95_s", "排队 P95"),
        ):
            lines.append(f"| {label}请求{desc}（秒） | {table_values(result['comparison'][case][metric])} |")
    lines += [
        f"| 吞吐（请求/分钟） | {table_values(result['comparison']['throughput'])} |",
        "",
        "差值为优先策略减去同层 FIFO。API 延迟从客户端发送到完整读完 MP4，排队从引擎实际入队到派发。"
        "引擎级列使用同种子的两次分步执行，端到端范围截至收到 Worker 输出。",
        f"API FIFO 和优先轮的最大发包偏差分别为 {fifo['max_send_lag_s'] * 1000:.1f} 毫秒和 "
        f"{priority['max_send_lag_s'] * 1000:.1f} 毫秒。"
        + ("两轮的实际入队顺序均与原轨迹一致。"
           if fifo["http_admission_order_equals_trace"] and priority["http_admission_order_equals_trace"]
           else "至少一轮的实际入队顺序与原轨迹有差异，调度规则按实际入队顺序校验。"),
        "",
        f"短请求 P95 在引擎级减少 {engine_gain:.2f} 秒，在 API 层"
        f"{'减少' if api_gain >= 0 else '增加'} {abs(api_gain):.2f} 秒。"
        + (f"API 轮次观察到的降幅比引擎级大 {api_gain - engine_gain:.2f} 秒。"
           if api_gain > engine_gain > 0 else
           f"按绝对秒数计算，API 层保留了约 {100 * api_gain / engine_gain:.0f}% 的观测下降量。"
           if engine_gain > 0 and api_gain >= 0 else
           "在这条 API 轨迹上，引擎级的 P95 改善未复现。" if engine_gain > 0 else ""),
        "",
        "两轮 API 测量分开执行，主机负载和视频编码波动会影响端到端差值。长请求 MP4 编码 P95 分别为 "
        f"{fifo['C']['mp4_encode_s']['p95_s']:.2f} 秒和 {priority['C']['mp4_encode_s']['p95_s']:.2f} 秒。"
        "同步端点在 API 进程内编码，编码波动也可能影响其他请求入队时间。"
        "跨层降幅的差异仅描述这条轨迹的观测数据，其中混有运行间的编码和排队波动。",
        "",
        "复现时保留与 FIFO 相同的 GPU、`WAN_ROOT` 和 `WAN_GPU`，为优先轮指定新的输出目录。",
        "",
        "```bash",
        "WANSERVE_API_POLICY=short-first bash api_bench/run.sh runs/api-sync-short-first-repro",
        "```",
        "",
        f"[API FIFO CSV]({fifo_prefix}/api-requests.csv) · [API 短请求优先 CSV]({prefix}/api-requests.csv) · "
        f"[优先调度事件]({prefix}/server-events.jsonl) · [同轨迹引擎结果]({engine_prefix}) · [汇总 JSON]({prefix}/summary.json)",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priority", required=True, type=Path)
    parser.add_argument("--fifo", required=True, type=Path)
    parser.add_argument("--engine-block", required=True, type=Path)
    parser.add_argument("--readme", required=True, type=Path)
    args = parser.parse_args()
    fifo, priority = analyze(args.fifo), analyze(args.priority)
    expected = signature(read_csv(args.fifo / "api-requests.csv"))
    if expected != signature(read_csv(args.priority / "api-requests.csv")):
        raise ValueError("API workload is not paired")
    proof = verify_policy(args.priority)
    engine_fifo = engine_run(args.engine_block, "step-fifo", expected)
    engine_priority = engine_run(args.engine_block, "short-first", expected)
    output = {"priority_evidence": proof, "api_fifo": fifo, "api_priority": priority,
              "comparison": comparison(fifo, priority, engine_fifo, engine_priority)}
    (args.priority / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    parent = args.readme.resolve().parent
    paths = [path.resolve().relative_to(parent).as_posix() for path in (args.priority, args.fifo, args.engine_block)]
    section = f"{BEGIN}\n{render(fifo, priority, output, *paths)}\n{END}"
    text = args.readme.read_text(encoding="utf-8")
    if BEGIN in text and END in text:
        before, previous = text.split(BEGIN, 1)
        _, after = previous.split(END, 1)
        text = before + section + after
    elif BEGIN not in text and END not in text:
        text = text.rstrip() + "\n\n" + section + "\n"
    else:
        raise ValueError("Incomplete sync API priority section markers")
    scratch = args.readme.with_name(".README.api-priority.tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(args.readme)
    print(section)


if __name__ == "__main__":
    main()
