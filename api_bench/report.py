"""Validate the sync API replay and produce the README section."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


COMPONENTS = {
    "before_queue_s": "发送至引擎入队",
    "queue_s": "引擎排队",
    "dispatch_to_model_s": "派发至模型开始",
    "model_s": "模型推理（含 VAE 解码）",
    "model_to_encode_s": "模型完成至编码开始",
    "mp4_encode_s": "服务端 MP4 编码",
    "encode_to_headers_s": "编码完成至收到响应头",
    "receive_body_s": "收到响应头至读完 MP4",
}
BEGIN = "<!-- wanserve-sync-api:begin -->"
END = "<!-- wanserve-sync-api:end -->"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def stats(values):
    ordered = sorted(values)
    return {"p50_s": statistics.median(ordered), "p95_s": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def signature(rows):
    return [(int(row["index"]), row["case"], float(row["offset_s"])) for row in rows]


def analyze(root):
    trace = json.loads((root / "trace.json").read_text())["requests"]
    engine = read_csv(root / "engine-requests.csv")
    api = read_csv(root / "api-requests.csv")
    if signature(trace) != signature(engine) or signature(trace) != signature(api) or len(api) != 100:
        raise ValueError("Replay row sequence differs from the original trace")
    if len({row["id"] for row in api}) != 100 or any(row["status"] != "ok" for row in [*api, *engine]):
        raise ValueError("Expected 100 distinct API successes and 100 engine successes")
    for row in api:
        if not math.isclose(sum(float(row[key]) for key in COMPONENTS), float(row["latency_s"]), abs_tol=1e-6):
            raise ValueError(f"Timing breakdown mismatch for {row['id']}")
    wall = max(float(row["finished_s"]) for row in api) - min(float(row["submitted_s"]) for row in api)
    api_order = [row["index"] for row in sorted(api, key=lambda row: float(row["queued"]))]
    scheduling_order = [row["index"] for row in sorted(api, key=lambda row: float(row["dispatch"]))]
    policy_path = root / "policy.json"
    policy = json.loads(policy_path.read_text()) if policy_path.is_file() else {"policy": "request-fifo"}
    if policy["policy"] == "request-fifo" and api_order != scheduling_order:
        raise ValueError("Scheduler did not dispatch in admission order")
    result = {"api_wall_s": wall, "api_requests_per_min": 100 * 60 / wall,
              "max_send_lag_s": max(float(row["send_lag_s"]) for row in api),
              "http_admission_order_equals_trace": api_order == [str(i) for i in range(100)], **policy}
    for case in "AC":
        api_rows = [row for row in api if row["case"] == case]
        engine_rows = [row for row in engine if row["case"] == case]
        result[case] = {key: stats([float(row[key]) for row in api_rows]) for key in ("latency_s", *COMPONENTS)}
        result[case]["engine_latency_s"] = stats([float(row["latency_s"]) for row in engine_rows])
        result[case]["engine_queue_s"] = stats([float(row["queue_s"]) for row in engine_rows])
    baseline = json.loads((root / "engine-summary.json").read_text())
    result["engine_requests_per_min"] = baseline["requests_per_min"]
    for case in "AC":
        if not math.isclose(baseline[case]["p95_s"], result[case]["engine_latency_s"]["p95_s"]):
            raise ValueError(f"Engine P95 mismatch for {case}")
    return result


def render(result, relative):
    lines = [
        "## 同步视频 API 端到端对照",
        "",
        "在 yyh 上使用同一张 A800 和 vLLM-Omni 0.20.0 的 `POST /v1/videos/sync` 重放名义负载 0.8、"
        "种子 42 的 100 条请求。服务端与客户端通过本机回环地址通信。整请求 FIFO 对照复用 70 条 A、"
        "30 条 C 的原始顺序和计划到达偏移，保留 BF16、eager、CPU offload 和 CFG 合批。"
        "Worker 用同样的 CPU 随机数代码重建初始噪声，每条请求校验 8 次合批 CFG 调用。"
        "预热阶段核对了短、长请求各自的分辨率与 17 帧。",
        "",
        "### 与原引擎级基线对照",
        "",
        "| 指标 | 原引擎级 | 同步 API | 差值 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case, label in (("A", "短请求"), ("C", "长请求")):
        base = result[case]["engine_latency_s"]["p95_s"]
        api = result[case]["latency_s"]["p95_s"]
        lines.append(f"| {label} P95 | {base:.2f} 秒 | {api:.2f} 秒 | {api - base:+.2f} 秒 |")
    base, api = result["engine_requests_per_min"], result["api_requests_per_min"]
    lines += [
        f"| 整体吞吐 | {base:.2f} 请求/分钟 | {api:.2f} 请求/分钟 | {api - base:+.2f} 请求/分钟 |",
        "",
        f"两边均为 100 条成功、零失败。同步 API 最大客户端发包偏差为 {result['max_send_lag_s'] * 1000:.1f} 毫秒。"
        f"HTTP 入队顺序{'与原轨迹一致' if result['http_admission_order_equals_trace'] else '与原轨迹略有不同'}，"
        "所有请求均按实际引擎入队顺序派发。"
        "API 延迟从客户端开始发送计至读完响应体，吞吐按首条发送至末条读完响应体计算。",
        "",
        "### API 各阶段耗时",
        "",
        "单位为秒。每个阶段独立求 P50 和 P95。阶段分位数不能相加，逐请求的八段耗时可以相加得到端到端延迟。",
        "",
        "| 阶段 | 短请求 P50 / P95 | 长请求 P50 / P95 |",
        "| --- | ---: | ---: |",
    ]
    for key, label in COMPONENTS.items():
        cells = [f"{result[case][key]['p50_s']:.3f} / {result[case][key]['p95_s']:.3f}" for case in "AC"]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines += [
        "",
        "模型计时覆盖 Worker 内部整个模型调用，包含模型计算和结束时的 CUDA 同步。"
        "模型完成至编码开始包含 Worker 输出传递、引擎后处理和 API 编码准备。"
        "原引擎结果来自先前的独立运行，端到端差值同时包含两次运行的排队变化。"
        "本轮只有一条轨迹，本机回环结果也不包含跨机器网络开销。",
        "",
        "### 观察",
        "",
    ]
    for case, label in (("A", "短请求"), ("C", "长请求")):
        queue_from = result[case]["engine_queue_s"]["p95_s"]
        queue_to = result[case]["queue_s"]["p95_s"]
        lines.append(f"- {label}的排队 P95 从原引擎级的 {queue_from:.2f} 秒变为 API 轮次的 {queue_to:.2f} 秒。")
    lines += [
        "",
        "长请求的 MP4 编码中位数为 "
        f"{result['C']['mp4_encode_s']['p50_s']:.2f} 秒，P95 为 "
        f"{result['C']['mp4_encode_s']['p95_s']:.2f} 秒。"
        "引擎排队和服务端编码应与本机响应体传输分开解读。",
        "",
        "### 复现",
        "",
        "在 yyh 上的 WanServe 目录，设置 `WAN_ROOT` 和 `WAN_GPU` 后运行以下命令。",
        "",
        "```bash",
        "bash api_bench/run.sh runs/api-sync-repro",
        "```",
        "",
        f"[API 逐请求 CSV]({relative}/api-requests.csv) · [服务端事件]({relative}/server-events.jsonl) · "
        f"[同轨迹引擎 CSV]({relative}/engine-requests.csv) · [汇总 JSON]({relative}/summary.json)",
    ]
    return "\n".join(lines)


def publish(root, readme=None):
    result = analyze(root)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if readme is not None:
        relative = root.resolve().relative_to(readme.resolve().parent).as_posix()
        section = f"{BEGIN}\n{render(result, relative)}\n{END}"
        text = readme.read_text(encoding="utf-8")
        if BEGIN in text and END in text:
            before, previous = text.split(BEGIN, 1)
            _, after = previous.split(END, 1)
            text = before + section + after
        elif BEGIN not in text and END not in text:
            text = text.rstrip() + "\n\n" + section + "\n"
        else:
            raise ValueError("Incomplete sync API section markers")
        scratch = readme.with_name(".README.api-sync.tmp")
        scratch.write_text(text, encoding="utf-8")
        scratch.replace(readme)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    publish(args.root, args.readme)
