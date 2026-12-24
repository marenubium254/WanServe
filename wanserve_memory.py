"""CUDA allocator high-water marks for one benchmark dispatch."""

import json
import os
from functools import wraps
from pathlib import Path

import torch


def _measure(call, kind):
    @wraps(call)
    def measured(self, payload):
        output_path = os.getenv("WANSERVE_MEMORY")
        if not output_path:
            return call(self, payload)
        device = torch.cuda.current_device()
        if kind == "step":
            ids = payload.scheduled_req_ids
        else:
            ids = payload.request_ids
        torch.cuda.reset_peak_memory_stats(device)
        try:
            return call(self, payload)
        finally:
            event = {
                "ids": ids, "kind": kind,
                "allocated_bytes": torch.cuda.max_memory_allocated(device),
                "reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
            with Path(output_path).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")

    return measured


def measure_worker_memory(cls):
    cls.execute_model = _measure(cls.execute_model, "request")
    cls.execute_stepwise = _measure(cls.execute_stepwise, "step")
    return cls
