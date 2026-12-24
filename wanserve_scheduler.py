"""One short request may interrupt a running large request at a step boundary."""

from __future__ import annotations

import json
import time

from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler


class ScheduleEvents:
    def __init__(self, events_path):
        super().__init__()
        self.events_path = events_path

    def record(self, event, **data):
        row = {"event": event, "time_s": time.monotonic(), **data}
        with self.events_path.open("a", encoding="utf-8") as events:
            events.write(json.dumps(row) + "\n")

    def add_request(self, request):
        req_id = super().add_request(request)
        self.record("arrival", request_id=req_id)
        return req_id


class WanRequestFIFO(ScheduleEvents, RequestScheduler):
    def schedule(self):
        output = super().schedule()
        for req_id in output.scheduled_req_ids:
            self.record("dispatch", request_id=req_id, step=None, new=True)
        return output


class WanStepScheduler(ScheduleEvents, StepScheduler):
    def __init__(self, events_path):
        super().__init__(events_path)
        self.allow_preemption = False
        self.prioritize_short = False
        self.paused = None
        self.bypassed = set()

    def request_class(self, req_id):
        params = self._request_states[req_id].req.sampling_params
        return (params.extra_args or {}).get("wanserve_class")

    def preview_candidate(self):
        earlier = []
        for req_id in self._waiting:
            kind = self.request_class(req_id)
            if kind == "preview":
                return req_id, earlier
            if kind != "large" or req_id in self.bypassed:
                break
            earlier.append(req_id)
        return None, []

    def promote(self, preview, earlier):
        self._waiting.remove(preview)
        self._waiting.appendleft(preview)
        self.bypassed.update(earlier)
        if earlier:
            self.record("promote", request_id=preview, overtaken=earlier)

    def schedule(self):
        if self.max_num_running_reqs != 1:
            raise ValueError("WanServe requires max_num_seqs=1")
        if self.allow_preemption and self.paused is None and self._running:
            running = self._running[0]
            progress = self._request_progress[running]
            can_pause = (
                self.request_class(running) == "large"
                and running not in self.bypassed
                and 2 <= progress.current_step <= progress.total_steps - 2
            )
            if can_pause:
                preview, earlier = self.preview_candidate()
                if preview is not None and self.preempt_request(running):
                    self.promote(preview, [running, *earlier])
                    self.paused = running
                    self.record("pause", request_id=running, after_step=progress.current_step, preview=preview)
        if self.prioritize_short and self.paused is None and not self._running:
            preview, earlier = self.preview_candidate()
            if preview is not None and earlier:
                self.promote(preview, earlier)
        output = super().schedule()
        for req_id in output.scheduled_req_ids:
            if req_id == self.paused:
                self.record("resume", request_id=req_id, after_step=self._request_progress[req_id].current_step)
                self.paused = None
            self.record(
                "dispatch",
                request_id=req_id,
                step=self._request_progress[req_id].current_step + 1,
                new=any(item.sched_req_id == req_id for item in output.scheduled_new_reqs),
            )
        return output

    def update_from_output(self, sched_output, output):
        finished = super().update_from_output(sched_output, output)
        for req_id in sched_output.scheduled_req_ids:
            result = output.get_req_output(req_id)
            if result is not None:
                self.record("step_return", request_id=req_id, step=result.step_index, finished=result.finished)
        return finished

    def _pop_extra_request_state(self, sched_req_id):
        super()._pop_extra_request_state(sched_req_id)
        self.bypassed.discard(sched_req_id)
        if self.paused == sched_req_id:
            self.paused = None
