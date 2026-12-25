"""Patch only the isolated vLLM-Omni copy used by the sync API benchmark."""

import argparse
from pathlib import Path


def patch(root, filename, replacements):
    path = root / filename
    source = path.read_text(encoding="utf-8")
    for original, replacement in replacements:
        if source.count(original) != 1:
            raise RuntimeError(f"Expected exactly one match in {path}: {original!r}")
        source = source.replace(original, replacement, 1)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")


def install(root):
    patch(root, "diffusion/sched/request_scheduler.py", [
        ("class RequestScheduler(_BaseScheduler):",
         "from probe import emit, forget_bypass, prioritize_waiting_preview\n\n\nclass RequestScheduler(_BaseScheduler):"),
        ("        return super().add_request(request)",
         "        req_id = super().add_request(request)\n        emit('queued', req_id)\n        return req_id"),
        ("        return super().schedule()",
         "        prioritize_waiting_preview(self)\n"
         "        result = super().schedule()\n        for req_id in result.scheduled_req_ids:\n"
         "            emit('dispatch', req_id)\n        return result"),
        ("    def update_from_output(",
         "    def _pop_extra_request_state(self, sched_req_id):\n"
         "        super()._pop_extra_request_state(sched_req_id)\n"
         "        forget_bypass(self, sched_req_id)\n\n"
         "    def update_from_output("),
    ])
    patch(root, "diffusion/worker/diffusion_model_runner.py", [
        ("class DiffusionModelRunner(OmniConnectorModelRunnerMixin):",
         "from probe import measure_forward\n\n\nclass DiffusionModelRunner(OmniConnectorModelRunnerMixin):"),
        ("                    output = self.pipeline.forward(req)",
         "                    output = measure_forward(self.pipeline, req)"),
    ])
    patch(root, "entrypoints/openai/serving_video.py", [
        ("class OmniOpenAIServingVideo:", "from probe import emit\n\n\nclass OmniOpenAIServingVideo:"),
        ("        video_bytes = _encode_video_bytes(\n            artifacts.videos[0],",
         "        emit('encode_start', reference_id)\n        video_bytes = _encode_video_bytes(\n            artifacts.videos[0],"),
        ('        logger.info("Video response encoding (MP4 bytes): %.2f ms", _t_encode_ms)',
         '        emit("encode_end", reference_id)\n'
         '        logger.info("Video response encoding (MP4 bytes): %.2f ms", _t_encode_ms)'),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    install(parser.parse_args().root)
