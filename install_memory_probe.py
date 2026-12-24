"""Install the benchmark probe in the isolated vLLM-Omni copy."""

from pathlib import Path


path = Path("vllm_omni/diffusion/worker/diffusion_model_runner.py")
source = path.read_text()
anchor = "class DiffusionModelRunner(OmniConnectorModelRunnerMixin):"
if source.count(anchor) != 1:
    raise RuntimeError("Expected the vLLM-Omni v0.20.0 runner class")
path.write_text(source.replace(anchor, "from wanserve_memory import measure_worker_memory\n\n\n"
                               "@measure_worker_memory\n" + anchor))
