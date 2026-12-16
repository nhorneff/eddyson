"""Sample NVIDIA board power with nvidia-smi; integrate using actual timestamps."""

import math
import os
import subprocess
from time import perf_counter

from reference_repos.eddyson.src.eddyson.performance.meter import power_meter


class gpu_energy_meter(power_meter):
    """Measure total board power of selected physical NVIDIA devices.

    gpu_index accepts an nvidia-smi index, UUID, or comma-separated selection.
    None uses CUDA_VISIBLE_DEVICES, or all GPUs when it is unset.
    This includes other processes and idle power. Energy uses trapezoidal
    integration of sampled watts; it is an estimate, not a hardware counter.
    """

    def __init__(self, gpu_index=None, sample_interval_s=1.0, output_path=None):
        super().__init__(sample_interval_s, output_path)
        self.gpu_index = gpu_index if gpu_index is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
        self._energy_j = 0.0

    def _read_power(self):
        if self.gpu_index is not None and str(self.gpu_index).strip() in ("", "-1"):
            raise RuntimeError("GPU power recording requires a visible NVIDIA GPU")
        command = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]
        if self.gpu_index is not None:
            command += ["-i", str(self.gpu_index)]
        try:
            output = subprocess.check_output(command, text=True, stderr=subprocess.PIPE, timeout=10)
            values = [float(line.strip()) for line in output.splitlines() if line.strip()]
            if not values or any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("Missing or invalid GPU power readings")
            return sum(values)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise RuntimeError("Cannot read NVIDIA GPU power via nvidia-smi; check the driver, device selection and power telemetry support") from error

    def _initialize(self):
        self._previous_power = self._read_power()
        self._started = self._previous_time = perf_counter()

    def _record_initial(self):
        self._record(0.0, self._previous_power, 0.0)

    def _sample(self):
        power = self._read_power()
        now = perf_counter()
        self._energy_j += (self._previous_power + power) * 0.5 * (now - self._previous_time)
        self._record(now - self._started, power, self._total_kwh())
        self._previous_time, self._previous_power = now, power

    def _total_kwh(self):
        return self._energy_j / 3_600_000
