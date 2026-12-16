"""Measure CPU package energy-to-solution with Linux RAPL counters."""

import shutil
import subprocess
from pathlib import Path
from time import perf_counter

from reference_repos.eddyson.src.eddyson.performance.meter import power_meter


microjoules_per_kwh = 3_600_000_000_000


class cpu_energy_meter(power_meter):
    """Continuously accumulate top-level CPU package energy in kWh.

    RAPL reports machine-wide package energy, not energy attributed only to the
    measured process. Regular sampling prevents counter wraparound during long
    simulations. Permission-denied reads fall back to ``sudo -n cat`` unless
    ``allow_sudo_fallback=False``; sudo must already authorize these reads.
    """

    def __init__(self, powercap_path=Path("/sys/class/powercap"), sample_interval_s=1.0, allow_sudo_fallback=True, output_path=None):
        super().__init__(sample_interval_s, output_path)
        self.allow_sudo_fallback = allow_sudo_fallback
        self._previous_uj = {}
        self._energy_uj = 0

        powercap_path = Path(powercap_path)
        zone_paths = {
            path
            for pattern in ("intel-rapl:[0-9]*", "amd-rapl:[0-9]*")
            for path in powercap_path.glob(pattern)
            if path.name.count(":") == 1 and (path / "energy_uj").is_file()
        }
        if not zone_paths:
            raise RuntimeError(f"No CPU RAPL energy counters found in {powercap_path}")
        self._max_energy_uj = {
            path: self._read_integer(path / "max_energy_range_uj")
            for path in sorted(zone_paths)
        }

    def _read_integer(self, path):
        try:
            try:
                value = path.read_text()
            except PermissionError:
                if not self.allow_sudo_fallback:
                    raise
                sudo = shutil.which("sudo")
                if sudo is None:
                    raise RuntimeError("sudo is not installed")
                value = subprocess.check_output(
                    [sudo, "-n", "cat", str(path)], text=True,
                    stderr=subprocess.PIPE, timeout=10,
                )
            return int(value.strip())
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                f"Cannot read CPU energy counter {path}. Grant this user read access "
                "to the Linux powercap/RAPL files, or authorize sudo cat for these files "
                "before starting the run (for example, sudo -v in the same terminal). "
                "Long runs may require a narrowly scoped passwordless sudo rule because "
                "cached credentials expire. The fallback uses sudo -n and never prompts."
            ) from error

    def _sample(self):
        current_uj = {
            path: self._read_integer(path / "energy_uj")
            for path in self._max_energy_uj
        }
        now = perf_counter()
        previous_energy = self._energy_uj
        for path, current in current_uj.items():
            previous = self._previous_uj[path]
            maximum = self._max_energy_uj[path]
            self._energy_uj += current - previous if current >= previous else maximum - previous + current
        self._previous_uj = current_uj
        duration = now - self._previous_time
        power_w = (self._energy_uj - previous_energy) / 1e6 / duration
        self._record(now - self._started, power_w, self._total_kwh())
        self._previous_time = now

    def _initialize(self):
        self._previous_uj = {
            path: self._read_integer(path / "energy_uj")
            for path in self._max_energy_uj
        }
        self._started = self._previous_time = perf_counter()

    def _total_kwh(self):
        # Sum of interval-average watts × wall seconds; exactly the RAPL energy deltas.
        return self._energy_uj / microjoules_per_kwh
