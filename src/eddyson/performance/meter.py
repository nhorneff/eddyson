"""Shared sampling lifecycle and flushed CSV output for hardware energy meters."""

import csv
import math
from pathlib import Path
from threading import Event, Thread


class power_meter:
    """Shared start/stop lifecycle; subclasses provide sampling and integration."""

    def __init__(self, sample_interval_s=1.0, output_path=None):
        if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
            raise ValueError("sample_interval_s must be positive and finite")
        self.sample_interval_s = sample_interval_s
        self.output_path = Path(output_path) if output_path is not None else None
        self.energy_kwh = None
        self._stop_event = Event()
        self._thread = None
        self._error = None
        self._file = None

    def _record(self, elapsed, power, energy_kwh):
        if self._file is not None:
            self._writer.writerow((elapsed, power, energy_kwh))
            self._file.flush()

    def _sample_until_stopped(self):
        while not self._stop_event.wait(self.sample_interval_s):
            try:
                self._sample()
            except Exception as error:
                self._error = error
                self._stop_event.set()

    def start(self):
        """Start a single-use meter; CSV rows are flushed after each sample."""
        if self._thread is not None:
            raise RuntimeError("Energy measurement has already started")
        try:
            self._initialize()
            if self.output_path is not None:
                self.output_path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self.output_path.open("w", newline="")
                self._writer = csv.writer(self._file)
                self._writer.writerow(("elapsed_s", "power_w", "energy_kwh"))
                self._file.flush()
            self._record_initial()
            self._thread = Thread(target=self._sample_until_stopped, daemon=True)
            self._thread.start()
        except Exception:
            if self._file is not None:
                self._file.close()
            raise
        return self

    def _record_initial(self):
        pass

    def stop(self):
        """Take a final sample and return energy in kWh; propagate read failures."""
        if self._thread is None:
            raise RuntimeError("Energy measurement has not started")
        if self.energy_kwh is not None:
            return self.energy_kwh
        self._stop_event.set()
        self._thread.join()
        try:
            if self._error is not None:
                raise self._error
            self._sample()
            self.energy_kwh = self._total_kwh()
            return self.energy_kwh
        finally:
            if self._file is not None:
                self._file.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.stop()
        except Exception:
            if exc_type is None:
                raise
