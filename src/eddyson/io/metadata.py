"""Versioned run records and readers for earlier solver output layouts."""

from datetime import datetime
from copy import deepcopy
from pathlib import Path
import platform
from time import perf_counter

from reference_repos.eddyson.src.eddyson.config.yaml import digest, read_yaml
from .json import read_json, write_json


class run_metadata:
    """Save inputs immediately and record completion or failure atomically.

    The caller supplies software revisions and solver-specific information.
    Times are seconds, power is watts, and recorded energy is kWh.
    """

    def __init__(self, path, config, *, solver, run_id, scope, software=None):
        self.path = Path(path) if path is not None else None
        self.started = perf_counter()
        document = read_yaml(config) if isinstance(config, str) else deepcopy(config)
        self.record = {
            "schema_version": 1,
            "config": document,
            "run": {"solver": solver, "run_id": run_id, "status": "running",
                    "simulation_started": datetime.now().astimezone().isoformat()},
            "resolved": {},
            "performance": {
                "measurement_scope": scope,
                "timing": {"t2s_in_s": None},
                "energy": {"e2s_in_kwh": None, "cpu_e2s_in_kwh": None, "gpu_e2s_in_kwh": None},
                "sampling": {"power_sample_interval_s": None},
            },
            "software": {"python": platform.python_version(), **(software or {})},
        }
        if isinstance(config, str):
            self.record["run"]["input_sha256"] = digest(config)

    def save(self):
        if self.path is not None:
            write_json(self.path, self.record)

    def __enter__(self):
        self.save()
        return self

    @staticmethod
    def group_runtime(values):
        return values

    def complete(self, resolved, info):
        """Save measured values; missing measurements stay null."""
        self.record["run"].update(
            status="completed",
            simulation_finished=info.get("simulation_finished", datetime.now().astimezone().isoformat()),
        )
        if "simulation_started" in info:
            self.record["run"]["simulation_started"] = info["simulation_started"]
        self.record["resolved"] = self.group_runtime(resolved)
        self.record["performance"]["timing"]["t2s_in_s"] = info["time_to_solution_seconds"]
        self.record["performance"]["energy"].update(
            e2s_in_kwh=info.get("energy_to_solution_kwh"),
            cpu_e2s_in_kwh=info.get("cpu_energy_to_solution_kwh"),
            gpu_e2s_in_kwh=info.get("gpu_energy_to_solution_kwh"),
        )
        self.record["performance"]["sampling"]["power_sample_interval_s"] = info.get("power_sample_interval_s")
        self.save()

    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.record["run"].update(status="failed", error=f"{kind.__name__}: {error}",
                                      simulation_finished=datetime.now().astimezone().isoformat())
            self.record["performance"]["timing"]["elapsed_before_failure_s"] = perf_counter() - self.started
            self.save()


def read_run_record(directory, solver="vf"):
    directory = Path(directory)
    candidates = [directory / "meta/meta.json", directory / "meta.json"]
    if directory.name in ("hawc2", "hawc2_output"):
        candidates.insert(0, directory.parent / "meta/meta.json")
    candidates.extend((directory / f"{solver}_meta.json", directory / "hawc2_output/hawc2_meta.json"))
    path = next((path for path in candidates if path.is_file()), candidates[0])
    return read_json(path)


def read_run_metadata(directory, solver="vf"):
    """Expose common measurements from generic and historical run records."""
    record = read_run_record(directory, solver)
    version = record.get("schema_version", 1)
    if version not in (1, 2):
        raise ValueError(f"Unsupported run metadata schema: {version}")
    resolved = record.get("resolved", {})
    if version == 2:
        expanded = {}
        for fields in resolved.values():
            for path, value in fields.items():
                target = expanded
                *parents, key = path.split("/")
                for parent in parents:
                    target = target.setdefault(parent, {})
                target[key] = value
        resolved = expanded
    performance = record["performance"]
    timing = performance.get("timing", performance)
    energy = performance.get("energy", performance)
    sampling = performance.get("sampling", performance)
    return {
        **resolved, **record["run"],
        "time_to_solution_seconds": timing.get("t2s_in_s"),
        "energy_to_solution_kwh": energy.get("e2s_in_kwh"),
        "cpu_energy_to_solution_kwh": energy.get("cpu_e2s_in_kwh"),
        "gpu_energy_to_solution_kwh": energy.get("gpu_e2s_in_kwh"),
        "power_sample_interval_s": sampling.get("power_sample_interval_s"),
    }
