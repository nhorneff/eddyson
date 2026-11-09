# minimal performance helpers and store (with docstrings)
from copy import deepcopy
from math import isfinite
from types import MappingProxyType

def mem_per_cell_kb(total_memory_gb, n_cells):
    """
    Memory per cell in kB/cell.
    total_memory_gb: total memory available for the run (GB).
    n_cells: total number of fluid cells or nodes.
    returns: kB per cell (float).
    """
    return total_memory_gb / n_cells * 1e6

def t2s_from_tts(tts_s):
    """Absolute wall time to solution in seconds for the compared duration."""
    return tts_s


def e2s_wh(avg_power_w, t2s_s):
    """Absolute energy to solution in Wh for the compared duration."""
    return avg_power_w * t2s_s / 3600.0

def tdp_cpu(cpus_per_node, peak_per_cpu_w):
    """
    Thermal design power per node in W.
    cpus_per_node: number of CPU sockets/cores counted per node (int or numeric).
    peak_per_cpu_w: peak power per CPU (W).
    returns: node TDP in W (float).
    """
    return cpus_per_node * peak_per_cpu_w

def idle_node_cpu(idle_per_cpu_w, cpus_per_node):
    """
    Idle power per node in W.
    idle_per_cpu_w: idle power per CPU (W).
    cpus_per_node: number of CPUs per node.
    returns: idle node power in W (float).
    """
    return idle_per_cpu_w * cpus_per_node

def avg_node_power_fvm(idle_node_w, loading, tdp_node_w):
    """
    Approximate average node power for FVM in W.
    idle_node_w: idle power per node (W).
    loading: fraction of TDP used (0..1).
    tdp_node_w: thermal design power per node (W).
    returns: average node power in W (float).
    """
    return idle_node_w + loading * (tdp_node_w - idle_node_w)

def updates_per_s(n_cells, total_iterations, t2s_s):
    """
    Average cell/node updates per second.
    n_cells: number of cells or nodes.
    total_iterations: total iterations (timesteps) in the compared run.
    t2s_s: total wall time in seconds.
    returns: updates per second (float).
    """
    return n_cells * total_iterations / t2s_s

metric_rows = (
    ("CPU cores", "n_cpu_cores"),
    ("Number of cells", "number_of_cells"),
    ("Memory usage [GB]", "memory_gb"),
    ("Memory per cell [kB/cell]", "memory_per_cell_kb"),
    ("TTS [s]", "tts_s"),
    ("Simulated time [s]", "sim_time_s"),
    ("Wall time per simulated second [s/s]", "wall_s_per_sim_s"),
    ("T2S [s]", "t2s_s"),
    ("CPU load estimate [% of available cores]", "processor_usage_in_percent"),
    ("Average updates [#/s]", "updates_per_s"),
    ("Average total power [W]", "avg_power_w"),
    ("Total energy [Wh]", "energy_wh"),
    ("E2S [Wh]", "e2s_wh"),
    ("Hardware type", "hardware_type"),
)


def format_metric(value):
    """Use the same compact formatting for terminal and LaTeX output."""
    if value is None:
        return "-"
    return f"{value:.6g}" if isinstance(value, (int, float)) else str(value)


def number(value, name, allow_zero=False):
    """Accept YAML numeric strings; reject invalid measurements, preserve missing ones."""
    if value is None:
        return None
    value = float(value)
    if not isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return value


def cpu_core_count(usage):
    """Resolve total used cores from a direct count or nodes × used cores/node."""
    cores = number(usage.get("n_cpu_cores"), "n_cpu_cores")
    nodes = number(usage.get("n_nodes", usage.get("nnodes")), "n_nodes")
    per_node = number(usage.get("n_cores_per_node", usage.get("nprocs_per_node")), "n_cores_per_node")
    for value in (cores, nodes, per_node):
        if value is not None and not value.is_integer():
            raise ValueError("CPU core, node and process counts must be integers")
    if (nodes is None) != (per_node is None) and cores is None:
        raise ValueError("provide both n_nodes and n_cores_per_node, or n_cpu_cores")
    if nodes is not None and per_node is not None:
        total = nodes * per_node
        if cores is not None and cores != total:
            raise ValueError("n_cpu_cores differs from nodes × cores per node")
        cores = total
    return int(cores) if cores is not None else None


def scale_to_simulation_time(dataset, simulated_time_s):
    """Return a copy with runtime scaled linearly to the target simulated duration.

    Assumes constant average simulation cost. Memory, hardware, average power,
    and per-revolution inputs stay unchanged. Measured energy scales with
    duration; otherwise compute_metrics derives energy from scaled runtime. The original measurement is never modified.
    """
    target = number(simulated_time_s, "target simulated_time_in_s")
    performance = dataset.get("performance", {})
    source = number(performance.get("simulated_time_in_s"), "source simulated_time_in_s")
    runtime_key = "t2s_in_s" if "t2s_in_s" in performance else "tts_in_s"
    runtime = number(performance.get(runtime_key), runtime_key)
    if None in (target, source, runtime):
        raise ValueError("scaling requires source/target simulated duration and t2s_in_s (or legacy tts_in_s)")
    scaled = deepcopy(dataset)
    scaled["performance"]["simulated_time_in_s"] = target
    scaled["performance"][runtime_key] = runtime * target / source
    energy = number(performance.get("e2s_in_kwh"), "e2s_in_kwh", True)
    if energy is not None:
        scaled["performance"]["e2s_in_kwh"] = energy * target / source
    iterations = number(performance.get("number_of_iterations"), "number_of_iterations")
    if iterations is not None:
        scaled["performance"]["number_of_iterations"] = iterations * target / source
    return scaled


def compute_metrics(dataset, loading=None, gpu_power=None):
    """Calculate solver-independent metrics from one YAML mapping.

    Runtime uses t2s_in_s, falling back to legacy tts_in_s.
    Times and memory describe the whole run. Measured e2s_in_kwh takes precedence
    over power-based energy estimates and supplies average power when timed.
    Power is otherwise measured total
    power, measured power per GPU times GPU count, or an explicit CPU estimate.
    CPU estimation needs total power-rated CPU count (not MPI process count),
    idle/peak power per CPU and loading. Missing inputs leave metrics unavailable.
    """
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a mapping")
    dom = dataset.get("domain", {})
    perf = dataset.get("performance", {})
    hw = {**dataset.get("hardware_properties", {}), **dataset.get("hardware", {})}
    usage = dataset.get("hardware_usage", {})
    cores = cpu_core_count(usage)
    cells = number(dom.get("number_of_cells"), "number_of_cells")
    memory = number(dom.get("memory_usage_in_GB"), "memory_usage_in_GB", True)
    runtime_key = "t2s_in_s" if "t2s_in_s" in perf else "tts_in_s"
    tts = number(perf.get(runtime_key), runtime_key)
    simulated = number(perf.get("simulated_time_in_s"), "simulated_time_in_s")
    iterations = number(perf.get("number_of_iterations"), "number_of_iterations")
    t2s = t2s_from_tts(tts)
    utilization = number(usage.get("processor_usage_in_percent"), "processor_usage_in_percent", True)
    if utilization is not None and utilization > 100:
        raise ValueError("processor_usage_in_percent must be between 0 and 100")
    measured_energy = number(perf.get("e2s_in_kwh"), "e2s_in_kwh", True)
    energy = measured_energy * 1000 if measured_energy is not None else None
    power = number(perf.get("average_total_power_in_w"), "average_total_power_in_w", True)
    if energy is not None and tts is not None:
        power = energy * 3600 / tts
    if power is None and hw.get("hardware_type") == "gpu":
        per_gpu = number(perf.get("average_gpu_power_in_w", gpu_power), "average_gpu_power_in_w", True)
        ngpus = number(usage.get("ngpus", hw.get("ngpus", 1)), "ngpus")
        if per_gpu is not None:
            power = per_gpu * ngpus
    if power is None and hw.get("hardware_type") in ("cpu", "cpu only"):
        count = number(usage.get("power_rated_cpu_count"), "power_rated_cpu_count")
        cpu = hw.get("cpu", hw)
        peak = number(cpu.get("peak_power_per_cpu_in_W"), "peak_power_per_cpu_in_W", True)
        idle = number(cpu.get("idle_power_per_cpu_in_W"), "idle_power_per_cpu_in_W", True)
        if hw.get("peak_power_per_core_in_W") is not None:
            count = cores
            peak = number(hw.get("peak_power_per_core_in_W"), "peak_power_per_core_in_W", True)
            idle = number(hw.get("idle_power_per_core_in_W"), "idle_power_per_core_in_W", True)
        fraction = utilization / 100 if utilization is not None else number(perf.get("cpu_loading", loading), "cpu_loading", True)
        if fraction is not None and fraction > 1:
            raise ValueError("cpu_loading must be between 0 and 1")
        if "n_cpus_per_node" in hw:
            nodes = number(usage.get("n_nodes", usage.get("nnodes")), "n_nodes")
            cpus = number(hw.get("n_cpus_per_node"), "n_cpus_per_node")
            cores_per_cpu = number(cpu.get("n_cores_per_cpu"), "n_cores_per_cpu")
            for value in (nodes, cpus, cores_per_cpu):
                if value is not None and not value.is_integer():
                    raise ValueError("Node, processor and core counts must be integers")
            if None not in (nodes, cpus, cores_per_cpu, cores):
                count = nodes * cpus
                allocated_fraction = cores / (count * cores_per_cpu)
                if allocated_fraction > 1:
                    raise ValueError("Used cores exceed available physical cores")
                # Assume allocated cores are fully busy unless usage is supplied.
                fraction = allocated_fraction * (fraction if fraction is not None else 1.0)
                utilization = fraction * 100
        if peak is not None and idle is not None and idle > peak:
            raise ValueError("idle CPU power cannot exceed peak CPU power")
        if None not in (count, peak, idle, fraction):
            power = avg_node_power_fvm(idle_node_cpu(idle, count), fraction, tdp_cpu(count, peak))
    return {
        "n_cpu_cores": cores,
        "number_of_cells": cells,
        "memory_gb": memory,
        "memory_per_cell_kb": mem_per_cell_kb(memory, cells) if None not in (memory, cells) else None,
        "tts_s": tts,
        "sim_time_s": simulated,
        "wall_s_per_sim_s": tts / simulated if None not in (tts, simulated) else None,
        "t2s_s": t2s,
        "processor_usage_in_percent": utilization,
        "updates_per_s": updates_per_s(cells, iterations, t2s) if None not in (cells, iterations, t2s) else None,
        "avg_power_w": power,
        "energy_wh": energy if energy is not None else e2s_wh(power, tts) if None not in (power, tts) else None,
        "e2s_wh": energy if energy is not None else e2s_wh(power, t2s) if None not in (power, t2s) else None,
        "hardware_type": hw.get("hardware_type"),
    }


# minimal store
class metrics_store:
    """
    Minimal store for raw datasets and computed metrics.

    Usage:
      s = MetricsStore()
      s.add_dataset("EL3D-AL", el3d_al_dict)
      s.compute_all(loading=0.6, gpu_power=479)
      print(s.computed)         # read-only view
      latex = s.get_latex_performance_table()
    """

    def __init__(self):
        """Create empty store."""
        self._raw = {}
        self._computed = {}

    def add_dataset(self, label, dataset):
        """
        Add a dataset.
        label: string key for the dataset.
        dataset: dict parsed from YAML (copied to prevent stale cached metrics).
        """
        self._raw[label] = deepcopy(dataset)
        self._computed.pop(label, None)

    @property
    def raw(self):
        """Read-only outer mapping of a detached raw-data snapshot."""
        return MappingProxyType(deepcopy(self._raw))

    @property
    def computed(self):
        """Read-only outer mapping of a detached computed-data snapshot."""
        return MappingProxyType(deepcopy(self._computed))

    def compute_all(self, loading=None, gpu_power=None, target_simulated_time_s=None):
        """Compute each solver, optionally scaling all to one simulated duration.

        Raw measurements remain unchanged. Omitting the target restores the
        original-duration comparison; other arguments supply missing inputs.
        """
        computed = {}
        for label, dataset in self._raw.items():
            try:
                if target_simulated_time_s is not None:
                    dataset = scale_to_simulation_time(dataset, target_simulated_time_s)
                computed[label] = compute_metrics(dataset, loading, gpu_power)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{label}: {error}") from error
        self._computed = computed

    def get_latex_performance_table(self, labels=None):
        """
        Build a LaTeX table comparing datasets.
        labels: optional list of labels to include (default: all).
        returns: LaTeX string.
        """
        if labels is None:
            labels = list(self._raw.keys())
        header = " & ".join([""] + labels) + r" \\"
        rows = []
        for label_text, key in metric_rows:
            row = [label_text]
            for lab in labels:
                row.append(format_metric(self._computed.get(lab, {}).get(key)))
            rows.append(" & ".join(row) + r" \\")
        col_spec = " ".join(["p{0.22\\textwidth}"] * (len(labels) + 1))
        table = [
            r"\begin{table}[b!]",
            r"  \centering",
            f"  \\begin{{tabular}}{{{col_spec}}}",
            r"    \hline",
            f"    {header}",
            r"    \hline",
        ]
        table += [f"    {r}" for r in rows]
        table += [
            r"    \hline",
            r"  \end{tabular}",
            r"  \caption{Performance comparison}",
            r"  \label{tab:performance}",
            r"\end{table}",
        ]
        return "\n".join(table)

    def print_metrics(self, reference_label=None):
        """Print available metrics and optional dataset/reference ratios to stdout."""
        reference = self._computed[reference_label] if reference_label is not None else None
        for label, comp in self._computed.items():
            print(f"--- {label} ---")
            for title, key in metric_rows:
                value = comp.get(key)
                print(f"{title}: {format_metric(value)}")
            if reference is not None and label != reference_label:
                print(f"Ratios to {reference_label} (dataset/reference):")
                for title, key in metric_rows:
                    value, base = comp.get(key), reference.get(key)
                    if isinstance(value, (int, float)) and isinstance(base, (int, float)) and base != 0:
                        print(f"  {title}: {value / base:.4g}")
            print()
