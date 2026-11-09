"""CPU availability shared by rendering entry points."""
import os


def available_cpu_workers():
    """Respect process CPU affinity, with a portable CPU-count fallback."""
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0)) or 1
        except OSError:
            pass
    return os.cpu_count() or 1
