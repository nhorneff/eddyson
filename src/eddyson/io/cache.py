"""Discover compact VTK snapshots written by a previous analysis or run."""

from pathlib import Path

from .json import read_json


def snapshot_files(directory, level=None, start=0):
    directory = Path(directory)
    cache = directory / "cache"
    settings = read_json(cache / "settings.json")
    if level is not None and settings["level"] != level:
        raise ValueError(f"Cached mesh level differs in {directory}")
    snapshots = {int(path.stem.split("_")[-1]): [path]
                 for path in sorted(cache.glob("snapshot_*.vtm"))
                 if int(path.stem.split("_")[-1]) >= start}
    if len(snapshots) < 2:
        raise ValueError(f"Need at least two cached snapshots in {directory}")
    return settings["level"], dict(sorted(snapshots.items()))
