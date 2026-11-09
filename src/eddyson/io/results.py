"""Save analysis results separately from a simulation's run metadata."""

from .json import read_json, write_json


def write_results(path, values, *, units=None, sources=()):
    """Write a versioned result record with explicit units and source paths."""
    return write_json(path, {"schema_version": 1, "values": values,
                             "units": units or {}, "sources": list(sources)})


def read_results(path):
    record = read_json(path)
    if record.get("schema_version") != 1:
        raise ValueError("Unsupported results schema")
    return record
