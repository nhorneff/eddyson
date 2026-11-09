"""Packaged schemas for the common configuration and output records."""

from importlib.resources import files
import json


def schema(name="config"):
    if name == "config":
        resource = files("eddyson.config").joinpath("templates/config.schema.json")
    elif name in ("metadata", "results"):
        resource = files("eddyson.io").joinpath(f"templates/{name}.schema.json")
    else:
        raise ValueError(f"Unknown schema: {name}")
    return json.loads(resource.read_text(encoding="utf-8"))
