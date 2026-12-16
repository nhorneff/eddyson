"""Journal presets are separate YAML files with dimensions and typography."""

from importlib.resources import files
import re

from reference_repos.eddyson.src.eddyson.config.yaml import read_yaml


def journal(name):
    """Load a named journal; add a YAML file here to support another journal.

    Return a fresh dictionary so a caller's changes cannot affect other figures.
    Widths are in inches, converted from TeX points in the journal description.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid journal name: {name!r}")
    path = files("eddyson.plot.journals").joinpath(name + ".yaml")
    if not path.is_file():
        raise ValueError(f"Unknown journal preset: {name}")
    preset = read_yaml(path.read_text(encoding="utf-8"))
    dimensions = preset["dimensions"]
    return {
        "text_width_pt": dimensions["text_width_pt"],
        "column_width_pt": dimensions["column_width_pt"],
        "text_width": dimensions["text_width_pt"] / 72.27,
        "column_width": dimensions["column_width_pt"] / 72.27,
        "font_size": preset["font_size"],
        "rc_params": preset.get("rc_params", {}),
    }
