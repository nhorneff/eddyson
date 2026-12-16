"""Safe YAML mappings without solver defaults or case-specific rules."""

from pathlib import Path
import hashlib
import math

import yaml


class unique_loader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently replacing their values."""


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


unique_loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(text):
    """Read a nonempty mapping from text; unsafe tags and duplicate keys fail."""
    try:
        document = yaml.load(text, Loader=unique_loader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML: {error}") from error
    if not isinstance(document, dict) or not document:
        raise ValueError("The YAML input must be a nonempty mapping")
    return document


def dump_yaml(document):
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100)


def load_yaml(path):
    return read_yaml(Path(path).read_text(encoding="utf-8"))


def write_yaml(path, document):
    from reference_repos.eddyson.src.eddyson.io.files import write_text

    return write_text(path, dump_yaml(document))


def scalar_string(value):
    """Convert a finite scalar to the spelling used by solver text inputs."""
    if isinstance(value, bool):
        return str(value).lower()
    if not isinstance(value, (str, int, float)) or not str(value).strip():
        raise ValueError(f"Expected a nonempty YAML scalar, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("YAML numbers must be finite")
    if any(char in str(value) for char in ("\n", "\r", "#", "=")):
        raise ValueError(f"Invalid character in input value: {value!r}")
    return str(value)


def flatten(document, prefix=""):
    """Keep group names as dotted paths so repeated leaf names stay distinct."""
    result = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        else:
            if name in result:
                raise ValueError(f"Ambiguous configuration path: {name}")
            result[name] = value
    return result


def find_value(document, name):
    """Read a unique recorded leaf without depending on its historical groups."""
    matches = [value for key, value in flatten(document).items() if key.split(".")[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one configuration value for {name!r}, found {len(matches)}")
    return matches[0]


def digest(text):
    """Hash the exact saved input, including comments and formatting."""
    return hashlib.sha256(text.encode()).hexdigest()


def validate(document, schema):
    """Validate against the caller's schema; requires the validation extra."""
    import jsonschema

    jsonschema.validate(document, schema)


def template():
    from importlib.resources import files

    return files("eddyson.config").joinpath("templates/config.yaml").read_text(encoding="utf-8")
