"""Atomic text output and cleanup restricted to an explicit data directory."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import re
import shutil


def write_text(path, text):
    """Replace a file only after its complete new contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _cleanup_path(path, allowed_root):
    path = Path(path).absolute()
    root = Path(allowed_root).resolve()
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing to delete through a symlink or traversal: {path}")
    if root not in path.parents:
        raise ValueError(f"Refusing to delete the allowed root or outside it: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Refusing to delete non-directory: {path}")
    return path


def remove_directory(path, allowed_root):
    path = _cleanup_path(path, allowed_root)
    if path.exists():
        shutil.rmtree(path)


def remove_directory_contents(path, allowed_root, keep=()):
    """Clear one run directory, retaining explicitly named direct children."""
    path = _cleanup_path(path, allowed_root)
    if not path.exists():
        return
    keep = set(keep)
    for child in path.iterdir():
        if child.name in keep:
            continue
        if child.is_dir() and not child.is_symlink():
            remove_directory(child, allowed_root)
        else:
            child.unlink()


def validate_run_name(name):
    """Validate a single existing or new run-directory component."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {".", ".."}:
        raise ValueError(f"Invalid simulation/sweep name: {name!r}")
    return name
