"""Atomic text output, guarded cleanup, and directory size checks."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import re
import shutil
import stat


def directory_size_bytes(path):
    """Sum file sizes recursively in bytes, excluding symbolic links.

    The selected directory must exist. Files removed during the scan are
    ignored; other read errors propagate. This measures logical file sizes,
    not filesystem allocation or available device space.
    """
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Refusing to measure a symlink directory: {path}")
    total = 0
    pending = [path]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):
                        total += info.st_size
        except FileNotFoundError:
            if directory == path:
                raise
    return total


def check_directory_size(path, *, max_bytes):
    """Return folder size, raising RuntimeError when it exceeds max_bytes.

    Call before starting and periodically inside a simulation loop. Let the
    exception propagate to stop that loop. This function does not monitor or
    terminate a separately running process. The limit is a positive integer
    in bytes (for example, 100 * 1024**3 for 100 GiB); equality is allowed.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    size = directory_size_bytes(path)
    if size > max_bytes:
        raise RuntimeError(
            f"Directory {path} uses {size} bytes, exceeding the limit of {max_bytes} bytes"
        )
    return size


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


def check_directory_idle(path):
    """Refuse to replace or archive data held open by a local process (Linux)."""
    path = Path(path).absolute()
    # Older launchers may not participate in the case writer lock.
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            for descriptor in (process / "fd").iterdir():
                try:
                    opened = os.readlink(descriptor).removesuffix(" (deleted)")
                except OSError:
                    continue
                if opened == str(path) or opened.startswith(str(path) + "/"):
                    raise RuntimeError(f"Raw data is open in PID {process.name}: {opened}")
        except (PermissionError, FileNotFoundError):
            continue


def _cleanup_path(path, allowed_root, solver):
    """Require explicit solver ownership before any recursive deletion."""
    solvers = {solver} if isinstance(solver, str) else set(solver)
    if not solvers or not solvers <= {"walberla", "virtualfluids", "kynema", "dwm", "standalone", "openlb"}:
        raise ValueError(f"Cleanup is not allowed for solver: {solver!r}")
    path = Path(path).absolute()
    root = Path(allowed_root).resolve()
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing to delete through a symlink or traversal: {path}")
    if root not in path.parents:
        raise ValueError(f"Refusing to delete the allowed root or outside it: {path}")
    if any(part in {".git", "runs", "archive", "archieve"} for part in path.parts):
        raise ValueError(f"Refusing to delete metadata or archives: {path}")
    if not path.exists():
        return path
    if not path.is_dir():
        raise ValueError(f"Refusing to delete non-directory: {path}")
    marker = path / ".solver-raw.json"
    if not marker.is_file() or marker.is_symlink():
        raise ValueError(f"Raw-data ownership marker required: {marker}")
    ownership = json.loads(marker.read_text())
    owned = ownership.get("solver")
    owned = {owned} if isinstance(owned, str) else set(owned or ())
    if ownership.get("kind") != "solver_raw" or owned != solvers or ownership.get("preserve"):
        raise ValueError(f"Raw-data ownership does not permit cleanup: {path}")
    check_directory_idle(path)
    # Preflight the entire tree so rejection cannot leave a partly cleared run.
    for directory, children, files in os.walk(path, followlinks=False):
        for name in children:
            child = Path(directory) / name
            if name in {".git", "runs", "archive", "archieve"} or os.path.ismount(child):
                raise ValueError(f"Protected directory inside raw data: {child}")
        if ".solver-raw.json" in files:
            child_marker = Path(directory) / ".solver-raw.json"
            if child_marker.is_symlink():
                raise ValueError(f"Refusing linked ownership marker: {child_marker}")
            child_ownership = json.loads(child_marker.read_text())
            child_solvers = child_ownership.get("solver")
            child_solvers = {child_solvers} if isinstance(child_solvers, str) else set(child_solvers or ())
            if child_ownership.get("preserve") or not child_solvers or not child_solvers <= solvers or child_ownership.get("kind") != "solver_raw":
                raise ValueError(f"Protected or differently owned raw data: {directory}")
    return path


def remove_directory(path, allowed_root, *, solver):
    """Delete marked raw data for the explicitly supplied allowed solver(s).

    Callers must inspect ownership before creating .solver-raw.json containing
    {"kind": "solver_raw", "solver": "virtualfluids"} in the selected directory.
    A solver name alone never authorizes deleting an unmarked directory.
    Allowed providers: walberla, virtualfluids, kynema, dwm, standalone, openlb.
    The standalone provider covers explicitly authorized turbine-only baselines.
    A list/tuple supports a comparison containing multiple allowed providers.
    allowed_root must strictly contain the target. Metadata, archives, linked
    targets and nested protected ownership markers are rejected before deletion.
    """
    path = _cleanup_path(path, allowed_root, solver)
    if path.exists():
        shutil.rmtree(path)


def remove_directory_contents(path, allowed_root, keep=(), *, solver):
    """Clear marked solver raw data, retaining ownership and named children."""
    path = _cleanup_path(path, allowed_root, solver)
    if not path.exists():
        return
    keep = set(keep) | {".solver-raw.json"}
    for child in path.iterdir():
        if child.name in keep:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def validate_run_name(name):
    """Validate a single existing or new run-directory component."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {".", ".."}:
        raise ValueError(f"Invalid simulation/sweep name: {name!r}")
    return name
