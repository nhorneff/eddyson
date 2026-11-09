"""Paths within saved runs, including historical output layouts."""
from pathlib import Path

def input_file(run_path, name):
    """Find an archived input in current or historical raw output."""
    run_path = Path(run_path)
    path = run_path / 'meta' / name
    if path.exists():
        return path
    legacy_name = 'config.yaml' if name == 'input.yaml' else name
    return run_path / 'input_files' / legacy_name

def standalone_input(stem, name):
    """Read a standalone run's inputs or historical result sidecars."""
    stem = Path(stem)
    run_root = stem.parent.parent if stem.parent.name in ('hawc2', 'hawc2_output') else stem.parent
    archived = input_file(run_root, name)
    if archived.is_file():
        return archived
    suffix = {'input.yaml': '.yaml', 'input.htc': '.htc', 'inflow_shear.dat': '_shear.dat'}[name]
    return stem.with_suffix(suffix) if suffix.startswith('.') else stem.with_name(stem.name + suffix)

def turbine_input(run_path, turbine_id=0):
    """Locate the exact saved input for one turbine, including historical runs."""
    primary = input_file(run_path, 'input.htc')
    if turbine_id == 0 and primary.is_file():
        return primary
    directory = input_file(run_path, 'input.yaml').parent
    paths = list(directory.glob(f'*_wt{turbine_id}.htc'))
    if len(paths) != 1:
        raise ValueError(f'Expected one archived turbine HTC, found {paths}')
    return paths[0]

def output_directory(run_path, name):
    """Resolve current output folders while retaining historical-run readers."""
    run_path = Path(run_path)
    path = run_path / name
    if path.is_dir():
        return path
    legacy = run_path / ('hawc2_output' if name == 'hawc2' else 'virtualfluids_output')
    return legacy if name == 'hawc2' else legacy / name

def vf_path(run_path):
    """VF now writes into the run root; historical runs retain their wrapper."""
    run_path = Path(run_path)
    legacy = run_path / 'virtualfluids_output'
    return legacy if legacy.is_dir() else run_path
