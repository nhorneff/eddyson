"""Read Georg's two-case comparison tables without changing units or radial grids."""
import numpy as np


def load_comparison_tables(files, suffix):
    """Return radial columns and rotor totals for suffix 1.1 or 1.2."""
    datasets = {}
    for solver, (load_path, ll_path) in files.items():
        data = {}
        for path, skip in ((load_path, 3), (ll_path, 1)):
            if path is None:
                print(f'{solver}: no lifting-line table supplied.')
                continue
            if not path.is_file():
                print(f'{solver}: missing {path}')
                continue
            with path.open() as stream:
                header = stream.readline().split()
                if skip == 3:
                    thrust = stream.readline().split()
                    torque = stream.readline().split()
            values = np.loadtxt(path, skiprows=skip, ndmin=2)
            if values.shape[1] != len(header) or not np.isfinite(values).all():
                raise ValueError(f'Invalid comparison table: {path}')
            for column, name in enumerate(header):
                if name.endswith(suffix):
                    data[name[:-len(suffix)]] = (values[:, 0], values[:, column])
            if skip == 3:
                column = header.index('Fn_c' + suffix)
                data['THRUST'] = float(thrust[column])
                data['TORQUE'] = float(torque[column])
        if data:
            datasets[solver] = data
    if not datasets:
        raise ValueError('No comparison tables found; check case_specific_paths.py.')
    return datasets
