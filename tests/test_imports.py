from pathlib import Path
import subprocess
import sys
import textwrap


def test_package_imports_without_source_projects_or_solver_bindings(tmp_path):
    script = textwrap.dedent('''
        import importlib
        import importlib.abc
        import pkgutil
        import sys

        class blocked(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('dynamiksrunner', 'virtualfluids', 'pyfluids', 'dynamiks', 'wiFI'):
                    raise ImportError('Solver projects are deliberately unavailable')

        sys.meta_path.insert(0, blocked())
        import matplotlib
        matplotlib.use('svg')
        from matplotlib import pyplot as plt
        plt.rcParams['font.size'] = 13
        import eddyson
        for module in pkgutil.walk_packages(eddyson.__path__, 'eddyson.'):
            importlib.import_module(module.name)
        assert matplotlib.get_backend().lower() == 'svg'
        assert plt.rcParams['font.size'] == 13
    ''')
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, capture_output=True, text=True)


def test_core_io_does_not_require_optional_plotting_or_hawc2(tmp_path):
    script = textwrap.dedent('''
        import importlib.abc
        import sys
        class blocked(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('matplotlib', 'pyvista', 'scipy', 'wetb', 'pandas'):
                    raise ImportError('Optional dependency is deliberately unavailable')
        sys.meta_path.insert(0, blocked())
        from eddyson.config.yaml import read_yaml
        from eddyson.io.json import write_json
        from eddyson.io.metadata import run_metadata
        from eddyson.io.results import write_results
        from eddyson.performance.cpu import cpu_energy_meter
        from eddyson.performance.gpu import gpu_energy_meter
        from eddyson.flow.fields import compute_turbulent_kinetic_energy
        assert read_yaml('name: example') == {'name': 'example'}
    ''')
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, capture_output=True, text=True)
