#%%
# Read a native VF snapshot selected by the caller
from pathlib import Path

from reference_repos.eddyson.src.eddyson.io.virtualfluids import snapshot_files, read_snapshot, pressure
from reference_repos.eddyson.src.eddyson.flow.fields import compute_qcriterion_field, compute_turbulent_kinetic_energy
from reference_repos.eddyson.src.eddyson.io.results import write_results

directory = Path("data/raw/example")
level, snapshots = snapshot_files(directory)
step = max(snapshots)
field = read_snapshot(snapshots[step])

#%%
# Calculate Q after merging all MPI pieces
field = compute_qcriterion_field(field)
pressure_pa = pressure(field)

#%%
# Calculate resolved TKE when saved component variances are available
# Plane-probe variances are vx_var/vy_var/vz_var, in m²/s².
# For a sequence of instantaneous vectors, use tke_from_samples instead.
variance_names = ("vx_var", "vy_var", "vz_var")
if all(name in field.point_data for name in variance_names):
    field["tke"] = compute_turbulent_kinetic_energy(*(field[name] for name in variance_names))

#%%
# Store a compact result summary
write_results("data/post/example/flow.json",
              {"step": step, "level": level, "mean_pressure": float(pressure_pa.mean())},
              units={"mean_pressure": "Pa"}, sources=snapshots[step])
