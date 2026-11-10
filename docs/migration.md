# Migration notes

The shared code now lives in `src/eddyson`, grouped by responsibility:

| Folder | Contents |
| --- | --- |
| `config` | Safe YAML, caller-supplied validation, generic templates and schemas |
| `io` | VF, HAWC2 and EllipSys readers, JSON records, saved paths and cleanup |
| `flow` | Velocity, TKE, pressure, vorticity, Q, averaging and spectra |
| `plot` | Layouts, colormaps, journal presets, geometry and animations |
| `performance` | Timers, power traces, CPU/GPU meters and T2S/E2S metrics |

The source projects retain case definitions, model presets, native solver
configuration, placement rules, sweep selection, and executable analysis scripts.
Their reusable numerical and rendering work delegates to eddyson. Small import
adapters preserve old utility paths while current callers use the shared package.
eddyson does not import either application or a compiled solver binding.

## Working copies and branches

Both source repositories have a `refactor/eddyson` branch in a separate worktree:

- `../.eddyson_migration/dynamiksrunner`
- `../.eddyson_migration/wind_turbine_technology_and_aerodynamics`

The VAWT project is a folder in the second repository, so its branch applies to
that repository. The package is on `feature/package` in its normal checkout.
The source branches start from the committed heads present when work began:
`7d91981` for dynamiksrunner and `c4e11a8` for the teaching repository.

The original source checkouts, their branches, and their staged/unstaged edits
were left in place. In particular, pending aeroelastic changes, figure changes,
case settings, tests, and visualization assets were not folded into this refactor.
Those edits need to be reconciled with the new package before replacing the
original working copies. This was a deliberate choice to keep unfinished work
out of the migration commits. Some retired notebook-style scripts still reference
obsolete solver or test helpers from before this work; those need separate case
modernization before reuse.

## Journal presets

WES is selected explicitly with `journal("wes")` or `style("wes")`. Its current
503 pt text width, 241.8 pt column width, and 8 pt typography were carried over
from the existing projects. They are stored in `plot/journals/wes.yaml`.
Another journal can be added as another YAML file in that folder. Library
defaults remain independent of a journal; case colors and cameras remain in
the calling project. Spawned rotor renderers accept explicit style parameters.

## Decisions to review

- The generic YAML template describes analysis and output. It is not a complete
  runnable input for every solver. Applications retain their physical validation,
  presets, and native configuration translation, using shared YAML parsing.
- Native YAML/CSV/VTK fields and historical run-record fields retain their spelling. New Python names
  and generic templates are lowercase. `AGENTS.md` keeps its conventional name.
- Existing metadata readers support the runner's historical versions 1 and 2.
  New generic metadata/results records have their own version-1 schemas. The
  runner retains its version-2 record shape through a small metadata subclass.
- TKE means resolved fluctuation energy. Probe variances use VF's velocity-squared
  scaling. Instantaneous samples can use physical-time weights; no SGS energy is
  silently added.
- Pressure is not inferred from an ambiguous `rho` field. Native volume `rho` is
  already pressure-scaled; probe `rho` is density-scaled. Conversion requires the
  caller to identify the source and supply the appropriate physical unit ratio.
  These conventions were checked against the local VF C++ writers and samplers.
- CPU RAPL measures package energy, and NVIDIA telemetry measures selected device
  power. Those readings do not attribute energy exclusively to one process.
  Existing meter behavior was retained; no privileged hardware setup was changed.
- Restart cleanup is scoped to the caller's explicit data root. The application
  still chooses when to clear a run and what to retain. No simulation data was
  deleted during the migration.

## Verification

The completed checks cover 48 package tests against the installed wheel,
702 affected runner tests, and 58 VAWT tests. The wheel contains all modules,
schemas, templates, the Asmuth asset, and the journal presets. Two runner checks
specifically cover old flat folders containing both volumes and plane probes,
and the public snapshot/hub imports used by older scripts.


Checks cover analytic Q and vorticity, resolved TKE, pressure scaling, MPI-piece
discovery, YAML validation, atomic JSON, metadata lifecycle, cleanup boundaries,
power counters, journal layouts, cached snapshots, physical GIF timing, and the
adapted application workflows. Imports are tested with both source projects and
solver bindings blocked. The wheel is also built and tested separately from src.

The original runner tests had stale expectations for output cadence, display-label
case, and historical VF filenames. These failures were reproduced in the original
checkout before updating only their fixtures and expectations in the refactor
branch. Useful coverage was kept. Full native LES and licensed HAWC2 production
runs are outside this verification; the extraction is exercised through the
existing numerical, file-format, mocked-solver, and rendering regressions.

## Fixed animation color scales

`plot.colors.fixed_velocity_range` accepts a stream of speed arrays. It chooses
zero to the largest per-array 99th percentile or supplied reference speed, adds
5% headroom, and rounds upward to a readable tick bound. Nonfinite values are
ignored. A positive reference can supply the scale for empty Q surfaces; wholly
missing data without a reference is an error. A measured all-zero field uses 0..1.
Rare values above the robust upper limit saturate the colormap.

`plot.rotor.gif_velocity_range` samples up to five evenly spaced displayed
snapshots from every compared run, reading one at a time. It uses Q-surface
speeds for Q GIFs and the displayed slices for velocity GIFs. Call it once before
building frame jobs and pass the resulting pair as `velocity_range` to every
frame. Explicit numeric limits remain supported. The plane-animation pipeline
also computes one range per plane kind across the entire series, rather than
replacing the range while visiting successive timesteps.
