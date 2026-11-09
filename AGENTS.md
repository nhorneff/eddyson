# Working on eddyson

Keep this package easy to read. Prefer familiar names, explicit arguments, and
short modules with one clear responsibility. A helper is useful when it removes
repetition or gives an important calculation a name; avoid adding layers just to
wrap a few straightforward lines.

Use lowercase names with underscores for our files, folders, functions, variables,
and constants. Keep external API names and file-format fields as they are. This
file keeps the conventional AGENTS.md name so coding agents can find it.

The package lives in src/eddyson. Configuration belongs in config, readers and
writers in io, numerical analysis in flow, figures in plot, and measurements in
performance. Pass paths and settings into functions. Do not import a runner,
study, or case, and do not discover a neighbouring repository from __file__.

Keep journal dimensions and typography in plot/journals. Add another journal as
a separate preset. Case labels, colors, cameras, and analysis windows belong to
the calling project. Applying a plotting style must be an explicit action.

Keep optional dependencies inside the modules that need them. Reading YAML or
JSON must work without a solver installation, VTK, or a GPU. Be clear about
physical units, averaging conventions, and the scope of energy measurements.
Unknown or unmeasured results should stay unavailable rather than become zero.

Put tests in tests, grouped by subject. Test numerical behavior, file-format
boundaries, and failure handling. Store generated test output in ignored folders.
Examples that plot figures should use #%% cells with a short description below
each cell. The readme is only for installation; explain APIs in docstrings and
examples, and record migration decisions in docs.

Preserve existing user edits and historical data formats. Check the affected
behavior, then make small commits with one clear purpose. Never commit raw
simulation output or unrelated changes.

