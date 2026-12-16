#%%
# Imports and a caller-owned output directory
from pathlib import Path

from reference_repos.eddyson.src.eddyson.config.yaml import read_yaml, template, write_yaml
from reference_repos.eddyson.src.eddyson.io.metadata import run_metadata
from reference_repos.eddyson.src.eddyson.io.results import write_results
from reference_repos.eddyson.src.eddyson.performance.timer import timer

directory = Path("data/post/example")
config = read_yaml(template())

#%%
# Save the exact configuration and a completed run record
write_yaml(directory / "config.yaml", config)
timing = timer()
with run_metadata(directory / "meta.json", config, solver="example", run_id="example", scope="analysis") as metadata:
    with timing.time("analysis"):
        values = {"mean_velocity": 8.0}
    metadata.complete({}, {"time_to_solution_seconds": sum(timing.samples["analysis"])})

#%%
# Save results with their physical units
write_results(directory / "results.json", values, units={"mean_velocity": "m/s"})
timing.write(directory / "timings.json")
