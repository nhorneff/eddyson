import json

import numpy as np
import pytest

from eddyson.config.yaml import dump_yaml, find_value, flatten, read_yaml, template
from eddyson.config.yaml import validate
from eddyson.config.schema import schema
from eddyson.io.files import remove_directory, remove_directory_contents
from eddyson.io.json import read_json, write_json
from eddyson.io.metadata import read_run_metadata, run_metadata
from eddyson.io.results import read_results, write_results


def test_yaml_preserves_groups_and_rejects_duplicate_or_unsafe_keys():
    values = {"first": {"method": "a"}, "second": {"method": "b"}}
    assert read_yaml(dump_yaml(values)) == values
    assert flatten(values) == {"first.method": "a", "second.method": "b"}
    with pytest.raises(ValueError, match="Expected one"):
        find_value(values, "method")
    for text in ("group: {key: 1, key: 2}", "!!python/object:object {}", "[]"):
        with pytest.raises(ValueError):
            read_yaml(text)
    assert read_yaml(template())["plot"]["journal"] == "wes"


def test_failed_json_serialization_preserves_previous_file(tmp_path):
    path = tmp_path / "record.json"
    write_json(path, {"value": np.int64(2), "path": tmp_path, "array": np.arange(2)})
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_json(path, {"value": float("nan")})
    assert path.read_bytes() == before
    assert read_json(path)["array"] == [0, 1]


def test_metadata_records_completion_and_failure(tmp_path):
    path = tmp_path / "meta.json"
    with run_metadata(path, "name: example", solver="example", run_id="one", scope="run") as record:
        record.complete({"duration_s": 2}, {"time_to_solution_seconds": 3})
    assert read_run_metadata(tmp_path)["time_to_solution_seconds"] == 3
    assert read_run_metadata(tmp_path)["energy_to_solution_kwh"] is None
    with pytest.raises(RuntimeError):
        with run_metadata(path, {}, solver="example", run_id="two", scope="run"):
            raise RuntimeError("failed step")
    assert read_json(path)["run"]["status"] == "failed"


def test_results_roundtrip(tmp_path):
    path = tmp_path / "results.json"
    write_results(path, {"tke": np.array([1., 2.])}, units={"tke": "m^2/s^2"}, sources=[tmp_path])
    assert read_results(path)["values"]["tke"] == [1., 2.]
    validate(read_results(path), schema("results"))


def test_generic_templates_validate_and_metadata_captures_a_detached_input(tmp_path):
    validate(read_yaml(template()), schema())
    values = {"solver": {"method": "example"}}
    record = run_metadata(tmp_path / "meta.json", values, solver="example", run_id="one", scope="run")
    values["solver"]["method"] = "changed"
    assert record.record["config"]["solver"]["method"] == "example"
    validate(record.record, schema("metadata"))


def test_cleanup_stays_inside_selected_run_and_retains_requested_files(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "keep.json").write_text("{}")
    (run / "old.vtu").touch()
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (run / "link").symlink_to(sibling, target_is_directory=True)
    remove_directory_contents(run, tmp_path, keep=["keep.json"])
    assert list(run.iterdir()) == [run / "keep.json"]
    assert sibling.is_dir()
    for target in (tmp_path, tmp_path.parent, run / ".." / "sibling"):
        with pytest.raises(ValueError):
            remove_directory(target, tmp_path)
