from reference_repos.eddyson.src.eddyson.performance.cpu import cpu_energy_meter


def make_zone(root, name, energy_uj, maximum_uj=1_000):
    zone = root / name
    zone.mkdir()
    (zone / "energy_uj").write_text(str(energy_uj))
    (zone / "max_energy_range_uj").write_text(str(maximum_uj))
    return zone


def test_cpu_energy_meter_sums_packages_and_handles_counter_wrap(tmp_path):
    first = make_zone(tmp_path, "intel-rapl:0", 900)
    second = make_zone(tmp_path, "intel-rapl:1", 100)
    subdomain = make_zone(first, "intel-rapl:0:0", 500)

    meter = cpu_energy_meter(tmp_path, sample_interval_s=60).start()
    (first / "energy_uj").write_text("100")
    (second / "energy_uj").write_text("400")
    (subdomain / "energy_uj").write_text("900")

    assert meter.stop() == 500 / 3_600_000_000_000


def test_cpu_energy_meter_requires_package_counters(tmp_path):
    try:
        cpu_energy_meter(tmp_path)
    except RuntimeError as error:
        assert "No CPU RAPL energy counters" in str(error)
    else:
        raise AssertionError("Missing RAPL counters should be rejected")


def test_permission_denied_uses_sudo_and_preserves_energy_result(tmp_path, monkeypatch):
    from pathlib import Path
    from reference_repos.eddyson.src.eddyson.performance import cpu as e2s_cpu

    zone = make_zone(tmp_path, "intel-rapl:0", 100)
    read_text = Path.read_text
    calls = []

    def protected_read(path, *args, **kwargs):
        if path.name == "energy_uj":
            raise PermissionError("restricted counter")
        return read_text(path, *args, **kwargs)

    def sudo_read(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 10
        return read_text(Path(command[-1]))

    monkeypatch.setattr(Path, "read_text", protected_read)
    monkeypatch.setattr(e2s_cpu.shutil, "which", lambda name: "/usr/bin/sudo")
    monkeypatch.setattr(e2s_cpu.subprocess, "check_output", sudo_read)
    meter = cpu_energy_meter(tmp_path, sample_interval_s=60).start()
    (zone / "energy_uj").write_text("400")
    assert meter.stop() == 300 / 3_600_000_000_000
    assert calls == [["/usr/bin/sudo", "-n", "cat", str(zone / "energy_uj")]] * 2


def test_sudo_failure_and_opt_out_report_access_problem(tmp_path, monkeypatch):
    import subprocess
    import pytest
    from pathlib import Path
    from reference_repos.eddyson.src.eddyson.performance import cpu as e2s_cpu

    make_zone(tmp_path, "intel-rapl:0", 100)
    meter = cpu_energy_meter(tmp_path)
    calls = []

    def denied_read(path):
        raise PermissionError("restricted counter")

    def denied_sudo(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command, stderr="password required")

    monkeypatch.setattr(Path, "read_text", denied_read)
    monkeypatch.setattr(e2s_cpu.shutil, "which", lambda name: "/usr/bin/sudo")
    monkeypatch.setattr(e2s_cpu.subprocess, "check_output", denied_sudo)
    for enabled in (True, False):
        meter.allow_sudo_fallback = enabled
        with pytest.raises(RuntimeError, match="Grant this user read access"):
            meter.start()
    assert len(calls) == 1


def test_flat_subdomains_are_excluded(tmp_path):
    make_zone(tmp_path, "intel-rapl:0", 100)
    make_zone(tmp_path, "intel-rapl:0:0", 500)
    meter = cpu_energy_meter(tmp_path)
    assert len(meter._max_energy_uj) == 1
