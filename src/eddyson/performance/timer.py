"""Wall-clock timing with explicit scopes and JSON output."""

from contextlib import contextmanager
from time import perf_counter

from reference_repos.eddyson.src.eddyson.io.json import write_json


class timer:
    def __init__(self):
        self.samples = {}

    @contextmanager
    def time(self, name):
        started = perf_counter()
        try:
            yield
        finally:
            self.samples.setdefault(name, []).append(perf_counter() - started)

    def write(self, path):
        return write_json(path, self.samples)
