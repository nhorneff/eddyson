"""Small adapters for callers migrating from the original utility names."""

from functools import wraps


def rename_keywords(function, names):
    """Retain old keyword spellings in a source project's compatibility module."""
    @wraps(function)
    def call(*args, **kwargs):
        translated = {}
        for key, value in kwargs.items():
            name = names.get(key, key)
            if name in translated:
                raise TypeError(f"Duplicate keyword after translating {key!r}")
            translated[name] = value
        return function(*args, **translated)

    return call
