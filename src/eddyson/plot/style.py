"""Apply plotting settings explicitly, optionally for a named journal."""

from contextlib import contextmanager

from . import settings
from .journals import journal


def parameters(journal_name=None, *, tex=None):
    params = dict(settings.rc_params)
    if journal_name is not None:
        preset = journal(journal_name)
        params.update(preset["rc_params"])
        for key in ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize",
                    "ytick.labelsize", "legend.fontsize", "legend.title_fontsize",
                    "figure.titlesize", "figure.labelsize"):
            params[key] = preset["font_size"]
    if tex is not None:
        params["text.usetex"] = tex
    return params


@contextmanager
def style(journal_name=None, *, tex=None):
    import matplotlib.pyplot as plt

    with plt.rc_context(parameters(journal_name, tex=tex)):
        yield
