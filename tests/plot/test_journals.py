from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from reference_repos.eddyson.src.eddyson.plot.colors import colormap
from reference_repos.eddyson.src.eddyson.plot.figures import layout_paper_figure
from reference_repos.eddyson.src.eddyson.plot.journals import journal
from reference_repos.eddyson.src.eddyson.plot.style import style


def test_wes_dimensions_and_style_are_explicit_and_local():
    preset = journal("wes")
    assert preset["column_width"] == pytest.approx(241.8 / 72.27)
    assert preset["text_width"] == pytest.approx(503 / 72.27)
    before = deepcopy(dict(plt.rcParams))
    with style("wes", tex=False):
        assert plt.rcParams["font.size"] == 8
        assert not plt.rcParams["text.usetex"]
    assert dict(plt.rcParams) == before
    preset["rc_params"]["font.family"] = "changed"
    assert journal("wes")["rc_params"]["font.family"] == "serif"


def test_another_journal_can_be_added_as_a_separate_file(tmp_path, monkeypatch):
    from reference_repos.eddyson.src.eddyson.plot import journals

    (tmp_path / "example.yaml").write_text("dimensions: {text_width_pt: 500, column_width_pt: 230}\nfont_size: 9\n")
    monkeypatch.setattr(journals, "files", lambda package: tmp_path)
    assert journal("example")["font_size"] == 9
    with pytest.raises(ValueError):
        journal("../wes")


def test_asmuth_and_paper_layout_render_on_the_selected_canvas(tmp_path):
    preset = journal("wes")
    with style("wes", tex=False):
        fig, axes = plt.subplots(1, 2, squeeze=False)
        try:
            axes[0, 0].imshow(np.arange(9).reshape(3, 3), cmap=colormap())
            layout_paper_figure(fig, axes, width=preset["column_width"], aspect=1, height=.7)
            fig.savefig(tmp_path / "figure.png", dpi=60)
            assert fig.get_figwidth() == preset["column_width"]
        finally:
            plt.close(fig)
