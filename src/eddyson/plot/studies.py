"""Shared paper layouts for matched yaw/tilt parameter studies."""
import matplotlib.pyplot as plt
import numpy as np

from reference_repos.eddyson.src.eddyson.plot import settings as defaults
from reference_repos.eddyson.src.eddyson.plot.figures import layout_paper_figure


def stiffness_comparison_figures(groups, *, labels=None, quantity=None, rated=None, settings, layout_settings=None):
    """Wind columns at fixed yaw/tilt; radial curves or integrated stiffness bars."""
    plot_settings = defaults if layout_settings is None else layout_settings
    figures = []
    integrated = quantity is not None
    margins = settings.yawed_integrated_margins if integrated else settings.yawed_radial_margins
    gaps = settings.radial_gaps if integrated else settings.yawed_radial_gaps
    for group in groups:
        studies = group['studies']
        fig, axes = plt.subplots(1 if integrated else len(labels), len(studies), squeeze=False,
                                 sharex=not integrated, sharey=True if integrated else 'row', layout='none')
        for column, runs in enumerate(studies):
            if integrated:
                ax = axes[0, column]
                for index, (solver, color) in enumerate(settings.radial_solver_colors.items()):
                    values = [next(run[quantity] for run in runs if run['solver'] == solver and run['stiff'] == stiff)
                              for stiff in (False, True)]
                    bar_width = settings.axisymmetric_integrated_bar_width
                    ax.bar(np.arange(2) + (index - .5) * bar_width, values,
                           width=bar_width, color=color, label=solver)
                ax.set_xticks([0, 1], settings.yawed_integrated_labels)
                ax.set_axisbelow(True)
            else:
                for run in runs:
                    linestyle, stiffness = settings.yawed_stiffness_styles[run['stiff']]
                    for row, ax in enumerate(axes[:, column]):
                        ax.plot(run['span'], run['values'][:, row],
                                color=settings.radial_solver_colors[run['solver']], linestyle=linestyle,
                                label=f"{run['solver']} ({stiffness})")
            axes[0, column].set_title(f"{runs[0]['wind_speed']:g} m/s")
        for ax, label in zip(axes[:, 0], labels):
            ax.set_ylabel(label)
        for ax in axes.flat:
            ax.grid(axis='y' if integrated else 'both')
            ax.tick_params(axis='both', which='both', direction='in')
        if integrated:
            top = max(axes[0, 0].get_ylim()[1], rated * (1 + plt.rcParams['axes.ymargin']))
            axes[0, 0].set_yticks([rated])
            axes[0, 0].set_ylim(0, top)
        else:
            for ax in axes[-1]:
                ax.set_xlabel(settings.radial_xlabel)
        fig.suptitle(rf"Yaw = {group['yaw_in_deg']:g}$^\circ$, tilt = {group['tilt_in_deg']:g}$^\circ$")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center',
                   ncols=2, frameon=False)
        height = min(plot_settings.subplot_height,
                     (settings.radial_figure_width - margins['left'] - margins['right']
                      - (len(studies) - 1) * gaps['horizontal']) / len(studies)
                     * settings.radial_subplot_aspect)
        layout_paper_figure(fig, axes, width=settings.radial_figure_width, height=height,
                            aspect=settings.radial_subplot_aspect, margins=margins, gaps=gaps)
        figures.append(fig)
    return figures


def radial_angle_figures(groups, labels, *, settings, layout_settings=None):
    """One figure per study, one column per tested angle, both solvers overlaid."""
    plot_settings = defaults if layout_settings is None else layout_settings
    figures = []
    for group in groups:
        angles = sorted({pair['angle_deg'] for pair in group['pairs']})
        fig, axes = plt.subplots(len(labels), len(angles), squeeze=False, sharex=True, sharey='row', layout='none')
        for column, angle in enumerate(angles):
            for pair in (pair for pair in group['pairs'] if pair['angle_deg'] == angle):
                for key, solver in (('hawc2', 'HAWC2'), ('vf_al', 'VF-AL')):
                    run = pair[key]
                    for row, ax in enumerate(axes[:, column]):
                        ax.plot(run['span'], run['values'][:, row], label=solver,
                                color=settings.radial_solver_colors[solver],
                                linestyle=settings.yaw_tilt_solver_styles[solver])
            axes[0, column].set_title(rf'{angle:g}$^\circ$')
        for ax, label in zip(axes[:, 0], labels):
            ax.set_ylabel(label)
        for ax in axes.flat:
            ax.grid()
            ax.tick_params(axis='both', which='both', direction='in')
        for ax in axes[-1]:
            ax.set_xlabel(settings.radial_xlabel)
        parameter = settings.yaw_tilt_parameter_labels[group['parameter']]
        other = settings.yaw_tilt_parameter_labels[group['other_parameter']].lower()
        stiffness = settings.yaw_tilt_stiffness_labels[group['stiff']].lower()
        fig.suptitle(f"{parameter}, {stiffness}, {group['wind_speed']:g} m/s; "
                     rf"{other}={group['fixed_angle_deg']:g}$^\circ$")
        handles, names = axes[0, 0].get_legend_handles_labels()
        legend = dict(zip(names, handles))
        fig.legend(legend.values(), legend.keys(), loc='lower center', ncols=2, frameon=False)
        margins, gaps = settings.yaw_tilt_radial_margins, settings.yaw_tilt_radial_gaps
        height = min(plot_settings.subplot_height, (plot_settings.column_width - margins['left'] - margins['right']
                     - (len(angles) - 1) * gaps['horizontal']) / len(angles) * plot_settings.subplot_aspect)
        layout_paper_figure(fig, axes, width=plot_settings.column_width, height=height,
                            aspect=plot_settings.subplot_aspect, margins=margins, gaps=gaps)
        figures.append(fig)
    return figures


def integrated_angle_figure(groups, quantity, ylabel, rated, *, settings, layout_settings=None):
    """Group solver bars by angle, with yaw/tilt columns and wind/stiffness rows."""
    plot_settings = defaults if layout_settings is None else layout_settings
    parameters = [parameter for parameter in settings.yaw_tilt_parameter_labels
                  if any(group['parameter'] == parameter for group in groups)]
    variants = sorted({(group['wind_speed'], group['stiff']) for group in groups})
    lookup = {(group['wind_speed'], group['stiff'], group['parameter']): group for group in groups}
    fig, axes = plt.subplots(len(variants), len(parameters), squeeze=False, sharey=True, sharex='col', layout='none')
    for row, (wind, stiff) in enumerate(variants):
        for column, parameter in enumerate(parameters):
            group, ax = lookup[wind, stiff, parameter], axes[row, column]
            angles = sorted({pair['angle_deg'] for pair in group['pairs']})
            for index, (key, solver) in enumerate((('hawc2', 'HAWC2'), ('vf_al', 'VF-AL'))):
                values = [np.mean([pair[key][quantity] for pair in group['pairs'] if pair['angle_deg'] == angle])
                          for angle in angles]
                ax.bar(np.arange(len(angles)) + (index - .5) * settings.yaw_tilt_bar_width, values,
                       width=settings.yaw_tilt_bar_width, color=settings.radial_solver_colors[solver], label=solver)
            other = settings.yaw_tilt_parameter_labels[group['other_parameter']].lower()
            ax.set_title(f"{settings.yaw_tilt_parameter_labels[parameter]}, "
                         f"{settings.yaw_tilt_stiffness_labels[stiff].lower()}\n"
                         rf"{wind:g} m/s, {other}={group['fixed_angle_deg']:g}$^\circ$")
            ax.set_xticks(range(len(angles)), [f'{angle:g}' for angle in angles])
            ax.set_axisbelow(True)
            ax.grid(axis='y')
            ax.tick_params(axis='both', which='both', direction='in')
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax, parameter in zip(axes[-1], parameters):
        ax.set_xlabel(settings.yaw_tilt_parameter_labels[parameter] + r' [$^\circ$]')
    top = max(axes[0, 0].get_ylim()[1], rated * (1 + plt.rcParams['axes.ymargin']))
    axes[0, 0].set_yticks([rated])
    axes[0, 0].set_ylim(0, top)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncols=2, frameon=False)
    layout_paper_figure(fig, axes, width=plot_settings.column_width, height=plot_settings.subplot_height,
                        aspect=settings.yaw_tilt_integrated_aspect, margins=settings.yaw_tilt_integrated_margins,
                        gaps=settings.yaw_tilt_integrated_gaps)
    return fig, axes
