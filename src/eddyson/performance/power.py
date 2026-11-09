"""Align saved power samples on their shared physical coverage."""
import numpy as np

def power_statistics(traces):
    """Align repetitions on wall time within their common coverage, without extrapolation."""
    curves, finish_times = [], {}
    for blade in ('flexible', 'stiff'):
        blade_traces = [trace for trace in traces if trace['blade'] == blade]
        if not blade_traces:
            continue
        # Each repetition contributes one finish time, independent of component count.
        finishes = {trace['repeat']: trace['finish_time'] for trace in blade_traces}
        values = np.array(list(finishes.values()))
        finish_times[blade] = dict(mean=values.mean(), std=values.std(ddof=1 if len(values) > 1 else 0))
        for component in ('cpu', 'gpu'):
            group = [trace for trace in blade_traces if trace['component'] == component]
            if not group:
                continue
            start = max(trace['time'][0] for trace in group)
            stop = min(trace['time'][-1] for trace in group)
            if start > stop:
                raise ValueError(f'No shared time range for {blade} {component}')
            # Use actual sample times inside the common coverage; interpolate between measured points only.
            time = np.unique(np.concatenate([trace['time'] for trace in group]))
            time = time[(time >= start) & (time <= stop)]
            power = np.array([np.interp(time, trace['time'], trace['power']) for trace in group])
            curves.append(dict(blade=blade, component=component, time=time, mean=power.mean(axis=0),
                               std=power.std(axis=0, ddof=1 if len(group) > 1 else 0), count=len(group)))
    return curves, finish_times
