"""Stream GIF frames with physical delays and atomic final replacement."""
from pathlib import Path
import numpy as np
from PIL import Image, GifImagePlugin
from reference_repos.eddyson.src.eddyson.plot.animation.gif import _quantize_gif_intervals_ms

def assemble_gif(frame_paths, output_file, times, speedup):
    """Copy runner GIF quantization: physical timing, looping, >=20 ms delays."""
    times = np.asarray(times, dtype=float)
    if (len(times) < 2 or len(times) != len(frame_paths) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(speedup) or speedup <= 0):
        raise ValueError("GIF needs matching frames, increasing physical times and a positive speedup")
    durations = _quantize_gif_intervals_ms((np.diff(times) / speedup).tolist(), minimum_ms=20)
    durations.append(durations[-1])
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(".gif.tmp")
    try:
        with temporary.open("wb") as stream:
            for index, (path, delay) in enumerate(zip(frame_paths, durations)):
                with Image.open(path) as source:
                    frame = source.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE)
                try:
                    if index == 0:
                        header, _ = GifImagePlugin.getheader(frame, info={"loop": 0})
                        for block in header:
                            stream.write(block)
                    for block in GifImagePlugin.getdata(frame, duration=delay, disposal=2, include_color_table=True):
                        stream.write(block)
                finally:
                    frame.close()
            stream.write(b";")
        temporary.replace(output_file)
    finally:
        temporary.unlink(missing_ok=True)
    return output_file
