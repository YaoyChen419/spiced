"""Optional SwanLab logging adapter; no training or environment state."""
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


class SwanLabLogger:
    def __init__(self, args):
        import swanlab

        self.swanlab = swanlab
        self.run_id = uuid4().hex[:8]
        self.run = swanlab.init(
            project=args["swanlab_project"], name=args.get("swanlab_run_name"),
            group=args.get("swanlab_group"), config=args,
            tags=[args["tag"]] if args.get("tag") is not None else [],
            id=self.run_id, resume="never")

    def log(self, logs, step):
        self.run.log(logs, step=step)

    def histogram(self, values):
        import numpy as np
        from pyecharts.charts import Bar

        counts, edges = np.histogram(values, bins=64)
        chart = Bar().add_xaxis([
            f"{left:.6g}–{right:.6g}" for left, right in zip(edges[:-1], edges[1:])])
        chart.add_yaxis("count", counts.tolist())
        return self.swanlab.ECharts(chart)

    def log_video(self, key, path, caption, step):
        import subprocess

        # Reuse the renderer's ffmpeg; no optional imageio video backend.
        # SDK 0.10.x accepts GIF only and owns its bytes before cleanup.
        with TemporaryDirectory(prefix="ppo_swanlab_video_") as directory:
            gif = Path(directory) / "video.gif"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                            "-i", str(path), "-loop", "0", str(gif)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.log({key: self.swanlab.Video(str(gif), caption=caption)}, step)

    def checkpoint(self, *paths):
        for path in paths:
            path = Path(path).resolve()
            self.run.save(str(path), base_path=str(path.parent), policy="now")

    def close(self, model_path):
        self.checkpoint(model_path)
        self.run.finish()
