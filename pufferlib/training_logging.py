"""Original SPiCED loggers shared without importing the PPO learner."""
import os
import time
import pufferlib

class NoLogger:
    def __init__(self, args):
        self.run_id = str(int(100 * time.time()))

    def log(self, logs, step):
        pass

    def close(self, model_path):
        pass

    def finish(self):
        """Finish a metrics-only run without fabricating a model artifact."""
        pass


class NeptuneLogger:
    def __init__(self, args, load_id=None, mode="async"):
        import neptune as nept

        neptune_name = args["neptune_name"]
        neptune_project = args["neptune_project"]
        neptune = nept.init_run(
            project=f"{neptune_name}/{neptune_project}",
            capture_hardware_metrics=False,
            capture_stdout=False,
            capture_stderr=False,
            capture_traceback=False,
            with_id=load_id,
            mode=mode,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.run_id = neptune._sys_id
        self.neptune = neptune
        for k, v in pufferlib.unroll_nested_dict(args):
            neptune[k].append(v)

    def log(self, logs, step):
        for k, v in logs.items():
            self.neptune[k].append(v, step=step)

    def close(self, model_path):
        self.neptune["model"].track_files(model_path)
        self.neptune.stop()

    def download(self):
        self.neptune["model"].download(destination="artifacts")
        return f"artifacts/{self.run_id}.pt"

    def finish(self):
        """Finish a metrics-only run without fabricating a model artifact."""
        self.neptune.stop()


class SwanLabLogger:
    """Direct optional backend; file uploads require private deployment."""
    def __init__(self, args):
        import swanlab

        self.swanlab = swanlab
        self.save_files = args.get('swanlab_save_files', False)
        self.run = swanlab.init(project=args['swanlab_project'],
                                experiment_name=args.get('swanlab_run_name'),
                                group=args.get('swanlab_group'), config=args,
                                tags=[args['tag']] if args.get('tag') else [])
        self.run_id = self.run.id
        if not self.save_files:
            print('[FlashSAC] SwanLab checkpoint upload disabled; complete checkpoints remain local')

    def log(self, logs, step):
        self.run.log(logs, step=step)

    def video(self, path, caption):
        from pathlib import Path
        import imageio.v2 as imageio

        path = Path(path)
        gif = path.with_suffix('.swanlab.gif')
        with imageio.get_reader(str(path)) as reader:
            fps = reader.get_meta_data().get('fps', 15)
            with imageio.get_writer(str(gif), mode='I', duration=1000 / fps, loop=0) as writer:
                for frame in reader:
                    writer.append_data(frame)
        return self.swanlab.Video(str(gif), caption=caption)

    def checkpoint(self, path):
        from pathlib import Path

        if not self.save_files:
            return
        path = Path(path).resolve()
        sidecar = path.with_suffix('.flashsac')
        if not sidecar.is_dir():
            raise ValueError('Complete FlashSAC checkpoint sidecar is missing')
        for pattern in (path.name, f'{sidecar.name}/**/*', 'trainer_state.pt'):
            self.run.save(pattern, base_path=str(path.parent), policy='now')

    def close(self, model_path):
        pass  # Checkpoints are published at save time; finish follows environment shutdown.

    def finish(self, success=False):
        self.run.finish(state='success' if success else 'crashed',
                        error=None if success else 'FlashSAC execution or environment shutdown failed')


class WandbLogger:
    def __init__(self, args, load_id=None, resume="allow"):
        import wandb

        run_name = args.get("wandb_run_name", None)
        wandb.init(
            id=load_id,
            name=run_name,
            project=args["wandb_project"],
            group=args["wandb_group"],
            allow_val_change=True,
            save_code=False,
            resume=resume,
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.wandb = wandb
        self.run_id = wandb.run.id

    def log(self, logs, step):
        self.wandb.log(logs, step=step)

    def close(self, model_path):
        artifact = self.wandb.Artifact(self.run_id, type="model")
        artifact.add_file(model_path)
        self.wandb.run.log_artifact(artifact)
        self.wandb.finish()

    def download(self):
        artifact = self.wandb.use_artifact(f"{self.run_id}:latest")
        data_dir = artifact.download()
        model_file = max(os.listdir(data_dir))
        return f"{data_dir}/{model_file}"

    def finish(self):
        """Finish a metrics-only run without fabricating a model artifact."""
        self.wandb.finish()
