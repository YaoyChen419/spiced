"""SwanLab-only transport for author BC metric payloads; no training logic."""
import json
import os
import shutil
import subprocess
import tempfile
import swanlab

_log_step = 0
Image = swanlab.Image


def start_run(config):
    global _log_step
    _log_step = 0
    dynamics = config['dynamics_model']
    directory = os.path.basename(config.get('map_dir', 'resources/drive/binaries/training'))
    run = swanlab.init(project='delta_bc_corl_26',
        experiment_name=f"{dynamics}_{directory}_{config['num_maps']}maps",
        tags=['bc_policy', dynamics], config=config)
    return run, swanlab.config


def log(data):
    global _log_step
    swanlab.log(data, step=_log_step)
    _log_step += 1


def log_video(path, caption):
    with tempfile.TemporaryDirectory() as directory:
        gif = os.path.join(directory, 'rollout.gif')
        subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-loop', '0', gif], check=True)
        log({'rollout_video': swanlab.Video(gif, caption=caption)})


def save_local_model(path, run):
    shutil.copy2(path, os.path.join(str(run.dir), os.path.basename(path)))


def log_summary(summary, run):
    with open(os.path.join(str(run.dir), 'bc_summary.json'), 'w') as file:
        json.dump(summary, file)
    swanlab.log(summary, step=_log_step - 1)


def finish():
    swanlab.finish()
