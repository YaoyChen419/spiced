"""Platform tool adapters; no algorithm or observation computations."""
from copy import deepcopy
from functools import partial
from pathlib import Path
import shutil

import pufferlib


def download_checkpoint(config):
    """Read an existing model without initializing or resuming a training run."""
    if bool(config.get("wandb")) == bool(config.get("neptune")):
        raise ValueError("load_id requires exactly one of --wandb or --neptune")
    if config.get("wandb"):
        import wandb

        name = config["load_id"]
        if "/" not in name:
            name = f"{config['wandb_project']}/{name}"
        if ":" not in name:
            name += ":latest"
        artifact = wandb.Api().artifact(name, type="model")
        root = Path(artifact.download()).resolve()
        files = list(root.rglob("*.pt"))
        if len(files) != 1:
            raise ValueError("A FastDSAC model artifact must contain exactly one unified .pt checkpoint")
        return str(files[0])
    from pufferlib.pufferl import NeptuneLogger

    logger = NeptuneLogger(config, config["load_id"], mode="read-only")
    try:
        return logger.download()
    finally:
        logger.neptune.stop()


def export(config, *, path=None, silent=False, vecenv=None, policy=None):
    from .checkpoint import read_checkpoint, resolve_path

    if policy is not None:
        raise pufferlib.APIUsageError("FastDSAC export requires its saved unified checkpoint")
    source = Path(resolve_path(config))
    destination = Path(path) if path is not None else source.with_name(source.stem + "_export.pt")
    if destination.suffix != ".pt":
        raise pufferlib.APIUsageError("FastDSAC exports .pt for FastDSACPolicy/eval; the fixed browser C network cannot consume Gaussian/LSTM .bin weights")
    read_checkpoint(source)
    if destination.resolve() != source.resolve():
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep normalization, memory metadata and native tensors byte for byte.
        with destination.open("xb") as output, source.open("rb") as input_file:
            shutil.copyfileobj(input_file, output)
    if not silent:
        print(f"FastDSAC checkpoint export: {destination.resolve()} (Python inference/evaluation)")
    return str(destination.resolve())


def autotune(env_name, config, *, vecenv=None, policy=None):
    if vecenv is not None or policy is not None:
        raise pufferlib.APIUsageError("Autotune owns its temporary environments and uses sampled actions")
    from pufferlib.ocean import env_creator
    from pufferlib import vector
    from .train import _configuration

    native, projected, _, _ = _configuration(env_name, config)
    count = projected["vec"]["num_envs"]
    if type(count) is not int or count <= 0:
        raise ValueError("vec.num_envs must be a positive integer")
    environment = dict(projected["env"], seed=native.seed)
    creator = partial(env_creator(env_name), **environment)
    # Keep the same environment count: optimize backend/workers, never async pools.
    return vector.autotune(creator, batch_size=count, max_envs=count, full_batch=True)


def sanity_config(config, directory, name):
    result = deepcopy(config)
    if result["eval"].get("wosac_realism_eval"):
        raise ValueError("Single sanity maps do not define a WOSAC dataset; disable WOSAC for sanity and evaluate it separately on valid multi-scene data")
    result["eval"].update(map_dir=str(directory), num_eval_maps=1)
    result["wandb_run_name"] = name
    result["fastdsac_sanity"] = {"map": name, "score": "environment/score"}
    return result
