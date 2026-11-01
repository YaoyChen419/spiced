"""Actor-only snapshot adapter around the original SPiCED evaluator."""
import copy
import multiprocessing as mp
from pathlib import Path
import tempfile
import traceback
import os
import random

import numpy as np
import torch

from pufferlib.training_runtime import load_env


class _CompletedEpisodeLogs:
    """Keep the first completed report per scene during one non-resetting rollout."""

    def __init__(self, env):
        self.env = env
        self.reports = [{} for _ in range(env.driver_env.num_envs)]

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        self.reports = [{} for _ in self.reports]
        return self.env.reset(*args, **kwargs)

    def step(self, actions, per_env_logs=False):
        result = self.env.step(actions, per_env_logs=per_env_logs)
        if not per_env_logs:
            return result
        infos = result[-1]
        if infos:
            if len(infos) != len(self.reports):
                raise RuntimeError('Evaluation scene log order/width changed')
            for index, info in enumerate(infos):
                if not self.reports[index] and info.get('n', 0) > 0:
                    self.reports[index] = dict(info)
        return (*result[:-1], [dict(info) for info in self.reports])


class FlashSACEvalPolicy:
    def __init__(self, actor, action_dim):
        from pufferlib.flashsac_models import _official_networks
        _official_networks()
        from flash_rl.agents.flashSAC.agent import _sample_flashsac_actions
        from flash_rl.agents.utils.network import Network
        self.actor = actor
        self.actor.eval().requires_grad_(False)
        self.recurrent = hasattr(actor, 'backbone')
        self.hidden_size = actor.backbone.hidden_size if self.recurrent else 0
        self.action_dim = action_dim
        self._sample_native = _sample_flashsac_actions
        self._head = Network(network=actor.head if self.recurrent else actor)

    @torch.no_grad()
    def sample_eval_actions(self, observations, state):
        if self.recurrent:
            features, updated = self.actor.backbone.step_features(observations, state)
            state['lstm_h'], state['lstm_c'] = updated['lstm_h'], updated['lstm_c']
        else:
            features = observations
        zero = torch.zeros((), dtype=torch.int32, device=features.device)
        # The official temperature=0 branch returns tanh(mean) before any noise RNG.
        _, actions, _, _ = self._sample_native(
            actor=self._head, observations=features, temperature=0.0,
            noise=features.new_zeros((len(features), self.action_dim)),
            cur_count=zero, cur_n=zero, zeta_cdf=features.new_empty(0))
        return actions


def _evaluation_worker(sender, args, weights, output_dir, project_dir):
    try:
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.deterministic = args['train']['torch_deterministic']
        torch.backends.cudnn.benchmark = True
        from pufferlib.flashsac_models import build_actor
        from pufferlib.ocean.benchmark.evaluator import Evaluator
        evaluator = Evaluator(args)
        results = {}
        policy = None
        for mode, flag, config_name, env_name, stats_name in (
            ('human_replay', 'human_replay_eval', 'hr_eval_config', 'hr_env', 'human_replay_stats'),
            ('self_play', 'self_play_eval', 'sp_eval_config', 'sp_env', 'self_play_stats'),
        ):
            if not args['eval'][flag]:
                continue
            folder = Path(output_dir) / mode
            folder.mkdir()
            # Original renderer resolves its read-only assets under resources/.
            (folder / 'resources').symlink_to(Path(project_dir) / 'resources', target_is_directory=True)
            os.chdir(folder)
            config = getattr(evaluator, config_name)
            config['env']['capture_final_observations'] = False
            env = load_env('puffer_drive', config)
            # Run through the configured environment horizon, not the original
            # evaluator's shorter 90-step loop. Early-completed scenes are
            # captured once so destructive per-step log reads cannot lose them.
            evaluator.sim_steps = max(evaluator.sim_steps, env.driver_env.episode_length)
            setattr(evaluator, env_name, _CompletedEpisodeLogs(env))
            try:
                if policy is None:
                    driver = getattr(env, 'driver_env', env)
                    actor = build_actor(driver, args['policy'], args['rnn'],
                                        args['native_training']['agent'],
                                        network=args.get('network', 'drive-lstm')).to(args['train']['device'])
                    actor.load_state_dict(weights, strict=True)
                    policy = FlashSACEvalPolicy(actor, env.single_action_space.shape[-1])
                evaluator.rollout(policy, mode=mode)
                results[mode] = getattr(evaluator, stats_name)
            finally:
                try:
                    env.driver_env.stop_recorder(0)
                finally:
                    env.close()
        sender.send(('ok', results))
    except BaseException:
        sender.send(('error', traceback.format_exc()))
    finally:
        sender.close()


def _evaluate_snapshot(args, weights, logger, agent_steps, epoch):
    """No training env/RNG/replay/state crosses the spawn boundary."""
    from pufferlib.ocean.benchmark.evaluator import Evaluator
    config = copy.deepcopy(args)
    project_dir = Path.cwd()
    # Absolute dataset paths allow isolated video output directories without changing maps.
    for section in ('env', 'eval'):
        config[section]['map_dir'] = str(Path(config[section]['map_dir']).resolve())
    context = mp.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    with tempfile.TemporaryDirectory(prefix='spiced-flashsac-eval-') as output_dir:
        process = context.Process(target=_evaluation_worker,
                                  args=(sender, config, weights, output_dir, str(project_dir)))
        try:
            process.start()
            sender.close()
            while not receiver.poll(1.0):
                if not process.is_alive():
                    raise RuntimeError(f'Evaluation worker exited without results: {process.exitcode}')
            status, payload = receiver.recv()
            process.join()
            if status != 'ok':
                raise RuntimeError(f'Platform evaluation failed:\n{payload}')
            evaluator = Evaluator(config, logger)
            evaluator.human_replay_stats = payload.get('human_replay')
            evaluator.self_play_stats = payload.get('self_play')
            stats = evaluator.collect_stats()
            # Keep the project's scene-mean evaluation convention. Export
            # offroad alongside its existing score/collision metrics.
            for mode, prefix in (('human_replay', 'hr'), ('self_play', 'sp')):
                populated = [row for row in (payload.get(mode) or [])
                             if row and row.get('n', 0) > 0 and 'offroad_rate' in row]
                if populated:
                    stats[f'eval/{prefix}_offroad_rate'] = float(
                        np.mean([row['offroad_rate'] for row in populated]))
            for mode, flag, score in (
                ('human_replay', 'human_replay_eval', 'eval/hr_score'),
                ('self_play', 'self_play_eval', 'eval/sp_score'),
            ):
                if config['eval'][flag]:
                    if score not in stats:
                        raise RuntimeError(f'Original evaluator produced no valid {mode} statistics')
                    render = config['eval'][f'render_{mode}_eval']
                    if render:
                        if hasattr(logger, 'swanlab'):
                            videos = [logger.video(path, f'scene_{path.stem}_epoch_{epoch}_select_{evaluator.render_select_mode}')
                                      for path in sorted((Path(output_dir) / mode).glob('*.mp4'))]
                            if videos:
                                logger.log({f'render/{mode}': videos}, agent_steps)
                        else:
                            evaluator.log_videos(mode, epoch, video_dir=str(Path(output_dir) / mode),
                                                 step=agent_steps)
            return stats
        finally:
            receiver.close()
            sender.close()
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()


def evaluate_weights(args, weights, logger, agent_steps, epoch):
    # Protect parent RNGs as well, including possible lazy logger/evaluator imports.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            return _evaluate_snapshot(args, weights, logger, agent_steps, epoch)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def evaluate_platform(args, actor, logger, agent_steps, epoch):
    weights = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
    return evaluate_weights(args, weights, logger, agent_steps, epoch)
