"""Evaluate a continuous PPO BC checkpoint with the author's SP/HR evaluator."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from examples.train_bc_policy import load_bc_policy
from pufferlib.pufferl import load_config, load_env
from pufferlib.ocean.benchmark.evaluator import Evaluator


class BCAdapter:
    def __init__(self, model, driver):
        self.model = model
        self.indices = [driver.lambda_obs_idx, driver.reward_veh_obs_idx,
                        driver.reward_offroad_obs_idx, driver.reward_goal_obs_idx]

    def forward_eval(self, observations, state=None):
        observations = observations.float().clone()
        observations[:, self.indices] = observations.new_tensor([0, -1, -1, 1])
        dist = self.model.get_action_dist_logits(observations)
        return dist, observations.new_zeros((observations.shape[0], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--map-dir', default='resources/drive/binaries/validation')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    map_dir = Path(args.map_dir).resolve()
    if not checkpoint.is_file() or not map_dir.is_dir():
        parser.error('checkpoint file and map directory must exist')
    # Reuse the project configuration without passing this script's flags to it.
    argv = sys.argv
    try:
        sys.argv = ['bc-eval']
        config = load_config('puffer_drive')
    finally:
        sys.argv = argv
    config['rnn_name'] = None
    config['train'].update(device=args.device, use_rnn=False)
    config['env'].update(action_type='continuous', dynamics_model='delta_local',
                         reg_mode='None', lambda_value=0., fix_lambdas=True,
                         fix_rewards=True, reward_vehicle_collision=-1.,
                         reward_offroad_collision=-1., reward_goal=1.,
                         seed=1, uses_memory=False, memory_size=0)
    config['eval'].update(map_dir=str(map_dir), backend='PufferEnv',
                          render_human_replay_eval=False, render_self_play_eval=False)
    evaluator = Evaluator(config)
    coverage = {}
    metadata = None
    for mode, cfg, attr, stats_attr in [
        ('human_replay', evaluator.hr_eval_config, 'hr_env', 'human_replay_stats'),
        ('self_play', evaluator.sp_eval_config, 'sp_env', 'self_play_stats'),
    ]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        env = load_env('puffer_drive', cfg)
        try:
            driver = env.driver_env
            model, metadata = load_bc_policy(
                str(checkpoint), obs_dim=driver.num_obs, input_size=128,
                max_partner_objects=driver.max_partner_objects,
                partner_features=driver.partner_features,
                max_road_objects=driver.max_road_objects,
                road_features=driver.road_features, ego_dim=driver.ego_features,
                hidden_size=512, output_sizes=[], device=args.device,
                action_type='continuous')
            setattr(evaluator, attr, env)
            evaluator.rollout(BCAdapter(model, driver), mode=mode)
            logs = getattr(evaluator, stats_attr)
            populated = [log for log in logs if log and log.get('n', 0) > 0]
            coverage[mode] = dict(scene_slots=len(logs), populated_scenes=len(populated),
                                  logged_agents=sum(log['n'] for log in populated))
        finally:
            env.close()
    result = dict(checkpoint=str(checkpoint),
                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  checkpoint_metrics=metadata, map_dir=str(map_dir),
                  map_constructor_seed=1, policy_rng_seed=42, environment_reset_seed=0,
                  policy_mode='stochastic', sim_steps=evaluator.sim_steps,
                  metrics=evaluator.collect_stats(), coverage=coverage)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
