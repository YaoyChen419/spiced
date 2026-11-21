"""Visualize PPO/FastDSAC checkpoints; does not run or modify benchmark evaluation."""
import argparse
import os
from pathlib import Path
import random
import sys
import tempfile
import shutil
import json

import numpy as np
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--agent', choices=['ppo', 'fastdsac'], required=True)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--maps', type=Path, nargs='+', required=True, help='Specific .bin or CARLA .json files')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--carla', action='store_true')
p.add_argument('--steps', type=int, default=None)
p.add_argument('--scene-actors', type=int, default=32, help='0 replays all recorded background tracks')
p.add_argument('--mask-partner-padding', action='store_true')
p.add_argument('--device', default='cuda')
p.add_argument('--repeats', type=int, default=1)
p.add_argument('--seed', type=int, default=42, help='Policy sampling RNG seed; repeats increment this')
p.add_argument('--env-seed', type=int, default=1, help='Environment constructor seed; author default is 1')
p.add_argument('--lambda-value', type=float, default=0.0, help='PPO observation conditioning; FastDSAC requires 0')
p.add_argument('--mode', choices=['self_play', 'human_replay'], default='self_play')
p.add_argument('--view', choices=['follow', 'full'], default='follow',
               help='Author third-person follow camera, or full-scene top-down camera')
opt = p.parse_args()
if opt.repeats < 1 or (opt.steps is not None and opt.steps < 1):
    p.error('steps and repeats must be positive')
if not 0 <= opt.scene_actors <= 128:
    p.error('scene-actors must be 0 for full replay or between 1 and 128')
if opt.agent == 'fastdsac' and opt.lambda_value != 0:
    p.error('FastDSAC environment lambda must be 0')
root = Path.cwd().resolve()
checkpoint = opt.checkpoint.resolve(strict=True)
maps = [m.resolve(strict=True) for m in opt.maps]
output = opt.output.resolve()
output.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(root))
from pufferlib import pufferl
from pufferlib.pytorch import sample_logits
from pufferlib.ocean.drive.drive import load_map, RenderView, binding

sys.argv = [sys.argv[0]]
cfg = pufferl.load_config('puffer_drive')
cfg['load_model_path'] = str(checkpoint)
cfg['train']['device'] = opt.device
cfg['env'].update(action_type='continuous', dynamics_model='delta_local',
    lambda_value=opt.lambda_value, fix_lambdas=True, fix_rewards=True,
    reg_mode='None', num_maps=1, num_agents=1, render_mode=1,
    async_resets=False, termination_mode=0 if opt.carla else 1,
    max_scene_actors=opt.scene_actors, mask_partner_padding=opt.mask_partner_padding,
    control_mode='control_agents' if opt.mode == 'self_play' else 'control_sdc_only',
    sdc_controller='policy',
    non_sdc_controller='policy' if opt.mode == 'self_play' else 'replay',
    non_vehicle_controller='policy' if opt.mode == 'self_play' else 'replay',
    ini_file_path=str(root / 'pufferlib/config/ocean/drive.ini'))
steps = opt.steps or (300 if opt.carla else 90)
cfg['env']['episode_length'] = steps if opt.carla else 130
if opt.carla:
    cfg['env'].update(goal_speed=10.0, goal_behavior=1,
        goal_target_distance=30.0, resample_frequency=100000)
cfg['vec'] = dict(backend='PufferEnv', num_envs=1)
if opt.agent == 'fastdsac':
    cfg.update(agent='fastdsac', fastdsac_eval_mode='stochastic')
    cfg['env'].update(uses_memory=False, memory_size=0, capture_transitions=False)
else:
    cfg['env'].update(uses_memory=cfg['train']['use_rnn'],
        memory_size=cfg['train']['rollout_horizon'] if cfg['train']['use_rnn'] else 0)

policy = None
try:
    for m in maps:
        for repeat in range(opt.repeats):
            seed = opt.seed + repeat
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            dest = output / f'{opt.mode}_{m.stem}_seed{seed}'
            dest.mkdir()
            # Copy only render assets. Output folders must never link to source data.
            assets = dest / 'resources' / 'drive'
            assets.mkdir(parents=True)
            for asset in (root / 'pufferlib' / 'resources' / 'drive').glob('*.glb'):
                shutil.copy2(asset, assets / asset.name)
            os.chdir(dest)
            with tempfile.TemporaryDirectory(prefix='maps_', dir=dest) as tmp:
                target = Path(tmp) / 'map_000.bin'
                if m.suffix.lower() == '.json':
                    load_map(str(m), 0, str(target))
                else:
                    target.symlink_to(m)
                cfg['env']['map_dir'] = tmp
                cfg['env']['seed'] = opt.env_seed
                if opt.mode == 'self_play':
                    # Use the native selector to count one complete scene. A budget
                    # above MAX_AGENTS exposes its full count in offsets[1].
                    offsets, _, _ = binding.shared(
                        seed=opt.env_seed, map_dir=tmp, num_maps=1,
                        num_agents=binding.MAX_AGENTS + 1,
                        init_mode=0, control_mode=1, init_steps=cfg['env']['init_steps'],
                        sdc_controller=1, non_sdc_controller=1, non_vehicle_controller=1,
                        goal_behavior=cfg['env']['goal_behavior'],
                        goal_target_distance=cfg['env']['goal_target_distance'],
                        max_controlled_agents=cfg['env']['max_controlled_agents'],
                        max_scene_actors=opt.scene_actors)
                    cfg['env']['num_agents'] = int(offsets[1])
                else:
                    cfg['env']['num_agents'] = 1
                env = pufferl.load_env('puffer_drive', cfg)
                try:
                    driver = env.driver_env
                    if driver.num_envs != 1:
                        raise RuntimeError(f'Expected one complete scene, got {driver.num_envs}')
                    if driver.num_agents != cfg['env']['num_agents']:
                        raise RuntimeError('Controlled-agent count differs from requested scene count')
                    if policy is None:
                        if opt.agent == 'fastdsac':
                            from pufferlib.fast_dsac.policy import load_policy
                            policy = load_policy(cfg, env)
                        else:
                            policy = pufferl.load_policy(cfg, env, 'puffer_drive')
                        policy.eval()
                    ob, _ = env.reset(seed=0)
                    metadata = dict(mode=opt.mode, view=opt.view, map=str(m),
                                    checkpoint=str(checkpoint), seed=seed,
                                    scene_actors_limit=opt.scene_actors,
                                    mask_partner_padding=opt.mask_partner_padding,
                                    controlled_agents=driver.num_agents,
                                    controlled_ids=driver.get_global_agent_state()['id'].tolist())
                    (dest / 'render_metadata.json').write_text(json.dumps(metadata, indent=2))
                    print(json.dumps(metadata), flush=True)
                    state = {}
                    recurrent = getattr(policy, 'is_recurrent', cfg['train']['use_rnn'])
                    if recurrent:
                        n = env.observation_space.shape[0]
                        state = dict(lstm_h=torch.zeros(n, policy.hidden_size, device=opt.device),
                                     lstm_c=torch.zeros(n, policy.hidden_size, device=opt.device))
                    for _ in range(steps):
                        driver.render(env_idx=0, view_mode=(RenderView.AGENT_PERSP
                                      if opt.view == 'follow' else RenderView.FULL_SIM_STATE))
                        with torch.no_grad():
                            obs = torch.as_tensor(ob, dtype=torch.float32, device=opt.device)
                            if opt.agent == 'fastdsac':
                                action = policy.act(obs, state)
                            else:
                                logits, _ = policy.forward_eval(obs, state)
                                action, _, _ = sample_logits(logits)
                        action = np.clip(action.cpu().numpy().reshape(env.action_space.shape), -1, 1)
                        ob, _, _, truncated, _ = env.step(action)
                        if truncated.all():
                            break
                    driver.stop_recorder(0)
                finally:
                    env.close()
            print('Video directory:', dest, flush=True)
finally:
    os.chdir(root)
