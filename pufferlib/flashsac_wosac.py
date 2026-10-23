"""Original WOSAC evaluator, loaded from a FlashSAC actor checkpoint in a subprocess."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def evaluate_checkpoint(checkpoint, result_path, config_path=None):
    from pufferlib.flashsac_checkpoint import read_checkpoint
    from pufferlib.flashsac_evaluation import FlashSACEvalPolicy
    from pufferlib.flashsac_models import build_actor
    from pufferlib.training_runtime import load_env
    from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

    _, saved = read_checkpoint(checkpoint)
    import torch
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.deterministic = saved['full_args']['train']['torch_deterministic']
    torch.backends.cudnn.benchmark = True
    args = json.loads(Path(config_path).read_text()) if config_path else copy.deepcopy(saved['full_args'])
    args['native_training'] = saved['full_args']['native_training']
    args['env']['termination_mode'] = 0
    args['env']['map_dir'] = args['eval']['map_dir']
    backend = args['eval']['backend']
    if backend != 'PufferEnv':
        raise ValueError('Original WOSAC evaluation supports only PufferEnv')
    args['vec'] = dict(backend=backend, num_envs=1)
    for key in ('init_mode', 'control_mode', 'init_steps', 'goal_behavior', 'goal_radius'):
        args['env'][key] = args['eval'][f'wosac_{key}']
    args['env']['num_agents'] = args['eval']['wosac_batch_size'] * 10
    args['env']['num_maps'] = args['eval']['wosac_scenario_pool_size']
    args['env']['capture_final_observations'] = False
    env = load_env('puffer_drive', args)
    try:
        actor = build_actor(env.driver_env, args['policy'], args['rnn'],
                            args['native_training']['agent'],
                            network=saved['full_args'].get('network', 'drive-lstm')).to(args['train']['device'])
        actor.load_state_dict(saved['model_state_dict'], strict=True)
        policy = FlashSACEvalPolicy(actor, env.single_action_space.shape[-1])
        # The original class owns trajectory collection and all realism formulas.
        frame = WOSACEvaluator(args).evaluate(args, env, policy)
        result = frame.mean().to_dict()
        result['total_num_agents'] = frame['num_agents_per_scene'].sum()
        result['total_unique_scenarios'] = frame.index.unique().shape[0]
        result['realism_meta_score_std'] = frame['realism_meta_score'].std()
        result = {key: value.item() if hasattr(value, 'item') else value for key, value in result.items()}
        Path(result_path).write_text(json.dumps(result))
    finally:
        env.close()


def run_checkpoint_wosac(checkpoint, args=None):
    with tempfile.TemporaryDirectory(prefix='flashsac-wosac-') as temporary:
        result = Path(temporary) / 'result.json'
        command = [sys.executable, '-m', 'pufferlib.flashsac_wosac',
                   '--checkpoint', str(Path(checkpoint).resolve()), '--result', str(result)]
        if args is not None:
            config = Path(temporary) / 'config.json'
            config.write_text(json.dumps(args))
            command.extend(('--config', str(config)))
        # Original platform timeout; no random-policy fallback or fake zero scores.
        subprocess.run(command, check=True, timeout=600)
        values = json.loads(result.read_text())
    names = {'realism_meta_score': 'realism_meta_score_mean',
             'realism_meta_score_std': 'realism_meta_score_std',
             'kinematic_metrics': 'kinematic_metrics', 'interactive_metrics': 'interactive_metrics',
             'map_based_metrics': 'map_based_metrics', 'ade': 'ade', 'min_ade': 'min_ade'}
    return {f'eval/wosac_{target}': values[source] for source, target in names.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--config')
    options = parser.parse_args()
    evaluate_checkpoint(options.checkpoint, options.result, options.config)
