"""Real C-binding regression: final observations must be an independent side channel."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pufferlib.ocean.drive.drive import Drive, save_map_binary

ROOT = Path(__file__).resolve().parents[1]


class FinalObservationTests(unittest.TestCase):
    def run_environment(self, folder, capture, **overrides):
        options = dict(map_dir=str(folder), num_agents=2, num_maps=3, seed=17,
                       episode_length=7, termination_mode=0, resample_frequency=0,
                       action_type='continuous', dynamics_model='delta_local',
                       ini_file_path=str(ROOT / 'pufferlib/config/ocean/drive.ini'),
                       goal_behavior=0, goal_radius=.01, collision_behavior=0,
                       offroad_behavior=0, obs_partner_noise_pos=.1,
                       obs_partner_noise_speed=.1, capture_final_observations=capture)
        options.update(overrides)
        env = Drive(**options)
        try:
            rows = []
            obs, _ = env.reset(seed=42)
            rows.append((obs.copy(), env.rewards.copy(), env.terminals.copy(),
                         env.truncations.copy(), copy.deepcopy(env.get_global_agent_state()), []))
            for _ in range(21):
                action = np.zeros(env.actions.shape, dtype=np.float32)
                action.reshape(-1, 3)[:, 0] = .05
                obs, reward, terminal, truncated, info = env.step(action)
                rows.append((obs.copy(), reward.copy(), terminal.copy(), truncated.copy(),
                             copy.deepcopy(env.get_global_agent_state()), copy.deepcopy(info)))
            return rows
        finally:
            env.close()

    def paired(self, **options):
        with tempfile.TemporaryDirectory(prefix='drive-final-observation-') as tmp:
            folder = Path(tmp)
            scenario = json.loads((ROOT / 'resources/drive/sanity/sanity_jsons/two_agent_forward_goal_in_front.json').read_text())
            scenario['scenario_id'] = str(scenario['scenario_id'])
            if options.pop('overlapping', False):
                scenario['objects'][1]['position'] = copy.deepcopy(scenario['objects'][0]['position'])
                for point in scenario['objects'][1]['position']:
                    point['x'] += 1
            for index in range(3):
                save_map_binary(scenario, folder / f'map_{index:03d}.bin', index)
            original = self.run_environment(folder, False, **options)
            captured = self.run_environment(folder, True, **options)
        for step, (a, b) in enumerate(zip(original, captured)):
            for field in range(4):
                np.testing.assert_array_equal(a[field], b[field], err_msg=f'step={step}, field={field}')
            for field in a[4]:
                np.testing.assert_array_equal(a[4][field], b[4][field], err_msg=f'step={step}, state={field}')
            regular_info = [row for row in b[5] if '_fasttd3_transition' not in row]
            np.testing.assert_equal(a[5], regular_info)
        return captured

    def test_goal_removal_preserves_platform_with_and_without_noise(self):
        for noise in (0., .1):
            with self.subTest(noise=noise):
                rows = self.paired(goal_radius=1e6, obs_partner_noise_pos=noise,
                                   obs_partner_noise_speed=noise)
                self.assertTrue(rows[1][2].any(), 'goal fixture must terminate')
                transition = rows[1][5][-1]['_fasttd3_transition']
                indices = transition['indices']
                np.testing.assert_array_equal(indices, np.flatnonzero(rows[1][2] | rows[1][3]))
                self.assertTrue(np.isfinite(transition['observations']).all())
                self.assertFalse(np.array_equal(rows[1][0][indices], transition['observations']),
                                 'final observations must retain the pre-removal state')

    def test_noisy_timeout_keeps_autoreset_rng_unchanged(self):
        rows = self.paired()
        timeouts = [row for row in rows[1:] if row[3].any()]
        self.assertGreaterEqual(len(timeouts), 2)
        for row in timeouts:
            transition = row[5][-1]['_fasttd3_transition']
            self.assertTrue(np.isfinite(transition['observations']).all())
            self.assertFalse(np.array_equal(row[0][transition['indices']], transition['observations']))

    def test_noisy_map_resampling_preserves_platform(self):
        rows = self.paired(episode_length=91, resample_frequency=4)
        resamples = [row for row in rows[1:] if row[3].all()]
        self.assertGreaterEqual(len(resamples), 2)
        for row in resamples:
            transition = row[5][-1]['_fasttd3_transition']
            self.assertIn('terminals', transition)
            self.assertEqual(transition['observations'].shape, row[0].shape)

    def test_collision_removal_and_reset_flags_preserve_platform(self):
        rows = self.paired(overlapping=True, collision_behavior=2)
        self.assertTrue(any(np.any(row[2] & ~row[3]) for row in rows),
                        'collision fixture must remove an agent')
        for row in rows[1:]:
            if row[2].any():
                transition = row[5][-1]['_fasttd3_transition']
                self.assertTrue(np.all(transition['terminals'][row[2].astype(bool)]))

    def test_adapter_uses_side_terminal_without_mutating_platform_buffers(self):
        from types import SimpleNamespace
        import torch
        from pufferlib.fast_td3_train import PufferDriveEnv

        observations = np.zeros((2, 3), dtype=np.float32)
        terminals = np.zeros(2, dtype=bool)
        class Vector:
            num_agents = 2
            observation_space = SimpleNamespace(shape=(2, 3))
            single_observation_space = SimpleNamespace(shape=(3,))
            single_action_space = SimpleNamespace(shape=(2,), dtype=np.float32)
            def async_reset(self, seed):
                self.started = False
            def send(self, actions):
                self.started = True
            def recv(self):
                info = []
                if self.started:
                    info = [{'_fasttd3_transition': dict(count=2, indices=np.array([0]),
                             observations=np.ones((1, 3), dtype=np.float32),
                             terminals=np.array([True, False]))}]
                return (observations, np.zeros(2, dtype=np.float32), terminals,
                        np.zeros(2, dtype=bool), info, np.arange(2), np.ones(2, dtype=bool))
        env = PufferDriveEnv(Vector(), 'cpu', 42)
        env.reset()
        obs, _, dones, info = env.step(torch.zeros(2, 2))
        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(env.agent_dead.tolist(), [True, False])
        np.testing.assert_array_equal(obs.numpy(), observations)
        self.assertTrue(torch.equal(info['observations']['raw']['obs'][0], torch.ones(3)))
        self.assertFalse(terminals.any())
        _, _, _, info = env.step(torch.zeros(2, 2))
        self.assertEqual(info['valid_cpu'].tolist(), [False, True])


if __name__ == '__main__':
    unittest.main()
