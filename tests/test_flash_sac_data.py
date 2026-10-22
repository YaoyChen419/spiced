import unittest
from types import SimpleNamespace
import numpy as np
from pufferlib.flash_sac_data import FlashSACCollector, SequenceReplay, TRANSITION_KEY
from pufferlib.vector import _offset_replay_infos


def result(ids, values, terminals=None, truncated=None, infos=None, rewards=None):
    n = len(ids)
    return (np.asarray(values, np.float32).reshape(n, 1),
            np.zeros(n, np.float32) if rewards is None else np.asarray(rewards, np.float32),
            np.zeros(n, bool) if terminals is None else np.asarray(terminals, bool),
            np.zeros(n, bool) if truncated is None else np.asarray(truncated, bool),
            [] if infos is None else infos, np.asarray(ids), np.ones(n, bool))


class FakeVector:
    num_agents = 4
    single_observation_space = SimpleNamespace(shape=(1,))
    single_action_space = SimpleNamespace(shape=(3,))

    def __init__(self, results):
        self.results = iter(results)

    def async_reset(self, seed):
        pass

    def recv(self):
        return next(self.results)

    def send(self, actions):
        self.sent = actions.copy()

    def close(self):
        pass


def batch(ids, step, starts=False, valid=True, done=False):
    ids = np.asarray(ids)
    n = len(ids)
    obs = (ids * 1000 + step).astype(np.float32).reshape(n, 1)
    return dict(agent_ids=ids, observations=obs, next_observations=obs + 1,
                actions=np.zeros((n, 3), np.float32), rewards=np.ones(n, np.float32),
                terminated=np.full(n, done), truncated=np.zeros(n, bool),
                valid=np.full(n, valid), memory_starts=np.full(n, starts))


class CollectorTests(unittest.TestCase):
    def test_async_pairing_boundaries_and_context(self):
        final = {TRANSITION_KEY: dict(offset=1, count=1, indices=np.array([0]),
                                     observations=np.array([[110]], np.float32))}
        c = FlashSACCollector(FakeVector([
            result([2, 3], [20, 30]), result([0, 1], [0, 10]),
            result([3, 0], [31, 1], rewards=[3, -3]),
            result([2, 1], [21, 11], terminals=[1, 1], truncated=[0, 1],
                   infos=[final, {"score": 0.5}]),
            result([2, 1], [22, 12], terminals=[1, 0]),
            result([3, 0], [32, 2]),
        ]))
        self.assertEqual(len(c.reset()["agent_ids"]), 0)
        c.send(np.full((2, 3), 0.2))
        self.assertEqual(len(c.recv()["agent_ids"]), 0)
        c.send(np.full((2, 3), 0.4))
        data = c.recv()
        np.testing.assert_array_equal(data["observations"][:, 0], [30, 0])
        np.testing.assert_allclose(data["actions"][:, 0], [0.2, 0.4])
        np.testing.assert_array_equal(data["rewards"], [3, -3])
        np.testing.assert_array_equal(data["raw_rewards"], [3, -3])
        c.send(np.zeros((2, 3)))
        data = c.recv()
        np.testing.assert_array_equal(data["next_observations"][:, 0], [21, 110])
        np.testing.assert_array_equal(c.observations[:, 0], [21, 11])
        np.testing.assert_array_equal(data["terminated"], [True, True])
        self.assertEqual(c.infos, [{"score": 0.5}])
        # Done/reset do not reset collector memory.
        self.assertFalse(c.memory_starts.any())
        c.send(np.zeros((2, 3)))
        data = c.recv()
        np.testing.assert_array_equal(data["valid"], [False, True])
        np.testing.assert_array_equal(data["memory_starts"], [False, False])
        c.begin_collection()
        self.assertTrue(c.memory_starts.all())
        c.send(np.zeros((2, 3)))
        self.assertTrue(c.recv()["valid"].all())

    def test_map_resample_restores_real_terminal(self):
        meta = {TRANSITION_KEY: dict(count=2, indices=np.arange(2),
                                    observations=np.array([[99], [98]], np.float32),
                                    terminals=np.array([True, False]))}
        c = FlashSACCollector(FakeVector([
            result([0, 1], [0, 1]),
            result([0, 1], [100, 101], terminals=[1, 1], truncated=[1, 1], infos=[meta]),
        ]))
        c.reset()
        c.send(np.zeros((2, 3)))
        data = c.recv()
        np.testing.assert_array_equal(data["terminated"], [True, False])
        np.testing.assert_array_equal(data["truncated"], [True, True])
        np.testing.assert_array_equal(data["next_observations"][:, 0], [99, 98])

    def test_missing_final_observation_fails(self):
        c = FlashSACCollector(FakeVector([
            result([0], [0]), result([0], [10], truncated=[1]),
        ]))
        c.reset()
        c.send(np.zeros((1, 3)))
        with self.assertRaisesRegex(RuntimeError, "pre-reset"):
            c.recv()

    def test_metadata_offsets_compose(self):
        infos = [{TRANSITION_KEY: dict(count=2, indices=np.array([1]), observations=np.array([[9]]))}]
        _offset_replay_infos(infos, 2)
        _offset_replay_infos(infos, 4)
        self.assertEqual(infos[0][TRANSITION_KEY]["offset"], 6)

    def test_sent_inputs_are_snapshots(self):
        c = FlashSACCollector(FakeVector([result([0], [1]), result([0], [2])]))
        c.reset()
        actions = np.zeros((1, 3), np.float32)
        c.send(actions)
        actions[:] = 0.9
        c.observations[:] = 999
        data = c.recv()
        self.assertEqual(data["observations"][0, 0], 1)
        self.assertEqual(data["actions"][0, 0], 0)


class ReplayTests(unittest.TestCase):
    def make_replay(self, agents=2, capacity=9, length=4):
        return SequenceReplay(agents, capacity, (1,), (3,), length)

    def test_done_does_not_cut_context_or_become_loss(self):
        r = self.make_replay()
        for t in range(4):
            r.add(batch([1, 0], t, starts=t == 0, valid=t != 2, done=t == 1))
        data = r.sample(2, indices=np.flatnonzero(r._ready))
        for row, agent in enumerate(data["agent_ids"]):
            np.testing.assert_array_equal(data["observations"][row, :, 0], agent * 1000 + np.arange(4))
            np.testing.assert_array_equal(data["mask"][row], [1, 1, 0, 1])
            self.assertTrue(data["context_mask"][row].all())
            np.testing.assert_array_equal(data["memory_starts"][row], [1, 0, 0, 0])

    def test_collection_boundary_closes_partial_fragment(self):
        r = self.make_replay(agents=1)
        for t in range(3):
            r.add(batch([0], t, starts=t in (0, 2)))
        data = r.sample(1)
        np.testing.assert_array_equal(data["observations"][0, :, 0], [0, 1, 1, 1])
        np.testing.assert_array_equal(data["context_mask"][0], [1, 1, 0, 0])
        np.testing.assert_array_equal(data["mask"][0], [1, 1, 0, 0])

    def test_overwriting_interior_invalidates_fragment(self):
        r = self.make_replay(agents=1, capacity=5, length=4)
        for t in range(4):
            r.add(batch([0], t, starts=t == 0))
        self.assertEqual(r.ready_count, 1)
        for t in range(4, 6):
            r.add(batch([0], t))
        self.assertEqual(r.ready_count, 0)

    def test_ring_wraps_and_worker_order(self):
        r = self.make_replay(agents=3, capacity=11)
        clock = np.zeros(3, int)
        rng = np.random.default_rng(42)
        for _ in range(300):
            ids = rng.choice(3, size=2, replace=False)
            # Uneven worker advancement with actual collection boundaries.
            for agent in ids:
                t = clock[agent]
                r.add(batch([agent], int(t), starts=t % 13 == 0, valid=t % 7 != 2))
                clock[agent] += 1
            if r.ready_count:
                data = r.sample(8, rng)
                for row, agent in enumerate(data["agent_ids"]):
                    values = data["observations"][row, data["context_mask"][row], 0] - agent * 1000
                    np.testing.assert_array_equal(np.diff(values), np.ones(len(values) - 1))
                    self.assertGreaterEqual(values[0], clock[agent] - r.capacity)
                    self.assertLess(values[-1], clock[agent])
                    self.assertTrue(data["mask"][row].any())

    def test_all_invalid_context_not_sampled(self):
        r = self.make_replay(agents=1)
        for t in range(4):
            r.add(batch([0], t, valid=False))
        with self.assertRaisesRegex(RuntimeError, "No complete"):
            r.sample(1)

    def test_short_reused_anchor_survives_old_tail_overwrite(self):
        r = self.make_replay(agents=1, capacity=5, length=4)
        for t in range(6):
            r.add(batch([0], t, starts=t in (0, 5)))
        r.add(batch([0], 6, starts=True))
        self.assertTrue(r._ready[0, 0])
        data = r.sample(1, indices=[0])
        self.assertEqual(data["observations"][0, 0, 0], 5)

    def test_seal_and_no_old_embedding_storage(self):
        r = self.make_replay(agents=1)
        r.add(batch([0], 1, starts=True))
        r.seal()
        self.assertEqual(r.ready_count, 1)
        self.assertNotIn("hidden", r.storage)
        self.assertGreater(r.allocated_bytes, 0)


if __name__ == "__main__":
    unittest.main()
