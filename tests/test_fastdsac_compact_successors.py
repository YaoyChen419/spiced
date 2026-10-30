"""Compact successor storage and combined validation preserve transition contracts."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict

import pufferlib
from pufferlib.fast_dsac.prioritized_replay import PrioritizedRecurrentReplay
from test_fastdsac_replay_workspace import make_replay


class CompactSuccessors(unittest.TestCase):
    def test_proxy_uses_frontier_but_final_observation_keeps_full_storage(self):
        proxy = make_replay()
        final = make_replay(mode='final_observation')
        self.assertIsNone(proxy.next_observations)
        self.assertEqual(proxy.latest_next_observations.numel(), 3*4)
        self.assertEqual(final.next_observations.shape, (3,8,4))

    def test_compact_matches_dense_needed_successors_and_retained_histories(self):
        for capacity,steps,boundaries in [(4,4,()),(8,8,(2,6)),(8,13,(4,9))]:
            compact = make_replay(capacity,steps,boundaries)
            dense = make_replay(capacity,steps,boundaries,dense=True)
            for seed in range(3):
                torch.manual_seed(seed)
                batch = compact.sample(64,beta=.4)
                torch.manual_seed(seed)
                reference = dense.sample(64,beta=.4)
                torch.testing.assert_close(batch.sample.segment_ids,reference.sample.segment_ids)
                draw,time = batch.position_to_segment,batch.position_in_segment
                agents = batch.sample.agents[draw]
                slots = (batch.sample.starts[draw]+time) % capacity
                needed = ~batch.data['next']['dones'].bool()
                torch.testing.assert_close(compact.successor_observations(agents[needed],slots[needed]),
                                           dense.next_observations[agents[needed],slots[needed]],rtol=0,atol=0)

    def test_async_worker_frontiers_match_dense_storage_after_wrap(self):
        replays = [PrioritizedRecurrentReplay(4,8,4,3,.99,'cpu',alpha=.4,eps=1e-6,length=4,sequence_length=4)
                   for _ in range(2)]
        replays[1].next_observations = torch.zeros_like(replays[1].observations)
        for replay in replays: replay.partition_workers(2)
        clocks = [0,0]
        for worker in [0,1,0,0,1,0,1]*5:
            step = clocks[worker]
            ids = np.arange(worker*2,worker*2+2)
            agents = torch.from_numpy(ids).float()
            def obs(t): return torch.stack((agents,agents*0+t,agents*0+1,agents*0),dim=1)
            packet = TensorDict({'observations':obs(step),'actions':torch.zeros(2,3),
                'next':{'observations':obs(step+1),'rewards':torch.zeros(2),
                        'dones':torch.zeros(2,dtype=torch.long),'truncations':torch.zeros(2,dtype=torch.long)}},batch_size=[2])
            for replay in replays:
                replay.extend_workers(packet,torch.ones(2,dtype=torch.bool),ids,
                    metadata={worker:(step,0,step,False,0)},
                    cpu_events=(torch.ones(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool)))
            clocks[worker] += 1
        compact,dense = replays
        for worker,step in enumerate(clocks):
            self.assertTrue((compact.latest_slots[worker*2:worker*2+2]==(step-1)%8).all())
        batch = compact.sample(128,beta=.4)
        draw,time = batch.position_to_segment,batch.position_in_segment
        agents = batch.sample.agents[draw]
        slots = (batch.sample.starts[draw]+time)%8
        torch.testing.assert_close(compact.successor_observations(agents,slots),
                                   dense.next_observations[agents,slots],rtol=0,atol=0)

    def test_combined_validation_keeps_both_errors_and_weight_error_precedence(self):
        replay = make_replay()
        original = replay.segments.sample
        def bad_weights(*args,**kwargs):
            sample = original(*args,**kwargs)
            return replace(sample,weights=torch.full_like(sample.weights,float('inf')))
        with patch.object(replay.segments,'sample',side_effect=bad_weights):
            with self.assertRaisesRegex(pufferlib.APIUsageError,'IS weights overflowed'):
                replay.sample(32,beta=.4)
        replay.valid.zero_()
        with self.assertRaisesRegex(pufferlib.APIUsageError,'lost its learning positions'):
            replay.sample(32,beta=.4)
        with patch.object(replay.segments,'sample',side_effect=bad_weights):
            with self.assertRaisesRegex(pufferlib.APIUsageError,'IS weights overflowed'):
                replay.sample(32,beta=.4)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
