"""PER history equivalence and workspace lifetime across consecutive samples."""
import unittest

import numpy as np
import torch
from torch import nn
from tensordict import TensorDict

from pufferlib.fast_dsac.prioritized_replay import PrioritizedRecurrentReplay
from pufferlib.observation_memory import ObservationMemory


class Encoder(nn.Module):
    hidden_size = 8

    def __init__(self, device):
        super().__init__()
        self.linear = nn.Linear(4, 8, device=device)

    def forward(self, observations):
        return self.linear(observations)


def make_replay(capacity=8, steps=8, boundaries=(), mode='ppo_proxy', device='cpu', dense=False):
    replay = PrioritizedRecurrentReplay(3, capacity, 4, 3, .99, device,
        alpha=.4, eps=1e-6, length=4, sequence_length=4, timeout_bootstrap=mode)
    if dense and replay.next_observations is None:
        replay.next_observations = torch.zeros_like(replay.observations)
    replay.partition_workers(3)
    window = position = 0
    agents = torch.arange(3, device=device).float()
    def observation(step):
        return torch.stack((agents, agents*0+step, (agents+step).sin(), agents*0+1), dim=1)
    for step in range(steps):
        terminal = torch.tensor([step % 4 == 1, False, False], device=device)
        timeout = torch.tensor([False, step % 5 == 2, False], device=device)
        successor = observation(step+1)
        if mode == 'ppo_proxy':
            successor = torch.where(timeout[:, None], observation(step), successor)
        else:
            successor = successor + timeout[:, None]*50
        packet = TensorDict({'observations': observation(step), 'actions': torch.zeros(3,3,device=device),
            'next': {'observations': successor, 'rewards': agents*.01,
                     'dones': (terminal|timeout).long(), 'truncations': timeout.long()}}, batch_size=[3])
        valid_cpu = torch.tensor([True, True, step % 4 < 2])
        end = step in boundaries
        replay.extend_workers(packet, valid_cpu.to(device), np.arange(3),
            metadata={0:(step,window,position,end,int(mode=='final_observation'))},
            cpu_events=(valid_cpu, (terminal|timeout).cpu()))
        window, position = (window+1,0) if end else (window,position+1)
    return replay


def reference_states(memory, replay, batch):
    current, successor = [], []
    for draw, time in zip(batch.position_to_segment.tolist(), batch.position_in_segment.tolist()):
        agent = int(batch.sample.agents[draw])
        start = int(batch.sample.starts[draw])
        slot = (start+time) % replay.buffer_size
        prefix = replay.observations[agent, (start+torch.arange(time+1,device=replay.device)) % replay.buffer_size]
        current.append(memory.sequence(prefix[None])[0,-1])
        done = bool(replay.dones[agent,slot])
        timeout = bool(replay.truncations[agent,slot])
        end = bool(replay.clock_at('memory_ends',torch.tensor([agent],device=replay.device),
                                   torch.tensor([slot],device=replay.device))[0])
        if done and (not timeout or replay.timeout_bootstrap=='ppo_proxy'):
            next_prefix = prefix
        elif end and not done:
            next_prefix = replay.successor_observations(agent,torch.tensor(slot,device=replay.device))[None]
        else:
            next_prefix = torch.cat((prefix,replay.successor_observations(agent,torch.tensor(slot,device=replay.device))[None]))
        successor.append(memory.sequence(next_prefix[None])[0,-1])
    return torch.stack(current), torch.stack(successor)


class ReplayWorkspace(unittest.TestCase):
    def check_states(self, replay, include_actor=True, gradients=False):
        torch.manual_seed(42)
        batch = replay.sample(32,beta=.4,include_actor=include_actor)
        memory = ObservationMemory(Encoder(replay.device),replay.device)
        current = memory.sequence(batch.current_history)[batch.current_indices]
        successor = memory.sequence(batch.successor_history)[batch.successor_indices]
        expected_current, expected_successor = reference_states(memory,replay,batch)
        torch.testing.assert_close(current,expected_current,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(successor,expected_successor,atol=2e-6,rtol=2e-5)
        if include_actor:
            states = memory.sequence(batch.actor_history)
            inverse = batch.learning_inverse
            torch.testing.assert_close(states[batch.unique_actor_current_indices[inverse]],current,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(states[batch.unique_actor_successor_indices[inverse]],successor,atol=2e-6,rtol=2e-5)
        if gradients:
            def loss(a,b):
                return ((a.square().mean(-1)+b.square().mean(-1))*batch.weights).mean()
            parameters = list(memory.parameters())
            actual = torch.autograd.grad(loss(current,successor),parameters)
            expected = torch.autograd.grad(loss(expected_current,expected_successor),parameters)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)

    def test_histories_match_direct_sequences_across_boundaries_and_wrap(self):
        cases = [(8,8,()), (8,8,(2,6)), (4,4,()), (8,13,(4,9))]
        for capacity,steps,boundaries in cases:
            for include_actor in (False,True):
                with self.subTest(capacity=capacity,steps=steps,boundaries=boundaries,actor=include_actor):
                    self.check_states(make_replay(capacity,steps,boundaries),include_actor,gradients=include_actor)

    def test_final_observation_forks_still_match_direct_sequences(self):
        self.check_states(make_replay(boundaries=(3,7),mode='final_observation'),gradients=True)

    def test_large_clock_falls_back_without_integer_key_collisions(self):
        replay = make_replay(boundaries=(2,6))
        replay.ptr = torch.iinfo(torch.long).max // replay.n_env
        self.check_states(replay,gradients=True)

    def test_later_samples_and_feedback_do_not_overwrite_returned_batches(self):
        replay = make_replay(boundaries=(2,6))
        first = replay.sample(32,beta=.4)
        memory = ObservationMemory(Encoder('cpu'),'cpu')
        before = memory.sequence(first.actor_history).detach().clone()
        original_inverse = first.learning_inverse.clone()
        second = replay.sample(64,beta=.4)
        third = replay.sample(16,beta=.4)
        replay.update_priorities(second,torch.ones(second.numel()))
        replay.update_priorities(third,torch.full((third.numel(),),2.))
        replay.update_priorities(first,torch.full((first.numel(),),.5))
        torch.testing.assert_close(memory.sequence(first.actor_history),before,rtol=0,atol=0)
        torch.testing.assert_close(first.learning_inverse,original_inverse,rtol=0,atol=0)
        selected = first.sample.segment_ids.unique()
        for segment in selected:
            draws = (first.sample.segment_ids==segment).nonzero().flatten()
            counts = torch.stack([(first.position_to_segment==draw).sum() for draw in draws])
            expected = (counts.max().float()*.5+replay.segments.eps).pow(replay.segments.alpha)
            torch.testing.assert_close(replay.segments.mass.flatten()[segment],expected)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_histories_and_retained_batch_lifetime(self):
        replay = make_replay(boundaries=(2,6),device='cuda')
        # Compare different cuDNN batch layouts in full FP32, rather than
        # measuring TF32 rounding differences between batch and per-query calls.
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.backends.cudnn.flags(allow_tf32=False):
                self.check_states(replay,gradients=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        first = replay.sample(32,beta=.4)
        observations = first.actor_history.observations.clone()
        replay.sample(64,beta=.4)
        replay.update_priorities(first,torch.ones(first.numel(),device='cuda'))
        torch.testing.assert_close(first.actor_history.observations,observations,rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
