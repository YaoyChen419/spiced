"""Independent recurrent Actor/Critic dense replay matches the packed path."""
import copy
from unittest.mock import patch
import torch
from pufferlib.fast_dsac.config import BaseArgs
from pufferlib.fast_dsac.learner import build_fastdsac
from tests.test_fastdsac_fixed_batch import replay

def test_independent_dense_updates_match_packed():
    torch.set_num_threads(1)
    buffer = replay()
    rng = torch.get_rng_state()
    packed = buffer.sample(64, beta=.4, include_actor=True, fixed_shape=True)
    torch.set_rng_state(rng)
    dense = buffer.sample(64, beta=.4, include_actor=True, fixed_shape=True, dense_history=True)
    torch.testing.assert_close(packed.learning_mask, dense.learning_mask)
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    actor_hidden_dim=16, critic_hidden_dim=32, num_envs=3)
    encoder = dict(observation_size=1125, ego_features=12, max_partner_objects=31,
                   partner_features=7, max_road_objects=128, road_features=7,
                   input_size=4, hidden_size=8)
    def build():
        torch.manual_seed(42)
        return build_fastdsac(args,1125,3,'cpu',encoder_config=encoder,recurrent=True,shared=False)
    reference, candidate = build(), build()
    actor_before = [p.detach().clone() for p in candidate.actor.memory.parameters()]
    assert not ({id(p) for p in candidate.actor.parameters()} &
                {id(p) for p in candidate.qnet.parameters()})
    for update in (0,1,0,1):
        rng = torch.get_rng_state()
        a = reference.update(copy.deepcopy(packed),12,update,priority_feedback=lambda *a:None)
        torch.set_rng_state(rng)
        b = candidate.update(copy.deepcopy(dense),12,update,priority_feedback=lambda *a:None)
        for key in ('qf_loss','actor_loss','alpha_loss','entropy','mean_std1'):
            if key in a:
                assert torch.isfinite(b[key]).all(), key
                torch.testing.assert_close(a[key],b[key],rtol=2e-4,atol=2e-5)
    assert any(not torch.equal(a,b) for a,b in zip(actor_before,candidate.actor.memory.parameters()))
    for module in ('actor','qnet','qnet_target'):
        for a,b in zip(getattr(reference,module).parameters(),getattr(candidate,module).parameters()):
            torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
