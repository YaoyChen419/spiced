"""Opt-in CPU IDM observation adapter. Not yet a FastDSAC training environment."""
import numpy as np
import gymnasium
import pufferlib
from pufferlib.ocean.drive import binding
from .drive import Drive
from .idm_observations import ObservationProducer, SCHEMA_VERSION


class IDMDrive(pufferlib.PufferEnv):
    def __init__(self, *, layout=None, radius=50., height_tolerance=2., buf=None, **kwargs):
        if kwargs.get('capture_transitions',False):
            raise ValueError('IDM final-observation/replay capture is not implemented yet')
        if kwargs.get('dynamics_model','classic')!='delta_local' or kwargs.get('action_type','discrete')!='continuous':
            raise ValueError('IDM observations currently require continuous delta_local')
        if kwargs.get('uses_memory',False) or kwargs.get('obs_partner_noise_pos',0) or kwargs.get('obs_partner_noise_speed',0):
            raise ValueError('Legacy appended memory and sensor noise are unsupported in the initial adapter')
        self.native=Drive(**kwargs);self.num_agents=self.native.num_agents
        self.producer=ObservationProducer(layout,radius,height_tolerance)
        self.observation_schema=SCHEMA_VERSION
        self._resample_count=self.native._resample_count
        n_obs=self.producer.layout.pack(self.producer.layout.empty()).size
        self.single_observation_space=gymnasium.spaces.Box(-np.inf,np.inf,(n_obs,),dtype=np.float32)
        self.single_action_space=self.native.single_action_space
        self.num_obs=n_obs
        super().__init__(buf=buf)
        try:
            for state in self._states():self.producer.metadata(state['map_path'])
        except BaseException:self.native.close();raise

    def _states(self):
        states=[binding.env_get(handle) for handle in self.native.env_ids]
        if any('actors' not in state for state in states):raise RuntimeError('Rebuild drive binding for current IDM state export')
        return states

    def _observe(self, actions=None):
        if self.native._resample_count!=self._resample_count:
            self.producer.reset();self._resample_count=self.native._resample_count
        self.observations[:]=self.producer.build(self._states(),self.native.observations,
            self.native.agent_offsets,self.native.dt,actions)
        return self.observations

    def reset(self,seed=None):
        self.native.reset(seed=seed);self.producer.reset()
        return self._observe(),[]

    def step(self,actions):
        actions=np.asarray(actions,dtype=np.float32)
        if actions.shape!=(self.num_agents,3) or not np.isfinite(actions).all():
            raise ValueError('Expected finite [num_agents,3] actions')
        _,reward,terminal,truncated,info=self.native.step(actions)
        self.rewards[:]=reward;self.terminals[:]=terminal;self.truncations[:]=truncated
        return self._observe(actions),self.rewards,self.terminals,self.truncations,info

    def close(self):self.native.close()

    def render(self):return self.native.render()
