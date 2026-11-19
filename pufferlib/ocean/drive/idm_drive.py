"""Opt-in IDM observations around unchanged native Drive dynamics."""
import numpy as np
import gymnasium
import pufferlib
from pufferlib.ocean.drive import binding
from .drive import Drive
from .idm_observations import ObservationProducer, SCHEMA_VERSION


class IDMDrive(pufferlib.PufferEnv):
    supports_policy_mean = True
    def __init__(self, *, layout=None, radius=50., height_tolerance=2., reference_config=None, buf=None, **kwargs):
        self.capture_transitions = kwargs.get('capture_transitions', False)
        kwargs['capture_idm_states'] = self.capture_transitions
        kwargs['idm_ego_observations'] = True
        if kwargs.get('dynamics_model','classic')!='delta_local' or kwargs.get('action_type','discrete')!='continuous':
            raise ValueError('IDM observations currently require continuous delta_local')
        if kwargs.get('uses_memory',False) or kwargs.get('obs_partner_noise_pos',0) or kwargs.get('obs_partner_noise_speed',0):
            raise ValueError('Legacy appended memory and sensor noise are unsupported in the initial adapter')
        self.native=Drive(**kwargs);self.num_agents=self.native.num_agents
        self.dynamics_model = self.native.dynamics_model
        self.num_envs = self.native.num_envs
        self.producer=ObservationProducer(layout,radius,height_tolerance,reference_config)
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
        if any(not state.get('idm_ego_observations') or 'delta_limits' not in state or any(len(a)<18 for a in state.get('actors',[])) for state in states):raise RuntimeError('Rebuild drive binding for current IDM state export')
        return states

    def _observe(self, actions=None, policy_means=None, states=None):
        if self.native._resample_count!=self._resample_count:
            self.producer.reset();self._resample_count=self.native._resample_count
            self.num_envs = self.native.num_envs
        self.observations[:]=self.producer.build(self._states() if states is None else states,self.native.observations,
            self.native.agent_offsets,self.native.dt,actions,policy_means)
        return self.observations

    def reset(self,seed=0):
        self.native.reset(seed=seed);self.producer.reset()
        return self._observe(),[]

    def reference_snapshot(self):
        return dict(actions=self.producer.reference_actions.copy(),weights=self.producer.reference_weights.copy(),
                    frames=self.producer.reference_frames.copy())

    def step(self,actions,*,policy_mean=None,per_env_logs=False):
        actions=np.asarray(actions,dtype=np.float32)
        if actions.shape!=(self.num_agents,3) or not np.isfinite(actions).all():
            raise ValueError('Expected finite [num_agents,3] actions')
        if policy_mean is not None:
            policy_mean=np.asarray(policy_mean,dtype=np.float32)
            if policy_mean.shape!=actions.shape or not np.isfinite(policy_mean).all():raise ValueError('Invalid policy mean')
        source_reference = self.reference_snapshot() if self.capture_transitions else None
        resample_count=self.native._resample_count
        _,reward,terminal,truncated,info=self.native.step(actions,per_env_logs=per_env_logs)
        self.rewards[:]=reward;self.terminals[:]=terminal;self.truncations[:]=truncated
        if self.capture_transitions:
            for entry in info:
                if not isinstance(entry, dict) or '_spiced_transition' not in entry:
                    continue
                transition = entry['_spiced_transition']
                transition['idm_reference'] = source_reference
                if not len(transition['final_indices']):
                    transition['final_observations'] = np.empty((0, self.num_obs), dtype=np.float32)
                    continue
                # Advance old-world context before building reset/new-map observations.
                states = [state.get('final_state', state) for state in self.native.transition_states]
                successors = self.producer.build(states, self.native.transition_baseline,
                    self.native.transition_offsets, self.native.dt, actions, policy_mean)
                transition['final_observations'] = successors[transition['final_indices']].copy()
        # Native already exported post-step/current states, including after C resets.
        # Python map replacement closes those handles, so only that path re-exports.
        states=(self.native.transition_states if self.capture_transitions
                and self.native._resample_count==resample_count else None)
        return self._observe(actions,policy_mean,states),self.rewards,self.terminals,self.truncations,info

    def close(self):self.native.close()

    def render(self, *args, **kwargs):return self.native.render(*args, **kwargs)

    def resample_maps(self):
        self.native.resample_maps()
        self.num_envs = self.native.num_envs
        self.producer.reset()
        self._observe()

    def get_global_agent_state(self):return self.native.get_global_agent_state()
    def get_road_edge_polylines(self):return self.native.get_road_edge_polylines()
    def get_ground_truth_trajectories(self):return self.native.get_ground_truth_trajectories()
    def stop_recorder(self, env_idx=0):return self.native.stop_recorder(env_idx)
    def get_env_logs(self):return self.native.get_env_logs()

    @property
    def scenario_ids(self):return self.native.scenario_ids
