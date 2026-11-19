"""Typed IDM contract; draft9 fixes curved-road longitudinal closing-speed semantics."""
from dataclasses import dataclass
import numpy as np

SCHEMA_VERSION = 'idm_obs_v1_draft9'
# Continuous values are ego-frame meters, m/s, radians, seconds unless named otherwise.
# Previous dx/dy/dyaw store bounded normalized action commands in [-1,1].
# Categorical and validity fields remain unnormalized. Unknown != physical zero.
# Preserve all 12 original delta_local ego channels verbatim, including lambda.
BASELINE_EGO_FIELDS = ('lambda', 'reward_collision', 'reward_offroad', 'reward_goal',
                       'goal_x_norm', 'goal_y_norm', 'signed_speed_norm', 'width_norm',
                       'length_norm', 'collision', 'reserved', 'type_norm')
FIELDS = {
    'baseline_ego': BASELINE_EGO_FIELDS,
    'ego': ('speed', 'lateral_speed', 'acceleration', 'previous_dx', 'previous_dy', 'previous_dyaw', 'lateral_speed_valid', 'acceleration_valid', 'previous_action_valid', 'valid'),
    'context': ('goal_x', 'goal_y', 'goal_valid', 'reward_collision', 'reward_offroad', 'reward_goal'),
    'partners': ('x', 'y', 'vx', 'vy', 'heading', 'length', 'width', 'type', 'lane_role', 'lane_role_valid'),
    'lanes': ('x', 'y', 'z', 'heading', 'width', 'width_valid', 'speed_limit', 'speed_limit_valid', 'type', 'role', 'role_valid'),
    'boundaries': ('x', 'y', 'heading', 'length', 'type', 'crossing_rule', 'crossing_rule_valid'),
    'controls': ('x', 'y', 'type', 'state', 'state_valid', 'lane_role', 'lane_role_valid'),
    'reference': ('lateral_mode', 'target_role', 'progress', 'stop_phase', 'valid', 'longitudinal_mode', 'desired_speed'),
    'lane_summaries': ('lateral_error', 'heading_error', 'curvature', 'speed_limit', 'lead_gap',
                'closing_speed', 'lane_valid', 'speed_limit_valid', 'lead_valid', 'curvature_valid', 'lead_search_valid'),
}
# closing_speed: own velocity projected on the nearest raw query segment minus
# leader velocity projected on its contact-sample tangent; never reverse-infer speed.
# Fixed slots: current lane, confirmed-crossable left, confirmed-crossable right.
FIELDS['reference_summary'] = FIELDS['lane_summaries']


@dataclass(frozen=True)
class ObservationLayout:
    partners: int = 31
    lanes: int = 4
    points_per_lane: int = 20
    boundaries: int = 32
    controls: int = 16

    def __post_init__(self):
        for value in (self.partners, self.lanes, self.points_per_lane, self.boundaries, self.controls):
            if type(value) is not int or value <= 0:
                raise ValueError('Capacities must be positive integers')

    def shapes(self):
        return {name: prefix+(len(fields),) for name, fields in FIELDS.items()
                for prefix in [dict(lane_summaries=(3,), partners=(self.partners,), lanes=(self.lanes,self.points_per_lane),
                                    boundaries=(self.boundaries,), controls=(self.controls,)).get(name, ())]}

    def empty(self):
        result = {name:np.zeros(shape, dtype=np.float32) for name, shape in self.shapes().items()}
        result.update({name+'_mask':np.zeros(shape[:-1], dtype=bool)
                       for name, shape in self.shapes().items() if len(shape)>1})
        return result

    def validate(self, observation):
        expected = self.empty()
        if observation.keys() != expected.keys():
            raise ValueError('Observation fields differ from schema')
        for name, template in expected.items():
            value = np.asarray(observation[name])
            if value.shape != template.shape or value.dtype != template.dtype:
                raise ValueError('Invalid shape/dtype: '+name)
            if not np.isfinite(value).all():
                raise ValueError('Non-finite observation: '+name)
            mask = observation.get(name+'_mask')
            if mask is not None and np.any(value[~mask] != 0):
                raise ValueError('Padding must be zero: '+name)

    def pack(self, observation):
        self.validate(observation)
        # Explicit masks support non-prefix holes and cannot hide valid zeros.
        return np.concatenate([np.asarray(observation[key],dtype=np.float32).ravel()
                               for key in self.empty()])

    def unpack(self, flat):
        flat = np.asarray(flat)
        if flat.ndim != 1 or flat.dtype != np.float32:
            raise ValueError('Expected flat float32 observation')
        result = {}; offset = 0
        for name, template in self.empty().items():
            size = template.size
            values = flat[offset:offset+size]
            if name.endswith('_mask') and not np.isin(values,[0,1]).all():
                raise ValueError('Invalid binary mask')
            result[name] = values.astype(template.dtype).reshape(template.shape)
            offset += size
        if offset != flat.size:
            raise ValueError('Observation size mismatch')
        self.validate(result)
        return result
