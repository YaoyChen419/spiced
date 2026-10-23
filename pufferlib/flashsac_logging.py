"""SPiCED metric names and collection accounting; no learning computation."""
from collections import defaultdict

import numpy as np
import pufferlib


LOSS_KEYS = {'actor/loss': 'actor_loss', 'critic/loss': 'critic_loss',
             'temperature/loss': 'temperature_loss'}


# C exports these as agent-episode means, accompanied by their sample count n.
AGENT_RATES = ('score', 'offroad_rate', 'collision_rate',
               'at_fault_collision_rate', 'rear_collision_rate')


def weighted_agent_rates(reports):
    totals, weights = {}, {}
    for report in reports:
        count = float(report.get('n', 0))
        if not np.isfinite(count) or count <= 0:
            continue
        for key in AGENT_RATES:
            if key in report:
                totals[key] = totals.get(key, 0.0) + float(report[key]) * count
                weights[key] = weights.get(key, 0.0) + count
    return {key: value / weights[key] for key, value in totals.items()}


class FlashSACMetrics:
    def __init__(self):
        self.environment = defaultdict(list)
        self.learning = defaultdict(list)
        self.agent_reports = []
        self.windows = {}
        self.received_rows = 0
        self.last_usage = None

    @property
    def pending(self):
        return bool(self.environment or self.learning)

    def add_environment(self, infos):
        for info in infos:
            if info.get('n', 0) > 0:
                self.agent_reports.append(dict(info))
            for key, value in pufferlib.unroll_nested_dict(info):
                try:
                    values = np.asarray(value)
                except (TypeError, ValueError):
                    continue
                if np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_:
                    # Collect report values; agent rates are weighted by n in drain().
                    self.environment[key].extend(values.reshape(-1).tolist())

    def add_update(self, info):
        for key, value in info.items():
            self.learning[key].append(float(value))

    def sent(self, collection_id, count):
        # [sent rows, returned rows, valid returned rows, closed]
        self.windows.setdefault(collection_id, [0, 0, 0, False])[0] += count

    def received(self, transition):
        ids = transition['collection_id']
        self.received_rows += len(ids)
        for collection_id in np.unique(ids):
            rows = ids == collection_id
            window = self.windows[int(collection_id)]
            window[1] += int(rows.sum())
            window[2] += int(transition['valid'][rows].sum())
        self._complete_windows()

    def close_window(self, collection_id):
        self.windows[collection_id][3] = True
        self._complete_windows()

    def _complete_windows(self):
        for collection_id, (sent, received, valid, closed) in list(self.windows.items()):
            if closed and received == sent:
                if sent and (self.last_usage is None or collection_id > self.last_usage[0]):
                    self.last_usage = (collection_id, valid / sent)
                del self.windows[collection_id]

    def drain(self):
        environment = {key: float(np.mean(values)) for key, values in self.environment.items() if values}
        learning = {key: float(np.mean(values)) for key, values in self.learning.items() if values}
        # Weight C means by their actual agent-episode counts, not report count.
        environment.update(weighted_agent_rates(self.agent_reports))
        if self.agent_reports:
            environment['n'] = float(sum(report['n'] for report in self.agent_reports))
        self.agent_reports.clear()
        self.environment.clear()
        self.learning.clear()
        logs = {f'environment/{key}': value for key, value in environment.items()}
        logs.update({f'losses/{LOSS_KEYS[key]}' if key in LOSS_KEYS else f'flashsac/{key}': value
                     for key, value in learning.items()})
        if self.last_usage is not None:
            collection_id, usage = self.last_usage
            logs.update({'environment/perc_transitions_used': usage,
                         'flashsac/usage_collection_id': collection_id})
        return environment, learning, logs
