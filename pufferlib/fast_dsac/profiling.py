"""Bounded profiling of the actual SPiCED FastDSAC loop."""
import torch

import pufferlib


class TrainingProfiler:
    def __init__(self, limit):
        if type(limit) is not int or limit <= 0:
            raise pufferlib.APIUsageError("fastdsac_profile_steps must be a positive integer")
        self.limit = limit
        self.iterations = 0
        self.q_updates = 0
        self.profiler = None

    def start(self, device, directory, q_updates):
        self.initial_q_updates = q_updates
        self.q_updates = q_updates
        self.path = directory / "trace.json"
        activities = [torch.profiler.ProfilerActivity.CPU]
        self.sort_by = "self_cpu_time_total"
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.sort_by = "self_cuda_time_total"
        self.profiler = torch.profiler.profile(activities=activities, record_shapes=True)
        self.profiler.start()

    def step(self, q_updates):
        self.q_updates = q_updates
        self.iterations += 1
        self.profiler.step()
        return self.iterations >= self.limit

    def close(self):
        if self.profiler is None:
            return
        profiler, self.profiler = self.profiler, None
        profiler.stop()
        profiler.export_chrome_trace(str(self.path))
        print(profiler.key_averages().table(sort_by=self.sort_by, row_limit=10))
        updates = self.q_updates - self.initial_q_updates
        print(f"FastDSAC profile: {self.iterations} vector iterations, {updates} learner calls; {self.path.resolve()}")
        if updates == 0:
            print("No learner update was captured. Increase --fastdsac-profile-steps to cover warmup and replay readiness.")


def profile(env_name, args, vecenv=None, policy=None):
    from pufferlib.pufferl import NoLogger
    from .train import train

    profiler = TrainingProfiler(args.get("fastdsac_profile_steps", 10))
    try:
        return train(env_name, args, vecenv=vecenv, policy=policy,
                     logger=NoLogger(args), _profiler=profiler)
    finally:
        profiler.close()
