# Adapted from luge66/FastDSAC@7c916b430d474ee80df0dc391ddfd1c90c50bbe0.
# See LICENSE in this package for retained upstream notices.

from dataclasses import dataclass


@dataclass
class BaseArgs:
    # Experiment
    env_name: str = "h1hand-stand-v0"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    device_rank: int = 0
    exp_name: str = "FastDSAC"
    project: str = "FastDSAC"
    use_wandb: bool = True
    checkpoint_path: str | None = None

    # Environment and training
    num_envs: int = 128
    num_eval_envs: int = 128
    total_timesteps: int = 100000
    learning_starts: int = 10
    num_updates: int = 2
    policy_frequency: int = 2
    batch_size: int = 32768
    buffer_size: int = 1024 * 50
    num_steps: int = 1
    gamma: float = 0.99
    tau: float = 0.1

    # Optimizer
    joint_shared_update: bool = False
    joint_shared_actor_grad: bool = True
    td_only_updates_trunk: bool = True
    shared_grad_log_interval: int = 0  # Actor updates between samples; zero disables diagnostics.
    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4
    critic_learning_rate_end: float = 3e-4
    actor_learning_rate_end: float = 3e-4
    alpha_lr_anneal_steps: int = 0  # Agent steps; zero uses the run budget.
    weight_decay: float = 0.1

    # Frozen BC anchor (disabled without loading at zero).
    anchor_path: str = ""
    anchor_lambda: float = 0.0
    idm_lambda: float = 0.0
    mobil_lambda: float = 0.0
    mobil_safe_braking: float = 3.0

    # Actor
    std_min: float = 0.001
    std_max: float = 0.4
    log_std_init: float = 0.0

    # Mean-centered truncation radius used by FastDSAC
    policy_noise: float = 0.001

    use_nact: bool = True
    target_entropy: float = 0.0

    # Critic
    v_min: float = -250.0
    v_max: float = 250.0
    critic_hidden_dim: int = 1024
    actor_hidden_dim: int = 512
    use_cdq: bool = True
    bias: float = 0.1

    # Normalization and optimization options
    obs_normalization: bool = True
    reward_normalization: bool = False
    use_grad_norm_clipping: bool = False
    max_grad_norm: float = 0.0
    disable_bootstrap: bool = False
    amp: bool = True
    amp_dtype: str = "bf16"
    compile: bool = True
    compile_mode: str = "reduce-overhead"

    # MuJoCo Playground options
    use_domain_randomization: bool = False
    use_push_randomization: bool = False
    use_tuned_reward: bool = False

    # Evaluation and saving
    measure_burnin: int = 3
    eval_interval: int = 1000
    render_interval: int = 5000
    save_interval: int = 20000
