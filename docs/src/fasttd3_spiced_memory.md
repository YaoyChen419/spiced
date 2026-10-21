# Actor-only LSTM control on the ft-per critic

Selected experiment A: keep the current recurrent Actor and restore both online
Q networks and target Q networks to the native ft-per Critic class. No recurrent
features replace the critic observation input, and no extra Q memory branch is added.

Default Actor: observation -> 512 -> 256 -> LSTM256 -> 128 -> 3 -> Tanh.
Each default Q: concat(observation1125, action3) -> 1024 -> 512 -> 256 -> 101.
The Q class, parameter layout and distributional projection are exactly those in
fast_td3.py, which is unchanged from ft-per. Online and target Q receive the current
and n-step successor observations directly. Only target actions need Actor history.

Collection and Actor sequence replay retain the previously selected SPiCED
approximation: approximately 64 collected steps per agent at the current interval,
32-step sampled training sequences starting from zero, no burn-in or prefix replay,
and no collector reset at a replay cut. Environment/collection-window resets and
timeout final-observation handling remain unchanged.

UTD, learning rates, batch size, PER, n-step returns, normalization, target update,
Actor delay and environment/reward behavior are unchanged. Compare at the same UTD
and complete namespace; this control does not establish that recurrent Q caused
the earlier plateau until real training outcomes are available.

Start a fresh run: old recurrent-Q checkpoints are incompatible and are rejected.
Actor checkpoint loading for evaluation is unaffected. RecurrentCritic remains in
the source for historical/reference tests but is not selected by this trainer.

Validation: 17 unit tests pass, including the production factory and actual
update functions for one-step/3-step targets and Actor memory gradients. A
full-width CUDA+compile asynchronous Drive smoke with 32-step sequences, PER,
3-step returns and num_updates=16 completed 2048 agent slots. Instrumentation
confirmed native MLP critics and actual changes to Q and Actor-LSTM parameters.
The smoke uses small environment/batch sizes and does not establish convergence.
