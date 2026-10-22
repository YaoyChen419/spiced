# Drive memory integration

Current architecture and replay lifecycle are documented in
[fasttd3_lstm.md](fasttd3_lstm.md).

Drive defaults to shared Drive128/fusion512 + LSTM256 for the Actor and both Qs.
Only the critic losses train this backbone; policy/Q heads remain independent.
Use --train.shared-drive-memory False for the earlier Actor-only recurrent
control, or --rnn-name None for independent feedforward encoders.

Memory continues within a collection window and resets between learning windows;
training fragments start from zero. This change does not introduce burn-in,
per-episode memory reset or previous-action/reward history inputs.
