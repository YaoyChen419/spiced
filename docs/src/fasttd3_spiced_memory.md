# Actor-only memory integration

The current merged implementation and its exact lifecycle are documented in
[fasttd3_lstm.md](fasttd3_lstm.md). Source branch: ftLSTM@3e5f508c.

Actor memory follows the source collection-window lifecycle, not per-episode
resets or burn-in. Both critics remain feedforward and retain their independent
Drive encoders. Historical recurrent-Q classes are kept for reference tests;
the training factory does not select them.

The merge keeps ft-drive buffer64, two updates per 65536 collected slots,
batch32768 and summed segment priorities. The former ftLSTM buffer96/64-update
experiment configuration is not imported. No better convergence or production
throughput is inferred from this merge.
