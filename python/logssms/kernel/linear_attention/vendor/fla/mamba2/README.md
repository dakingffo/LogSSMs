# Mamba2 inference kernels

The SSD chunk-state and state-passing operations and the selective state update
are adapted from [mamba_ssm v2.3.1](https://github.com/state-spaces/mamba/tree/c5afbdf3bda1a09d68f65181ae3a43ec71079820/mamba_ssm/ops/triton),
the source of the [FLA Mamba2 fast path](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/mamba2.py).
The SSD stage fuses chunk-state construction and state passing and writes
selected checkpoints through the cache descriptors. Decode accepts independent
source and destination slots. These adaptations are distributed under the
Apache 2.0 [license](LICENSE).
