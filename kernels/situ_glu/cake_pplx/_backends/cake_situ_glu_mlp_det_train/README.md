# `cake_situ_glu_mlp_det_train`

Deterministic fused dense GEMM + SiTU-GLU training backend for SM100 (`sm_100a`), SM103 (`sm_103a`) and SM107 (`sm_107a`).

Provides two persistent 2-CTA fused MLP stages (whole tiles only, ascending K order in one FP32 accumulator, no split-K/stream-K/atomics, no workspace):

- `cake_situ_glu_mlp_det_train_gate_up_forward`: fuses `gate = bf16(x @ w_gate.T)`, `up = bf16(x @ w_up.T)` and SiTU-GLU forward `h` (plus optional merged `gate_up`) into one shared program across `sm_100a`, `sm_103a` and `sm_107a` (`dynamic_smem_bytes = 230528`).
- `cake_situ_glu_mlp_det_train_down_dgrad`: fuses `dh = bf16(grad_y @ w_down)` and SiTU-GLU backward (`d_gate`, `d_up`, optional `h` and `dh_out`); `sm_100a`/`sm_103a` use the register path (`dynamic_smem_bytes = 230528`) and `sm_107a` uses TMA staging (`dynamic_smem_bytes = 296960`).
- Every launch supports run-time programmatic dependent launch (`enable_pdl`, enabled by default).
- Import the public facade `cake_pplx.cake_situ_glu_mlp_det_train` rather than this backend package directly.
