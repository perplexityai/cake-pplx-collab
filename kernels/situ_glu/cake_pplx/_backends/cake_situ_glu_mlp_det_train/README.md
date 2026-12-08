# `cake_situ_glu_mlp_det_train`

Deterministic fused dense GEMM + SiTU-GLU training backend for SM100 (`sm_100a`), SM103 (`sm_103a`) and SM107 (`sm_107a`).

Round 1 provides `cake_situ_glu_mlp_det_train_down_dgrad`, fusing `dh = bf16(grad_y @ w_down)` and the SiTU-GLU backward (`d_gate`, `d_up`, optional `h` and `dh_out`) into a single persistent 2-CTA launch (whole tiles only, ascending K order in one FP32 accumulator, no split-K/stream-K/atomics, no workspace).

- `sm_100a` and `sm_103a` load `gate` and `up` through registers (`dynamic_smem_bytes = 230528`).
- `sm_107a` stages `gate` and `up` through TMA into oversized shared memory (`dynamic_smem_bytes = 296960`).
- Every launch supports run-time programmatic dependent launch (`enable_pdl`, enabled by default).
- Import the public facade `cake_pplx.cake_situ_glu_mlp_det_train` rather than this backend package directly.
