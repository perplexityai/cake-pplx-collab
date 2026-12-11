# Cake training kernels: architecture

This repository holds the Cake training kernels for Perplexity. NVIDIA engineers maintain the kernels. Perplexity training engineers use them.

## Core requirement

Each kernel family is decoupled from the other families. When you integrate, you can take each family from a different commit.

The rest of this document explains how the repository meets this requirement.

## Terms

| Term | Meaning |
|---|---|
| Family | One operation, for example `kda` or `rmsnorm`. A family is the unit of release. |
| Mode | `det` or `nondet`. The mode is part of the name. No `deterministic=` keyword exists. |
| `det` | Bitwise identical output from run to run. |
| `nondet` | No bitwise promise. At its non-deterministic step, it raises the PyTorch deterministic-algorithms alert, or, while that mode is on, runs the step in a fixed order instead (the mhc backward on `sm_107a`). [docs/API.md](docs/API.md#det-and-nondet) lists the behavior of each family. It never falls back to `det`. |
| KCP | Context-parallel route. The suffix is `_kcp`. |
| Facade | Public module `cake_pplx.<module>`. It wraps one backend package. |
| Backend package | `cake_pplx._backends.<module>/`. Holds kernels, `build.json` and `csrc/`. |

The names follow this pattern:

- Public module: `cake_<op>_<det|nondet>_train[_kcp]`
- Autograd entry: `cake_<op>_<mode>[_kcp]`

## Repository layout

```
README.md
ARCHITECTURE.md
kernels/
  <family>/
    pyproject.toml  VERSION  README.md
    cake_pplx/
      cake_<op>_<mode>_train[_kcp].py          # public facades
      _backends/cake_<op>_<mode>_train[_kcp]/  # kernels, build.json, csrc/
    tests/  benchmarks/
tests/
  cross_family/
    <family>/       # tests that need another family, run on a pinned combination
      tests/  benchmarks/                      # same layout as kernels/<family>/
tools/              # check_isolation.py, templates/ (JIT shim and API decorator)
.github/workflows/
```

Each `kernels/<family>/` directory is an independent Python distribution named `cake-pplx-<family>`. It has its own `pyproject.toml`, `VERSION`, `README.md`, tests and benchmarks. mok has no `benchmarks/` directory.

The `det`, `nondet` and KCP variants of one family ship together. They share tests and reference code. `det` is the reference for `nondet`. fmha's tests use an FP64 oracle beside the same math in BF16; its `det` module is not compared bitwise with `nondet`. act_qdq has no `nondet` and no KCP module: no step of the op has an order to relax, and the op works on each token alone; its tests compare every output bit for bit with an FP64 oracle. clamped_swiglu, like gated_act_mxfp8, has no `nondet` module: every output is elementwise or a sum within one row. route_weight_scale has a `det` module only for the same reason: nothing sums across rows, so `nondet` and KCP are not applicable. situ_glu has no `nondet` and no KCP module: every activation output is elementwise, and its fused MLP `gate_up_forward` and `down_dgrad` steps sum each output tile's full K range in ascending K order inside one FP32 accumulator with no split-K, stream-K or atomics. gated_kv_compression has a `det` module only, because each of its outputs depends on one token pair and no non-deterministic step exists; its tests also use an FP64 oracle beside the same math in BF16.

## Overview

```mermaid
flowchart LR
  subgraph repo["cake-pplx-collab repository"]
    KDA["kernels/kda"]
    RMS["kernels/rmsnorm"]
    CONV["kernels/causal_conv1d"]
  end
  subgraph env["Consumer Python environment"]
    DKDA["cake-pplx-kda @ SHA A"]
    DRMS["cake-pplx-rmsnorm @ SHA B"]
    DCONV["cake-pplx-causal-conv1d @ SHA C"]
    NS["cake_pplx namespace (PEP 420)"]
  end
  KDA -->|"pip VCS URL @ SHA A"| DKDA
  RMS -->|"pip VCS URL @ SHA B"| DRMS
  CONV -->|"pip VCS URL @ SHA C"| DCONV
  DKDA --> NS
  DRMS --> NS
  DCONV --> NS
  DCONV -.->|"KCP context"| DKDA
```

## Family index

The repository has 24 families and 48 backend packages, about 380 MB in total. About 318 MB of this is generated CUDA in `csrc/`.

| Family | Backend packages | Distribution |
|---|---|---|
| `rmsnorm` | det, nondet | `cake-pplx-rmsnorm` |
| `rmsnorm_silu_gate` | det, nondet | `cake-pplx-rmsnorm-silu-gate` |
| `causal_conv1d` | det, nondet (each package also holds a KCP route; `_kcp` facades) | `cake-pplx-causal-conv1d` |
| `mhc` | det, nondet | `cake-pplx-mhc` |
| `mhc_head` | det, nondet | `cake-pplx-mhc-head` |
| `engram_gate` | det, nondet | `cake-pplx-engram-gate` |
| `attn_res` | det, nondet | `cake-pplx-attn-res` |
| `gdn` | det, det_kcp, nondet, nondet_kcp | `cake-pplx-gdn` |
| `kda` | det, det_kcp, nondet, nondet_kcp | `cake-pplx-kda` |
| `lm_head` | det, nondet | `cake-pplx-lm-head` |
| `moe_grouped_gemm` | det, nondet | `cake-pplx-moe-grouped-gemm` |
| `dense_gemm` | det, nondet | `cake-pplx-dense-gemm` |
| `gated_kv_compression` | det | `cake-pplx-gated-kv-compression` |
| `dsa_indexer` | det, nondet | `cake-pplx-dsa-indexer` |
| `dsa_sparse_attention` | det, det_kcp, nondet, nondet_kcp (the `_kcp` packages are Python only: no kernels, `build.json` or `csrc/`; they run the same-mode single-rank package's kernels) | `cake-pplx-dsa-sparse-attention` |
| `gqa` | det, nondet | `cake-pplx-gqa` |
| `fmha` | det, det_kcp, nondet, nondet_kcp (the `_kcp` packages are pure Python, no kernels of their own) | `cake-pplx-fmha` |
| `gated_act_mxfp8` | det | `cake-pplx-gated-act-mxfp8` |
| `clamped_swiglu` | det | `cake-pplx-clamped-swiglu` |
| `situ_glu` | det | `cake-pplx-situ-glu` |
| `engram_lookup` | det | `cake-pplx-engram-lookup` |
| `mok` | det (backend package `cake_mok_bf16`) | `cake-pplx-mok` |
| `act_qdq` | det | `cake-pplx-act-qdq` |
| `route_weight_scale` | det | `cake-pplx-route-weight-scale` |

pip normalizes `_` and `-` in distribution names. Both spellings resolve to the same distribution.

## Import namespace

`cake_pplx` is a PEP 420 namespace package. Each family adds modules to it:

- Facades: `cake_pplx/<module>.py`
- Backends: `cake_pplx/_backends/<module>/`

Do not add `cake_pplx/__init__.py` or `cake_pplx/_backends/__init__.py`. If you add one, one family takes ownership of the namespace and the other families break.

## Selecting a commit per family

Install each family from its own commit with a pip VCS URL. Use full commit SHAs.

`requirements.txt`:

```text
cake-pplx-kda @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/kda
cake-pplx-rmsnorm @ git+https://github.com/perplexityai/cake-pplx-collab@<other-sha>#subdirectory=kernels/rmsnorm
```

pip or uv:

```bash
pip install -r requirements.txt
# or
uv pip install -r requirements.txt
# or add one family to a uv project
uv add "cake-pplx-kda @ git+https://github.com/perplexityai/cake-pplx-collab@<sha>#subdirectory=kernels/kda"
```

Rules:

- One environment can hold only one commit of a family. The distribution name is unique.
- Different families can come from different commits.
- Record the selected SHAs in the lock file of the consumer repository.
- You can also use a family tag `<family>/vX.Y.Z` in place of a SHA.

## Isolation rules

CI enforces these rules with `tools/check_isolation.py` on every PR.

1. The runtime and test code of a family imports only these modules:
   - its own `cake_pplx` modules
   - `torch`, `tvm_ffi`, `numpy`, `pytest`
   - the Python standard library
2. No shared runtime package exists. Each family has its own copy of the small common pieces:
   - the JIT build shim (`_cake_pplx_jit.py` in each backend package)
   - the API decorator (`_cake_pplx_api_<family>.py`, a no-op)
   - `cake_ffi_checks.h`
   - the test helpers

   These copies can diverge.
3. `tools/` at the repository root is only for development. Kernels never import it.
4. Do not add `__init__.py` at the namespace levels.
5. A change in `kernels/<family>/` must not change another family. Use one family per PR. Changes to repo-wide tooling are the exception.

Backend packages already import no other backend package. Kernel sources include only CUDA headers, `tvm_ffi` headers and a local `cake_ffi_checks.h`.

## Cross-family contract: KCP context

There is one cross-family runtime contract. The `causal_conv1d` KCP route consumes the context object that the KDA or GDN KCP `..._build_context` function builds. An example is `CakeKDADetKcpContext`.

- The contract is a documented duck-typed protocol.
- Planned, not implemented yet: a version integer, `KCP_CONTEXT_PROTOCOL`, that `causal_conv1d` checks at run time, raising a clear error on a mismatch. Until then, pin `causal_conv1d` with a `kda`/`gdn` commit that was tested together.
- Tests that need another family live in `tests/cross_family/<family>/`, not in `kernels/<family>/tests/`.
- Run them in one environment that has the families they need, each at a chosen commit.

If you change the context shape, update the consumer side in a separate PR and record the tested combination. Once `KCP_CONTEXT_PROTOCOL` exists, also increase it.

## Build and runtime

Runtime dependencies:

- `torch`
- `apache-tvm-ffi>=0.1.11,<0.2`
- CUDA toolkit >= 12.8 with `nvcc`, for JIT builds

Each backend package has these files:

| File | Purpose |
|---|---|
| `build.json` | Self-contained build manifest, schema `cake-build/1`. It lists per-library sources, the sha256 closure, the arch flags (`sm_100a`, `sm_103a`, `sm_107a`), compile and link flags, and the minimum CUDA version. |
| `cake_build.py` | Library loader. It loads `aot/<name>.so` when a builder made it, else builds the library through the JIT shim. |
| `_cake_pplx_jit.py` | JIT shim. It compiles one manifest entry with `nvcc` and caches the result under `$CAKE_PPLX_CACHE_DIR` (default `~/.cache/cake_pplx`). |
| `cake_jit.py` | The package's library registry, used by the backend code. |
| `csrc/` | CUDA sources. |

Build paths:

- **JIT (default).** If no prebuilt `.so` exists, the loader builds from `build.json` the first time you use the kernel. The shim uses exactly the manifest's arch flags, so it never adds a generic `sm_XX` target.
- **AOT (optional).** A builder compiles the manifest into `aot/` and writes `aot/build_info.json`. A per-family wheel builder is planned.

## CI

- Each PR runs the isolation check.
- A path-filtered matrix runs only the families that changed.
- For each changed family, CI installs only that family from the PR head, with the default (CUDA) build of torch. Then it imports every public module and runs all tests of that family on the CPU runner, outside the source tree. Tests that need a GPU skip.
- Actions are pinned to full commit SHAs (organization policy).
- GPU tests and `tests/cross_family/` tests are not in the GitHub CI yet. Run them on Blackwell machines (`sm_100a`, `sm_103a`, `sm_107a`) before you merge a family change.

## Running tests

Run the tests of a family against the installed distribution, not the source tree. Copy `tests/`, `benchmarks/` (some tests read it; mok has none) and `pyproject.toml` to a directory outside `kernels/<family>/`, then run pytest there.

```bash
pip install "./kernels/kda[test]"
mkdir -p /tmp/kda-tests
cp -r kernels/kda/tests kernels/kda/benchmarks kernels/kda/pyproject.toml /tmp/kda-tests/
cd /tmp/kda-tests && python -m pytest -p no:cacheprovider tests
```

Run the tests of `tests/cross_family/<family>/` the same way, in an environment that has every family they import. For example, `tests/cross_family/causal_conv1d/` needs `kda` and `gdn` too. Tests that need several GPUs start their own processes when one process sees all GPUs. Run them with the `SLURM_*` task variables unset.

## Release a family

1. Change only files in `kernels/<family>/`.
2. Increase the version in `kernels/<family>/VERSION`. Increase it only for changes in that directory.
3. Merge the PR after the family CI passes.
4. Tag the merge commit `<family>/vX.Y.Z`.
5. Consumers update the SHA or tag for that family. Other family pins do not change.

## Open items

- **GPU CI.** The GPU CI runners are not yet configured, and no CI lane runs `tests/cross_family/` yet.
- **Architecture coverage.** The kernels are validated on GB300 (`sm_103a`) only. `sm_100a` and `sm_107a` are not validated yet. Exceptions: fmha (its single-rank modules; its KCP modules: see the root README's status), causal_conv1d, mhc, mhc_head, mok and rmsnorm are validated on GB200 (`sm_100a`), GB300 (`sm_103a`) and VR200 (`sm_107a`), and act_qdq, clamped_swiglu, dsa_sparse_attention, engram_lookup, gated_kv_compression, kda and situ_glu on B200 (`sm_100a`), GB300 (`sm_103a`) and VR200 (`sm_107a`); attn_res on B200 and GB200 (`sm_100a`), GB300 (`sm_103a`), VR200 and R200 (`sm_107a`).
- **Wheel publication.** We have not decided whether to publish wheels to a package index.
- **KCP context protocol.** Add the `KCP_CONTEXT_PROTOCOL` version check for the `causal_conv1d`/KDA/GDN KCP context, starting at version 1.
