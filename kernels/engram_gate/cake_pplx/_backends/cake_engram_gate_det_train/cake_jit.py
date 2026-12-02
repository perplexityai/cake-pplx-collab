"""
Copyright (c) 2026, NVIDIA CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Registry of the Cake Engram context gate training kernels: four streams of
width 5120 (SM100 / SM103 / SM107), deterministic package.  The loader
and the launch plan are :mod:`.cake_backend`.

Every record of ``MODULES`` is one generated program: a CUDA device
translation unit plus a tvm-ffi binding, compiled once per architecture.  A
record is keyed by ``<stage>_<acc>`` for the two stages that sum the dot
product (``fwd`` and ``bwd``) and by the stage name for ``dw_reduce``, and
carries the host plan: the ``stage`` it serves, the architectures it is
delivered for and the ``run`` entry.  The derived leaves (``library``,
``kernel_symbol``, ``launch``, ``arg_plan``) are written by the code
generator from the rendered binding; ``library`` is the program identity
(``cake_engram_gate_det_train_<20 hex>``), so a kernel swap renames it.
``MODULES`` is a literal table (the generator and the manifest checker read
it with ``ast.literal_eval``).

The stages, in launch order: ``fwd`` (per token and stream, the RMS of the
stream and of its key, the weighted dot product, the signed square-root gate
and ``out = bf16(x + gate * value)``; nothing is saved for the backward),
``bwd`` (recomputes the forward sums from the inputs; writes dX, dK, dV
and one FP32 row of the weight-gradient partial sums per cluster,
``[clusters, 4, 5120]``, every row written in full) and ``dw_reduce`` (sums the
partial rows in one fixed order and writes ``dq_weight = dw * k_weight`` and
``dk_weight = dw * q_weight`` in FP32).  Every sum has one fixed order, so every
output is bitwise reproducible run to run on one device: the cluster count
follows the token count, the record, the device and whether the call has a
token mask, nothing else.

The ``fwd`` and ``bwd`` kernels give each token to one cluster of four CTAs
(each CTA owns 1280 of the 5120 columns of every stream) and walk the tokens
persistently: cluster ``c`` of ``n`` serves the tokens ``c, c + n, ...``.
The grid is ``(4 * n, 1, 1)`` with ``n = min(T, resident clusters)``, the
clusters one device holds at once (:func:`resident_clusters`: measured per
architecture, SM count and CTAs per SM), or ``n = min(T, entry)`` with the
device's entry of :data:`LARGE_BWD_CLUSTERS` for a backward call of at least
:data:`LARGE_BWD_MIN_TOKENS` tokens, or of :data:`HELD_FWD_CLUSTERS` for a
forward call of at most that many tokens or without a token mask of at least
:data:`HELD_FWD_UNMASKED_MIN_TOKENS` tokens (:func:`clusters`); any grid is
correct (the clusters never wait on each other).  The dot product
``P = sum_d w_d h_d k_d`` is summed in one of two ways: ``dot2`` as a
compensated FP32 dot product (each
product split with an FMA, each running sum with an error-free two-sum, the
error words summed in FP32 and added once at the end) or ``f32`` in one FP32
word.  ``fwd`` ships both (``fwd_f32`` the default, ``fwd_dot2`` opt-in);
``bwd`` sums ``P`` as ``dot2`` only, which serves either forward (it recomputes
``P`` from the inputs), in two programs with the same bits: ``bwd_dot2`` and
``bwd_dot2_stage``, which also stages the next token's ``dout``, ``x`` and
``key`` slices in shared memory by ``cp.async``.  A call without a token mask
of at least :data:`STAGE_BWD_MIN_TOKENS` tokens on an architecture of
:data:`STAGE_BWD_ARCHES` launches ``bwd_dot2_stage``.  A call with a token
mask of at least the :data:`ORDER_BWD_MIN_TOKENS` tokens of its architecture
launches ``bwd_dot2_order``, which reads the mask itself: each cluster serves
its kept tokens in ascending order on the stage program's path, then its
masked tokens with only ``dout`` read.  Its ``dx``, ``dkey`` and ``dvalue``
are the bits of ``bwd_dot2``; its weight-gradient row of a cluster adds that
cluster's kept tokens in their order, and with every token kept every output
is the output of ``bwd_dot2``.  Every other call launches ``bwd_dot2``
(:func:`backward_record`).  Every other sum is one FP32 word.  Nothing
launches cooperatively.

The ``fwd_f32`` record also has a ``cta1`` form, ``fwd_f32_cta1``: one CTA
of 640 threads per token (the warps of the cluster's four CTAs in one CTA,
exchanging through its shared memory), the same sums in the same order, so
the same bits.  It runs one CTA an SM on ``(n, 1, 1)`` CTAs with
``n = min(T, SMs)`` (:func:`resident_units`), so it fills every SM where the
four-CTA clusters leave some idle (VR200: 184 clusters on 212 SMs).  A
forward call launches it from the :data:`CTA1_FWD_MIN_TOKENS` tokens of its
architecture, SM count and summation, every other call the cluster program
(:func:`forward_record`).  ``fwd_dot2`` has no ``cta1`` form.

``fwd_f32`` and its ``cta1`` form each have a routed form for a call with a
token mask, ``fwd_f32_route`` and ``fwd_f32_cta1_route`` (sm_107a only),
which take two more parameters, ``route_min`` and ``route_shift``: the
kernel counts the masked tokens ``z``; with ``z`` at least ``max(route_min,
ceil(T / 2^route_shift))`` each unit serves its kept tokens first, then its
masked ones, and otherwise it walks the tokens as the unrouted program does
(with no mask byte read a token when ``z == 0``).  Each token's ``out``
takes the same sums in the same order on every walk, so the same bits.  A
routed program takes at most :data:`ROUTE_FWD_MAX_TOKENS` tokens.  A record
with a ``bound`` entry is a bound form of a routed record, named
``<routed>_<route_min>_<route_shift>`` (:func:`bound_record`): the routed
record's kernel with the two values held in its binding, so it takes its
unrouted record's parameters (:data:`BOUND_RECORDS`,
:func:`route_arguments`).  A call with a token mask of
:data:`ROUTE_FWD_MIN_TOKENS` to :data:`ROUTE_FWD_MAX_TOKENS` tokens on a
device and form that table holds launches the bound form of the routed form
of its record at the device's :data:`ROUTE_FWD_ARGUMENTS`
(:func:`forward_record`).
"""

from __future__ import annotations

from typing import Any

ARCHES = ("sm_100a", "sm_103a", "sm_107a")
ARCH_BY_CAPABILITY = {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}
# The fixed operand geometry: four residual streams of width 5120.
STREAMS = 4
HIDDEN = 5120
PACKAGE = "cake_pplx._backends.cake_engram_gate_det_train"
LIBRARY_PREFIX = "cake_engram_gate_det_train"
MANIFEST = "build.json"

# The stages of one training step, in launch order (``fwd`` in the forward,
# ``bwd`` then ``dw_reduce`` in the backward).
STAGES = ("fwd", "bwd", "dw_reduce")
# The summations of the dot product P each stage that sums it ships; a record
# of ``fwd`` or ``bwd`` is named ``<stage>_<acc>``.  The one backward sums P
# compensated after either forward.
ACC_MODES: dict[str, tuple[str, ...]] = {"fwd": ("f32", "dot2"), "bwd": ("dot2",)}

MODULES: dict[str, dict[str, Any]] = {
    "bwd_dot2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dout"], ["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "dx"], ["buffer", "dkey"], ["buffer", "dvalue"], ["buffer", "dw_part"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_d0c6b3417c9cd0b85e9f",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 43520,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_d0c6b3417c9cd0b85e9f",
        "stage": "bwd",
    },
    "bwd_dot2_order": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dout"], ["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "dx"], ["buffer", "dkey"], ["buffer", "dvalue"], ["buffer", "dw_part"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_d025b699fdc9fd358684",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 75008,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_d025b699fdc9fd358684",
        "stage": "bwd",
    },
    "bwd_dot2_stage": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dout"], ["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "dx"], ["buffer", "dkey"], ["buffer", "dvalue"], ["buffer", "dw_part"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_f432570962d690736ab8",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 74880,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_f432570962d690736ab8",
        "stage": "bwd",
    },
    "dw_reduce": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "dw_part"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "dq"], ["buffer", "dk"], ["parameter", "NP"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_86e6b25d037311a56d45",
        "launch": {
            "block": (256, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 4096,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_86e6b25d037311a56d45",
        "stage": "dw_reduce",
    },
    "fwd_dot2": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_d68e1766584b775b8f3f",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 23040,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_d68e1766584b775b8f3f",
        "stage": "fwd",
    },
    "fwd_f32": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_1857a748ab0245abafbe",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 23040,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_1857a748ab0245abafbe",
        "stage": "fwd",
    },
    "fwd_f32_cta1": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_ac9ccca56ddc1ebd50d5",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 83584,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_ac9ccca56ddc1ebd50d5",
        "stage": "fwd",
    },
    "fwd_f32_cta1_route": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["parameter", "route_min"], ["parameter", "route_shift"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_b10f025a23ba668a4eb6",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 87936,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_b10f025a23ba668a4eb6",
        "stage": "fwd",
    },
    "fwd_f32_cta1_route_424_3": {
        "arches": ["sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "bound": {"record": "fwd_f32_cta1_route", "route_min": 424, "route_shift": 3},
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_b10f025a23ba668a4eb6",
        "launch": {
            "block": (640, 1, 1),
            "cluster": (1, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 87936,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_67ac1b697d9a797d7578",
        "stage": "fwd",
    },
    "fwd_f32_route": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["parameter", "route_min"], ["parameter", "route_shift"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 27392,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "stage": "fwd",
    },
    "fwd_f32_route_250_3": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "bound": {"record": "fwd_f32_route", "route_min": 250, "route_shift": 3},
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 27392,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_a8e018dae674c66dc393",
        "stage": "fwd",
    },
    "fwd_f32_route_284_3": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "bound": {"record": "fwd_f32_route", "route_min": 284, "route_shift": 3},
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 27392,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_75213a9997c8bf5b55eb",
        "stage": "fwd",
    },
    "fwd_f32_route_296_3": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "bound": {"record": "fwd_f32_route", "route_min": 296, "route_shift": 3},
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 27392,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_cfaa017dc25aa9e056da",
        "stage": "fwd",
    },
    "fwd_f32_route_368_3": {
        "arches": ["sm_100a", "sm_103a", "sm_107a"],
        "arg_plan": [["buffer", "x"], ["buffer", "key"], ["buffer", "value"], ["buffer", "q_weight"], ["buffer", "k_weight"], ["buffer", "mask"], ["buffer", "out"], ["parameter", "T"], ["parameter", "eps"], ["parameter", "clamp"], ["parameter", "wmode"], ["grid", "grid_x"], ["grid", "grid_y"], ["grid", "grid_z"]],
        "bound": {"record": "fwd_f32_route", "route_min": 368, "route_shift": 3},
        "ffi_entry": "run",
        "kernel_symbol": "kernel_cake_engram_gate_det_train_a3c46403ff000ab229d6",
        "launch": {
            "block": (160, 1, 1),
            "cluster": (4, 1, 1),
            "cooperative": False,
            "dynamic_smem_bytes": 27392,
            "use_pdl": False,
        },
        "library": "cake_engram_gate_det_train_597c063ed918ee6a127a",
        "stage": "fwd",
    },
}

# The bound records (each with a ``bound`` entry: a routed record and its
# ``route_min`` and ``route_shift``) -> their routed record.  A bound record
# launches its routed record's kernel with the two values held in its
# binding, so it takes its unrouted record's parameters.
BOUND_RECORDS: dict[str, str] = {name: rec["bound"]["record"] for name, rec in MODULES.items() if "bound" in rec}
# CTAs of one cluster; a token's columns are split over them.
CLUSTER_CTAS = 4
# CTAs per SM each ``fwd`` / ``bwd`` program holds at once: the launch bound of
# its build, which its register count reaches on every architecture (its
# threads and shared memory would allow more).
CTAS_PER_SM = {
    "fwd_f32": 4,
    "fwd_dot2": 4,
    "fwd_f32_route": 4,
    "bwd_dot2": 3,
    "bwd_dot2_stage": 3,
    "bwd_dot2_order": 3,
}
# A bound record holds what its routed record holds (the same kernel).
CTAS_PER_SM.update({name: CTAS_PER_SM[routed] for name, routed in BOUND_RECORDS.items() if routed in CTAS_PER_SM})
# The backward program a call launches (:func:`backward_record`): the two give the
# same bits; ``bwd_dot2_stage`` is the faster one in a call without a token mask
# of at least ``STAGE_BWD_MIN_TOKENS`` tokens on these architectures, and the
# slower one or no faster one everywhere else (a call with a mask tensor, even an
# all-true one, fewer tokens, or another architecture).
STAGE_BWD_ARCHES: frozenset[str] = frozenset({"sm_100a", "sm_103a", "sm_107a"})
STAGE_BWD_MIN_TOKENS = 4096
# A call with a token mask launches ``bwd_dot2_order`` from these token counts
# on these architectures and ``bwd_dot2`` below them; the two give the same
# ``dx``, ``dkey`` and ``dvalue`` bits.  Each threshold comes from timing the
# two programs on the devices of its architecture with token masks from every
# token kept to none kept.
ORDER_BWD_MIN_TOKENS: dict[str, int] = {"sm_100a": 4096, "sm_103a": 6144, "sm_107a": 4096}
# The forward record a call launches (:func:`forward_record`): ``fwd_f32``'s
# ``cta1`` form gives the same bits; it is the faster one from
# ``CTA1_FWD_MIN_TOKENS[(arch, sm_count, acc)]`` tokens on a device (its
# architecture and SM count) and summation the table holds, and the slower
# one or no faster one at fewer tokens and everywhere else, including other
# SM counts of the architecture, which were not measured.  The sm_107a entry
# was measured on VR200 of the 4752 MHz memory-clock class; on the 3186 MHz
# class, which the architecture and SM count do not tell apart, the cta1 form
# is slower with a random half of the tokens masked.  Its CTA of 640 threads
# takes a whole SM (its launch bound), so the device holds one a SM.
CTA1_FWD_MIN_TOKENS: dict[tuple[str, int, str], int] = {("sm_107a", 212, "f32"): 16384}
# The ``cta1`` form of the ``fwd`` records (``fwd_dot2`` has none), its
# routed form and the bound forms of that.
CTA1_RECORDS: frozenset[str] = frozenset(
    ("fwd_f32_cta1", "fwd_f32_cta1_route", *(name for name, of in BOUND_RECORDS.items() if of == "fwd_f32_cta1_route"))
)
# The routed form of each ``fwd`` record that has one.
ROUTE_RECORDS: dict[str, str] = {"fwd_f32": "fwd_f32_route", "fwd_f32_cta1": "fwd_f32_cta1_route"}
# The most tokens a routed program takes (its kernel requires ``T <= 2^30``).
ROUTE_FWD_MAX_TOKENS = 2**30
# A call with a token mask of ``ROUTE_FWD_MIN_TOKENS[(arch, sm_count, form)]``
# to :data:`ROUTE_FWD_MAX_TOKENS` tokens on a device (its architecture and SM
# count) and form (``"cluster"`` for a four-CTA record, ``"cta1"`` for a
# ``cta1`` one) the table holds launches the bound form of the routed form of
# its record at the device's ``ROUTE_FWD_ARGUMENTS`` (``route_min`` and
# ``route_shift``, :func:`bound_record`), and the unrouted record everywhere
# else.  The routed kernel walks a call's kept tokens first when its masked
# count ``z`` is at least ``max(route_min, ceil(T / 2^route_shift))``.
# ``route_min`` is twice the units of the form the device holds with a token
# mask (B300: 125 clusters).
ROUTE_FWD_MIN_TOKENS: dict[tuple[str, int, str], int] = {
    ("sm_103a", 148, "cluster"): 4096,
    ("sm_103a", 152, "cluster"): 4096,
}
ROUTE_FWD_ARGUMENTS: dict[tuple[str, int, str], tuple[int, int]] = {
    ("sm_103a", 148, "cluster"): (250, 3),
    ("sm_103a", 152, "cluster"): (296, 3),
}
# Whole four-CTA clusters one device holds at once, by the CTAs per SM of a
# program: (architecture, SM count) -> {CTAs per SM: clusters}, as
# ``cudaOccupancyMaxActiveClusters`` reported them (spread cluster scheduling,
# as the programs launch).  The count follows the CTAs per SM, not the program:
# the programs of this family with one count of CTAs per SM gave one count of
# clusters.  Every entry was measured on the shipped programs, 4 on the two
# forward programs and 3 on the backward program: B200 (148 SMs) 142 / 104;
# GB200 (152 SMs) 148 / 110; GB300 (152 SMs) 148 / 110; VR200 (212 SMs)
# 184 / 138.  The four CTAs of a cluster share one GPC, so a device holds
# fewer clusters than CTAs per SM * SMs / 4.
RESIDENT_CLUSTERS: dict[tuple[str, int], dict[int, int]] = {
    ("sm_100a", 148): {3: 104, 4: 142},
    ("sm_100a", 152): {3: 110, 4: 148},
    ("sm_103a", 152): {3: 110, 4: 148},
    ("sm_107a", 212): {3: 138, 4: 184},
}
# On a device or a count of CTAs per SM the table does not hold, the grid takes
# this fraction of CTAs per SM * SMs / 4 clusters: less than every measured
# device holds (the least, VR200, holds 0.868 of it).  Any grid is correct;
# a grid past the resident clusters is slow (a cluster that is not resident
# starts its tokens only after a resident one has walked all of its own, about
# twice the time at a large token count), a smaller one leaves CTA slots idle.
UNMEASURED_CLUSTER_FRACTION = 0.85
# The backward grid of a call of many tokens where it is not the resident
# count: (architecture, SM count) -> the clusters of the ``bwd`` records (all
# three backward programs) for a call of at least :data:`LARGE_BWD_MIN_TOKENS`
# tokens.  Every smaller backward call keeps :func:`resident_clusters` (the
# forward: :data:`HELD_FWD_CLUSTERS`).  B300 (148 SMs) has no
# ``RESIDENT_CLUSTERS`` entry (the fallback gives 125 forward and 94 backward
# clusters) and holds 142 / 104 clusters.  From 2048 tokens its backward runs
# 104, all it holds.  Below 2048 tokens it keeps 94: at 129 tokens with a token
# mask, 104 clusters were slower.
LARGE_BWD_CLUSTERS: dict[tuple[str, int], int] = {("sm_103a", 148): 104}
LARGE_BWD_MIN_TOKENS = 2048
# The forward grid of a device whose forward clusters were measured but which
# the resident table does not hold: (architecture, SM count) -> the clusters of
# the four-CTA ``fwd`` records it holds.  A forward call of at most that many
# tokens runs one cluster a token (one wave), with a token mask or without one;
# a forward call without a token mask of at least
# :data:`HELD_FWD_UNMASKED_MIN_TOKENS` tokens runs that many clusters; every
# other forward call keeps :func:`resident_clusters`.  B300 (148 SMs) holds 142
# forward clusters, where the fallback gives 125, so a call of 126 to 142
# tokens took two waves.  A call with a token mask of more than 142 tokens
# keeps 125: at 142 clusters the forward ran slower with every second token
# masked.  Below 4096 tokens a call without one keeps 125 too.
HELD_FWD_CLUSTERS: dict[tuple[str, int], int] = {("sm_103a", 148): 142}
HELD_FWD_UNMASKED_MIN_TOKENS = 4096
# Columns of the flattened [4 * 5120] weight gradient one CTA of ``dw_reduce``
# sums (32 lanes of four columns; its eight warps split the partial rows).
DW_REDUCE_COLUMNS_PER_CTA = 128


def record(stage: str, acc: str = "dot2") -> str:
    """The ``MODULES`` record of ``stage`` for the dot-product summation ``acc``
    (default ``dot2``, the one every stage ships; ``dw_reduce`` has one record
    and ignores it)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; the stages are {list(STAGES)}")
    if stage == "dw_reduce":
        return stage
    if acc not in ACC_MODES[stage]:
        raise ValueError(f"unknown acc {acc!r} for {stage!r}; it ships {list(ACC_MODES[stage])}")
    return f"{stage}_{acc}"


def backward_record(arch: str, masked: bool, T: int) -> str:
    """The ``bwd`` record a backward call of ``T`` tokens launches on ``arch``:
    ``bwd_dot2_stage`` for a call without a token mask (``masked`` False) of at
    least :data:`STAGE_BWD_MIN_TOKENS` tokens on an architecture of
    :data:`STAGE_BWD_ARCHES`, ``bwd_dot2_order`` for a call with a token mask
    of at least the :data:`ORDER_BWD_MIN_TOKENS` tokens of ``arch``, else
    ``bwd_dot2``.  ``bwd_dot2_stage`` gives the bits of ``bwd_dot2``;
    ``bwd_dot2_order`` gives its ``dx``, ``dkey`` and ``dvalue``."""
    if masked:
        least = ORDER_BWD_MIN_TOKENS.get(arch)
        return "bwd_dot2_order" if least is not None and T >= least else "bwd_dot2"
    staged = T >= STAGE_BWD_MIN_TOKENS and arch in STAGE_BWD_ARCHES
    return "bwd_dot2_stage" if staged else "bwd_dot2"


def forward_record(arch: str, sm_count: int, acc: str, T: int, masked: bool = False) -> str:
    """The ``fwd`` record a forward call of ``T`` tokens summing ``P`` as
    ``acc`` with a token mask (``masked``) or without one launches on a
    device of ``arch`` with ``sm_count`` SMs: ``fwd_<acc>_cta1`` from the
    :data:`CTA1_FWD_MIN_TOKENS` tokens of ``(arch, sm_count, acc)`` when the
    table holds it, else ``fwd_<acc>``; with a token mask, from the
    :data:`ROUTE_FWD_MIN_TOKENS` tokens of ``(arch, sm_count, form)`` to
    :data:`ROUTE_FWD_MAX_TOKENS` when that table holds it, the bound form of
    that record's routed form (:data:`ROUTE_RECORDS`) at the
    :data:`ROUTE_FWD_ARGUMENTS` of ``(arch, sm_count, form)``
    (:func:`bound_record`).  Every one gives the same bits."""
    name = record("fwd", acc)
    least = CTA1_FWD_MIN_TOKENS.get((arch, sm_count, acc))
    if least is not None and T >= least:
        name = f"{name}_cta1"
    if masked:
        routed = ROUTE_RECORDS.get(name)
        if routed is not None:
            key = (arch, sm_count, route_form(name))
            least = ROUTE_FWD_MIN_TOKENS.get(key)
            if least is not None and least <= T <= ROUTE_FWD_MAX_TOKENS:
                return bound_record(routed, *ROUTE_FWD_ARGUMENTS[key])
    return name


def route_form(record_name: str) -> str:
    """The form of the ``fwd`` record ``record_name`` the route tables key on:
    ``"cta1"`` for a ``cta1`` record (:data:`CTA1_RECORDS`), else
    ``"cluster"``."""
    return "cta1" if record_name in CTA1_RECORDS else "cluster"


def bound_record(record_name: str, route_min: int, route_shift: int) -> str:
    """The bound form of the routed ``fwd`` record ``record_name`` at
    ``route_min`` and ``route_shift``:
    ``<record_name>_<route_min>_<route_shift>``, the ``MODULES`` record whose
    ``bound`` entry names the three."""
    return f"{record_name}_{route_min}_{route_shift}"


def route_arguments(record_name: str) -> tuple[int, int]:
    """``(route_min, route_shift)`` the binding of the bound record
    ``record_name`` holds: its ``bound`` entry (``KeyError`` for a record that
    is not bound)."""
    bound = MODULES[record_name]["bound"]
    return bound["route_min"], bound["route_shift"]


def token_bounds(arch: str, sm_count: int, routed: bool = True) -> tuple[int, ...]:
    """The token counts, in ascending order, from which a call on a device of
    ``arch`` with ``sm_count`` SMs may launch another record or another grid:
    :data:`LARGE_BWD_MIN_TOKENS`, :data:`STAGE_BWD_MIN_TOKENS`, the
    :data:`ORDER_BWD_MIN_TOKENS` of ``arch``, the :data:`CTA1_FWD_MIN_TOKENS`
    of the device, with ``routed`` the :data:`ROUTE_FWD_MIN_TOKENS` of the
    device and one token more than :data:`ROUTE_FWD_MAX_TOKENS` on a device
    of that table and, on a device of :data:`HELD_FWD_CLUSTERS`, one token
    more than its entry and :data:`HELD_FWD_UNMASKED_MIN_TOKENS` (those above
    one token).  Below the first, between two neighbours and from the last,
    :func:`forward_record`, :func:`backward_record` and
    :func:`persistent_clusters` give one answer for every token count of a
    mask choice, so the host looks a call's record and grid up once per
    device, mask choice and token class (:mod:`.cake_backend`).  Only a
    forward call with a token mask summing as FP32 can launch a routed
    record, so the plans of every other call leave the route bounds out
    (``routed`` False): they read the bounds of a device without a route.
    A rule on another token count adds it here."""
    found = {LARGE_BWD_MIN_TOKENS, STAGE_BWD_MIN_TOKENS}
    order = ORDER_BWD_MIN_TOKENS.get(arch)
    if order is not None:
        found.add(order)
    found.update(least for (at, sms, _), least in CTA1_FWD_MIN_TOKENS.items() if (at, sms) == (arch, sm_count))
    if routed:
        found.update(least for (at, sms, _), least in ROUTE_FWD_MIN_TOKENS.items() if (at, sms) == (arch, sm_count))
        if any((at, sms) == (arch, sm_count) for at, sms, _ in ROUTE_FWD_MIN_TOKENS):
            found.add(ROUTE_FWD_MAX_TOKENS + 1)
    held = HELD_FWD_CLUSTERS.get((arch, sm_count))
    if held is not None:
        found.update((held + 1, HELD_FWD_UNMASKED_MIN_TOKENS))
    return tuple(sorted(least for least in found if least > 1))


def unit_ctas(record_name: str) -> int:
    """CTAs of one unit of the persistent grid of the ``fwd`` or ``bwd`` record
    ``record_name``: its launch's cluster (four CTAs, one for a ``cta1``
    forward)."""
    return int(MODULES[record_name]["launch"]["cluster"][0])


def resident_units(record_name: str, arch: str, sm_count: int) -> int:
    """The units of the persistent grid of the ``fwd`` or ``bwd`` record
    ``record_name`` one device of ``arch`` with ``sm_count`` SMs holds at
    once: its CTAs for a ``cta1`` forward (one an SM), else its four-CTA
    clusters (:func:`resident_clusters`); at least one."""
    if record_name in CTA1_RECORDS:
        return max(1, sm_count)
    return resident_clusters(record_name, arch, sm_count)


def resident_clusters(record_name: str, arch: str, sm_count: int) -> int:
    """The four-CTA clusters of the ``fwd`` or ``bwd`` record ``record_name``
    one device of ``arch`` with ``sm_count`` SMs holds at once: the
    :data:`RESIDENT_CLUSTERS` entry of its ``CTAS_PER_SM``, else
    :data:`UNMEASURED_CLUSTER_FRACTION` of ``CTAS_PER_SM * sm_count / 4``; at
    least one."""
    per_sm = CTAS_PER_SM[record_name]
    measured = RESIDENT_CLUSTERS.get((arch, sm_count), {}).get(per_sm)
    if measured is not None:
        return measured
    return max(1, int(UNMEASURED_CLUSTER_FRACTION * per_sm * sm_count) // CLUSTER_CTAS)


def persistent_clusters(record_name: str, arch: str, sm_count: int, tokens: int, masked: bool) -> int:
    """The units (four-CTA clusters, or the CTAs of a ``cta1`` forward) of the
    persistent grid of the ``fwd`` or ``bwd`` record ``record_name`` in a call
    of ``tokens`` tokens with a token mask (``masked``) or without one on a
    device of ``arch`` with ``sm_count`` SMs before the token count caps them:
    for a ``bwd`` record in a call of at least :data:`LARGE_BWD_MIN_TOKENS`
    tokens the :data:`LARGE_BWD_CLUSTERS` entry of the device if it has one;
    for a four-CTA ``fwd`` record in a call of at most the
    :data:`HELD_FWD_CLUSTERS` entry of the device tokens, or without a token
    mask of at least :data:`HELD_FWD_UNMASKED_MIN_TOKENS` tokens, that entry;
    else :func:`resident_units`."""
    stage = MODULES[record_name]["stage"]
    if stage == "bwd" and tokens >= LARGE_BWD_MIN_TOKENS:
        entry = LARGE_BWD_CLUSTERS.get((arch, sm_count))
        if entry is not None:
            return entry
    if stage == "fwd" and record_name not in CTA1_RECORDS:
        entry = HELD_FWD_CLUSTERS.get((arch, sm_count))
        if entry is not None and (tokens <= entry or (not masked and tokens >= HELD_FWD_UNMASKED_MIN_TOKENS)):
            return entry
    return resident_units(record_name, arch, sm_count)


def clusters(record_name: str, tokens: int, arch: str, sm_count: int, masked: bool) -> int:
    """The unit count of the persistent grid of the ``fwd`` or ``bwd`` record
    ``record_name`` (four-CTA clusters, or the CTAs of a ``cta1`` forward) in a
    call of ``tokens`` tokens with a token mask (``masked``) or without one:
    :func:`persistent_clusters` of the call (the units the device holds at
    once, or the grid of the call's table), never more units than tokens, at
    least one."""
    return max(1, min(tokens, persistent_clusters(record_name, arch, sm_count, tokens, masked)))


def dw_reduce_grid() -> tuple[int, int, int]:
    """The ``dw_reduce`` grid: one CTA per ``DW_REDUCE_COLUMNS_PER_CTA``
    columns of the ``[4, 5120]`` gradient, whatever the token count and the
    device."""
    return (STREAMS * HIDDEN // DW_REDUCE_COLUMNS_PER_CTA, 1, 1)


def grid(record_name: str, tokens: int, arch: str, sm_count: int, masked: bool) -> tuple[int, int, int]:
    """The launch grid of ``record_name`` for a call of ``tokens >= 1`` tokens
    with a token mask (``masked``) or without one on a device of ``arch`` with
    ``sm_count`` SMs: ``(4 * clusters, 1, 1)`` for ``fwd`` and ``bwd``
    (``(clusters, 1, 1)`` CTAs for a ``cta1`` forward), :func:`dw_reduce_grid`
    for ``dw_reduce``."""
    if MODULES[record_name]["stage"] == "dw_reduce":
        return dw_reduce_grid()
    return (unit_ctas(record_name) * clusters(record_name, tokens, arch, sm_count, masked), 1, 1)
