# Copyright 2026 Cursor Research
# Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
# Modified: standalone CUDA module loading; original host launch boundaries.
"""MoK functional adapter over the generated training kernels.

Copies, barriers, scheduler, epilogues and empty-expert zeroing retain the
native launch boundaries (a padded source prefix is staged with its constant
padding rows by one copy). Unequal source lengths use masked rows in common
symmetric storage; the fused kernels keep the same runtime-shape entrypoints.
Routed experts run in BF16, or natively in MXFP8 when the routed weights are
passed as caller-prequantized MXFP8 tuples, as in MoK's functional API. The FP32
router weight multiplies each routed expert's output in the combine
(``router_weight_position="after_down"``), or its SwiGLU activation before the
down projection, with an unweighted combine (``"before_down"``).
"""

from dataclasses import dataclass, field
import math
import sys

import torch
import torch.distributed as dist

from . import workspace as native
from ._kernels import (
    EPILOGUE_TOPKS,
    MODE_GROUPS,
    NONE_EPILOGUE_TOPKS,
    SCALED_EPILOGUE_TOPKS,
    SCHEDULER_LAYOUTS,
    check_configuration,
    check_situ_parameters,
    check_target,
    MoKBackward,
    MoKBackwardMXFP8,
    MoKCommunication,
    MoKEpilogues,
    MoKForward,
    MoKForwardMXFP8,
    MoKRecompute,
    MoKRecomputeMXFP8,
    MoKScheduler,
    MoKSharedScale,
    MXFP8_BEFORE_DOWN_TARGETS,
    MXFP8_NOCTX_TARGETS,
    SOURCE_SPLIT_UNIT,
    _ffi_stream,
    _recall,
    _remember,
    check_mxfp8_noctx_target,
)


@dataclass(frozen=True, slots=True)
class MoKSourceWorkspace:
    """Caller-owned physical storage; logical lengths belong to each schedule.

    ``source_capacity`` is common across ranks, not the current input length.
    Keep this object alive while any captured graph or context uses its buffers.
    """

    storage: native.MoKWorkspace
    initial_source_counts: tuple[int, ...]

    @property
    def source_capacity(self):
        return self.storage.num_local_tokens

    @property
    def resolved_schedule(self):
        """Read-only ``ResolvedMoKSchedule`` resolved when this workspace was created."""
        return self.storage.resolved_schedule

    def resolve_launch_schedule(self, precision="bf16", intermediate_size=None):
        """Return ``(fwd_comm_sms, bwd_comm_sms, source)`` for a launch on this workspace."""
        sched = self.storage.resolved_schedule
        if sched is None:
            raise ValueError(
                "Workspace was not created through create_mok_bf16_workspace; "
                "use resolve_mok_schedule(...) directly"
            )
        return sched.for_launch(
            precision,
            intermediate_size,
            hidden_size=self.storage.hidden_size,
            topk=self.storage.topk,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MoKSourceSchedule(native.MoKSchedule):
    num_source_tokens: int
    workspace: MoKSourceWorkspace


@dataclass(frozen=True, slots=True, kw_only=True)
class MoKForwardContext(native.MoKForwardContext):
    schedule: native.MoKSchedule


def _check_input(name, tensor, dtype, shape, device_index):
    if (
        not tensor.is_cuda
        or tensor.get_device() != device_index
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} on the workspace CUDA device"
        )
    if tensor.shape != shape:
        raise ValueError(f"{name} shape does not match the workspace")


def _validate_inputs(config, workspace, schedule, x, router_weights, grad_output, rows):
    """``workspace.validate_inputs`` with the source row count ``rows`` given
    explicitly (the variable-source wrapper's logical count), so no logical
    workspace copy is built per call. Same checks, order and messages."""
    if not isinstance(config, native.MoKConfig):
        raise TypeError("config must be a MoKConfig")
    if not isinstance(workspace, native.MoKWorkspace):
        raise TypeError("workspace must be a MoKWorkspace")
    if not isinstance(schedule, native.MoKSchedule):
        raise TypeError("schedule must be a MoKSchedule")
    index = workspace.device.index
    activation = (rows, workspace.hidden_size)
    _check_input("x", x, torch.bfloat16, activation, index)
    if grad_output is not None:
        _check_input("grad_output", grad_output, torch.bfloat16, activation, index)
    if router_weights is not None:
        _check_input(
            "router_weights",
            router_weights,
            torch.float32,
            (rows, workspace.topk),
            index,
        )
    if schedule.peer_rank.numel() != workspace.schedule_capacity:
        raise ValueError("schedule capacity does not match the workspace")


def _intermediate(gate):
    """Routed intermediate width of a routed gate weight: ``[E, I, H]`` BF16,
    or an MXFP8 tuple whose first entry is the ``[E, I, H]`` data."""
    return (gate[0] if isinstance(gate, tuple) else gate).shape[1]


def _weight_key(weight):
    """Validation-memo identity of one weight: storage pointer, shape, strides,
    dtype and device (MXFP8 tuples element-wise; ``None`` for an absent
    shared weight)."""
    if weight is None:
        return None
    if isinstance(weight, tuple):
        return tuple(map(_weight_key, weight))
    return (
        weight.data_ptr(),
        weight.shape,
        weight.stride(),
        weight.dtype,
        weight.get_device(),
    )


@dataclass(slots=True, eq=False)
class _StepPlan:
    """Launch plan of one adapter operation on one workspace (see
    ``MoKFunctional._plan``): fixed views of the workspace buffers the
    operation stages into, the fused-kernel, barrier and epilogue launches."""

    fused: object
    barrier: object
    epilogue: object
    x_rows: torch.Tensor
    scores: torch.Tensor | None = None
    dy_rows: torch.Tensor | None = None
    # Padded staging per padding row count (``MoKFunctional._padding``).
    padding: dict = field(default_factory=dict)


@dataclass(slots=True, eq=False)
class _PaddingRows:
    """Constant padding rows of one workspace (``MoKFunctional._padding_rows``):
    BF16 zeros ``[256, hidden]`` and FP32 ones ``[256, topk]``, never written
    after they are filled."""

    zeros: torch.Tensor
    ones: torch.Tensor


@dataclass(slots=True, eq=False)
class _SchedulePlan:
    """Schedule launches of one adapter on one workspace (see
    ``MoKFunctional._schedule_plan``). A fused plan (``fused``) gathers the
    caller's int64 expert ids with ``gather_i64`` and has no route buffer
    (``routes`` None)."""

    routes: torch.Tensor | None
    gather: object
    barrier: object
    scheduler: object
    fused: bool = False


def count_routed_load(routes, ep_size, local_experts):
    """Routed rows per owning rank over the gathered expert ids ``routes``.

    ``routes`` may have any shape; an id ``e`` in ``[0, ep_size * local_experts)``
    is owned by rank ``e // local_experts``. Negative ids (padding) and ids at or
    beyond the limit are not counted. Returns an int64 tensor of ``ep_size``
    counts on the device of ``routes``.

    One ``torch.histc`` pass with explicit bounds: no host synchronization
    (``torch.bincount`` sizes its output from a device ``max()``), no atomics
    on ``ep_size`` addresses (``scatter_add_``), and work and transient linear
    in the number of ids. The earlier compare-and-reduce form built an
    ``ep_size`` x ``ids`` boolean tensor and cost about 3 ms and 4.6 GB per call
    at EP64 (measured on GB200 in an earlier review). The
    owner ranks are histogrammed as float64 over ``[-1, ep_size + 1)`` in unit
    bins, so the integer bin arithmetic is exact: bin 0 collects the ``-1``
    padding, the last bin the ids at the limit, values outside the range are
    dropped, and the ``ep_size`` middle bins are the counts.

    Reference form. The production path reads the owner bins the count kernel
    writes into the tail of its ``counts`` buffer (``MoKScheduler.owner_loads``);
    the two agree exactly (``tests/experimental/test_mok_bf16.py``).
    """
    flat = routes.reshape(-1)
    owner = torch.div(flat, local_experts, rounding_mode="floor")
    hist = torch.histc(
        owner.to(torch.float64), bins=ep_size + 2, min=-1, max=ep_size + 1
    )
    return hist[1 : ep_size + 1].to(torch.int64)


def select_comm_split(loads, base, hot, threshold):
    """Communication-SM split for an observed per-rank routed-row ``loads`` sequence.

    Returns ``hot`` when it is set and the largest load is at least ``threshold``
    times the mean load (``sum(loads) / len(loads)``), else ``base``. Host-only;
    ``loads`` may be a list, a tuple or a CPU tensor. No observation yet or a
    zero total load (every rank empty) keeps ``base``.
    """
    if hot is None:
        return tuple(base)
    values = [int(value) for value in loads]
    total = sum(values)
    if total <= 0:
        return tuple(base)
    if max(values) * len(values) >= threshold * total:
        return tuple(hot)
    return tuple(base)


def select_multimacro(tokens, macro_size):
    """Whether a rank launches the sm_107a multimacro MXFP8 forward program.

    ``tokens`` is the rank's observed schedule row count (the padded
    ``num_tokens`` the forward kernel reads), ``None`` before any observation.
    True exactly when that schedule holds two macro batches, the case the
    program speeds up; the two programs give bitwise the same results for any
    schedule, so a stale observation costs time only. Host-only.
    """
    return tokens is not None and -(-int(tokens) // macro_size) == 2


class MoKFunctional:
    """Precompile kernels before capture; retain native function signatures."""

    # Class defaults, so an adapter built without ``__init__`` (host tests) is
    # the router-weight-after-down adapter.
    router_weight_position = "after_down"
    weight_before_down = False
    router_weight_gradient = "quotient"
    shared_expert = "unscaled"
    activation = "swiglu"
    mxfp8_transposed = "source"
    requantized = False
    group = None
    shared_scale_kernels = None

    def __init__(
        self,
        ep,
        local_experts,
        topk,
        *,
        clamped_swiglu=False,
        fp32_wgrad=False,
        router_weight_position="after_down",
        router_weight_gradient="quotient",
        shared_expert="unscaled",
        activation="swiglu",
        mxfp8_transposed="source",
    ):
        """``clamped_swiglu`` selects which SwiGLU variant is compiled now.

        Plain (``swiglu_limit=None``) and clamped (finite positive limit)
        SwiGLU are separate kernel builds, as in native MoK's clamped
        template; the limit itself is a runtime value. Other variants (the
        other SwiGLU form, MXFP8 routed experts, context recompute) compile on
        first use, which must happen outside CUDA Graph capture; see
        :meth:`prepare`. ``fp32_wgrad`` selects backward kernels that add
        weight gradients into caller-owned FP32 accumulators
        (``backward(weight_grad_accumulators=...)``).

        ``router_weight_position`` (:data:`ROUTER_WEIGHT_POSITIONS`) places the
        FP32 router weight ``w`` of each route. ``"after_down"`` (default)
        weights each routed expert's output in the combine,
        ``y = S(x) + sum_k w_k E_k(x)``. ``"before_down"`` weights the SwiGLU
        activation ``a`` before the down projection, ``h = BF16(w * a)``,
        ``y = S(x) + sum_k h_k Wd_k^T``, with ``d_w = dot(dh, a)`` (``dh`` the
        gradient of ``h``; a zero weight is allowed and has its gradient); it
        needs the layouts of ``BEFORE_DOWN_LAYOUTS``, ``clamped_swiglu=True``,
        ``fp32_wgrad=True``, BF16 routed weights and an sm_100a, sm_103a or
        sm_107a device. Every unsupported combination raises here, before any
        kernel is loaded or launched: ``TypeError`` for a position that is not
        a ``str``, an ``ep``, ``local_experts`` or ``topk`` that is not an
        ``int`` and a ``clamped_swiglu`` or ``fp32_wgrad`` that is not a
        ``bool`` (in both positions), ``ValueError`` for every other value.

        ``router_weight_gradient`` (:data:`ROUTER_WEIGHT_GRADIENTS`),
        ``shared_expert`` (:data:`SHARED_EXPERT_MODES`) and ``activation``
        (:data:`ACTIVATIONS`) are explicit modes; their defaults keep the
        behavior and the bits above. ``"direct"`` computes the
        ``"after_down"`` router-weight gradient as ``dot(dh, h)`` from the
        unscaled ``dy`` (defined at a zero weight; ``"quotient"`` divides by
        the weight). ``"scaled"`` multiplies the shared expert's output by a
        per-token FP32 scale ``s``, passed as ``shared_scale`` to every
        ``forward`` and ``backward``; ``backward`` then also returns
        ``d_shared_scale`` (a ninth item). ``activation="clamped_swiglu"`` is
        ``clamped_swiglu=True``. ``activation="situ_glu"`` runs the routed
        experts' activation ``beta tanh(gate / beta) sigmoid(gate) lb tanh(up /
        lb)``, ``situ_beta`` and ``situ_lb`` (finite positive floats) passed to
        every ``forward``, ``recompute_forward_context`` and ``backward``
        (run-time kernel values, fixed inside a captured CUDA graph, as
        ``swiglu_limit``). ``shared_expert="none"`` has no shared expert,
        ``y = sum_k w_k E_k(x)``: every call takes ``None`` for the three shared
        weights, the forward context's shared fields are ``None``, ``backward``
        takes the three routed FP32 accumulators and returns ``None`` for the
        three shared weight gradients. A mode, layout or top-k of a
        :data:`MODE_GROUPS` group runs that group's configuration only, with
        ``"after_down"``, ``fp32_wgrad=True``,
        ``router_weight_gradient="direct"`` and BF16 routed weights, on
        sm_100a, sm_103a and sm_107a: the 512 routed experts at ``(8, 64)``,
        ``(16, 32)``, ``(32, 16)`` and ``(64, 8)`` at top-k 10 with plain
        SwiGLU and ``shared_expert="scaled"``, and the 896 routed experts at
        ``(64, 14)``, ``(32, 28)``, ``(16, 56)`` and ``(8, 112)`` at top-k 16 with
        ``activation="situ_glu"`` and ``shared_expert="none"``. The type of
        each mode is checked with the other types (``TypeError``), its value
        after them (``ValueError``).

        ``mxfp8_transposed`` (:data:`MXFP8_TRANSPOSED_MODES`) selects the
        token-direction MXFP8 copies of the routed activations that the routed
        weight gradients read. ``"source"`` (default) quantizes the BF16 ``x``
        and SwiGLU activation ``h`` along the token dimension. ``"requantized"``
        quantizes the BF16 dequantized values of the feature-direction copies
        the forward GEMMs read: ``x_t = Q_tok(DQ(Q_feat(x)))`` and
        ``h_t = Q_tok(DQ(Q_feat(h)))``, in the forward, in
        ``recompute_forward_context`` and in the backward's replay of later
        macro batches; every other output and saved tensor keeps the
        ``"source"`` bits. It runs MXFP8 routed weights only, with
        ``"after_down"`` outside the :data:`MODE_GROUPS` groups, on sm_100a
        and sm_103a (raised here otherwise), and compiles the MXFP8 kernels of
        the SwiGLU variant now instead of the BF16 ones; a call with BF16
        routed weights raises.
        """
        group = check_configuration(
            ep,
            local_experts,
            topk,
            clamped_swiglu=clamped_swiglu,
            fp32_wgrad=fp32_wgrad,
            router_weight_position=router_weight_position,
            router_weight_gradient=router_weight_gradient,
            shared_expert=shared_expert,
            activation=activation,
            mxfp8_transposed=mxfp8_transposed,
        )
        if (ep, local_experts) not in SCHEDULER_LAYOUTS or topk not in (
            *EPILOGUE_TOPKS,
            *SCALED_EPILOGUE_TOPKS,
            *NONE_EPILOGUE_TOPKS,
        ):
            raise ValueError("Unsupported exported (EP, local experts, top-k) layout")
        self.ep, self.local_experts, self.topk = ep, local_experts, topk
        self.router_weight_position = router_weight_position
        self.weight_before_down = router_weight_position == "before_down"
        self.router_weight_gradient = router_weight_gradient
        self.shared_expert, self.activation, self.group = (
            shared_expert,
            activation,
            group,
        )
        self.mxfp8_transposed = mxfp8_transposed
        self.requantized = mxfp8_transposed == "requantized"
        clamped_swiglu = clamped_swiglu or activation == "clamped_swiglu"
        self.device = torch.device("cuda", torch.cuda.current_device())
        from .jit import target_arch

        check_target(
            router_weight_position, target_arch(self.device), group, mxfp8_transposed
        )
        self.communication = MoKCommunication()
        self.scheduler = MoKScheduler(ep, local_experts)
        self.fp32_wgrad = fp32_wgrad
        self._forward_kernels, self._backward_kernels = {}, {}
        self._recompute_kernels = {}
        self._context_free_forward_kernels = {}
        # id(native workspace) -> asynchronous per-rank routed-load observation.
        self._load_state = {}
        from .jit import target_arch

        self._multimacro_target = target_arch(self.device) == "sm_107a"
        self._sm_count = {}  # device index -> multi_processor_count
        # device index -> the last configuration build_schedule validated there.
        self._schedule_configs = {}
        # Validated weight sets (LRU, ``_weight_key`` per weight): one entry
        # per MoE layer and operation, no reference to any weight.
        self._validated = {}
        self._kernels(1.0 if clamped_swiglu else None, self.requantized)
        scaled = shared_expert == "scaled"
        self.epilogues = MoKEpilogues(
            topk,
            weighted=not self.weight_before_down,
            shared_row=shared_expert,
        )
        self.shared_scale_kernels = MoKSharedScale() if scaled else None

    def _check_variant(self, swiglu_limit, mxfp8):
        """The per-call refusals of ``router_weight_position="before_down"``,
        of a :data:`MODE_GROUPS` group and of ``mxfp8_transposed="requantized"``,
        before any copy, barrier or launch: plain SwiGLU and MXFP8 routed
        weights run with ``"after_down"`` only, a group runs its activation
        with BF16 routed weights only, and ``"requantized"`` runs MXFP8 routed
        weights only."""
        if self.requantized and not mxfp8:
            raise ValueError(
                "mxfp8_transposed='requantized' runs MXFP8 routed weights only: pass "
                "MXFP8 tuples (quantize_mok_mxfp8_weights) and prepare(..., mxfp8=True)"
            )
        if self.group is not None:
            group = MODE_GROUPS[self.group]
            description = group.description
            if swiglu_limit is not None:
                runs = (
                    "SiTU-GLU (situ_beta, situ_lb)"
                    if group.activation == "situ_glu"
                    else "plain SwiGLU"
                )
                raise ValueError(
                    f"The {description} runs {runs}: pass swiglu_limit=None"
                )
            if mxfp8:
                raise ValueError(
                    f"The {description} takes BF16 routed weights, not MXFP8 tuples"
                )
            return
        if not self.weight_before_down:
            return
        if swiglu_limit is None:
            raise ValueError(
                "router_weight_position='before_down' requires swiglu_limit (a finite "
                "positive number); plain SwiGLU (swiglu_limit=None) runs with "
                "'after_down'"
            )
        if mxfp8:
            from . import jit

            arch = jit.target_arch(getattr(self, "device", None))
            if arch not in MXFP8_BEFORE_DOWN_TARGETS:
                raise ValueError(
                    f"router_weight_position='before_down' with MXFP8 routed weights has no {arch} "
                    f"MXFP8 build; use an {', '.join(MXFP8_BEFORE_DOWN_TARGETS)} device"
                )

    def _kernels(self, swiglu_limit, mxfp8=False):
        """Kernel pair for (SwiGLU variant, routed precision); MXFP8 is native."""
        self._check_variant(swiglu_limit, mxfp8)
        key = (mxfp8, swiglu_limit is not None)
        if key not in self._forward_kernels:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Call prepare() for this variant before CUDA Graph capture"
                )
            if self.weight_before_down:
                if mxfp8:
                    self._forward_kernels[key] = MoKForwardMXFP8(
                        True, self.requantized, weight_before_down=True
                    )
                    self._backward_kernels[key] = MoKBackwardMXFP8(
                        True, True, self.requantized, weight_before_down=True
                    )
                else:
                    self._forward_kernels[key] = MoKForward(
                        True, weight_before_down=True
                    )
                    self._backward_kernels[key] = MoKBackward(
                        True, True, weight_before_down=True
                    )
                return self._forward_kernels[key], self._backward_kernels[key]
            if self.group is not None:
                situ_glu = self.activation == "situ_glu"
                self._forward_kernels[key] = MoKForward(False, situ_glu=situ_glu)
                self._backward_kernels[key] = MoKBackward(
                    False,
                    self.fp32_wgrad,
                    router_weight_gradient=self.router_weight_gradient,
                    shared_operands=self.shared_expert == "scaled",
                    situ_glu=situ_glu,
                )
                return self._forward_kernels[key], self._backward_kernels[key]
            forward, backward = (
                (MoKForwardMXFP8, MoKBackwardMXFP8)
                if mxfp8
                else (MoKForward, MoKBackward)
            )
            if mxfp8:
                self._forward_kernels[key] = forward(key[1], self.requantized)
                self._backward_kernels[key] = backward(
                    key[1], self.fp32_wgrad, self.requantized
                )
            else:
                self._forward_kernels[key] = forward(key[1])
                self._backward_kernels[key] = backward(key[1], self.fp32_wgrad)
        return self._forward_kernels[key], self._backward_kernels[key]

    def _context_free_forward_kernel(self, swiglu_limit, mxfp8=False):
        """The context-free forward of a SwiGLU variant (BF16 or sm_100a/sm_103a MXFP8)."""
        self._check_variant(swiglu_limit, mxfp8)
        if mxfp8:
            from . import jit

            check_mxfp8_noctx_target(True, jit.target_arch(getattr(self, "device", None)))
        key = (mxfp8, swiglu_limit is not None)
        if key not in self._context_free_forward_kernels:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Call prepare(..., save_context=False) before CUDA Graph capture"
                )
            if mxfp8:
                self._context_free_forward_kernels[key] = MoKForwardMXFP8(
                    key[1],
                    self.requantized,
                    weight_before_down=self.weight_before_down,
                    context=False,
                )
            else:
                self._context_free_forward_kernels[key] = MoKForward(
                    key[1],
                    context=False,
                    weight_before_down=self.weight_before_down,
                    situ_glu=self.activation == "situ_glu",
                )
        return self._context_free_forward_kernels[key]

    def _recompute_kernel(self, swiglu_limit, mxfp8=False):
        self._check_variant(swiglu_limit, mxfp8)
        key = (mxfp8, swiglu_limit is not None)
        if key not in self._recompute_kernels:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Call prepare_recompute() before CUDA Graph capture")
            if self.weight_before_down:
                if mxfp8:
                    self._recompute_kernels[key] = MoKRecomputeMXFP8(
                        True, self.requantized, weight_before_down=True
                    )
                else:
                    self._recompute_kernels[key] = MoKRecompute(
                        True, weight_before_down=True
                    )
            elif self.activation == "situ_glu":
                self._recompute_kernels[key] = MoKRecompute(False, situ_glu=True)
            elif mxfp8:
                self._recompute_kernels[key] = MoKRecomputeMXFP8(
                    key[1], self.requantized
                )
            else:
                self._recompute_kernels[key] = MoKRecompute(key[1])
        return self._recompute_kernels[key]

    def prepare(self, swiglu_limit=None, mxfp8=False, *, save_context=True):
        """Compile the forward/backward kernels of this variant now.

        ``save_context=False`` also compiles the context-free forward that
        ``forward(..., save_context=False)`` runs (BF16 routed experts only).
        With ``mxfp8_transposed="requantized"`` only ``mxfp8=True`` is a
        variant.
        """
        if type(save_context) is not bool:
            raise TypeError("save_context must be a boolean")
        self._kernels(swiglu_limit, mxfp8)
        if not save_context:
            self._context_free_forward_kernel(swiglu_limit, mxfp8)

    def prepare_recompute(self, swiglu_limit=None, mxfp8=False):
        """Compile the context-recompute kernel for this variant now."""
        self._recompute_kernel(swiglu_limit, mxfp8)

    def create_workspace(
        self,
        config,
        group,
        *,
        device,
        num_local_tokens,
        hidden_size,
        topk,
        source_capacity=None,
    ):
        """Collectively reserve storage for rank-local input lengths."""
        if dist.get_world_size(group) != self.ep or topk != self.topk:
            raise ValueError("Workspace differs from the prepared EP/top-k geometry")
        return create_source_workspace(
            config,
            group,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_size,
            topk=topk,
            source_capacity=source_capacity,
        )

    @staticmethod
    def _inputs(config, workspace, schedule, x, router_weights, grad_output=None):
        if isinstance(workspace, MoKSourceWorkspace):
            if (
                not isinstance(schedule, MoKSourceSchedule)
                or schedule.workspace is not workspace
            ):
                raise ValueError(
                    "A variable-source schedule must belong to this workspace"
                )
            count = schedule.num_source_tokens
            storage = workspace.storage
            if not 0 <= count <= workspace.source_capacity:
                raise ValueError("Schedule source count exceeds workspace capacity")
            # The native checks against the logical source count; no buffer is
            # allocated or resized and the shared workspace is not mutated.
            _validate_inputs(
                config, storage, schedule, x, router_weights, grad_output, count
            )
            return storage, count
        if isinstance(schedule, MoKSourceSchedule):
            raise ValueError(
                "A variable-source schedule requires its owning workspace wrapper"
            )
        if not isinstance(workspace, native.MoKWorkspace):
            native.validate_inputs(
                config, workspace, schedule, x, router_weights, grad_output
            )
        count = workspace.num_local_tokens
        _validate_inputs(
            config, workspace, schedule, x, router_weights, grad_output, count
        )
        return workspace, count

    @staticmethod
    def _copy_source(destination, source, padding, rows):
        """Stage source rows; pad only the active tile prefix ``[count, rows)``.

        Shared-expert GEMMs, their weight gradients and the epilogues read
        exactly ``rows`` local rows; peers read only routed (valid) rows. Rows
        beyond the prefix are never read, so capacity does not add work.
        """
        count = source.shape[0]
        destination[:count].copy_(source)
        if rows > count:
            destination[count:rows].fill_(padding)

    @staticmethod
    def _cat_rows(*stagings):
        """Stage each ``(source, padding_rows, destination)``, ``destination``
        a plan's ``[rows]`` prefix view, with one ``torch.cat``: the bytes of
        ``_copy_source`` (source rows, then the constant padding rows), one
        launch instead of a copy and a fill; None entries are skipped. False
        when ``cat`` rejects a staging (a source that autograd records, or one
        that overlaps the workspace); the caller then stages every buffer by
        ``_copy_source``."""
        try:
            for staging in stagings:
                if staging is not None:
                    source, padding, destination = staging
                    torch.cat((source, padding), out=destination)
        except RuntimeError:
            return False
        return True

    @staticmethod
    def _shared_rows(source_count):
        # Peer addressing retains the symmetric allocation. Shared-expert work
        # only needs the active local prefix rounded to the existing MMA tile.
        return max(256, (source_count + 255) // 256 * 256)

    @staticmethod
    def _padding_rows(workspace):
        """The workspace's constant padding rows (BF16 zeros ``[256, hidden]``,
        FP32 ones ``[256, topk]``; a padded prefix has 1 to 256 padding rows),
        filled on first use and shared by the adapters of the workspace. None
        during CUDA Graph capture before they exist: a fill recorded by the
        capture would only run at replay. Normal tensors also when first used
        under ``torch.inference_mode()``."""
        key = ("padding_rows",)
        plans = workspace.launch_plans
        rows = plans.get(key)
        if rows is None and not torch.cuda.is_current_stream_capturing():
            with torch.inference_mode(False):
                rows = plans[key] = _PaddingRows(
                    zeros=torch.zeros(
                        (256, workspace.hidden_size),
                        dtype=torch.bfloat16,
                        device=workspace.device,
                    ),
                    ones=torch.ones(
                        (256, workspace.topk),
                        dtype=torch.float32,
                        device=workspace.device,
                    ),
                )
        return rows

    def _padding(self, workspace, plan, pad, tails=()):
        """The views of a padded staging with ``pad`` padding rows: zeros and
        ones of ``pad`` rows, then for each ``(buffer, width)`` of ``tails`` the
        buffer's padding rows ``[(rows - pad) * width, rows * width)`` (``rows``
        the plan's shared rows). Kept in the plan per ``pad`` (at most 256
        entries). None when the padding rows do not exist yet (capture)."""
        views = plan.padding.get(pad)
        if views is None:
            rows = self._padding_rows(workspace)
            if rows is None:
                return None
            end = plan.x_rows.shape[0]
            views = plan.padding[pad] = (
                rows.zeros[:pad],
                rows.ones[:pad],
                *(buffer[(end - pad) * width : end * width] for buffer, width in tails),
            )
        return views

    def _check_shared_scale(self, shared_scale, workspace, source_count):
        """The per-call ``shared_scale``: required exactly with
        ``shared_expert="scaled"``, a contiguous FP32 ``[source rows]`` tensor
        on the workspace device (``TypeError`` for another type). Checked
        before any copy, barrier or launch."""
        if self.shared_expert != "scaled":
            if shared_scale is not None:
                raise ValueError(
                    "shared_scale is taken only with shared_expert='scaled'"
                )
            return
        if shared_scale is None:
            raise ValueError(
                "shared_expert='scaled' requires shared_scale (contiguous FP32 "
                "[tokens]) on every forward and backward"
            )
        if not isinstance(shared_scale, torch.Tensor):
            raise TypeError(
                f"shared_scale must be a torch.Tensor, got {type(shared_scale).__name__}"
            )
        _check_input(
            "shared_scale",
            shared_scale,
            torch.float32,
            (source_count,),
            workspace.device.index,
        )

    @staticmethod
    def _scale_rows(shared_scale, shared_rows):
        """The FP32 ``[shared_rows]`` scales the epilogues and the helpers read:
        the caller's ``shared_scale``, or with padding rows a new tensor of the
        caller's scales then ones (a padding row's shared output and inputs are
        zero, so its scale reaches no returned value)."""
        count = shared_scale.shape[0]
        if count == shared_rows:
            return shared_scale
        rows = torch.ones(shared_rows, dtype=torch.float32, device=shared_scale.device)
        rows[:count].copy_(shared_scale)
        return rows

    def _check_situ(self, situ_beta, situ_lb):
        """The per-call SiTU-GLU scalars: required exactly with
        ``activation="situ_glu"`` (finite positive Python floats,
        :func:`check_situ_parameters`: ``TypeError`` for another type), refused
        otherwise. Checked before any copy, barrier or launch; returns the
        launcher keywords."""
        if self.activation != "situ_glu":
            if situ_beta is not None or situ_lb is not None:
                raise ValueError(
                    "situ_beta and situ_lb are taken only with activation='situ_glu'"
                )
            return {}
        if situ_beta is None or situ_lb is None:
            raise ValueError(
                "activation='situ_glu' requires situ_beta and situ_lb (finite positive "
                "floats) on every forward, recompute_forward_context and backward"
            )
        check_situ_parameters(situ_beta, situ_lb)
        return {"situ_beta": situ_beta, "situ_lb": situ_lb}

    def _shared_weights(self, *weights):
        """The shared-expert weights of a call, for validation: as given, or
        with ``shared_expert="none"`` exactly ``None`` each (then none)."""
        if self.shared_expert != "none":
            return weights
        if any(weight is not None for weight in weights):
            raise ValueError(
                "shared_expert='none' has no shared expert: pass None for the shared "
                "gate, up and down weights"
            )
        return ()

    def _check_device(self, workspace):
        if (
            workspace.device != self.device
            or torch.cuda.current_device() != self.device.index
        ):
            raise ValueError(
                "Use the prepared CUDA device for this workspace and adapter"
            )

    def _barrier(self, workspace):
        self.communication.barrier_all(
            workspace.barrier_buffer,
            workspace.barrier_buffer_ptrs,
            workspace.barrier_buffer_multicast_ptr,
            workspace.barrier_target,
        )

    def build_schedule(self, workspace, config, top_experts, *, num_local_experts):
        owner = workspace if isinstance(workspace, MoKSourceWorkspace) else None
        if owner is not None:
            workspace = owner.storage
        if not isinstance(workspace, native.MoKWorkspace) or not isinstance(
            config, native.MoKConfig
        ):
            raise TypeError("Native MoK workspace/config objects are required")
        if (
            workspace.ep_size != self.ep
            or workspace.topk != self.topk
            or num_local_experts != self.local_experts
        ):
            raise ValueError(
                "Workspace/expert geometry differs from the compiled scheduler"
            )
        self._check_device(workspace)
        self._check_schedule_config(config, workspace.device)
        if not isinstance(top_experts, torch.Tensor) or top_experts.ndim != 2:
            raise ValueError("Expert IDs must have shape [source_tokens, topk]")
        count = top_experts.shape[0]
        if owner is not None and count > owner.source_capacity:
            raise ValueError(
                "Input length exceeds source capacity; collectively recreate the workspace"
            )
        expected_count = count if owner is not None else workspace.num_local_tokens
        if (
            top_experts.device != workspace.device
            or top_experts.dtype != torch.int64
            or not top_experts.is_contiguous()
            or tuple(top_experts.shape) != (expected_count, workspace.topk)
        ):
            raise ValueError(
                "Expert IDs must be contiguous int64 on the workspace device with its source shape"
            )
        if workspace.num_local_tokens * workspace.topk * 4 % 2048:
            raise ValueError("The route buffer must contain complete metadata chunks")
        plan = self._schedule_plan(workspace)
        # The before-down forward's source split reads the owner-rank route
        # totals of this schedule (``MoKSchedule.owner_routes``).
        split = config.source_split_comm_sms is not None
        if plan is None:
            rank, token, num_tokens, counts, layout, owner_routes = (
                self._schedule_launches(workspace, config, top_experts, count, split)
            )
        else:
            with _ffi_stream():
                if plan.fused:
                    # ``gather_i64`` gathers the low 32 bits of the caller's
                    # ids and -1 past them: the words the route buffer's copy
                    # (and -1 fill) and the gather below give.
                    plan.gather.launch((top_experts, count * workspace.topk))
                else:
                    # The same copies and launches as ``_schedule_launches``,
                    # in the same order, through the workspace's prebuilt plan.
                    routes = plan.routes
                    if count == workspace.num_local_tokens:
                        routes.copy_(top_experts)
                    else:
                        routes.fill_(-1)
                        routes[:count].copy_(top_experts)
                    if plan.gather is None:
                        self.communication.all_gather_top_experts(
                            routes,
                            workspace.all_gather_top_experts_buffer,
                            workspace.all_gather_top_experts_buffer_multicast_ptr,
                            workspace.ep_rank,
                        )
                    else:
                        plan.gather.launch(())
                if plan.barrier is not None:
                    plan.barrier.launch(())
                # A fused plan writes the layout in its count launch.
                rank, token, num_tokens, counts, layout = self.scheduler.launch_planned(
                    plan.scheduler
                )
                self._observe_load(workspace, config, num_tokens)
                if not plan.fused:
                    self.scheduler.layout_planned(plan.scheduler, counts, rank, layout)
                owner_routes = self.scheduler.owner_loads() if split else None
                self.scheduler.release_counts()
        if owner is not None:
            return MoKSourceSchedule(
                peer_rank=rank,
                peer_token_idx=token,
                num_tokens=num_tokens,
                tokens_per_expert=counts,
                layout=layout,
                owner_routes=owner_routes,
                num_source_tokens=count,
                workspace=owner,
            )
        return native.MoKSchedule(
            peer_rank=rank,
            peer_token_idx=token,
            num_tokens=num_tokens,
            tokens_per_expert=counts,
            layout=layout,
            owner_routes=owner_routes,
        )

    def _check_schedule_config(self, config, device):
        """The configuration checks of :meth:`build_schedule`, once per
        (device, configuration object): ``MoKConfig`` is frozen, so a
        configuration that passed on a device passes again; the last one that
        passed is kept per device index (a reference, so its identity is not
        reused)."""
        index = device.index
        if self._schedule_configs.get(index) is config:
            return
        sms = self._sm_count.get(index)
        if sms is None:
            sms = self._sm_count[index] = torch.cuda.get_device_properties(
                device
            ).multi_processor_count
        for count in (config.fwd_num_comm_sms, config.bwd_num_comm_sms):
            if type(count) is not int or count <= 0 or count % 2 or count >= sms:
                raise ValueError(
                    "Communication-SM counts must be positive, even and leave compute SMs"
                )
        for name in ("bf16_comm_sms", "mxfp8_comm_sms"):
            split = getattr(config, name)
            if split is not None and (
                type(split) is not tuple
                or len(split) != 2
                or any(
                    type(count) is not int or count <= 0 or count % 2 or count >= sms
                    for count in split
                )
            ):
                raise ValueError(
                    f"{name} must be None or a (forward, backward) pair of positive, "
                    "even communication-SM counts that leave compute SMs"
                )
        rows = config.shape_comm_sms
        if rows is not None and (
            type(rows) is not tuple
            or any(
                type(row) is not tuple
                or len(row) != 6
                or row[0] not in ("bf16", "mxfp8")
                or any(type(width) is not int or width <= 0 for width in row[1:4])
                or any(
                    type(count) is not int or count <= 0 or count % 2 or count >= sms
                    for count in row[4:]
                )
                for row in rows
            )
        ):
            raise ValueError(
                "shape_comm_sms must be None or a tuple of (precision, hidden, "
                "intermediate, topk, forward, backward) rows with positive, even "
                "communication-SM counts that leave compute SMs"
            )
        if config.imbalance_comm_sms is not None:
            hot = config.imbalance_comm_sms
            if (
                type(hot) is not tuple
                or len(hot) != 2
                or any(
                    type(count) is not int or count <= 0 or count % 2 or count >= sms
                    for count in hot
                )
            ):
                raise ValueError(
                    "imbalance_comm_sms must be a (forward, backward) pair of positive, "
                    "even communication-SM counts that leave compute SMs"
                )
            threshold = config.imbalance_threshold
            if (
                type(threshold) not in (int, float)
                or not math.isfinite(threshold)
                or threshold <= 1.0
            ):
                raise ValueError(
                    "imbalance_threshold must be a finite number above 1.0"
                )
        split = config.source_split_comm_sms
        if split is not None and (
            type(split) is not int or split <= 0 or split % 2 or split >= sms
        ):
            raise ValueError(
                "source_split_comm_sms must be a positive, even communication-SM "
                "count that leaves compute SMs"
            )
        threshold = config.source_split_threshold
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or not 1.0 < threshold <= 65536
            or round(threshold * SOURCE_SPLIT_UNIT) <= SOURCE_SPLIT_UNIT
        ):
            raise ValueError(
                "source_split_threshold must be a finite number at most 65536 "
                "that stays above 1.0 in 1/256 steps"
            )
        if type(config.comm_split_log) is not bool:
            raise TypeError("comm_split_log must be a boolean")
        if (
            type(config.minibatch_size) is not int
            or config.minibatch_size <= 0
            or config.minibatch_size % 256
            or type(config.macrobatch_size) is not int
            or config.macrobatch_size <= 0
            or config.macrobatch_size % config.minibatch_size
        ):
            raise ValueError("Native minibatch/macrobatch geometry is required")
        if config.all_gather_top_experts_chunk_bytes != 2048:
            raise ValueError(
                "This Cake metadata pipeline currently uses the native 2048-byte chunk"
            )
        self._schedule_configs[index] = config

    def _schedule_plan(self, workspace):
        """The workspace's schedule launches for this adapter, built and
        validated on first use (like the operations' launch plans, they live in
        ``workspace.launch_plans`` and die with the workspace): a persistent
        int32 route buffer (each call overwrites it in stream order before the
        gather reads it, as the workspace's shared buffers already require),
        the gather and barrier plans and the scheduler plan. None during CUDA
        Graph capture before the first eager build: the plan writes its
        template eagerly, so that capture runs ``_schedule_launches``. The
        plan's tensors are normal tensors also when the first build runs under
        ``torch.inference_mode()``, so later builds in or outside inference
        mode can write the route buffer.

        On a 384-expert layout whose fused count kernel the package ships for
        the device (``MoKScheduler.count_fused``), with a communication object
        that plans ``gather_i64`` (EP > 1), the plan is fused: no route buffer;
        ``gather_i64`` reads the caller's int64 ids, then the barrier, the
        scheduler's ``count_fused`` launch (counts, padding, layout and the
        ``-1`` sentinel) and its rows launch. Its words equal the unfused
        plan's."""
        key = ("schedule", self.scheduler, self.communication)
        plans = workspace.launch_plans
        plan = plans.get(key)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            with torch.inference_mode(False):
                fused = None
                planner64 = getattr(self.communication, "gather_i64_plan", None)
                if (
                    planner64 is not None
                    and getattr(self.scheduler, "count_fused", None) is not None
                ):
                    fused = planner64(
                        workspace.all_gather_top_experts_buffer,
                        workspace.all_gather_top_experts_buffer_multicast_ptr,
                        workspace.ep_rank,
                    )
                if fused is not None:
                    plan = plans[key] = _SchedulePlan(
                        routes=None,
                        gather=fused,
                        barrier=self._barrier_plan(workspace),
                        scheduler=self.scheduler.plan(
                            workspace.all_gather_top_experts_buffer,
                            workspace.schedule_capacity,
                            workspace.ep_rank,
                            fused=True,
                        ),
                        fused=True,
                    )
                    return plan
                routes = torch.empty(
                    (workspace.num_local_tokens, workspace.topk),
                    dtype=torch.int32,
                    device=workspace.device,
                )
                # A stand-in communication object without ``gather_plan``
                # gathers through ``all_gather_top_experts`` (as at EP 1, where
                # the gather is a copy).
                planner = getattr(self.communication, "gather_plan", None)
                plan = plans[key] = _SchedulePlan(
                    routes=routes,
                    gather=None
                    if planner is None
                    else planner(
                        routes,
                        workspace.all_gather_top_experts_buffer,
                        workspace.all_gather_top_experts_buffer_multicast_ptr,
                        workspace.ep_rank,
                    ),
                    barrier=self._barrier_plan(workspace),
                    scheduler=self.scheduler.plan(
                        workspace.all_gather_top_experts_buffer,
                        workspace.schedule_capacity,
                        workspace.ep_rank,
                    ),
                )
        return plan

    def _schedule_launches(self, workspace, config, top_experts, count, split=False):
        """The schedule's copies and launches without a plan (first build under
        CUDA Graph capture): ``(peer_rank, peer_token, num_tokens,
        tokens_per_expert, layout, owner_routes)``, ``owner_routes`` None
        unless ``split``."""
        if count == workspace.num_local_tokens:
            top_experts_int32 = top_experts.to(torch.int32)
        else:
            top_experts_int32 = torch.full(
                (workspace.num_local_tokens, workspace.topk),
                -1,
                dtype=torch.int32,
                device=workspace.device,
            )
            top_experts_int32[:count].copy_(top_experts)
        self.communication.all_gather_top_experts(
            top_experts_int32,
            workspace.all_gather_top_experts_buffer,
            workspace.all_gather_top_experts_buffer_multicast_ptr,
            workspace.ep_rank,
        )
        self._barrier(workspace)
        rank, token, num_tokens, counts = self.scheduler(
            workspace.all_gather_top_experts_buffer,
            workspace.schedule_capacity,
            workspace.ep_rank,
        )
        self._observe_load(workspace, config, num_tokens)
        layout = self.scheduler.layout(counts, workspace.schedule_capacity, rank)
        owner_routes = self.scheduler.owner_loads() if split else None
        self.scheduler.release_counts()
        return rank, token, num_tokens, counts, layout, owner_routes

    def _load_entry(self, workspace, create):
        entry = self._load_state.get(id(workspace))
        if entry is None and create:
            # Normal tensors also when the first observation runs under
            # ``torch.inference_mode()``: every later observation copies into
            # these slots in place, in or outside inference mode.
            with torch.inference_mode(False):
                host = [
                    torch.empty(workspace.ep_size, dtype=torch.int32, pin_memory=True)
                    for _ in range(2)
                ]
                tokens_host = [
                    torch.empty(1, dtype=torch.int32, pin_memory=True) for _ in range(2)
                ]
            entry = {
                "host": host,
                "events": [torch.cuda.Event() for _ in range(2)],
                "slot": 0,
                "pending": None,
                "loads": (),
                "split": None,
                "tokens_host": tokens_host,
                "tokens_observed": [False, False],
                "tokens": None,
                "multimacro": False,
            }
            self._load_state[id(workspace)] = entry
        return entry

    def _observe_load(self, workspace, config, num_tokens=None):
        """Queue an asynchronous observation of the per-rank routed-row load.

        Every rank counts the gathered expert IDs per owning rank on device
        (the scheduler's count kernel bins them in the pass that counts this
        rank's experts; padding and invalid IDs excluded, as
        ``count_routed_load`` specifies) and copies the counts into pinned
        host memory behind a CUDA event: no host synchronization.
        ``_comm_split`` reads the latest completed observation, so a split
        change takes effect from the first later launch whose event has
        completed; a completed observation is also adopted here, before the
        next one replaces it. The gathered IDs, and so the counts, are
        identical on every rank, but each rank decides from its own latest
        completed observation: with back-to-back steps a launch may run with different
        splits on different ranks for a step. The split is a per-rank launch
        parameter (how many of that rank's SMs run its communication program);
        the protocol does not require the ranks to agree on it. Skipped during
        CUDA Graph capture: captured launches keep the split in force at
        capture time.

        Behind the same event it copies this rank's schedule row count
        ``num_tokens`` (the scheduler's ``(1,)`` int32) for the forward program
        choice (``_multimacro``) whenever that choice is open (sm_107a,
        schedule capacity above one macro batch), with or without
        ``imbalance_comm_sms``.
        """
        rows = num_tokens is not None and self._multimacro_open(config, workspace)
        if (
            config.imbalance_comm_sms is None and not rows
        ) or torch.cuda.is_current_stream_capturing():
            return
        entry = self._load_entry(workspace, create=True)
        # Keep a completed observation before its slot stops being pending:
        # when the host runs ahead of the device, no launch of the previous
        # step may have found it complete.
        self._collect_load(entry)
        loads = self.scheduler.owner_loads()
        slot = entry["slot"] ^ 1
        entry["host"][slot].copy_(loads, non_blocking=True)
        if rows:
            entry["tokens_host"][slot].copy_(num_tokens, non_blocking=True)
        entry["tokens_observed"][slot] = rows
        entry["events"][slot].record()
        entry["slot"] = entry["pending"] = slot

    @staticmethod
    def _collect_load(entry):
        """Adopt the pending observation once its event has completed."""
        pending = entry["pending"]
        if pending is not None and entry["events"][pending].query():
            entry["loads"] = entry["host"][pending].tolist()
            if entry["tokens_observed"][pending]:
                entry["tokens"] = int(entry["tokens_host"][pending][0])
            entry["pending"] = None

    def _multimacro_open(self, config, workspace):
        """Static guard of the forward program choice: sm_107a and a schedule
        capacity above one macro batch (otherwise every schedule has at most
        one macro batch and the default program always runs)."""
        return (
            self._multimacro_target
            and -(-workspace.schedule_capacity // config.macrobatch_size) > 1
        )

    def _multimacro(self, config, workspace):
        """Whether this rank's next MXFP8 forward launches the multimacro program.

        Decided per rank from its latest completed observation
        (``select_multimacro``), like the communication split: ranks may run
        different programs for a step, which the protocol permits (the
        programs differ only in the order of this rank's own work and give
        bitwise the same results). No observation yet keeps the default
        program; during CUDA Graph capture the choice in force is kept.
        ``config.comm_split_log`` also prints each change of the choice.
        """
        if not self._multimacro_open(config, workspace):
            return False
        capturing = torch.cuda.is_current_stream_capturing()
        entry = self._load_entry(workspace, create=not capturing)
        if entry is None:
            return False
        if not capturing:
            self._collect_load(entry)
        choice = select_multimacro(entry["tokens"], config.macrobatch_size)
        if choice != entry["multimacro"]:
            entry["multimacro"] = choice
            if config.comm_split_log:
                print(
                    f"[cake_mok_bf16 rank {workspace.ep_rank}] forward program -> "
                    f"{'multimacro' if choice else 'default'} (schedule rows "
                    f"{entry['tokens']}, macro batch {config.macrobatch_size})",
                    file=sys.stderr,
                    flush=True,
                )
        return choice

    def _comm_split(self, config, workspace, mxfp8=False, intermediate=None):
        """(forward, backward) communication-SM counts for the next launch.

        The fixed split is the row of ``config.shape_comm_sms`` for the
        launch's routed precision and shape (the workspace's hidden width and
        top-k, the routed intermediate width ``intermediate``; the forward and
        backward launches pass it, the recompute launch does not) when there
        is one, else the row of the launch's routed precision
        (``config.mxfp8_comm_sms`` for MXFP8 routed weights,
        ``config.bf16_comm_sms`` for BF16), else ``fwd_num_comm_sms`` /
        ``bwd_num_comm_sms``; the imbalance split replaces it while the load
        is skewed. ``config.comm_split_log`` prints each change of the split to
        stderr.
        """
        routed = config.mxfp8_comm_sms if mxfp8 else config.bf16_comm_sms
        if routed is not None:
            base = tuple(routed)
        else:
            base = (config.fwd_num_comm_sms, config.bwd_num_comm_sms)
        matched_shape = False
        if config.shape_comm_sms and intermediate is not None:
            key = (
                "mxfp8" if mxfp8 else "bf16",
                workspace.hidden_size,
                intermediate,
                workspace.topk,
            )
            for row in config.shape_comm_sms:
                if tuple(row[:4]) == key:
                    base = tuple(row[4:])
                    matched_shape = True
                    break
        if (
            not matched_shape
            and intermediate is not None
            and config.auto_comm_fallback is not None
        ):
            ep_size, cap, sm_count, has_bf16, has_mxfp8 = config.auto_comm_fallback
            has_row = has_mxfp8 if mxfp8 else has_bf16
            if not has_row and sm_count is not None:
                from .api import resolve_fallback_comm_sms

                base = resolve_fallback_comm_sms(
                    "mxfp8" if mxfp8 else "bf16",
                    ep_size,
                    workspace.hidden_size,
                    intermediate,
                    workspace.topk,
                    capability=cap,
                    sm_count=sm_count,
                )
        if config.imbalance_comm_sms is None:
            return base
        capturing = torch.cuda.is_current_stream_capturing()
        entry = self._load_entry(workspace, create=not capturing)
        if entry is None:
            return base
        if not capturing:
            self._collect_load(entry)
        split = select_comm_split(
            entry["loads"], base, config.imbalance_comm_sms, config.imbalance_threshold
        )
        if split != entry["split"]:
            entry["split"] = split
            if config.comm_split_log:
                loads = entry["loads"]
                total = sum(loads)
                ratio = f"{max(loads) * len(loads) / total:.3f}" if total else "n/a"
                print(
                    f"[cake_mok_bf16 rank {workspace.ep_rank}] communication split -> "
                    f"{split} (max/mean routed load {ratio})",
                    file=sys.stderr,
                    flush=True,
                )
        return split

    def _source_split(self, config, workspace, schedule, fwd_comm_sms):
        """``(rich_comm_sms, rich_threshold, owner_routes)`` of a forward
        launch: the router-weight-before-down kernel's communication-SM count
        for a source-rich rank (``MoKConfig.source_split_comm_sms``), its
        threshold in 1/256 steps and the schedule's owner-rank route totals the
        kernel reads the ranks' mean source rows from. The split is off (the
        count in force, and ``num_tokens`` in place of the totals, which the
        kernel then never reads) for the router weight after the down
        projection, without a count, with a count not below the forward count
        in force (``fwd_comm_sms``), or for a schedule without totals."""
        rich = config.source_split_comm_sms
        threshold = round(config.source_split_threshold * SOURCE_SPLIT_UNIT)
        routes = schedule.owner_routes
        if (
            not self.weight_before_down
            or rich is None
            or rich >= fwd_comm_sms
            or routes is None
        ):
            return fwd_comm_sms, threshold, schedule.num_tokens
        if (
            routes.numel() != workspace.ep_size
            or routes.dtype != torch.int32
            or routes.get_device() != workspace.device.index
        ):
            raise ValueError(
                "schedule.owner_routes must be the schedule's int32 [ep_size] "
                "route totals on the workspace device"
            )
        return rich, threshold, routes

    @staticmethod
    def _schedule(schedule):
        return (
            schedule.peer_rank,
            schedule.peer_token_idx,
            schedule.num_tokens,
            schedule.tokens_per_expert,
        )

    def _weights(self, x, shared, routed):
        """:meth:`_validate_weights`, memoised per weight set.

        The key is the device and width of ``x`` plus every weight's storage
        pointer, shape, strides, dtype and device, so a hit is a weight set
        that validated before under exactly these properties. The memo holds
        no tensor (a freed weight costs nothing) and is an LRU of
        ``_GEOMETRY_LIMIT`` entries (MoE layers x operations). Unsupported
        argument types skip the memo and raise from the full validation.
        """
        try:
            key = (
                x.get_device(),
                x.shape[1],
                *map(_weight_key, shared),
                *map(_weight_key, routed),
            )
        except (AttributeError, TypeError):
            key = None
        if key is not None:
            hit = _recall(self._validated, key)
            if hit is not None:
                return hit[0]
        mxfp8 = self._validate_weights(x, shared, routed)
        if key is not None:
            _remember(self._validated, key, (mxfp8,))
        return mxfp8

    def _validate_weights(self, x, shared, routed):
        """BF16 shared weights; routed weights BF16 or native MXFP8 tuples.

        Returns True for MXFP8 routed experts. Routed MXFP8 tuples are
        validated by the kernels (``(data, scales)`` for forward/recompute,
        ``(data, scales, data_t, scales_t)`` gate/up and ``(data_t, scales_t)``
        down for backward).
        """
        kinds = {isinstance(weight, tuple) for weight in routed}
        if len(kinds) != 1:
            raise TypeError(
                "Routed weights must all be BF16 tensors or all MXFP8 tuples"
            )
        mxfp8 = kinds.pop()
        flat = [
            w
            for weight in (*shared, *routed)
            for w in (weight if isinstance(weight, tuple) else (weight,))
        ]
        if any(
            not isinstance(w, torch.Tensor)
            or w.device != x.device
            or not w.is_contiguous()
            for w in flat
        ):
            raise ValueError(
                "Expert weights must be contiguous CUDA tensors on the input device"
            )
        if any(w.dtype != torch.bfloat16 for w in shared) or (
            not mxfp8 and any(w.dtype != torch.bfloat16 for w in routed)
        ):
            raise ValueError("Shared and BF16 routed expert weights must be BF16")
        if not shared:
            # No shared expert (``shared_expert="none"``, BF16 routed weights
            # only: a group refuses MXFP8 after this): the widths come from
            # the routed gate weights.
            if mxfp8:
                return mxfp8
            if routed[0].ndim != 3:
                raise ValueError("Routed gate weights must be [experts, I, hidden]")
            intermediate, hidden = routed[0].shape[1:]
        elif shared[0].ndim != 2:
            raise ValueError("Shared gate weights must be a matrix")
        else:
            intermediate, hidden = shared[0].shape
        shapes = (
            (intermediate, hidden),
            (intermediate, hidden),
            (hidden, intermediate),
        )[: len(shared)]
        if (
            hidden != x.shape[1]
            or intermediate <= 0
            or intermediate % 256
            or any(tuple(w.shape) != s for w, s in zip(shared, shapes, strict=True))
        ):
            raise ValueError(
                "Expert weight shapes must match the prepared workspace and 256-column tiles"
            )
        if not mxfp8:
            routed_shapes = (
                (self.local_experts, intermediate, hidden),
                (self.local_experts, intermediate, hidden),
                (self.local_experts, hidden, intermediate),
            )[: len(routed)]
            if any(
                tuple(w.shape) != s for w, s in zip(routed, routed_shapes, strict=True)
            ):
                raise ValueError(
                    "Routed expert weight shapes must match the prepared local experts"
                )
        elif routed[0][0].ndim != 3 or routed[0][0].shape[0] != self.local_experts:
            raise ValueError(
                "MXFP8 routed weights must hold the prepared local experts"
            )
        return mxfp8

    def _plan(self, workspace, key, build):
        """The workspace's launch plan for ``key``, built (validated) on first use.

        Plans live in ``workspace.launch_plans`` and so die with the
        workspace. A key names only per-layer-stable state: the operation and
        its prepared launcher (variant), the source rows, the communication
        split, the SwiGLU limit and the geometry. Weights, inputs, outputs and
        schedules are per-call arguments, never part of a plan; all MoE
        layers of one geometry share a plan. Captured graphs keep using the
        plan's counter slab, which the workspace's lifetime contract covers;
        plans are therefore never evicted (their number is bounded by the
        distinct geometries and splits, not by the number of layers).
        """
        plans = workspace.launch_plans
        plan = plans.get(key)
        if plan is None:
            plan = plans[key] = build()
        return plan

    def _barrier_plan(self, workspace):
        key = ("barrier", self.communication)
        plans = workspace.launch_plans
        if key not in plans:
            plans[key] = self.communication.barrier_plan(
                workspace.barrier_buffer,
                workspace.barrier_buffer_ptrs,
                workspace.barrier_buffer_multicast_ptr,
                workspace.barrier_target,
            )
        return plans[key]

    def forward(
        self,
        config,
        workspace,
        schedule,
        x,
        router_weights,
        shared_gate_weights,
        shared_up_weights,
        shared_down_weights,
        routed_gate_weights,
        routed_up_weights,
        routed_down_weights,
        swiglu_limit=None,
        *,
        save_context=True,
        shared_scale=None,
        situ_beta=None,
        situ_lb=None,
    ):
        """Returns ``(y, context)``.

        ``shared_scale`` (exactly with ``shared_expert="scaled"``): the FP32
        ``[tokens]`` per-token scale ``s`` of the shared expert's output,
        ``y = s * S(x) + sum_k w_k E_k(x)`` (``s * BF16(S(x))`` in FP32, then
        the routed terms, one BF16 rounding).

        ``situ_beta``, ``situ_lb`` (exactly with ``activation="situ_glu"``):
        the SiTU-GLU scalars, finite positive Python floats (FP32 kernel
        values). With ``shared_expert="none"`` the three shared weights are
        ``None``, ``y = sum_k w_k E_k(x)`` (FP32 from zero, one BF16
        rounding) and the context's shared fields are ``None``.

        ``save_context=False`` (BF16 routed experts) runs the context-free
        forward of an activation-checkpointed step: it stores no gate/up
        context, returns ``(y, None)`` with ``y`` bitwise identical to the
        context forward's, and the step rebuilds the context with
        ``recompute_forward_context`` (same schedule, inputs, weights and
        ``swiglu_limit``) before ``backward``. Compile it with
        ``prepare(swiglu_limit, save_context=False)`` before CUDA Graph capture.

        With ``router_weight_position="before_down"`` the peers read this
        rank's router weights during dispatch: they are staged into the
        workspace before the peer barrier, and ``y`` sums the routed rows
        unweighted (they carry their weights).
        """
        if type(save_context) is not bool:
            raise TypeError("save_context must be a boolean")
        workspace, source_count = self._inputs(
            config, workspace, schedule, x, router_weights
        )
        self._check_device(workspace)
        weights = (
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
        )
        mxfp8 = self._weights(x, self._shared_weights(*weights[:3]), weights[3:])
        self._check_variant(swiglu_limit, mxfp8)
        if mxfp8 and not save_context:
            from . import jit

            check_mxfp8_noctx_target(True, jit.target_arch(getattr(self, "device", None)))
        self._check_shared_scale(shared_scale, workspace, source_count)
        situ = self._check_situ(situ_beta, situ_lb)
        shared_rows = self._shared_rows(source_count)
        if schedule.layout is None:
            return self._forward_native(
                config, workspace, schedule, x, router_weights, weights,
                swiglu_limit, source_count, shared_rows, mxfp8, save_context,
                shared_scale, situ,
            )  # fmt: skip
        topk = workspace.topk
        if save_context:
            forward_kernel, _ = self._kernels(swiglu_limit, mxfp8)
        else:
            # A launcher of its own, so its plans are keyed apart.
            forward_kernel = self._context_free_forward_kernel(swiglu_limit, mxfp8)
        intermediate = (
            routed_gate_weights[0].shape[1] if mxfp8 else routed_gate_weights.shape[1]
        )
        fwd_comm_sms, _ = self._comm_split(config, workspace, mxfp8, intermediate)
        experts = schedule.tokens_per_expert.numel()
        before_down = self.weight_before_down
        if mxfp8:
            rich_comm_sms = fwd_comm_sms
            rich_threshold = 0
            owner_routes = None
            multimacro = (
                save_context
                and not before_down
                and forward_kernel.multimacro_module is not None
                and workspace.schedule_capacity > config.macrobatch_size
            )
        else:
            rich_comm_sms, rich_threshold, owner_routes = self._source_split(
                config, workspace, schedule, fwd_comm_sms
            )
            multimacro = False

        def build():
            x_rows = workspace.x_buffer[:shared_rows]
            scores = workspace.router_weight_buffer[:shared_rows]
            plan_kwargs = (
                dict(
                    weight_ptrs=(
                        workspace.router_weight_buffer_ptrs if before_down else None
                    ),
                    multimacro=multimacro,
                )
                if mxfp8
                else dict(
                    weight_ptrs=(
                        workspace.router_weight_buffer_ptrs if before_down else None
                    ),
                    source_split=(
                        (rich_comm_sms, rich_threshold) if before_down else None
                    ),
                    **situ,
                )
            )
            return _StepPlan(
                fused=forward_kernel.plan(
                    x_rows,
                    workspace.x_buffer_ptrs,
                    workspace.combine_buffer_ptrs,
                    intermediate,
                    experts,
                    workspace.schedule_capacity,
                    topk,
                    swiglu_limit,
                    fwd_comm_sms,
                    config.macrobatch_size,
                    config.minibatch_size,
                    **plan_kwargs,
                ),
                barrier=self._barrier_plan(workspace),
                # Before the down projection the routed rows carry their
                # weights: the unweighted sum.
                epilogue=self.epilogues.plan(
                    workspace.combine_buffer[: shared_rows * topk],
                    False if before_down else scores,
                ),
                x_rows=x_rows,
                scores=scores,
            )

        plan = self._plan(
            workspace,
            (
                "forward",
                forward_kernel,
                shared_rows,
                fwd_comm_sms,
                swiglu_limit,
                config.macrobatch_size,
                config.minibatch_size,
                intermediate,
                experts,
                rich_comm_sms,
                rich_threshold,
                multimacro,
                *situ.values(),
            ),
            build,
        )
        barrier = plan.barrier
        with _ffi_stream():
            # Stage: counters, source rows, then the peer barrier (B2).
            plan.fused.slab.zero_()
            pad = shared_rows - source_count
            if pad:
                padding = self._padding(
                    workspace, plan, pad, ((workspace.combine_buffer, topk),)
                )
                if padding is not None and self._cat_rows(
                    (x, padding[0], plan.x_rows),
                    (router_weights, padding[1], plan.scores),
                ):
                    padding[2].zero_()
                else:
                    self._copy_source(workspace.x_buffer, x, 0, shared_rows)
                    self._copy_source(
                        workspace.router_weight_buffer, router_weights, 1, shared_rows
                    )
                    workspace.combine_buffer[
                        source_count * topk : shared_rows * topk
                    ].zero_()
                scores = plan.scores
            elif before_down:
                plan.x_rows.copy_(x)
                # Peers read the router weights during dispatch.
                plan.scores.copy_(router_weights)
            else:
                plan.x_rows.copy_(x)
                # Peers never read the router weights in forward and no row
                # needs padding: the epilogue reads the caller's tensor.
                scores = router_weights
            if barrier is not None:
                barrier.launch(())
            values = forward_kernel.launch_planned(
                plan.fused,
                shared_gate_weights,
                routed_gate_weights,
                shared_up_weights,
                routed_up_weights,
                shared_down_weights,
                routed_down_weights,
                schedule.peer_rank,
                schedule.peer_token_idx,
                schedule.num_tokens,
                schedule.layout,
                owner_routes,
            )
            if barrier is not None:
                barrier.launch(())
            # The shared scale is passed only with shared_expert="scaled": the
            # default call keeps its form.
            scales = (
                ()
                if shared_scale is None
                else (self._scale_rows(shared_scale, shared_rows),)
            )
            output = self.epilogues.launch_planned(
                plan.epilogue, values[7], None if before_down else scores, *scales
            )
        if not save_context:
            return output[:source_count], None
        context = MoKForwardContext(
            x_routed=values[0],
            gate_shared=values[1],
            gate_routed=values[2],
            up_shared=values[3],
            up_routed=values[4],
            hidden_shared=values[5],
            hidden_routed=values[6],
            schedule=schedule,
        )
        return output[:source_count], context

    def _forward_native(
        self,
        config,
        workspace,
        schedule,
        x,
        router_weights,
        weights,
        swiglu_limit,
        source_count,
        shared_rows,
        mxfp8,
        save_context,
        shared_scale=None,
        situ=None,
    ):
        """Unplanned forward (MXFP8 routed experts, or a schedule without
        layout): the launchers' own validation and launch path. ``situ``: the
        SiTU-GLU launcher keywords of :meth:`_check_situ`."""
        (
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
        ) = weights
        self._copy_source(workspace.x_buffer, x, 0, shared_rows)
        self._copy_source(
            workspace.router_weight_buffer, router_weights, 1, shared_rows
        )
        if shared_rows > source_count:
            workspace.combine_buffer[
                source_count * workspace.topk : shared_rows * workspace.topk
            ].zero_()
        self._barrier(workspace)
        if save_context:
            forward_kernel, _ = self._kernels(swiglu_limit, mxfp8)
        else:
            forward_kernel = self._context_free_forward_kernel(swiglu_limit, mxfp8)
        fwd_comm_sms, _ = self._comm_split(
            config, workspace, mxfp8, _intermediate(routed_gate_weights)
        )
        program = (
            {"multimacro": self._multimacro(config, workspace) and save_context}
            if mxfp8
            else {}
        )
        program.update(situ or {})
        if self.weight_before_down:
            program["weight_ptrs"] = workspace.router_weight_buffer_ptrs
            if not mxfp8:
                rich_comm_sms, rich_threshold, owner_routes = self._source_split(
                    config, workspace, schedule, fwd_comm_sms
                )
                program["source_split"] = (rich_comm_sms, rich_threshold)
                if rich_comm_sms < fwd_comm_sms:
                    program["owner_routes"] = owner_routes
        values = forward_kernel(
            workspace.x_buffer[:shared_rows],
            workspace.x_buffer_ptrs,
            workspace.combine_buffer,
            workspace.combine_buffer_ptrs,
            shared_gate_weights,
            routed_gate_weights,
            shared_up_weights,
            routed_up_weights,
            shared_down_weights,
            routed_down_weights,
            *self._schedule(schedule),
            workspace.topk,
            swiglu_limit,
            fwd_comm_sms,
            config.macrobatch_size,
            config.minibatch_size,
            layout=schedule.layout,
            **program,
        )
        self._barrier(workspace)
        combine = workspace.combine_buffer[: shared_rows * workspace.topk]
        if self.weight_before_down:
            output = self.epilogues.backward(values[7], combine)
        else:
            scales = (
                ()
                if shared_scale is None
                else (self._scale_rows(shared_scale, shared_rows),)
            )
            output = self.epilogues.forward(
                values[7],
                combine,
                workspace.router_weight_buffer[:shared_rows],
                *scales,
            )
        if not save_context:
            return output[:source_count], None
        context = MoKForwardContext(
            x_routed=values[0],
            gate_shared=values[1],
            gate_routed=values[2],
            up_shared=values[3],
            up_routed=values[4],
            hidden_shared=values[5],
            hidden_routed=values[6],
            schedule=schedule,
        )
        return output[:source_count], context

    def recompute_forward_context(
        self,
        config,
        workspace,
        schedule,
        x,
        shared_gate_weights,
        shared_up_weights,
        routed_gate_weights,
        routed_up_weights,
        swiglu_limit=None,
        *,
        router_weights=None,
        situ_beta=None,
        situ_lb=None,
    ):
        """Rebuild the backward context for activation checkpointing.

        Native ``recompute_forward_context`` semantics: dispatch plus shared and
        routed gate/up GEMMs and SwiGLU for the resident first macrobatch; no
        down projection, combine or output epilogue. Pass the same schedule,
        inputs, weights and ``swiglu_limit`` as the checkpointed forward; the
        returned context is interchangeable with that forward's context. It is
        the only context source after ``forward(..., save_context=False)``.

        ``router_weights`` (FP32 ``[source tokens, topk]``, the forward's): with
        ``router_weight_position="before_down"`` required, since the routed
        hidden of the context is ``BF16(w * a)``; staged into the workspace
        before the peer barrier, as the forward does. With ``"after_down"``
        they are checked and not read, so one call serves both positions.

        ``situ_beta``, ``situ_lb`` (exactly with ``activation="situ_glu"``):
        the forward's SiTU-GLU scalars. With ``shared_expert="none"`` the two
        shared weights are ``None`` and so are the context's shared fields.
        """
        workspace, source_count = self._inputs(
            config, workspace, schedule, x, router_weights
        )
        self._check_device(workspace)
        weights = (
            shared_gate_weights,
            shared_up_weights,
            routed_gate_weights,
            routed_up_weights,
        )
        mxfp8 = self._weights(x, self._shared_weights(*weights[:2]), weights[2:])
        self._check_variant(swiglu_limit, mxfp8)
        situ = self._check_situ(situ_beta, situ_lb)
        before_down = self.weight_before_down
        if before_down and router_weights is None:
            raise ValueError(
                "router_weight_position='before_down' needs router_weights in "
                "recompute_forward_context"
            )
        shared_rows = self._shared_rows(source_count)
        if schedule.layout is None:
            return self._recompute_native(
                config, workspace, schedule, x, weights, swiglu_limit,
                shared_rows, mxfp8, router_weights, situ,
            )  # fmt: skip
        kernel = self._recompute_kernel(swiglu_limit, mxfp8)
        intermediate = (
            routed_gate_weights[0].shape[1] if mxfp8 else routed_gate_weights.shape[1]
        )
        # Recompute uses the resolved forward comm split (shape-specific for MXFP8 too).
        fwd_comm_sms, _ = self._comm_split(config, workspace, mxfp8, intermediate if mxfp8 else None)
        experts = schedule.tokens_per_expert.numel()

        def build():
            x_rows = workspace.x_buffer[:shared_rows]
            return _StepPlan(
                fused=kernel.plan(
                    x_rows,
                    workspace.x_buffer_ptrs,
                    intermediate,
                    experts,
                    workspace.schedule_capacity,
                    workspace.topk,
                    swiglu_limit,
                    fwd_comm_sms,
                    config.macrobatch_size,
                    config.minibatch_size,
                    weight_ptrs=(
                        workspace.router_weight_buffer_ptrs if before_down else None
                    ),
                    **situ,
                ),
                barrier=self._barrier_plan(workspace),
                epilogue=None,
                x_rows=x_rows,
                scores=workspace.router_weight_buffer[:shared_rows],
            )

        plan = self._plan(
            workspace,
            (
                "recompute",
                kernel,
                shared_rows,
                fwd_comm_sms,
                swiglu_limit,
                config.macrobatch_size,
                config.minibatch_size,
                intermediate,
                experts,
                *situ.values(),
            ),
            build,
        )
        barrier = plan.barrier
        with _ffi_stream():
            plan.fused.slab.zero_()
            pad = shared_rows - source_count
            if pad:
                padding = self._padding(workspace, plan, pad)
                if padding is None or not self._cat_rows(
                    (x, padding[0], plan.x_rows),
                    (router_weights, padding[1], plan.scores) if before_down else None,
                ):
                    self._copy_source(workspace.x_buffer, x, 0, shared_rows)
                    if before_down:
                        self._copy_source(
                            workspace.router_weight_buffer,
                            router_weights,
                            1,
                            shared_rows,
                        )
            else:
                plan.x_rows.copy_(x)
                if before_down:
                    plan.scores.copy_(router_weights)
            if barrier is not None:
                barrier.launch(())
            values = kernel.launch_planned(
                plan.fused,
                shared_gate_weights,
                routed_gate_weights,
                shared_up_weights,
                routed_up_weights,
                schedule.peer_rank,
                schedule.peer_token_idx,
                schedule.num_tokens,
                schedule.layout,
            )
            # Peers read this rank's x_buffer (and router weights) during dispatch.
            if barrier is not None:
                barrier.launch(())
        return MoKForwardContext(
            x_routed=values[0],
            gate_shared=values[1],
            gate_routed=values[2],
            up_shared=values[3],
            up_routed=values[4],
            hidden_shared=values[5],
            hidden_routed=values[6],
            schedule=schedule,
        )

    def _recompute_native(
        self,
        config,
        workspace,
        schedule,
        x,
        weights,
        swiglu_limit,
        shared_rows,
        mxfp8,
        router_weights=None,
        situ=None,
    ):
        """Unplanned recompute (see :meth:`_forward_native`)."""
        (
            shared_gate_weights,
            shared_up_weights,
            routed_gate_weights,
            routed_up_weights,
        ) = weights
        self._copy_source(workspace.x_buffer, x, 0, shared_rows)
        program = dict(situ or {})
        if self.weight_before_down:
            self._copy_source(
                workspace.router_weight_buffer, router_weights, 1, shared_rows
            )
            program["weight_ptrs"] = workspace.router_weight_buffer_ptrs
        self._barrier(workspace)
        fwd_comm_sms, _ = self._comm_split(config, workspace, mxfp8)
        values = self._recompute_kernel(swiglu_limit, mxfp8)(
            workspace.x_buffer[:shared_rows],
            workspace.x_buffer_ptrs,
            shared_gate_weights,
            routed_gate_weights,
            shared_up_weights,
            routed_up_weights,
            *self._schedule(schedule),
            workspace.topk,
            swiglu_limit,
            fwd_comm_sms,
            config.macrobatch_size,
            config.minibatch_size,
            layout=schedule.layout,
            **program,
        )
        # Peers read this rank's x_buffer (and router weights) during dispatch.
        self._barrier(workspace)
        return MoKForwardContext(
            x_routed=values[0],
            gate_shared=values[1],
            gate_routed=values[2],
            up_shared=values[3],
            up_routed=values[4],
            hidden_shared=values[5],
            hidden_routed=values[6],
            schedule=schedule,
        )

    def backward(
        self,
        config,
        workspace,
        schedule,
        forward_context,
        grad_output,
        x,
        router_weights,
        shared_gate_weights,
        shared_up_weights,
        shared_down_weights,
        routed_gate_weights,
        routed_up_weights,
        routed_down_weights,
        swiglu_limit=None,
        weight_grad_accumulators=None,
        *,
        shared_scale=None,
        situ_beta=None,
        situ_lb=None,
    ):
        """``weight_grad_accumulators``: with ``fp32_wgrad=True``, six FP32
        tensors (shared gate, up, down, routed gate, up, down) to which this
        call adds the weight gradients in FP32; the same tensors are returned.
        With ``shared_expert="none"`` the three routed ones (gate, up, down);
        the shared weights are ``None`` and so are the three shared weight
        gradients returned. Routed macrobatch contributions are added in a
        fixed order. ``situ_beta``, ``situ_lb`` (exactly with
        ``activation="situ_glu"``): the forward's SiTU-GLU scalars.

        Returns ``(dx, dscores, routed gate, up, down, shared gate, up, down
        weight gradients)``, and with ``shared_expert="scaled"`` a ninth item,
        the FP32 ``[tokens]`` ``d_shared_scale``.

        ``dscores`` is ``dot(d_hidden, hidden) / score`` with
        ``router_weight_position="after_down"`` and the default
        ``router_weight_gradient="quotient"`` (zero at a zero score),
        ``dot(dh, hidden)`` with ``router_weight_gradient="direct"`` (``dh``
        from the unscaled ``dy``; defined at a zero weight) and ``dot(dh, a)``
        with ``"before_down"`` (``dh`` the gradient of the down projection's
        input, ``a`` the SwiGLU output; defined at a zero weight).

        ``shared_scale`` (exactly with ``shared_expert="scaled"``): the
        forward's FP32 ``[tokens]`` scale ``s``. ``dx`` adds ``s * dx_shared``
        (``dx_shared`` from the unscaled ``dy``) to the routed rows in FP32,
        then rounds once; the shared down-projection weight gradient reads
        ``BF16(s * dy)``, the shared gate/up weight gradients read
        ``BF16(s * x)`` in the launch and then gain the low BF16 word of
        ``s * x`` (``MoKSharedScale.add_low_word``), so their operand is
        ``s * x`` to about 2^-17 relative;
        ``d_shared_scale = dot(dh, h)`` after the launch
        (``MoKSharedScale.gradient``) with ``dh = dy Wd_shared`` (unscaled
        ``dy``), ``g = x Wg_shared^T`` and ``u = x Wu_shared^T`` in FP32 (three
        GEMMs with FP32 output) and ``h = silu(g) * u`` in FP32, each row summed
        in FP32 (defined at ``s = 0``): no BF16 rounding inside."""
        workspace, source_count = self._inputs(
            config, workspace, schedule, x, router_weights, grad_output
        )
        if (
            not isinstance(forward_context, MoKForwardContext)
            or forward_context.schedule is not schedule
        ):
            raise ValueError(
                "Backward requires the matching forward context and schedule"
            )
        self._check_device(workspace)
        weights = (
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
        )
        shared = self._shared_weights(*weights[:3])
        mxfp8 = self._weights(x, shared, weights[3:])
        self._check_variant(swiglu_limit, mxfp8)
        if mxfp8 != isinstance(forward_context.x_routed, tuple):
            raise ValueError("Forward context and routed weights differ in precision")
        self._check_shared_scale(shared_scale, workspace, source_count)
        situ = self._check_situ(situ_beta, situ_lb)
        shared_rows = self._shared_rows(source_count)
        if schedule.layout is None:
            return self._backward_native(
                config, workspace, schedule, forward_context, grad_output, x,
                router_weights, weights, swiglu_limit, weight_grad_accumulators,
                source_count, shared_rows, mxfp8, shared_scale, situ,
            )  # fmt: skip
        topk = workspace.topk
        _, backward_kernel = self._kernels(swiglu_limit, mxfp8)
        intermediate = (
            routed_gate_weights[0].shape[1] if mxfp8 else routed_gate_weights.shape[1]
        )
        _, bwd_comm_sms = self._comm_split(config, workspace, mxfp8, intermediate)
        backward_kernel.check_accumulators(
            (*shared, *weights[3:]), weight_grad_accumulators
        )
        experts = schedule.tokens_per_expert.numel()

        def build():
            dy_rows = workspace.d_y_buffer[:shared_rows]
            return _StepPlan(
                fused=backward_kernel.plan(
                    dy_rows,
                    workspace.d_y_buffer_ptrs,
                    workspace.d_x_routed_buffer_ptrs,
                    workspace.router_weight_buffer_ptrs,
                    workspace.d_router_weight_buffer_ptrs,
                    workspace.x_buffer_ptrs,
                    intermediate,
                    experts,
                    workspace.schedule_capacity,
                    topk,
                    swiglu_limit,
                    bwd_comm_sms,
                    config.macrobatch_size,
                    config.minibatch_size,
                    **situ,
                ),
                barrier=self._barrier_plan(workspace),
                epilogue=self.epilogues.plan(
                    workspace.d_x_routed_buffer[: shared_rows * topk], False
                ),
                x_rows=workspace.x_buffer[:shared_rows],
                scores=workspace.router_weight_buffer[:shared_rows],
                dy_rows=dy_rows,
            )

        plan = self._plan(
            workspace,
            (
                "backward",
                backward_kernel,
                shared_rows,
                bwd_comm_sms,
                swiglu_limit,
                config.macrobatch_size,
                config.minibatch_size,
                intermediate,
                experts,
                *situ.values(),
            ),
            build,
        )
        barrier = plan.barrier
        padded = shared_rows > source_count
        context = forward_context
        with _ffi_stream():
            plan.fused.slab.zero_()
            padding = None
            if padded:
                padding = self._padding(
                    workspace,
                    plan,
                    shared_rows - source_count,
                    (
                        (workspace.d_x_routed_buffer, topk),
                        (workspace.d_router_weight_buffer, 1),
                    ),
                )
                if padding is not None and not self._cat_rows(
                    (grad_output, padding[0], plan.dy_rows),
                    (x, padding[0], plan.x_rows),
                    (router_weights, padding[1], plan.scores),
                ):
                    padding = None
            if padding is not None:
                # Padded: dy, x and the router weights staged with their padding
                # rows (``_cat_rows``), then the gradient buffers' padding rows.
                padding[2].zero_()
                padding[3].zero_()
                x_local = plan.x_rows
            else:
                if padded:
                    self._copy_source(workspace.d_y_buffer, grad_output, 0, shared_rows)
                else:
                    plan.dy_rows.copy_(grad_output)
                # Peers read this rank's x_buffer only to replay a second
                # macrobatch. Without one, the shared-expert path reads the
                # caller's x when it needs no padding rows.
                if workspace.schedule_capacity <= config.macrobatch_size and not padded:
                    x_local = x
                else:
                    if padded:
                        self._copy_source(workspace.x_buffer, x, 0, shared_rows)
                    else:
                        plan.x_rows.copy_(x)
                    x_local = plan.x_rows
                if padded:
                    self._copy_source(
                        workspace.router_weight_buffer, router_weights, 1, shared_rows
                    )
                    workspace.d_x_routed_buffer[
                        source_count * topk : shared_rows * topk
                    ].zero_()
                    workspace.d_router_weight_buffer[source_count:shared_rows].zero_()
                else:
                    plan.scores.copy_(router_weights)
            scale_rows = shared_operands = None
            if shared_scale is not None:
                # BF16(s * dy) and BF16(s * x): the shared weight gradients' operands.
                scale_rows = self._scale_rows(shared_scale, shared_rows)
                helpers = self.shared_scale_kernels
                shared_operands = (
                    helpers.rows(plan.dy_rows, scale_rows),
                    helpers.rows(x_local, scale_rows),
                )
            # Passed only with the shared scale: the default call keeps its form.
            program = (
                {} if shared_operands is None else {"shared_operands": shared_operands}
            )
            if barrier is not None:
                barrier.launch(())
            values = backward_kernel.launch_planned(
                plan.fused,
                shared_gate_weights,
                routed_gate_weights,
                shared_up_weights,
                routed_up_weights,
                shared_down_weights,
                routed_down_weights,
                context.x_routed,
                context.gate_shared,
                context.gate_routed,
                context.up_shared,
                context.up_routed,
                context.hidden_shared,
                context.hidden_routed,
                x_local,
                schedule.peer_rank,
                schedule.peer_token_idx,
                schedule.num_tokens,
                schedule.tokens_per_expert,
                schedule.layout,
                weight_grad_accumulators,
                **program,
            )
            # Only dx_shared and the six weight gradients outlive the launch
            # (and, with the shared scale, dg_shared, du_shared and the two
            # shared operands until the low word is added); the scratch is
            # dropped before the epilogue output and the score-gradient copy
            # are allocated (see ``_backward_native``).
            d_shared_scale = None
            del program
            if shared_scale is not None:
                d_shared_scale = self.shared_scale_kernels.gradient(
                    plan.dy_rows,
                    x_local,
                    shared_gate_weights,
                    shared_up_weights,
                    shared_down_weights,
                )
                # The low word of s * x on the shared gate and up weight
                # gradients (dg_shared, du_shared into their accumulators);
                # BF16(s * dy), no longer read, holds it.
                self.shared_scale_kernels.add_low_word(
                    (values[2], values[4]),
                    (values[9], values[11]),
                    x_local,
                    shared_operands[1],
                    scale_rows,
                    shared_operands[0],
                )
                del shared_operands
            dx_shared, weight_grads = values[0], values[9:]
            del values
            if barrier is not None:
                barrier.launch(())
            # The default call keeps its form (no shared_scale argument).
            scales = {} if scale_rows is None else {"shared_scale": scale_rows}
            dx = self.epilogues.launch_planned(plan.epilogue, dx_shared, **scales)
            del dx_shared
        dscores = workspace.d_router_weight_buffer[:source_count].clone()
        return self._backward_result(
            dx, dscores, weight_grads, d_shared_scale, source_count
        )

    @staticmethod
    def _backward_result(dx, dscores, weight_grads, d_shared_scale, source_count):
        """``backward``'s return value: ``dx``, ``dscores``, the routed then the
        shared weight gradients, and with the shared scale its gradient."""
        dwg_shared, dwg_routed, dwu_shared, dwu_routed, dwd_shared, dwd_routed = (
            weight_grads
        )
        grads = (
            dx[:source_count],
            dscores,
            dwg_routed,
            dwu_routed,
            dwd_routed,
            dwg_shared,
            dwu_shared,
            dwd_shared,
        )
        if d_shared_scale is None:
            return grads
        return (*grads, d_shared_scale[:source_count])

    def _backward_native(
        self,
        config,
        workspace,
        schedule,
        forward_context,
        grad_output,
        x,
        router_weights,
        weights,
        swiglu_limit,
        weight_grad_accumulators,
        source_count,
        shared_rows,
        mxfp8,
        shared_scale=None,
        situ=None,
    ):
        """Unplanned backward (see :meth:`_forward_native`)."""
        (
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
        ) = weights
        self._copy_source(workspace.d_y_buffer, grad_output, 0, shared_rows)
        # Peers read this rank's x_buffer only to replay a second macrobatch.
        # Without one, the shared-expert path reads the caller's x when it
        # needs no padding rows.
        if (
            workspace.schedule_capacity <= config.macrobatch_size
            and shared_rows == source_count
        ):
            x_local = x
        else:
            self._copy_source(workspace.x_buffer, x, 0, shared_rows)
            x_local = workspace.x_buffer[:shared_rows]
        self._copy_source(
            workspace.router_weight_buffer, router_weights, 1, shared_rows
        )
        if shared_rows > source_count:
            workspace.d_x_routed_buffer[
                source_count * workspace.topk : shared_rows * workspace.topk
            ].zero_()
            workspace.d_router_weight_buffer[source_count:shared_rows].zero_()
        scale_rows = shared_operands = None
        if shared_scale is not None:
            scale_rows = self._scale_rows(shared_scale, shared_rows)
            with _ffi_stream():
                shared_operands = (
                    self.shared_scale_kernels.rows(
                        workspace.d_y_buffer[:shared_rows], scale_rows
                    ),
                    self.shared_scale_kernels.rows(x_local, scale_rows),
                )
        self._barrier(workspace)
        _, backward_kernel = self._kernels(swiglu_limit, mxfp8)
        _, bwd_comm_sms = self._comm_split(
            config, workspace, mxfp8, _intermediate(routed_gate_weights)
        )
        program = (
            {} if shared_operands is None else {"shared_operands": shared_operands}
        )
        program.update(situ or {})
        values = backward_kernel(
            workspace.d_y_buffer[:shared_rows],
            workspace.d_y_buffer_ptrs,
            workspace.d_x_routed_buffer,
            workspace.d_x_routed_buffer_ptrs,
            workspace.router_weight_buffer,
            workspace.router_weight_buffer_ptrs,
            workspace.d_router_weight_buffer,
            workspace.d_router_weight_buffer_ptrs,
            shared_gate_weights,
            routed_gate_weights,
            shared_up_weights,
            routed_up_weights,
            shared_down_weights,
            routed_down_weights,
            forward_context.x_routed,
            forward_context.gate_shared,
            forward_context.gate_routed,
            forward_context.up_shared,
            forward_context.up_routed,
            forward_context.hidden_shared,
            forward_context.hidden_routed,
            x_local,
            workspace.x_buffer_ptrs,
            *self._schedule(schedule),
            workspace.topk,
            swiglu_limit,
            bwd_comm_sms,
            config.macrobatch_size,
            config.minibatch_size,
            weight_grad_accumulators=weight_grad_accumulators,
            layout=schedule.layout,
            **program,
        )
        # Only dx_shared and the six weight gradients outlive the launch. The
        # kernel's routed and shared scratch (values[1:9]) is dropped here,
        # before the epilogue output and the score-gradient copy are allocated,
        # instead of at return: the caching allocator hands its blocks only to
        # later allocations on this stream, which are ordered after the kernel.
        # With the shared scale, d_shared_scale is taken first (FP32 dh, gate
        # and up from dy, x and the shared weights) and
        # the low word of s * x is added to the shared gate and up weight
        # gradients (into the buffer of BF16(s * dy), no longer read).
        d_shared_scale = None
        if shared_scale is not None:
            del program
            with _ffi_stream():
                d_shared_scale = self.shared_scale_kernels.gradient(
                    workspace.d_y_buffer[:shared_rows],
                    x_local,
                    shared_gate_weights,
                    shared_up_weights,
                    shared_down_weights,
                )
                self.shared_scale_kernels.add_low_word(
                    (values[2], values[4]),
                    (values[9], values[11]),
                    x_local,
                    shared_operands[1],
                    scale_rows,
                    shared_operands[0],
                )
            del shared_operands
        dx_shared, weight_grads = values[0], values[9:]
        del values
        self._barrier(workspace)
        dx = self.epilogues.backward(
            dx_shared,
            workspace.d_x_routed_buffer[: shared_rows * workspace.topk],
            *(() if scale_rows is None else (scale_rows,)),
        )
        del dx_shared
        dscores = workspace.d_router_weight_buffer[:source_count].clone()
        return self._backward_result(
            dx, dscores, weight_grads, d_shared_scale, source_count
        )


def create_source_workspace(
    config, group, *, device, num_local_tokens, hidden_size, topk, source_capacity=None
):
    """Collectively reserve storage for potentially unequal source counts.

    Setup only: negotiate counts/geometry once, then allocate native symmetric
    buffers with a common aligned capacity. Counts may change within that
    capacity without another collective. Shape/address changes require graph
    recapture; unchanged-shape input updates may replay the existing graph.
    ``source_capacity`` reserves future growth and must agree across ranks.
    Received-route capacity remains controlled by the native config multiplier.
    """
    if not isinstance(config, native.MoKConfig):
        raise TypeError("A native MoKConfig is required")
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Workspace creation is collective setup, outside CUDA Graph capture"
        )
    ep = dist.get_world_size(group)
    gathered = [None] * ep
    dist.all_gather_object(
        gathered,
        (num_local_tokens, hidden_size, topk, source_capacity, config),
        group=group,
    )
    counts = tuple(row[0] for row in gathered)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Source token counts must be nonnegative integers")
    if any(row[1:] != gathered[0][1:] for row in gathered):
        raise ValueError("Ranks must agree on hidden size, top-k, capacity and config")
    if type(topk) is not int or not 0 < topk <= 255:
        raise ValueError("Top-k must be an integer in [1, 255]")
    if source_capacity is not None and (
        type(source_capacity) is not int or source_capacity < max(counts)
    ):
        raise ValueError(
            "source_capacity must be an integer covering every source count"
        )
    # Native compute tiles need 256 rows; metadata uses 2048-byte int32 chunks.
    alignment = math.lcm(256, 512 // math.gcd(topk, 512))
    requested = max(counts) if source_capacity is None else source_capacity
    capacity = ((max(512, requested) + alignment - 1) // alignment) * alignment
    storage = native.create_workspace(
        config,
        group,
        device=device,
        num_local_tokens=capacity,
        hidden_size=hidden_size,
        topk=topk,
    )
    return MoKSourceWorkspace(storage, counts)
