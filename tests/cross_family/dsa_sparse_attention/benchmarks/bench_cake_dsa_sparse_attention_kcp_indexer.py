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

Benchmark of the context-parallel (KCP) DSA sparse-attention training entries inside one attention layer with the
DSA indexer: the layer, arms, ops, protocol, emulation, check and outputs of
``kernels/dsa_sparse_attention/benchmarks/bench_cake_dsa_sparse_attention_kcp.py`` (every option is that benchmark's;
see its docstring), plus the indexer that selects the attention's keys.  Needs the packages
``cake-pplx-dsa-sparse-attention`` and ``cake-pplx-dsa-indexer``.

The indexer (32 heads of 128 columns, top-k ``--topk``): BF16 keys ``LayerNorm(x W_ik)`` ``[T, 128]`` from the
input, queries ``q_a W_iq`` ``[T, 32, 128]`` from the query path's ``q_a``, FP32 head weights
``(x W_iw) * 32 ** -0.5``; the selection is ``cake_pplx.cake_dsa_indexer_<mode>_train_topk`` (the arm's numerical
mode: the det indexer for ``--mode det`` and the ``kcp_det`` arm) over the gathered keys in position order, one call
per run of consecutive positions of the rank's queries (one under the contiguous layout, two under zigzag) over the
causal key prefix of the run; its ids are global positions (``topk_length`` None: the ``-1`` slots are in no
order).  The indexer's RoPE is left out.  No gradient reaches the indexer (its training loss is not part of the
layer).

The indexer keys travel with the key rows: the KCP arms give them to the start (``index_k``, the contexts'
``index_key_dim=128``; the start gathers them before the key rows) and read them with ``handle.index_keys()``
(``--index-wait``); ``sync`` gathers them synchronously before the key rows; ``nocomm`` reads static keys; ``sota``
sorts the selection valid-first inside its timed step (the frontend's index form); ``sota_fa4`` takes it with its
``-1`` slots where they are.  Creation orders: overlap (``figure`` in the report; the ``kcp`` arms): key path, indexer
keys, start, query path, indexer queries, gate projection, ``index_keys``, indexer, attention, tail; today (``sync``,
``async_naive``, ``nocomm``, ``sota``, ``sota_fa4``): query path, indexer queries, key path, indexer keys, gathers,
indexer, attention, gate projection, tail.

Examples::

    torchrun --nproc_per_node 4 tests/cross_family/dsa_sparse_attention/benchmarks/\\
bench_cake_dsa_sparse_attention_kcp_indexer.py --rendezvous env --out results
    srun --ntasks-per-node 4 python tests/cross_family/dsa_sparse_attention/benchmarks/\\
bench_cake_dsa_sparse_attention_kcp_indexer.py --out $SHARED/results --emulate-world 64
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F

LAYER_BENCH = "bench_cake_dsa_sparse_attention_kcp"
INDEX_HEADS = 32
INDEX_DIM = 128
LN_EPS = 1e-6
# the command-line help (a class body would see its own docstring under the name __doc__)
MODULE_DOC = __doc__


def _load_layer_bench() -> Any:
    """The attention-layer benchmark module: next to this file, else in the family's ``benchmarks/``."""
    here = Path(__file__).resolve()
    places = [here.parent]
    if len(here.parents) > 4:
        places.append(
            here.parents[4] / "kernels" / "dsa_sparse_attention" / "benchmarks"
        )
    for directory in places:
        path = directory / f"{LAYER_BENCH}.py"
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location(LAYER_BENCH, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[LAYER_BENCH] = module
        spec.loader.exec_module(module)
        return module
    raise ImportError(
        f"{LAYER_BENCH}.py not found in {', '.join(str(p) for p in places)}"
    )


lb = _load_layer_bench()


class IndexerExtension(lb.LayerExtension):
    """The DSA indexer of the layer (see the module docstring)."""

    # the report's label of this layer (the attention layer alone is "F1")
    suite = "F2"
    description = (
        "attention layer with the DSA indexer (indexer keys gathered with the key rows)"
    )
    index_key_dim = INDEX_DIM
    packages = ("cake-pplx-dsa-indexer",)
    doc = MODULE_DOC

    def setup(self, layer: Any) -> None:
        dev = layer.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(layer.args.seed * 1000 + 53)
        st = SimpleNamespace(
            w_iq=lb.random_tensor(
                gen, (INDEX_HEADS * INDEX_DIM, lb.Q_RANK), lb.Q_RANK**-0.5, dev
            ),
            w_ik=lb.random_tensor(gen, (INDEX_DIM, lb.HIDDEN), lb.HIDDEN**-0.5, dev),
            ln_w=1.0 + 0.1 * torch.randn(INDEX_DIM, device=dev, generator=gen),
            ln_b=0.1 * torch.randn(INDEX_DIM, device=dev, generator=gen),
            w_iw=lb.random_tensor(gen, (INDEX_HEADS, lb.HIDDEN), lb.HIDDEN**-0.5, dev),
            segments=layer.geo.query_segments(),
            selectors={},
        )
        st.cu = [
            (
                torch.tensor([0, q1 - q0], dtype=torch.int32, device=dev),
                torch.tensor([0, end], dtype=torch.int32, device=dev),
            )
            for q0, q1, end in st.segments
        ]
        layer.indexer = st
        self._selector(layer, layer.mode)

    def _selector(self, layer: Any, mode: str) -> tuple:
        """``(topk entry, workspace)`` of ``mode``; the workspace covers every call of the row."""
        st = layer.indexer
        if mode not in st.selectors:
            module = importlib.import_module(f"cake_pplx.cake_dsa_indexer_{mode}_train")
            topk = getattr(module, f"cake_dsa_indexer_{mode}_train_topk")
            size = getattr(module, f"cake_dsa_indexer_{mode}_train_topk_workspace_size")
            nbytes = max(
                size(
                    q1 - q0,
                    end,
                    1,
                    top_k=layer.args.topk,
                    device=layer.device,
                    dtype=torch.bfloat16,
                )
                for q0, q1, end in st.segments
            )
            workspace = torch.empty(
                max(int(nbytes), 8), dtype=torch.uint8, device=layer.device
            )
            st.selectors[mode] = (topk, workspace)
        return st.selectors[mode]

    def keys(self, layer: Any, x: torch.Tensor) -> Optional[torch.Tensor]:
        st = layer.indexer
        with torch.no_grad():
            k = torch.mm(x, st.w_ik.t())
            k = F.layer_norm(k.float(), (INDEX_DIM,), st.ln_w, st.ln_b, LN_EPS)
            k = k.to(torch.bfloat16)
        layer.mk("ik")
        return k

    def queries(self, layer: Any, x: torch.Tensor, qa: torch.Tensor) -> Any:
        st = layer.indexer
        with torch.no_grad():
            iq = torch.mm(qa, st.w_iq.t()).view(layer.T, INDEX_HEADS, INDEX_DIM)
            iw = torch.mm(x, st.w_iw.t()).float().mul_(INDEX_HEADS**-0.5)
        layer.mk("iq")
        return iq, iw

    def select(
        self, layer: Any, keys: torch.Tensor, queries: Any, mode: str
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        st = layer.indexer
        topk, workspace = self._selector(layer, mode)
        iq, iw = queries
        top_k = layer.args.topk
        indices = torch.empty(layer.T, top_k, dtype=torch.int32, device=layer.device)
        with torch.no_grad():
            for (q0, q1, end), (cu_q, cu_k) in zip(st.segments, st.cu):
                out = indices[q0:q1]
                got, _ = topk(
                    iq[q0:q1],
                    keys[:end],
                    iw[q0:q1],
                    cu_q,
                    cu_k,
                    top_k=top_k,
                    max_seqlen_q=q1 - q0,
                    max_seqlen_k=end,
                    workspace_buffer=workspace,
                    indices=out,
                    return_scores=False,
                )
                if got.data_ptr() != out.data_ptr():
                    out.copy_(got)
        layer.mk("indexer")
        # the key segment starts at position 0: the segment-local ids are global positions
        return indices, None

    def close(self, layer: Any) -> None:
        layer.indexer = None


def main(argv: Optional[list[str]] = None) -> int:
    return lb.main(argv, ext=IndexerExtension())


if __name__ == "__main__":
    sys.exit(main())
