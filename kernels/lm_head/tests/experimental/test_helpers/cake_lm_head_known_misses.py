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

The outputs of the LM-head tests that miss the naive tier today, per architecture, each accepted only up to its caps
(:data:`KNOWN_MISSES`).

Version 0.3.0 folds each row's FP32 label residual into ``dX`` and version 0.4.0 folds it into ``dW``.  Together they
brought within the tier every loss and log-probability output that version 0.2.1 listed: the ``dX`` outputs in 0.3.0
(61 on each of ``sm_100``, ``sm_103`` and ``sm_107``, 3 on the CPU) and the ``dW`` outputs in 0.4.0 (80 outputs of 29
tests on each of ``sm_100``, ``sm_103`` and ``sm_107``, 2 on the CPU); their entries are removed.  One output stays
listed: the ``dW`` of the candidate-support test ``test_numerics_against_oracle[packed k_cap > V]`` on the CPU (the
candidate-support entries fold nothing).

The shared judge (``tests/cake_naive.py``) is unchanged: every output is judged against the naive BF16 tier, and
every verdict prints its ``TIER`` line.  After a judge, a test calls :func:`settle` instead of asserting that the
judge found no failure:

- a failure that is not a tier miss (a contract break, an output judged on fewer draws than the judge's, two draws
  with the same oracle values) fails the test with the judge's text;
- an output that misses the tier and is not listed for the running test and architecture fails the test with the
  judge's text;
- an output listed for the running test and architecture that meets the tier fails the test: the listing is stale;
- an output listed that misses the tier beyond its caps fails the test: in a norm it misses (its median or its largest
  error above :data:`NEAR_TIE` times the tier's), no cap in that norm, or a ratio of its median or of its largest error
  over the tier's above the norm's cap; whatever its caps, a tier error that is not finite or a draw where the tier's
  error is 0 and its own is not (the zero rule).  The message names the output, the norm, the statistic, the ratio and
  the cap;
- an output listed that misses the tier within its caps is recorded, and the test runs on.

Each listed output names, per architecture, a cap for each norm it missed in the recorded runs, ``{"l2": cap, "max":
cap}`` (a norm is present only where the output missed it): the largest of its median ratio and its largest ratio in
that norm over the recorded runs at the current test code (each ratio taken at its upper bound from the printed
errors), rounded up to four decimals, never below :data:`NEAR_TIE`.  A ratio is the output's error over the tier's, of
the median or of the largest error over the 32 draws.  Beside its caps the entry keeps the four ratios measured when
the output was listed, (L2 median, L2 largest, max median, max largest); they document the miss and are not compared.
:func:`check_registry` refuses a cap that is missing, not finite, below :data:`NEAR_TIE` or with more than four
decimals, and a cap of a norm the judge does not measure.

The family's ``conftest.py`` reports a test that passed with recorded misses as xfailed, its reason listing each
missed output with its ratios and caps (:func:`finish`); a test that passed without judging an output listed for it
fails, and a test that failed stays failed.  The list is checked only through the tests that run: the entries of a test
id that is not collected (a renamed or removed parametrization, or a run over other test ids) or whose test skips or
fails on the architecture are not checked, and :func:`check_registry` checks the entries' form only.  The test id is
pytest's node id (``tests/experimental/<file>::<test>[<params>]``, the id of the ``TIER`` lines), set by the conftest
around each test's call (:func:`running`).

The architecture is that of the device that ran the kernel (for the reference backend, the device of its inputs):
``"cpu"`` for the CPU, else ``"sm_<major><minor>"`` of that CUDA device (:func:`current_arch`).  The judge site passes
that device to :func:`settle`.  It is the judged outputs' device, unless the site passes the kernel's device explicitly:
``test_cake_sparse_weight_gradient_drops_out_of_range_ids`` copies its dW to the host before the judge and passes the
CUDA device that ran the kernel.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Iterator, Mapping

import torch

from tests.cake_naive import NEAR_TIE, NORMS, TIERS, TierJudge

#: The architectures an output may be listed for.
ARCHS = ("cpu", "sm_100", "sm_103", "sm_107")

_current: str | None = None
# test id -> {"judged": {arch: set of outputs}, "missed": {(arch, output): (ratios, caps)}}
_records: dict[str, dict] = {}


@contextlib.contextmanager
def running(test_id: str | None) -> Iterator[None]:
    """Make ``test_id`` (pytest's node id; ``None``: ``PYTEST_CURRENT_TEST``) the running test of :func:`settle`
    while the block runs."""
    global _current
    previous, _current = _current, test_id
    try:
        yield
    finally:
        _current = previous


def current_test() -> str:
    """The running test's id: the one :func:`running` set, else pytest's ``PYTEST_CURRENT_TEST``."""
    if _current is not None:
        return _current
    found = os.environ.get("PYTEST_CURRENT_TEST")
    if not found:
        raise RuntimeError("no running test: call settle() inside a pytest test")
    return found.rsplit(" (", 1)[0]


def current_arch(device: torch.device | str | None = None) -> str:
    """``"cpu"`` for a CPU ``device`` or, without a ``device``, when no CUDA device is available; else
    ``"sm_<major><minor>"`` of ``device`` (default: the current CUDA device)."""
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return "cpu"
    elif not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm_{major}{minor}"


def registered(test_id: str, arch: str) -> list[str]:
    """The outputs of ``test_id`` listed as known misses on ``arch``."""
    return [output for output, archs in KNOWN_MISSES.get(test_id, {}).items() if arch in archs]


def caps(test_id: str, output: str, arch: str) -> Mapping[str, float]:
    """The caps of ``output`` of ``test_id`` on ``arch``, ``{norm: cap}``: a norm without a cap is no part of the
    known miss."""
    return KNOWN_MISSES[test_id][output][arch]["caps"]


def ratios(verdict: Mapping) -> tuple[float, float, float, float]:
    """The output's error over the tier's, (L2 median, L2 largest, max median, max largest), of a
    :meth:`TierJudge.verdicts` entry (inf where the tier's error is 0 or not finite and the output's is not 0)."""
    (tier,) = TIERS
    found = []
    for norm in NORMS:
        ours, theirs = verdict["norms"][norm]["ours"], verdict["norms"][norm][tier]
        for i in (0, 1):
            if theirs is None or theirs[i] == 0:
                found.append(float("inf") if ours[i] > 0 else 1.0)
            else:
                found.append(ours[i] / theirs[i])
    return tuple(found)


def missed_norms(verdict: Mapping) -> list[str]:
    """The norms in which a :meth:`TierJudge.verdicts` entry misses the tier, by the judge's rule: its median or its
    largest error above :data:`NEAR_TIE` times the tier's, or a tier error that is not finite."""
    (tier,) = TIERS
    found = []
    for norm in NORMS:
        ours, bound = verdict["norms"][norm]["ours"], verdict["norms"][norm][tier]
        if bound is None or not (ours[0] <= NEAR_TIE * bound[0] and ours[1] <= NEAR_TIE * bound[1]):
            found.append(norm)
    return found


def beyond_caps(name: str, arch: str, verdict: Mapping, capped: Mapping[str, float]) -> list[str]:
    """Why the listed output ``name`` misses the tier beyond its caps ``capped`` on ``arch``, one message per reason, or
    none: a draw where the tier's error is 0 and its own is not (the zero rule, which no cap covers); in a norm it
    misses (:func:`missed_norms`), a tier error that is not finite (no cap covers it either), no cap, or the ratio of
    its median or of its largest error over the tier's (:func:`ratios`) above the norm's cap."""
    (tier,) = TIERS
    found = []
    if verdict["zero"][tier]:
        found.append(
            f"{name}: misses the naive tier beyond its known miss on {arch}: tier {tier} error 0 on draws "
            f"{verdict['zero'][tier]}, ours not (the zero rule; no cap covers it)"
        )
    measured, missed = ratios(verdict), missed_norms(verdict)
    for i, norm in enumerate(NORMS):
        if norm not in missed:
            continue
        pair = measured[2 * i : 2 * i + 2]
        if verdict["norms"][norm][tier] is None:
            found.append(
                f"{name}: misses the naive tier beyond its known miss on {arch}: {norm}: the tier's error is not "
                "finite on a draw (no cap covers it)"
            )
        elif norm not in capped:
            found.append(
                f"{name}: misses the naive tier beyond its known miss on {arch}: {norm} median / largest ours "
                f"x{pair[0]:.9g} / x{pair[1]:.9g} the tier's, and the known miss has no {norm} cap"
            )
        else:
            found += [
                f"{name}: misses the naive tier beyond its known miss on {arch}: {norm} {statistic} ours "
                f"x{ratio:.9g} the tier's, above its cap x{capped[norm]!r}"
                for statistic, ratio in zip(("median", "largest"), pair, strict=True)
                if not ratio <= capped[norm]
            ]
    return found


def _shown(r: tuple[float, ...], capped: Mapping[str, float]) -> str:
    cap = ", ".join(f"{norm} x{value!r}" for norm, value in capped.items())
    return f"l2 x{r[0]:.6f} / x{r[1]:.6f}, max x{r[2]:.6f} / x{r[3]:.6f} (cap {cap})"


def settle(judge: TierJudge, failures: list[str], device: torch.device | str | None = None) -> None:
    """Settle a judge's ``failures`` (``judge_case``'s, or ``judge.failures()`` and the contract's) against
    :data:`KNOWN_MISSES` for the running test on the architecture of ``device``, the device that ran the kernel (the
    judged outputs' device unless the site copied them to the host and passes the kernel's device):
    raise an ``AssertionError`` for a failure that is not a tier miss, for a tier miss that is not listed, for a listed
    output that met the tier and for a listed output that misses the tier beyond its caps (:func:`beyond_caps`); record
    the listed misses within their caps (the test runs on)."""
    verdicts = judge.verdicts()
    misses, others = {}, []
    for failure in failures:
        name = next(
            (n for n, v in verdicts.items() if v["tier"] is None and failure.startswith(f"{n}: misses the naive tier ")),
            None,
        )
        if name is None:
            others.append(failure)
        else:
            misses[name] = failure
    if others:
        raise AssertionError("\n".join(failures))
    test, arch = current_test(), current_arch(device)
    listed = registered(test, arch)
    problems = [failure for name, failure in misses.items() if name not in listed]
    problems += [
        f"{name}: registered as a known miss on {arch} but meets the naive tier now: remove it from KNOWN_MISSES"
        for name in listed
        if name in verdicts and verdicts[name]["tier"] is not None
    ]
    for name, failure in misses.items():
        if name in listed and (beyond := beyond_caps(name, arch, verdicts[name], caps(test, name, arch))):
            problems += [*beyond, failure]
    if problems:
        raise AssertionError("\n".join(problems))
    record = _records.setdefault(test, {"judged": {}, "missed": {}})
    record["judged"].setdefault(arch, set()).update(verdicts)
    for name in misses:
        record["missed"][(arch, name)] = (ratios(verdicts[name]), dict(caps(test, name, arch)))


def finish(test_id: str, report) -> None:
    """Report a passed call of ``test_id`` (pytest's call-phase ``report``) with recorded misses as xfailed (the reason
    lists each missed output with its ratios and caps), and one that did not judge an output listed for it on its
    architecture as failed; a failed or skipped call is left as it is, and so is a test that lists no output and
    recorded none (without reading the architecture: such a test may still hold its stubs of ``torch.cuda``).  Clears
    the test's records."""
    record = _records.pop(test_id, None)
    if report.when != "call" or not report.passed or (record is None and not KNOWN_MISSES.get(test_id)):
        return
    judged = record["judged"] if record else {current_arch(): set()}
    absent = [
        f"{name}: registered as a known miss on {arch} but not judged by the test: remove it from KNOWN_MISSES"
        for arch in sorted(judged)
        for name in registered(test_id, arch)
        if name not in judged[arch]
    ]
    if absent:
        report.outcome = "failed"
        report.longrepr = "\n".join(absent)
    elif record and record["missed"]:
        report.outcome = "skipped"
        report.wasxfail = "known naive-tier misses (KNOWN_MISSES): " + "; ".join(
            f"{name} on {arch}: {_shown(r, capped)}" for (arch, name), (r, capped) in sorted(record["missed"].items())
        )


def _cap_form(cap: object) -> bool:
    return type(cap) is float and math.isfinite(cap) and cap >= NEAR_TIE and round(cap, 4) == cap


def check_registry(registry: Mapping | None = None) -> list[str]:
    """Problems of the registry's form: a test id that is not a node id of the family's tests, an architecture outside
    :data:`ARCHS`, an entry that is not ``{"caps": {norm: cap}, "ratios": (four floats)}``, no cap, a cap of a norm
    outside :data:`NORMS`, a cap that is not a finite float of at least :data:`NEAR_TIE` with at most four decimals,
    and documented ratios none of which is above :data:`NEAR_TIE` (no miss)."""
    problems = []
    for test, outputs in (KNOWN_MISSES if registry is None else registry).items():
        if not test.startswith("tests/") or "::" not in test:
            problems.append(f"{test}: not a node id of the family's tests")
        for output, archs in outputs.items():
            for arch, entry in archs.items():
                where = f"{test} {output} {arch}"
                if arch not in ARCHS:
                    problems.append(f"{test} {output}: architecture {arch!r} is not one of {ARCHS}")
                if not (isinstance(entry, Mapping) and set(entry) == {"caps", "ratios"}):
                    problems.append(f"{where}: {entry!r} is not {{'caps': {{norm: cap}}, 'ratios': (four floats)}}")
                    continue
                capped, r = entry["caps"], entry["ratios"]
                if not (isinstance(capped, Mapping) and capped):
                    problems.append(f"{where}: no cap: a listed output names a cap for each norm it misses")
                else:
                    for norm, cap in capped.items():
                        if norm not in NORMS:
                            problems.append(f"{where}: a cap of {norm!r}, not a norm of the judge {NORMS}")
                        elif not _cap_form(cap):
                            problems.append(
                                f"{where}: {norm} cap {cap!r} is not a finite float of at least {NEAR_TIE} with at "
                                "most four decimals"
                            )
                if not (isinstance(r, tuple) and len(r) == 4 and all(isinstance(x, float) for x in r)):
                    problems.append(f"{where}: ratios {r!r} are not four floats")
                elif not max(r) > NEAR_TIE:
                    problems.append(f"{where}: no ratio above {NEAR_TIE}: not a miss")
    return problems


# The outputs that miss the naive tier today, by test id, output and architecture.  Each architecture's entry holds
# the caps the owner accepted, {norm: cap} for each norm the output missed in the recorded runs (the largest of its
# median and largest ratio in that norm over those runs, rounded up to four decimals, at least NEAR_TIE), and the
# ratios measured when the output was listed, (L2 median, L2 largest, max median, max largest) of its error over the
# tier's, 32 draws (documentation; not compared).  Remove an entry when its output meets the tier (the test fails until
# it is removed).
KNOWN_MISSES: dict[str, dict[str, dict[str, dict]]] = {
    # deterministic package: dW: the max-norm largest error above 1.005 x the tier's on cpu; worst x1.1060
    'tests/experimental/test_cake_lm_head_det_train_support.py::test_numerics_against_oracle[packed k_cap > V]': {
        'dW': {
            'cpu': {'caps': {'max': 1.1061}, 'ratios': (0.512869, 0.685513, 0.416471, 1.106026)},
        },
    },
}
