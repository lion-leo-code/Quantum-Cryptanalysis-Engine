"""Tabular views of Shor experiment results (pandas), used by the front end and reports."""

from __future__ import annotations

import pandas as pd

from qce.classical.shor_classical import FAILURE_EXPLANATIONS
from qce.shor.algorithm import ShorResult

__all__ = ["attempts_to_dataframe"]

COLUMNS = ["attempt", "base", "outcome_k", "shots", "phase", "convergent", "period", "a^(r/2) mod N", "status", "reason"]


def attempts_to_dataframe(result: ShorResult) -> pd.DataFrame:
    """One row per examined measurement outcome, with the stage-by-stage post-processing.

    `status` is "success" or the failure code; `reason` is the mathematical explanation.
    """
    rows = []
    for att in result.attempts:
        for chk in att.checks:
            order = chk.order
            failure = chk.failure
            rows.append(
                {
                    "attempt": att.attempt,
                    "base": att.base,
                    "outcome_k": order.outcome,
                    "shots": chk.count,
                    "phase": str(order.phase),
                    "convergent": str(order.convergent),
                    "period": order.period,
                    "a^(r/2) mod N": None if chk.factor is None else chk.factor.half_power,
                    "status": "success" if failure is None else failure,
                    "reason": "" if failure is None else FAILURE_EXPLANATIONS[failure],
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)