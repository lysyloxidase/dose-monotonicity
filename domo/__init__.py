"""DoseMonotonicity — metrics and pipeline for dose-response monotonicity.

The metrics library (:mod:`domo.metrics`) is standalone and CPU-only; importing
it must not pull in scanpy / torch / datasets.
"""

from domo import metrics
from domo.metrics import (
    all_metrics,
    bootstrap_condition_metric,
    condition_magnitudes,
    dose_ordering_accuracy,
    dose_spearman,
    e_distance,
    is_ground_truth_monotonic,
    l2_magnitude,
    monotonicity_violation_rate,
    permutation_null,
    positive_control_ceiling,
    sort_by_dose,
    weighted_mvr,
)

__all__ = [
    "metrics",
    "all_metrics",
    "bootstrap_condition_metric",
    "condition_magnitudes",
    "dose_ordering_accuracy",
    "dose_spearman",
    "e_distance",
    "is_ground_truth_monotonic",
    "l2_magnitude",
    "monotonicity_violation_rate",
    "permutation_null",
    "positive_control_ceiling",
    "sort_by_dose",
    "weighted_mvr",
]

__version__ = "0.1.0"
