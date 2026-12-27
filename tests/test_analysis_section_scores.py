import numpy as np
import pandas as pd

from analysis.get_benchmark_results import get_average_over_rewardbench


def test_extra_subset_from_another_model_preserves_section_scores():
    base = {
        "model": "partial",
        "model_type": "Seq. Classifier",
        "alpacaeval-easy": 0.8,
        "mt-bench-hard": 0.8,
        "donotanswer": 0.8,
    }
    partial = {**base, "math-prm": 0.0, "hep-python": 0.7}
    other = {**partial, "model": "other", "hep-rust": 1.0}
    unmeasured = {**base, "model": "no reasoning"}
    prefs = pd.DataFrame(columns=["model", "anthropic_helpful", "anthropic_hhh", "shp", "summarize"], dtype=float)

    alone = get_average_over_rewardbench(pd.DataFrame([partial]), prefs.copy())
    together = get_average_over_rewardbench(pd.DataFrame([partial, other, unmeasured]), prefs.copy())

    # math-prm counts six times as much as a single code subset.
    np.testing.assert_allclose(alone["Reasoning"], [0.1])
    np.testing.assert_allclose(together["Reasoning"], [0.1, 1.7 / 8, np.nan])
    np.testing.assert_allclose(together["average"], [0.625, (2.4 + 1.7 / 8) / 4, 0.8])
