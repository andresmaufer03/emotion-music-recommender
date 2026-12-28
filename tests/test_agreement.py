import krippendorff
import numpy as np
import pandas as pd

from mer.agreement import krippendorff_alpha_interval


def test_alpha_matches_reference_implementation():
    rng = np.random.default_rng(0)
    coders, units = 6, 40
    matrix = rng.normal(size=(coders, units)) + rng.normal(size=units)
    matrix[rng.random(matrix.shape) < 0.2] = np.nan
    long = pd.DataFrame(
        [(u, matrix[c, u]) for c in range(coders) for u in range(units) if not np.isnan(matrix[c, u])],
        columns=["unit", "value"],
    )
    expected = krippendorff.alpha(reliability_data=matrix, level_of_measurement="interval")
    assert np.isclose(krippendorff_alpha_interval(long, ["unit"]), expected)
