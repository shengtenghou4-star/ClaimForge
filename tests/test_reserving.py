from __future__ import annotations

import numpy as np

from claimforge.reserving import chain_ladder, generate_paid_triangle


def test_generated_triangle_has_expected_shape_and_missing_diagonal():
    triangle = generate_paid_triangle(8, seed=11, start_year=2019)
    assert triangle.shape == (8, 8)
    assert triangle.iloc[0].notna().all()
    assert triangle.iloc[-1].notna().sum() == 1
    assert np.all(np.diff(triangle.iloc[0].to_numpy()) >= 0)


def test_chain_ladder_projects_nonnegative_reserves():
    triangle = generate_paid_triangle(9, seed=15)
    result = chain_ladder(triangle)
    assert result.projected_triangle.notna().all().all()
    assert result.development_factors.ge(1).all()
    assert result.origin_summary.indicated_reserve.ge(-1e-6).all()
    assert result.total_ultimate >= result.total_latest
    assert result.total_reserve >= 0
