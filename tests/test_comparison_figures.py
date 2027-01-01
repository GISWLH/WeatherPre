"""The featured case is selected once for both plots, using only saved scores."""

import pandas as pd
import pytest

from scripts.comparison_figures import FOCUS, aggregate, mean_rank, select_start


def test_average_conventions():
    rows = pd.DataFrame(
        dict(
            model=[FOCUS, FOCUS],
            variable=["tp", "tp"],
            week=[1, 1],
            lead_h=[24, 24],
            rmse=[3.0, 4.0],
            acc=[0.3, 0.7],
        )
    )
    weekly = aggregate(rows, "week", [FOCUS])
    assert weekly.rmse.item() == pytest.approx(12.5**0.5)
    assert weekly.acc.item() == pytest.approx(0.5)
    assert aggregate(rows, "lead_h", [FOCUS]).rmse.item() == pytest.approx(3.5)


def test_shared_start_and_tie_break():
    weekly = pd.DataFrame(
        [
            (date, model, var, 1, error)
            for date in ["A", "B", "C"]
            for var in ["tp", "t2m"]
            for model, error in [
                (FOCUS, 1 if date == "C" or var == "tp" else 4),
                ("fuxi-s2s", 3),
                ("persistence", 0),
                ("climatology", 0),
            ]
        ],
        columns=["init", "model", "variable", "week", "rmse"],
    )
    daily = pd.DataFrame(
        [
            ("A", FOCUS, "tp", 24, 5),
            ("A", "fuxi", "tp", 24, 4),
            ("B", FOCUS, "tp", 24, 2),
            ("B", "fuxi", "tp", 24, 4),
        ],
        columns=["init", "model", "variable", "lead_h", "rmse"],
    )
    assert mean_rank(weekly, "week").to_dict() == {"A": 1.5, "B": 1.5, "C": 1.0}
    assert select_start(weekly, daily)[0] == "B"
    weekly.loc[(weekly.init == "A") & (weekly.model == FOCUS), "rmse"] = 1
    assert select_start(weekly, daily)[0] == "A"
    with pytest.raises(ValueError, match="No common"):
        select_start(weekly[weekly.init == "C"], daily)


def test_fuxi_s2s_weekly_means():
    import numpy as np
    from scripts.fuxi_s2s_hindcast import member, SCALE

    class Session:
        def run(self, outputs, inputs):
            step = int(inputs["step"][0])
            assert step == int(inputs["input"][0, -1, 0, 0, 0])
            return [inputs["input"] + 1]

    x = np.zeros((2, 76, 1, 1), dtype=np.float32)
    weeks = member(Session(), x) * SCALE
    np.testing.assert_allclose(weeks[:, 0, 0, 0], [4, 11, 18, 25, 32, 39], rtol=1e-6)
    np.testing.assert_allclose(weeks[0, :, 0, 0], [4, 4 / 9.80665, 4, 0.04, 96], rtol=1e-6)
