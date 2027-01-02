from dataclasses import dataclass

import pytest


@pytest.mark.parametrize("input_rows", [721, 720])
def test_aurora_rollout_state(input_rows):
    """The first step pairs a full ERA5 input with a cropped Aurora prediction."""
    torch = pytest.importorskip("torch")
    from weatherpre.adapters.aurora_run import _next_state

    @dataclass
    class Batch:
        surf_vars: dict
        atmos_vars: dict
        static_vars: dict

    def batch(rows, steps):
        lat = torch.arange(rows).reshape(1, 1, rows, 1)
        values = lat + torch.tensor(steps).reshape(1, -1, 1, 1)
        return Batch({"2t": values}, {"t": values.unsqueeze(2)}, {"z": lat[0, 0]})

    initial = batch(input_rows, [-6, 0])
    prediction = batch(720, [6])
    state = _next_state(initial, [initial, prediction])
    expected = batch(720, [0, 6])
    torch.testing.assert_close(state.surf_vars, expected.surf_vars)
    torch.testing.assert_close(state.atmos_vars, expected.atmos_vars)
    torch.testing.assert_close(state.static_vars, expected.static_vars)
