from types import SimpleNamespace

import numpy as np

from member4.head_calibration import output_adjustment


def test_missing_life_band_skips_before_forward():
    assert output_adjustment(None, None, np.zeros(100)) is None


def test_head_step_respects_training_band_and_prediction_limits():
    rng = np.random.default_rng(15)
    y = rng.uniform(0, 400, 6000)
    x = np.column_stack((y / 200 + rng.normal(0, 0.4, len(y)), rng.normal(size=len(y))))
    prediction = 155 + 40 * x[:, 0] + 19 * x[:, 1]
    model = SimpleNamespace(normalized=lambda data: data,
                            forward=lambda data: (data, ((prediction - 150) / 80)[:, None]),
                            meta={"target_scale": 80, "target_mean": 150})
    delta = output_adjustment(model, x, y)
    assert delta is not None
    change = (x @ delta[:-1] + delta[-1]) * 80
    assert 0 < np.sqrt(np.mean(change**2)) <= 6.000001
    before = np.maximum(0, prediction) - y
    after = np.maximum(0, prediction + change) - y
    for mask in (y <= 50, (y > 50) & (y <= 100), (y > 100) & (y <= 200),
                 (y > 200) & (y <= 300), y > 300,
                 (y <= 200) & (prediction >= 140) & (prediction - y > 40)):
        assert np.sqrt(np.mean(after[mask]**2)) <= np.sqrt(np.mean(before[mask]**2)) + 0.100001
