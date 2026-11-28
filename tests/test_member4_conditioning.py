from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np

from member4 import conditioning
from member4.trainer import CandidateTrainer, _validation_metrics
from tests.test_member4_trainer import budget, load_case, make_decision
from zhixun_harness.official import OfficialPredictor, import_baselines


def test_condition_normalization_preserves_parent_state():
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    candidate_model = deepcopy(model)
    candidate_model.meta["condition_normalizer"] = (
        conditioning.fit_condition_normalizer(bundle.features)
    )
    parent_mean = np.asarray(model.mean).copy()
    parent_scale = np.asarray(model.scale).copy()
    transformed = conditioning.model_inputs(candidate_model, bundle.features[:32])

    assert transformed.shape == (32, 24)
    assert np.all(np.isfinite(transformed))
    assert np.array_equal(candidate_model.mean, parent_mean)
    assert np.array_equal(candidate_model.scale, parent_scale)


def test_c_first_round_condition_candidate_exceeds_ten_percent_public():
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=1,
            max_epochs=8,
        ),
        active,
        budget(),
    )

    assert candidate is not None
    assert candidate.config["selected_plan"]["name"] == "condition-full-selected"
    assert candidate.config["selected_plan"]["max_epochs"] == 4
    with TemporaryDirectory() as directory:
        path = Path(directory) / "candidate.npz"
        path.write_bytes(candidate.checkpoint_bytes)
        continued = import_baselines().model.Model.load(path)
    metrics = _validation_metrics(continued, context.eval_bundle)
    baseline = 52.86857256611151

    assert "condition_normalizer" in continued.meta
    assert metrics["rmse"] <= baseline * 0.90


def test_condition_checkpoint_predicts_through_official_predictor(monkeypatch):
    model, bundle, active, context, _ = load_case(
        "C", "cpu-c-guide-20261110-v1"
    )
    trainer = CandidateTrainer()
    trainer.bind_round(context)
    candidate = trainer.train_candidate(
        bundle,
        make_decision(
            action="adaptive_update",
            seed=model.meta["seed"],
            max_candidates=1,
            max_epochs=1,
        ),
        active,
        budget(),
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "checkpoint.npz"
        checkpoint.write_bytes(candidate.checkpoint_bytes)
        monkeypatch.setenv("CONTEST_ARTIFACT_PATH", str(checkpoint))
        continued = import_baselines().model.Model.load(checkpoint)
        raw = np.asarray([bundle.features[0]], dtype=np.float64)
        expected = float(conditioning.predict(continued, raw)[0])
        sample = SimpleNamespace(
            task="regression",
            inputs={
                "settings": raw[0, 21:].tolist(),
                "sensors": raw[0, :21].tolist(),
            },
        )
        actual = OfficialPredictor().predict(sample, root)

    assert actual["value"] == expected
