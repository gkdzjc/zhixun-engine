"""Member 2 with member 4's adaptive_update, and the strategy-comparison tool."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from member2 import compare
from member2.drift import _update_hint
from member2.rules import DEFAULT_SEED, decision_from_diagnosis
from zhixun_harness.contracts import Diagnosis
from tests.test_member2 import _context, _data, _model, _run

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_C = ROOT / "cpu-c-guide-20261110-v1"


def _diagnosis(notes, recommendation="finetune"):
    return Diagnosis(diagnosis_id="diag-1", task_id="C", stage_id="s", attempt_id="a1", drift_score=0.5,
                     drift_detected=True, drift_type="concept", current_metrics={"rmse": 60.0},
                     baseline_metrics={"rmse": 50.0}, budget_remaining={"cpu_seconds": 100.0, "tokens": 1.0,
                                                                         "label_quota": 0.0},
                     recommendation=recommendation, evidence_ids=(), notes=json.dumps(notes))


def test_rule_fallback_resumes_with_the_parent_seed():
    """member 4 rejects any seed but the parent's; the fallback used to hard-code 1."""
    decision = decision_from_diagnosis(_diagnosis({"epochs_hint": 20, "model_seed": 7}, "retrain_full"))
    assert decision.params == {"epochs": 20, "seed": 7}
    # no model seed in the notes (model could not be loaded): the official checkpoints all use 42
    decision = decision_from_diagnosis(_diagnosis({"epochs_hint": 20}, "finetune"))
    assert decision.params["seed"] == DEFAULT_SEED == 42
    # a malformed value is ignored, not passed on
    decision = decision_from_diagnosis(_diagnosis({"epochs_hint": 5, "model_seed": "x"}, "finetune"))
    assert decision.params["seed"] == 42


def test_notes_carry_seed_new_fraction_and_update_hint(tmp_path):
    rng = np.random.default_rng(3)
    x_old, y_old = _data(600, rng)
    x_new, y_new = _data(300, rng)
    ckpt = _model(tmp_path, x_old, y_old)                  # trained with seed=1
    ctx = _context(tmp_path, checkpoint=ckpt, x_old=x_old, x_new=x_new, val=_data(300, rng))
    ctx.supported_actions = ("no_update", "adaptive_update", "finetune")
    ctx.training_policy = {"max_candidates": 3, "max_epochs": 2}
    diag, d = _run(ctx, np.vstack([x_old, x_new]), np.r_[y_old, y_new])
    notes = json.loads(diag.notes)
    assert notes["v"] == "member2-drift-v2"
    assert notes["model_seed"] == 1
    assert notes["new_fraction"] == pytest.approx(1 / 3, abs=1e-3)
    assert d.last_report["severity"] == "none"
    assert notes["update_hint"]["action"] == "adaptive_update"
    assert (notes["update_hint"]["max_candidates"], notes["update_hint"]["max_epochs"]) == (1, 1)
    assert len(diag.notes.encode("utf-8")) <= 3900
    # the rule fallback built from these notes is accepted by member 4's seed check
    assert decision_from_diagnosis(diag).params["seed"] == 1


def test_update_hint_sizes():
    ctx = SimpleNamespace(supported_actions=("no_update", "adaptive_update"),
                          training_policy={"max_candidates": 2, "max_epochs": 5})
    assert _update_hint("severe", "retrain_full", ctx)["max_candidates"] == 2
    assert _update_hint("mild", "finetune", ctx)["max_epochs"] == 5
    assert _update_hint("none", "finetune", ctx)["max_epochs"] == 1
    assert _update_hint("none", "no_update", ctx)["action"] == "no_update"
    assert _update_hint("severe", "retrain_full", SimpleNamespace(supported_actions=("finetune",))) is None
    assert _update_hint("severe", "retrain_full", SimpleNamespace()) is None


def test_compare_choose_policies():
    diag = SimpleNamespace(recommendation="finetune")
    assert compare.choose("static", "C", None, {}) == ("no_update", {}, "static")
    assert compare.choose("always_adaptive", "C", None, {})[0] == "adaptive_update"
    assert compare.choose("always_finetune", "A", None, {})[1]["epochs"] == 20
    assert compare.choose("m2_adaptive", "C", diag, {"severity": "severe"})[0] == "adaptive_update"
    light = compare.choose("m2_adaptive", "C", diag, {"severity": "none"})
    assert light[0] == "adaptive_update" and light[1]["max_candidates"] == 1
    quiet = compare.choose("m2_adaptive", "C", SimpleNamespace(recommendation="no_update"), {"severity": "none"})
    assert quiet[0] == "no_update"


@pytest.mark.skipif(not PACKAGE_C.is_dir(), reason="reference package is not present")
def test_compare_runs_the_real_trainer_and_gate(tmp_path):
    """Two tiny rounds through member 2 -> member 4 -> member 5, official C checkpoint."""
    rows = [json.loads(line) for line in (PACKAGE_C / "public/train.jsonl").read_text().splitlines()[:1100]]
    rounds = [("r1", rows[200:500], rows[500:600], rows[600:700]),
              ("r2", rows[700:900], rows[900:1000], rows[1000:1100])]
    stream = (PACKAGE_C / "checkpoint.npz", rows[:200], rounds)
    for policy in ("static", "always_adaptive", "m2_rules"):
        out = compare.run(policy, "C", stream, 0, tmp_path, th=0.10)
        assert len(out) == 2
        assert all(row["error"] is None for row in out), out       # the seed bug made m2_rules fail here
        assert all(np.isfinite(row["hidden"]) for row in out)
        if policy == "static":
            assert not any(row["promoted"] for row in out)
        else:
            assert all(row["action"] != "no_update" or row["severity"] == "none" for row in out)
