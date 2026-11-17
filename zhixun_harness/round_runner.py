"""Drive one official ``contest.harness.workspace.v2`` round.

``contest_submission.train`` is a thin wrapper around :func:`run_round`.  The
platform owns rounds, data projection, parent checkpoints, scoring and
metering; this module only adapts them to the internal StageBundle contract.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from .budget import BudgetState
from .codec import bind_stage, normalize_stage
from .config import HarnessConfig
from .contracts import ActiveModel, now_utc
from .errors import StageDataError
from .fakes import FakeEvaluator, FakePipeline, FakePredictor, RoundModelGateway
from .sources import WorkspaceV2Source

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]


def _work_dir() -> Path:
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    work.mkdir(parents=True, exist_ok=True)
    return work


def _digest(value) -> str:
    text = str(value)
    return text if text.startswith("sha256:") else "sha256:" + text


def _active_from_round(rnd) -> ActiveModel:
    return ActiveModel(
        task_id=str(rnd.dataset_key),
        checkpoint_uri="previous/checkpoint.npz",
        checkpoint_sha256=_digest(rnd.parent.checkpoint_sha256),
        stage_id=str(rnd.parent.artifact_id),
        activated_at=now_utc(),
        reason="initial",
    )


def _save_state(rnd, payload: dict):
    work = _work_dir()
    destination = work / f"state-{uuid.uuid4().hex[:12]}"
    state = rnd.state_workspace(destination)
    (state / "round.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    rnd.save_state(state)


def run_round(rnd, pipeline=None, evaluator=None, config: HarnessConfig | None = None) -> dict:
    config = config or HarnessConfig()
    source = WorkspaceV2Source(rnd)
    descriptor = source.next()
    if descriptor is None:
        raise StageDataError("the round source produced no stage")

    profile = source.profile
    bundle = bind_stage(normalize_stage(source.read(), profile), descriptor.stage_id)
    eval_bundle = None
    if source.validation_rows:
        eval_bundle = bind_stage(
            normalize_stage(source.read_validation(), profile),
            descriptor.stage_id + "-validation",
        )

    gateway = RoundModelGateway(rnd)
    pipeline = pipeline or FakePipeline(gateway, config.gate)
    evaluator = evaluator or FakeEvaluator()
    budget = BudgetState.from_config(config.budget)
    budget.begin_stage()

    active = _active_from_round(rnd)
    history_records = list(rnd.history())
    current = evaluator.evaluate(active, eval_bundle or bundle)
    diagnosis = pipeline.diagnose(bundle, current, budget)
    decision = pipeline.decide(diagnosis, history_records, budget)

    candidate = None
    evaluation = None
    selected_artifact_id = str(rnd.parent.artifact_id)
    final_action = decision.action

    if decision.action not in ("no_update", "rollback"):
        budget.begin_candidate()
        candidate = pipeline.train_candidate(bundle, decision, active, budget)
        if candidate is None:
            raise StageDataError("pipeline returned no candidate")
        evaluation = pipeline.evaluate_and_commit(
            bundle, candidate, active, config.gate, eval_bundle=eval_bundle
        )
        if evaluation.gate == "promote":
            candidate_dir = _work_dir() / f"candidate-{uuid.uuid4().hex[:12]}"
            candidate_dir.mkdir(parents=True, exist_ok=False)
            payload = candidate.checkpoint_bytes
            if payload is None:
                raise StageDataError("candidate has no checkpoint bytes")
            (candidate_dir / "checkpoint.npz").write_bytes(payload)
            submitted = rnd.submit_candidate(
                candidate_dir,
                hypothesis=diagnosis.notes or "fake harness candidate",
                change_summary=decision.rationale,
                configuration=dict(decision.params),
                seed=int(decision.params.get("seed", 1)),
                checkpoint_paths=["checkpoint.npz"],
                code_paths=[],
                predict_argv=PREDICT_ARGV,
            )
            selected_artifact_id = submitted["artifact_id"]
            final_action = "promote"
        else:
            final_action = "keep"

    _save_state(rnd, {
        "round_index": int(rnd.round_index),
        "dataset_key": str(rnd.dataset_key),
        "final_action": final_action,
        "diagnosis_id": diagnosis.diagnosis_id,
        "decision_id": decision.decision_id,
        "candidate_id": candidate.candidate_id if candidate else None,
        "evaluation_id": evaluation.evaluation_id if evaluation else None,
        "selected_artifact_id": selected_artifact_id,
    })

    reason = decision.rationale
    rnd.finish(
        selected_artifact_id=selected_artifact_id,
        hypothesis=diagnosis.notes or "fake harness candidate",
        change_summary=decision.rationale,
        reason=reason,
        configuration=dict(decision.params),
        seed=int(decision.params.get("seed", 1)),
        history_ids=[item["id"] for item in history_records],
        model_call_ids=list(rnd.call_ids),
    )
    return {
        "final_action": final_action,
        "selected_artifact_id": selected_artifact_id,
        "diagnosis": diagnosis,
        "decision": decision,
        "candidate": candidate,
        "evaluation": evaluation,
    }


def train(rnd):
    return run_round(rnd)


def predict(sample, model_dir):
    return FakePredictor().predict(sample, model_dir)
