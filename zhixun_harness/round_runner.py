"""Drive one official ``contest.harness.workspace.v2`` round.

``contest_submission.train`` is a thin wrapper around :func:`run_round`.  The
platform owns rounds, data projection, parent checkpoints, scoring and
metering; this module only adapts them to the internal StageBundle contract.
"""

from __future__ import annotations

import json
import os
import uuid
import hashlib
import time
from pathlib import Path

from .budget import BudgetState
from .codec import bind_stage, normalize_stage
from .config import HarnessConfig, load_config
from .components import build_pipeline, build_evaluator, build_predictor
from .round_state import RoundState, RoundContext, track_rows
from .contracts import ActiveModel, now_utc
from .errors import ConfigError, StageDataError, DecisionError
from .fakes import RoundModelGateway
from .sources import WorkspaceV2Source
from member5.record import write_round_record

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


def _save_state(rnd, payload: dict, state_root=None):
    work = _work_dir()
    destination = work / f"state-{uuid.uuid4().hex[:12]}"
    state = Path(state_root) if state_root is not None else rnd.state_workspace(destination)
    (state / "round.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    rnd.save_state(state)


def run_round(rnd, pipeline=None, evaluator=None, config: HarnessConfig | None = None) -> dict:
    cpu_started = time.process_time()
    config = config or load_config(os.environ.get("CONTEST_CONFIG"))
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
    pipeline = pipeline or build_pipeline(config, gateway)
    evaluator = evaluator or build_evaluator(config)
    budget = BudgetState.from_config(config.budget)
    active = _active_from_round(rnd)
    history_records = list(rnd.history())
    context = None
    state_root = None
    if hasattr(pipeline, "bind_round"):
        # SDK verifies the parent digest. Never search /app or swallow a mismatch.
        paths = rnd.parent.descriptor["checkpoint_paths"]
        if len(paths) != 1:
            raise StageDataError("baseline adapter requires exactly one declared checkpoint")
        checkpoint_path = rnd.parent.path(paths[0])
        state_root = rnd.state_workspace(_work_dir() / f"state-{uuid.uuid4().hex[:12]}")
        dataset_slot = hashlib.sha256(str(rnd.dataset_key).encode()).hexdigest()[:20]
        state = RoundState(Path(state_root) / "datasets" / dataset_slot)
        used = state.read("budget.json", {})
        budget.record_usage(cpu_seconds=used.get("cpu_seconds", 0), tokens=used.get("tokens", 0),
                            label_quota=used.get("label_quota", 0))
        budget.stages = used.get("stages", 0)
        deltas = track_rows(state, {"train": bundle, "validation": eval_bundle})
        reference = state.read("reference.json", {})
        if reference.get("checkpoint_sha256") != active.checkpoint_sha256:
            reference = {}
        gate = dict(config.gate)
        gate.update(metric_name=source.metric_name, direction=source.metric_direction)
        context = RoundContext(str(rnd.dataset_key), int(rnd.round_index), state, active,
                               parent_dir=checkpoint_path.parent, eval_bundle=eval_bundle,
                               history=history_records, checkpoint_path=checkpoint_path,
                               reference=reference, new_rows=deltas["train"],
                               new_validation_rows=deltas.get("validation"), gateway=gateway, gate=gate)
        pipeline.bind_round(context)
        if hasattr(evaluator, "bind_round"):
            evaluator.bind_round(context)
    budget.begin_stage()
    current = ({} if context is not None and eval_bundle is None
               else evaluator.evaluate(active, eval_bundle or bundle))
    diagnosis = pipeline.diagnose(bundle, current, budget)
    if context is not None:
        budget.record_usage(cpu_seconds=time.process_time() - cpu_started)
        cpu_started = time.process_time()
    decision = pipeline.decide(diagnosis, history_records, budget)
    if context is not None and decision.action == "rollback":
        raise DecisionError("rollback restoration is not implemented; cannot claim rollback")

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
            bundle, candidate, active, context.gate if context else config.gate, eval_bundle=eval_bundle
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
            final_action = "rollback" if evaluation.gate == "rollback" else "keep"

    if context is not None:
        budget.record_usage(cpu_seconds=time.process_time() - cpu_started)
        context.state.write("budget.json", budget.to_dict()["used"])
        # Persist the diagnosis and decision, not just their ids, for member 5 to export.
        context.state.write("latest-round.json", {"diagnosis": diagnosis.to_dict(), "decision": decision.to_dict()})
        ref = dict(context.reference)
        if final_action == "promote":
            ref = {"checkpoint_sha256": candidate.checkpoint_sha256,
                   "at_activation": dict(evaluation.candidate_metrics)}
        else:
            ref.update(checkpoint_sha256=active.checkpoint_sha256, last_round=current)
        context.state.write("reference.json", ref)
    _save_state(rnd, {
        "round_index": int(rnd.round_index),
        "dataset_key": str(rnd.dataset_key),
        "final_action": final_action,
        "diagnosis_id": diagnosis.diagnosis_id,
        "decision_id": decision.decision_id,
        "candidate_id": candidate.candidate_id if candidate else None,
        "evaluation_id": evaluation.evaluation_id if evaluation else None,
        "selected_artifact_id": selected_artifact_id,
    }, state_root=state_root)

    reason = decision.rationale
    ack = rnd.finish(
        selected_artifact_id=selected_artifact_id,
        hypothesis=diagnosis.notes or "fake harness candidate",
        change_summary=decision.rationale,
        reason=reason,
        configuration=dict(decision.params),
        seed=int(decision.params.get("seed", 1)),
        history_ids=[item["id"] for item in history_records],
        model_call_ids=list(rnd.call_ids),
    )
    record = write_round_record(
        run_id=str(rnd.frame.get("run_id", "unknown-run")),
        dataset_key=str(rnd.dataset_key),
        round_index=int(rnd.round_index),
        bundle=bundle,
        eval_bundle=eval_bundle,
        active_before=active,
        diagnosis=diagnosis,
        decision=decision,
        candidate=candidate,
        evaluation=evaluation,
        final_action=final_action,
        selected_artifact_id=selected_artifact_id,
        budget=budget.to_dict(),
        history_ids=[item["id"] for item in history_records],
        model_call_ids=list(rnd.call_ids),
        platform_ack={
            "received": True,
            "accepted": ack.get("accepted") is True,
            "ack_id": ack.get("ack_id"),
            "source": "rnd.finish",
        },
    )
    return {
        "final_action": final_action,
        "selected_artifact_id": selected_artifact_id,
        "diagnosis": diagnosis,
        "decision": decision,
        "candidate": candidate,
        "evaluation": evaluation,
        "record": record,
    }


def train(rnd):
    return run_round(rnd)


def predict(sample, model_dir):
    config_path = os.environ.get("CONTEST_CONFIG", "").strip()
    if not config_path:
        raise ConfigError("CONTEST_CONFIG is required for prediction")
    config = load_config(config_path)
    if config.predictor == "fakes":
        raise ConfigError("official prediction must not use the fake predictor")
    return build_predictor(config).predict(sample, model_dir)
