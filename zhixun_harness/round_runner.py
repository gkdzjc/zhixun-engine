"""Drive one official ``contest.harness.workspace.v2`` round.

``contest_submission.train`` is a thin wrapper around :func:`run_round`.  The
platform owns rounds, data projection, parent checkpoints, scoring and
metering; this module only adapts them to the internal StageBundle contract.
"""

from __future__ import annotations

from dataclasses import replace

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
from .round_state import (
    DEFAULT_WALL_RESERVE_SECONDS,
    RoundState,
    RoundContext,
    track_rows,
)
from .contracts import ActiveModel, now_utc
from .errors import BudgetExceeded, ConfigError, StageDataError, DecisionError
from .fakes import RoundModelGateway
from .hashing import file_sha256
from .official import import_baselines
from .sources import WorkspaceV2Source
from member5.record import write_round_record

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
MAX_UPLOAD_FILES = 64
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
WALL_RATIONALE = " [wall-clock reserve reached: keep parent]"


def _work_dir() -> Path:
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    work.mkdir(parents=True, exist_ok=True)
    return work


def check_upload_limits(directory, kind: str, limits: dict | None) -> None:
    """Fail before the SDK starts an upload that the host would reject.

    The SDK enforces the same limits, but a pre-flight check gives a clear
    error and avoids a partially streamed candidate/state upload.
    """

    root = Path(directory)
    files = []
    for item in root.rglob("*"):
        if item.is_symlink():
            raise StageDataError(f"{kind} upload contains a symlink: {item.name}")
        if item.is_file():
            files.append(item)
    if len(files) > MAX_UPLOAD_FILES:
        raise StageDataError(
            f"{kind} upload has {len(files)} files; limit is {MAX_UPLOAD_FILES}"
        )
    values = limits or {}
    byte_key = "artifact_bytes" if kind == "candidate" else "state_bytes"
    per_round_key = f"{kind}_upload_bytes_per_round"
    limit = min(
        int(values.get(byte_key) or MAX_UPLOAD_BYTES),
        int(values.get(per_round_key) or MAX_UPLOAD_BYTES),
    )
    total = sum(item.stat().st_size for item in files)
    if total > limit:
        raise StageDataError(f"{kind} upload is {total} bytes; limit is {limit}")


def _keep_for_wall(decision):
    return replace(
        decision,
        action="no_update",
        params={},
        rationale=(decision.rationale[:4000] + WALL_RATIONALE),
    )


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
    check_upload_limits(state, "state", getattr(rnd, "limits", {}) or {})
    rnd.save_state(state)


def _select_rollback_target(rnd, active, decision) -> tuple[str, dict]:
    targets = list(getattr(rnd, "artifacts", []) or [])
    requested_id = decision.params.get("target_artifact_id")
    requested_sha = decision.params.get("target_checkpoint_sha256")
    matches = []
    for receipt in targets:
        if not isinstance(receipt, dict):
            continue
        artifact_id = receipt.get("artifact_id")
        if artifact_id == active.stage_id:
            continue
        descriptor = receipt.get("artifact")
        manifest = receipt.get("files")
        if not isinstance(artifact_id, str) or not isinstance(descriptor, dict) or not isinstance(manifest, list):
            continue
        checkpoint_paths = descriptor.get("checkpoint_paths")
        if not isinstance(checkpoint_paths, list) or not checkpoint_paths:
            continue
        id_match = requested_id is None or artifact_id == requested_id
        checkpoint_set = set(checkpoint_paths)
        sha_match = requested_sha is None or any(
            isinstance(item, dict)
            and item.get("path") in checkpoint_set
            and item.get("sha256") == requested_sha
            for item in manifest
        )
        if id_match and sha_match:
            matches.append((artifact_id, receipt))
    if len(matches) != 1:
        raise DecisionError(
            "rollback target must identify exactly one historical artifact from this round"
        )
    return matches[0]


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
        budget.training_trials = used.get("training_trials", 0)
        deltas = track_rows(state, {"train": bundle, "validation": eval_bundle})
        reference = state.read("reference.json", {})
        if reference.get("checkpoint_sha256") != active.checkpoint_sha256:
            reference = {}
        gate = dict(config.gate)
        gate.update(metric_name=source.metric_name, direction=source.metric_direction)
        context = RoundContext(str(rnd.dataset_key), int(rnd.round_index), state, active,
                               parent_dir=checkpoint_path.parent, eval_bundle=eval_bundle,
                               history=history_records, artifacts=list(rnd.artifacts),
                               checkpoint_path=checkpoint_path,
                               reference=reference, new_rows=deltas["train"],
                               new_validation_rows=deltas.get("validation"), gateway=gateway, gate=gate,
                               wall_seconds=getattr(rnd, "wall_seconds", None),
                               limits=dict(getattr(rnd, "limits", {}) or {}))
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
    if (
        context is not None
        and decision.action not in ("no_update", "rollback")
        and context.wall_expired()
    ):
        decision = _keep_for_wall(decision)

    candidate = None
    evaluation = None
    rollback = None
    selected_artifact_id = str(rnd.parent.artifact_id)
    final_action = decision.action

    if decision.action == "rollback":
        target_id, receipt = _select_rollback_target(rnd, active, decision)
        descriptor = receipt["artifact"]
        checkpoint_relative = descriptor["checkpoint_paths"][0]
        restore_dir = _work_dir() / f"rollback-{uuid.uuid4().hex[:12]}"
        restored_root = rnd.restore_artifact(target_id, restore_dir)
        restored_path = Path(restored_root) / checkpoint_relative
        restored_sha256 = file_sha256(restored_path)
        restored_model = import_baselines().model.Model.load(restored_path)
        if restored_model.meta.get("task") != bundle.task_type:
            raise DecisionError("rollback artifact task does not match this round")
        if len(restored_model.meta.get("paths") or []) != bundle.feature_count:
            raise DecisionError("rollback artifact feature schema does not match this round")
        if bundle.task_type == "classification" and list(bundle.classes) != list(
            restored_model.meta.get("classes") or []
        ):
            raise DecisionError("rollback artifact classes do not match this round")
        requested_sha = decision.params.get("target_checkpoint_sha256")
        if requested_sha is not None and restored_sha256 != requested_sha:
            raise DecisionError("restored checkpoint digest does not match rollback target")
        rollback = {
            "artifact_id": target_id,
            "checkpoint_path": checkpoint_relative,
            "checkpoint_sha256": restored_sha256,
            "previous_checkpoint_sha256": active.checkpoint_sha256,
            "restore_dir": Path(restored_root).name,
            "predict_argv": list(descriptor.get("predict_argv") or []),
        }
        selected_artifact_id = target_id
        final_action = "rollback"
    elif decision.action != "no_update":
        try:
            budget.begin_candidate()
            candidate = pipeline.train_candidate(bundle, decision, active, budget)
            if candidate is None:
                raise StageDataError("pipeline returned no candidate")
            evaluation = pipeline.evaluate_and_commit(
                bundle, candidate, active, context.gate if context else config.gate, eval_bundle=eval_bundle
            )
        except BudgetExceeded as exc:
            if exc.detail.get("name") != "wall_seconds":
                raise
            # The model call already happened.  Keep the parent and finish the
            # round instead of being killed mid-training with no ack.
            decision = _keep_for_wall(decision)
            candidate = None
            evaluation = None
            final_action = "no_update"
        else:
            if evaluation.gate == "promote":
                candidate_dir = _work_dir() / f"candidate-{uuid.uuid4().hex[:12]}"
                candidate_dir.mkdir(parents=True, exist_ok=False)
                payload = candidate.checkpoint_bytes
                if payload is None:
                    raise StageDataError("candidate has no checkpoint bytes")
                (candidate_dir / "checkpoint.npz").write_bytes(payload)
                check_upload_limits(
                    candidate_dir,
                    "candidate",
                    getattr(rnd, "limits", {}) or {},
                )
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
        elif rollback is not None:
            ref = {
                "checkpoint_sha256": rollback["checkpoint_sha256"],
                "rollback_artifact_id": rollback["artifact_id"],
                "rolled_back_from": rollback["previous_checkpoint_sha256"],
            }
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
        "rollback": rollback,
    }, state_root=state_root)

    reason = decision.rationale
    record_id = f"round-record-{uuid.uuid4().hex}"
    record_args = dict(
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
        rollback=rollback,
    )
    # Persist evidence before the blocking finish/ack exchange.  If the process
    # is killed or the host rejects the round, the local record still exists.
    write_round_record(
        **record_args,
        record_id=record_id,
        platform_ack={"received": False, "accepted": False, "source": "pending"},
        finalize=False,
    )
    try:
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
    except BaseException as exc:
        write_round_record(
            **record_args,
            record_id=record_id,
            platform_ack={
                "received": False,
                "accepted": False,
                "source": "rnd.finish",
                "error": f"{type(exc).__name__}: {exc}"[:512],
            },
            finalize=True,
        )
        raise
    record = write_round_record(
        **record_args,
        record_id=record_id,
        platform_ack={
            "received": True,
            "accepted": ack.get("accepted") is True,
            "ack_id": ack.get("ack_id"),
            "source": "rnd.finish",
        },
        finalize=True,
    )
    return {
        "final_action": final_action,
        "selected_artifact_id": selected_artifact_id,
        "diagnosis": diagnosis,
        "decision": decision,
        "candidate": candidate,
        "evaluation": evaluation,
        "rollback": rollback,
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
