"""Paired offline C probe experiment; engine-disjoint validation/test partitions.

The official checkpoint and training projection are shared by both arms. Split
the public validation engines into gate and held-out test groups, stratified by
source subset. Only the gate partition reaches diagnosis and model selection.
Decisions follow the diagnosis's bounded update_hint, without a remote LLM.
This measures local generalization, not the platform's hidden score.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from member2.compare import bundles
from member2.drift import DriftDiagnoser
from member2.rules import decision_from_diagnosis
from member4.trainer import CandidateTrainer
from member4.policy import POLICIES
from member5.evaluator import EvaluationGate, evaluate_checkpoint
from zhixun_harness.config import load_config
from zhixun_harness.contracts import ActiveModel, now_utc
from zhixun_harness.budget import BudgetState
from zhixun_harness.hashing import file_sha256
from zhixun_harness.round_runner import _round_summary
from zhixun_harness.round_state import RoundContext, RoundState, track_rows


def engine(row):
    meta = row["meta"]
    return meta["source_subset"], meta["unit"]


def split_engines(rows, seed):
    rng = np.random.default_rng(seed)
    validation_ids, test_ids = set(), set()
    for subset in sorted({engine(row)[0] for row in rows}):
        units = sorted({engine(row) for row in rows if engine(row)[0] == subset})
        if len(units) < 2:
            raise ValueError("each subset needs at least two validation engines")
        order = rng.permutation(len(units))
        cut = max(1, len(units) // 2)
        validation_ids.update(units[i] for i in order[:cut])
        test_ids.update(units[i] for i in order[cut:])
    assert not validation_ids & test_ids
    return ([r for r in rows if engine(r) in validation_ids],
            [r for r in rows if engine(r) in test_ids],
            sorted(validation_ids), sorted(test_ids))


def run_arm(name, train, validation, checkpoint, output, rounds, enabled):
    output.mkdir(parents=True, exist_ok=False)
    active_path = output / "checkpoint.npz"
    active_path.write_bytes(checkpoint.read_bytes())
    state = RoundState(output / "state")
    config = load_config(ROOT / "configs/harness.full.json")
    gate = {**deepcopy(config.gate), "metric_name": "rmse", "direction": "minimize"}
    budget = BudgetState.from_config(config.budget)
    trainer, diagnoser, evaluator = CandidateTrainer(), DriftDiagnoser(), EvaluationGate()
    reference, log, details = {}, [], []
    began = time.perf_counter()
    cpu_began = time.process_time()
    for index in range(1, rounds + 1):
        bundle = replace(train, stage_id=f"round-{index:04d}")
        val = replace(validation, stage_id=f"round-{index:04d}-validation")
        sha = file_sha256(active_path)
        active = ActiveModel(task_id="C", checkpoint_uri=active_path.name, checkpoint_sha256=sha,
                             stage_id=f"{name}-parent-{index}", activated_at=now_utc(), reason="initial")
        deltas = track_rows(state, {"train": bundle, "validation": val})
        context = RoundContext("C", index, state, active, parent_dir=output,
                               checkpoint_path=active_path, eval_bundle=val,
                               new_rows=deltas["train"], new_validation_rows=deltas["validation"],
                               reference=reference, round_log=list(log), gate=gate)
        trainer.bind_round(context)
        context.supported_actions = trainer.supported_actions
        context.training_policy = trainer.policy_hints("C")
        if not enabled:
            context.training_policy["probe_interval"] = 0
        context.estimate_training_cost = trainer.estimate_training_cost
        diagnoser.bind_round(context)
        evaluator.bind_round(context)
        budget.begin_stage()
        current = evaluate_checkpoint(active_path, val)
        diagnosis = diagnoser.diagnose(bundle, current, budget)
        notes = json.loads(diagnosis.notes)
        decision = decision_from_diagnosis(diagnosis)
        hint = notes.get("update_hint") or {}
        if hint.get("action") == "adaptive_update":
            decision = replace(decision, action="adaptive_update", params={
                "max_candidates": hint["max_candidates"], "max_epochs": hint["max_epochs"],
                "seed": notes.get("model_seed", 42)})
        candidate, evaluation = None, None
        final = "no_update"
        if decision.action != "no_update":
            if decision.action == "rollback":
                raise RuntimeError("no historical artifacts are supplied in this experiment")
            budget.begin_candidate()
            candidate = trainer.train_candidate(bundle, decision, active, budget)
            evaluation = evaluator.evaluate_and_commit(bundle, candidate, active, gate, eval_bundle=val)
            final = {"promote": "promote", "keep": "keep", "rollback": "reject"}[evaluation.gate]
        rnd = SimpleNamespace(round_index=index, dataset_key="C", parent=SimpleNamespace(artifact_id=active.stage_id))
        summary = _round_summary(rnd, diagnosis, decision, final, current, evaluation, None, candidate, budget)
        if final == "promote":
            active_path.write_bytes(candidate.checkpoint_bytes)
            reference = {"at_activation": dict(evaluation.candidate_metrics)}
        log.append(summary)
        details.append({**summary, "probe_status": notes.get("probe_status"),
                        "params": decision.params, "gate_reasons": list(evaluation.reasons) if evaluation else []})
        print(f"{name} round={index} action={decision.action} final={final} probe={summary['probe_executed']}", flush=True)
    return {"checkpoint": str(active_path), "gate_metrics": evaluate_checkpoint(active_path, validation),
            "trained": sum(r["action"] != "no_update" for r in log),
            "probes": sum(r["probe_executed"] for r in log),
            "promotions": sum(r["final_action"] == "promote" for r in log),
            "cpu_seconds": time.process_time() - cpu_began,
            "wall_seconds": time.perf_counter() - began, "rounds": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CONTEST_WORK"] = str(args.output / "work")
    package = ROOT / "cpu-c-guide-20261110-v1"
    read = lambda name: [json.loads(line) for line in (package / f"public/{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    training, pool = read("train"), read("validation")
    assert not {engine(r) for r in training} & {engine(r) for r in pool}
    report = {"kind": "local-scripted-paired-C-probe", "official": False,
              "rounds": args.rounds, "seeds": [],
              "initial_checkpoint_sha256": file_sha256(package / "checkpoint.npz"),
              "enabled_policy": deepcopy(POLICIES["C"]),
              "nasa_definition": "mean per-row exponential asymmetric penalty (platform total may differ)",
              "test_usage": "scored once per final checkpoint; never used for diagnosis, training or selection"}
    for seed in args.seeds:
        val_rows, test_rows, val_ids, test_ids = split_engines(pool, seed)
        train, val = bundles("C", training, val_rows, 1)
        test, _ = bundles("C", test_rows, test_rows[:2], 1)
        result = {"seed": seed, "training_rows": len(training), "validation_rows": len(val_rows),
                  "test_rows": len(test_rows), "validation_engines": val_ids, "test_engines": test_ids}
        for name, enabled in (("off", False), ("on", True)):
            arm = run_arm(f"seed{seed}-{name}", train, val, package / "checkpoint.npz",
                          args.output / f"s{seed}-{name}", args.rounds, enabled)
            arm["test_metrics"] = evaluate_checkpoint(arm["checkpoint"], test)
            result[name] = arm
        result["relative_test_change"] = {
            metric: (result["on"]["test_metrics"][metric] / value - 1)
            for metric, value in result["off"]["test_metrics"].items() if value != 0}
        report["seeds"].append(result)
        (args.output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"seed": seed, "off": result["off"]["test_metrics"],
                          "on": result["on"]["test_metrics"], "relative_change": result["relative_test_change"]}), flush=True)


if __name__ == "__main__":
    main()
