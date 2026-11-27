"""Create candidate industrial models from the verified parent checkpoint."""

from __future__ import annotations

from copy import deepcopy
import json
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from member4.policy import candidate_plans, policy_hints
from member4.replay import load_buffer, update_buffer
from zhixun_harness.contracts import CandidateModel
from zhixun_harness.errors import BudgetExceeded, TrainingError
from zhixun_harness.hashing import sha256_bytes
from zhixun_harness.official import import_baselines


def _validation_metrics(model, bundle) -> dict[str, float]:
    predictions = model.predict(bundle.features)
    targets = np.asarray(bundle.targets)
    if bundle.task_type == "classification":
        probabilities = np.asarray(predictions)
        labels = probabilities.argmax(axis=1) if probabilities.ndim == 2 else probabilities.reshape(-1)
        targets = targets.astype(np.int64)
        scores = []
        for label in range(len(bundle.classes)):
            true_positive = np.sum((targets == label) & (labels == label))
            predicted = np.sum(labels == label)
            actual = np.sum(targets == label)
            denominator = predicted + actual
            scores.append(0.0 if denominator == 0 else 2.0 * true_positive / denominator)
        return {
            "macro_f1": float(np.mean(scores)),
            "accuracy": float(np.mean(labels == targets)),
        }
    values = np.asarray(predictions, dtype=float).reshape(-1)
    targets = targets.astype(float).reshape(-1)
    if values.shape != targets.shape:
        raise TrainingError("model prediction count does not match validation rows")
    error = values - targets
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
    }


def _better(value: float, current: float | None, direction: str) -> bool:
    if current is None:
        return True
    return value > current if direction == "maximize" else value < current


def _prune_hidden(model, parent, keep: int, ranking: str):
    hidden = int(parent.meta["hidden"])
    if keep >= hidden:
        return model, None
    if ranking == "input_norm":
        score = np.linalg.norm(parent.params["w1"], axis=0)
    elif ranking == "output_abs":
        score = np.linalg.norm(parent.params["w2"], axis=1)
    else:
        score = np.linalg.norm(parent.params["w1"], axis=0) * np.linalg.norm(
            parent.params["w2"], axis=1
        )
    keep = max(1, min(int(keep), hidden))
    selected = np.sort(np.argsort(score)[-keep:])

    for name, source, target in (
        ("params", parent.params, model.params),
        ("first", parent.first, model.first),
        ("second", parent.second, model.second),
    ):
        if name == "params":
            target["w1"][:] = source["w1"][:, selected]
            target["b1"][:] = source["b1"][selected]
            target["w2"][:] = source["w2"][selected]
        else:
            target["w1"][:] = source["w1"][:, selected]
            target["b1"][:] = source["b1"][selected]
            target["w2"][:] = source["w2"][selected]
    model.params["b2"][:] = parent.params["b2"]
    model.first["b2"][:] = parent.first["b2"]
    model.second["b2"][:] = parent.second["b2"]
    model.mean = parent.mean.copy()
    model.scale = parent.scale.copy()
    model.meta = dict(parent.meta)
    model.meta.update(
        hidden=keep,
        parameter_count=sum(value.size for value in model.params.values()),
        migration={
            "kind": "hidden_unit_prune",
            "parent_hidden": hidden,
            "keep": keep,
            "ranking": ranking,
            "selected": selected.tolist(),
        },
    )
    model.validate()
    return model, model.meta["migration"]


class CandidateTrainer:
    """Pipeline component registered as ``member4.trainer:CandidateTrainer``."""

    supported_actions = (
        "no_update",
        "adaptive_update",
        "finetune",
        "retrain_full",
        "retrain_recent",
    )

    def __init__(self):
        self.context = None

    def bind_round(self, context):
        self.context = context

    def policy_hints(self, dataset_key):
        replay = load_buffer(self.context)
        try:
            stats = self._load_strategy_stats().get(str(dataset_key), {})
        except Exception:
            stats = {}
        return policy_hints(dataset_key, replay_available=replay is not None, strategy_stats=stats)

    def estimate_training_cost(self, action, params):
        """Return a conservative CPU estimate before training starts."""
        if action == "no_update":
            return 0.0
        if action not in self.supported_actions:
            raise TrainingError(f"unsupported action: {action}")

        rows = 1000
        if self.context is not None and self.context.new_rows is not None:
            rows = max(1, len(self.context.new_rows.new_mask))
        if action == "adaptive_update":
            plans = candidate_plans(
                getattr(self.context, "dataset_key", ""),
                max_candidates=int(params["max_candidates"]),
                max_epochs=int(params["max_epochs"]),
            )
            epochs = sum(plan["max_epochs"] for plan in plans)
        else:
            epochs = int(params.get("epochs", 1))

        # This estimate is deliberately conservative. Replace the constant after
        # timing representative A/B/C runs under the contest resource limit.
        return float(epochs * max(rows, 1000) / 1000 * 0.02)

    def train_candidate(self, bundle, decision, active, budget):
        """Train from the active checkpoint without mutating or promoting it."""
        if decision.action == "no_update":
            return None
        if decision.action not in self.supported_actions:
            raise TrainingError(f"unsupported action: {decision.action}")
        if self.context is None or self.context.checkpoint_path is None:
            raise TrainingError("verified parent checkpoint is required")
        if bundle.targets is None:
            raise TrainingError("labeled training data is required")

        package = import_baselines()
        model = package.model.Model.load(self.context.checkpoint_path)
        self._validate_parent(model, bundle, active)

        requested_seed = decision.params.get("seed", model.meta["seed"])
        if requested_seed != model.meta["seed"]:
            raise TrainingError("resuming requires the parent checkpoint seed")

        if decision.action == "adaptive_update":
            return self._adaptive_candidate(bundle, decision, active, budget)

        budget.begin_training_trial()
        train_x, train_y = self._training_data(
            bundle,
            window_ratio=decision.params.get("window_ratio")
            if decision.action == "retrain_recent"
            else None,
        )
        if "learning_rate" in decision.params:
            model.meta["learning_rate"] = float(
                decision.params["learning_rate"]
            )
        if "batch_size" in decision.params:
            model.meta["batch_size"] = int(decision.params["batch_size"])
        model.validate()

        estimated_cpu = self.estimate_training_cost(
            decision.action,
            decision.params,
        )
        budget.check_cpu(estimated_cpu)

        started = time.process_time()
        try:
            losses = model.fit(
                train_x,
                train_y,
                int(decision.params["epochs"]),
            )
        except Exception as exc:
            raise TrainingError(
                f"industrial model training failed: {type(exc).__name__}: {exc}"
            ) from exc
        budget.consume_cpu(time.process_time() - started)

        candidate = self._candidate_from_model(
            model,
            bundle,
            decision,
            active,
            training_metrics={"loss": float(losses[-1])},
            config={
                "action": decision.action,
                "epochs": int(decision.params["epochs"]),
                "window_ratio": decision.params.get("window_ratio"),
                "learning_rate": float(model.meta["learning_rate"]),
                "batch_size": int(model.meta["batch_size"]),
                "seed": int(model.meta["seed"]),
            },
        )
        try:
            update_buffer(self.context, bundle)
        except Exception:
            pass
        self._save_audit(
            {
                "action": decision.action,
                "selected": candidate.config,
                "trials": [candidate.config],
            }
        )
        return candidate

    def _validate_parent(self, model, bundle, active):
        if model.meta["task"] != bundle.task_type:
            raise TrainingError("checkpoint task does not match the current bundle")
        if len(model.meta["paths"]) != bundle.feature_count:
            raise TrainingError("checkpoint feature schema is incompatible")
        if bundle.task_type == "classification":
            if list(bundle.classes) != list(model.meta["classes"]):
                raise TrainingError("checkpoint class order is incompatible")

        if active.task_id != bundle.task_id:
            raise TrainingError("active model belongs to another task")
        if active.checkpoint_sha256 != self.context.active.checkpoint_sha256:
            raise TrainingError("active checkpoint identity mismatch")

    def _training_data(self, bundle, *, window_ratio=None, replay=None, replay_fraction=0.0):
        train_x, train_y = bundle.features, bundle.targets
        if window_ratio is not None:
            ratio = float(window_ratio)
            if not 0 < ratio <= 1:
                raise TrainingError("window_ratio must be in (0, 1]")
            start = int(len(train_x) * (1.0 - ratio))
            train_x = train_x[start:]
            train_y = train_y[start:]
        if replay is not None and replay_fraction > 0:
            current_ids = {str(identity) for identity in bundle.ids}
            replay_indices = [
                index for index, identity in enumerate(replay["ids"])
                if str(identity) not in current_ids
            ]
            count = min(
                len(replay_indices),
                max(1, int(len(train_x) * float(replay_fraction))),
            )
            if count:
                selected = replay_indices[:count]
                train_x = np.concatenate((train_x, replay["features"][selected]), axis=0)
                train_y = np.concatenate((train_y, replay["targets"][selected]), axis=0)
        if not len(train_x):
            raise TrainingError("training window is empty")
        return train_x, train_y

    def _model_for_plan(self, parent, bundle, plan):
        transform = plan.get("transform") or {}
        if transform.get("kind") != "prune_hidden":
            return deepcopy(parent), None
        keep = int(transform.get("keep", parent.meta["hidden"]))
        template = import_baselines().model.Model(
            parent.meta["task"],
            parent.meta["paths"],
            parent.meta["classes"],
            bundle.features,
            bundle.targets,
            hidden=max(1, min(keep, parent.meta["hidden"])),
            seed=parent.meta["seed"],
            learning_rate=parent.meta["learning_rate"],
            batch_size=parent.meta["batch_size"],
        )
        return _prune_hidden(template, parent, keep, str(transform.get("ranking", "combined")))

    def _adaptive_candidate(self, bundle, decision, active, budget):
        validation = getattr(self.context, "eval_bundle", None)
        if validation is None or validation.targets is None:
            raise TrainingError("adaptive_update requires a labeled validation bundle")
        if validation.task_id != bundle.task_id or validation.task_type != bundle.task_type:
            raise TrainingError("validation bundle does not match the training task")
        gate = getattr(self.context, "gate", {}) or {}
        metric_name = str(gate.get("metric_name") or (
            "macro_f1" if bundle.task_type == "classification" else "rmse"
        ))
        direction = str(gate.get("direction") or (
            "maximize" if bundle.task_type == "classification" else "minimize"
        ))
        if direction not in ("maximize", "minimize"):
            raise TrainingError("invalid validation metric direction")

        new_fraction = 1.0
        new_rows = getattr(self.context, "new_rows", None)
        if new_rows is not None:
            mask = np.asarray(new_rows.new_mask, dtype=bool)
            if len(mask):
                new_fraction = float(np.mean(mask))
        replay = load_buffer(
            self.context,
            feature_count=bundle.feature_count,
            task_type=bundle.task_type,
        )
        plans = candidate_plans(
            getattr(self.context, "dataset_key", bundle.task_id),
            max_candidates=int(decision.params["max_candidates"]),
            max_epochs=int(decision.params["max_epochs"]),
            new_fraction=new_fraction,
            replay_available=replay is not None,
            strategy_stats=self._load_strategy_stats().get(str(bundle.task_id), {}),
        )
        trial_limit = budget.limits["max_training_trials_per_stage"]
        if trial_limit is not None and len(plans) > int(trial_limit):
            raise TrainingError(
                "adaptive candidate plan count exceeds training trial budget"
            )
        estimated_cpu = self.estimate_training_cost("adaptive_update", decision.params)
        budget.check_cpu(estimated_cpu)

        parent_metrics = _validation_metrics(import_baselines().model.Model.load(self.context.checkpoint_path), validation)
        parent_score = float(parent_metrics[metric_name])
        trials = []
        selected = None
        selected_plan = None
        selected_metric = None
        parent_path = Path(self.context.checkpoint_path)
        for plan in plans:
            budget.begin_training_trial()
            started = time.process_time()
            trial = {
                "name": plan["name"],
                "action": plan["action"],
                "window_ratio": plan.get("window_ratio"),
                "requested_epochs": plan["max_epochs"],
                "epochs": [],
            }
            if plan.get("transform"):
                trial["transform"] = deepcopy(plan["transform"])
            if plan.get("data_mode"):
                trial["data_mode"] = plan["data_mode"]
            epoch_best = None
            epoch_best_metric = None
            epoch_best_loss = None
            try:
                parent_model = import_baselines().model.Model.load(parent_path)
                model, migration = self._model_for_plan(parent_model, bundle, plan)
                if migration:
                    trial["migration"] = migration
                train_x, train_y = self._training_data(
                    bundle,
                    window_ratio=plan.get("window_ratio"),
                    replay=replay if plan.get("data_mode") == "replay" else None,
                    replay_fraction=float(plan.get("replay_fraction", 0.0)),
                )
                trial["training_rows"] = int(len(train_x))
                for epoch in range(1, plan["max_epochs"] + 1):
                    losses = model.fit(train_x, train_y, 1)
                    metrics = _validation_metrics(model, validation)
                    if metric_name not in metrics:
                        raise TrainingError(f"validation metric is missing: {metric_name}")
                    score = float(metrics[metric_name])
                    epoch_record = {
                        "epoch": epoch,
                        "loss": float(losses[-1]),
                        "metrics": dict(metrics),
                    }
                    trial["epochs"].append(epoch_record)
                    if _better(score, epoch_best_metric, direction):
                        epoch_best = deepcopy(model)
                        epoch_best_metric = score
                        epoch_best_loss = float(losses[-1])
                        trial["best_epoch"] = epoch
                        trial["best_metrics"] = dict(metrics)
                        trial["best_loss"] = epoch_best_loss
            except BudgetExceeded:
                raise
            except Exception as exc:
                trial["error"] = f"{type(exc).__name__}: {exc}"[:512]
            finally:
                budget.consume_cpu(time.process_time() - started)
            trials.append(trial)

            if epoch_best is not None and _better(epoch_best_metric, selected_metric, direction):
                selected = epoch_best
                selected_plan = plan
                selected_metric = epoch_best_metric
                selected_loss = epoch_best_loss
                selected_metrics = dict(trial["best_metrics"])

        if selected is None:
            detail = trials[-1].get("error", "all candidate plans failed") if trials else "no plans"
            raise TrainingError(f"adaptive search produced no candidate: {detail}")

        stats = self._update_strategy_stats(
            bundle.task_id,
            metric_name,
            parent_score,
            direction,
            trials,
            selected_plan["name"],
        )
        try:
            replay_record = update_buffer(self.context, bundle)
            replay_rows = 0 if replay_record is None else len(replay_record["features"])
        except Exception as exc:
            replay_rows = 0
            replay_record = None
            replay_error = f"{type(exc).__name__}: {exc}"[:512]
        else:
            replay_error = None

        candidate = self._candidate_from_model(
            selected,
            bundle,
            decision,
            active,
            training_metrics={**selected_metrics, "loss": float(selected_loss)},
            config={
                "action": "adaptive_update",
                "selected_plan": dict(selected_plan),
                "max_candidates": int(decision.params["max_candidates"]),
                "max_epochs": int(decision.params["max_epochs"]),
                "learning_rate": float(selected.meta["learning_rate"]),
                "batch_size": int(selected.meta["batch_size"]),
                "seed": int(selected.meta["seed"]),
                "new_rows_fraction": round(new_fraction, 6),
                "replay_rows_used": 0 if replay is None else len(replay["features"]),
                "replay_rows_saved": replay_rows,
                "replay_error": replay_error,
                "strategy_stats": stats,
                "trials": trials,
            },
        )
        self._save_audit({
            "action": "adaptive_update",
            "selected": candidate.config,
            "trials": trials,
        })
        return candidate

    def _candidate_from_model(
        self, model, bundle, decision, active, *, training_metrics, config
    ):
        with tempfile.TemporaryDirectory(prefix="zhixun-member4-") as directory:
            checkpoint = Path(directory) / "checkpoint.npz"
            model.save(checkpoint)
            payload = checkpoint.read_bytes()

        return CandidateModel(
            candidate_id=f"cand-{uuid.uuid4()}",
            task_id=bundle.task_id,
            stage_id=bundle.stage_id,
            attempt_id=decision.attempt_id,
            checkpoint_uri="candidate/checkpoint.npz",
            checkpoint_sha256=sha256_bytes(payload),
            parent_checkpoint_sha256=active.checkpoint_sha256,
            training_metrics=training_metrics,
            config=config,
            seed=int(model.meta["seed"]),
            checkpoint_bytes=payload,
        )

    def _save_audit(self, record: dict):
        member_dir = getattr(self.context, "member_dir", None)
        if not callable(member_dir):
            return
        folder = member_dir("training")
        path = folder / "latest.json"
        path.write_text(
            json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        with (folder / "audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _load_strategy_stats(self) -> dict:
        member_dir = getattr(self.context, "member_dir", None)
        if not callable(member_dir):
            return {}
        path = member_dir("training") / "strategy_stats.json"
        if not path.is_file() or path.is_symlink():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _update_strategy_stats(
        self,
        dataset_key: str,
        metric_name: str,
        parent_score: float,
        direction: str,
        trials: list[dict],
        selected_name: str,
    ) -> dict:
        stats = self._load_strategy_stats()
        dataset = stats.setdefault(str(dataset_key), {})
        scale = max(abs(parent_score), 1e-12)
        for trial in trials:
            if "best_metrics" not in trial:
                continue
            score = float(trial["best_metrics"][metric_name])
            improvement = score - parent_score if direction == "maximize" else parent_score - score
            normalized = improvement / scale
            entry = dataset.setdefault(trial["name"], {
                "trials": 0,
                "wins": 0,
                "mean_improvement": 0.0,
                "last_improvement": 0.0,
            })
            count = int(entry.get("trials", 0)) + 1
            mean = float(entry.get("mean_improvement", 0.0))
            entry["trials"] = count
            entry["mean_improvement"] = (mean * (count - 1) + normalized) / count
            entry["last_improvement"] = normalized
            if trial["name"] == selected_name:
                entry["wins"] = int(entry.get("wins", 0)) + 1
        member_dir = getattr(self.context, "member_dir", None)
        if callable(member_dir):
            folder = member_dir("training")
            path = folder / "strategy_stats.json"
            temporary = folder / "strategy_stats.json.tmp"
            temporary.write_text(
                json.dumps(stats, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2),
                encoding="utf-8",
            )
            temporary.replace(path)
        return dataset
