"""Task-level training priors and the bounded candidate portfolio."""

from __future__ import annotations

from copy import deepcopy


POLICIES = {
    "A": {
        "task_type": "classification",
        "metric_name": "macro_f1",
        "metric_direction": "maximize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 2,
        "max_epochs": 5,
        "guidance": (
            "比较全量1个epoch与最多5个epoch；优先低成本候选。"
            "性能没有下降时选择no_update。"
        ),
    },
    "B": {
        "task_type": "regression",
        "metric_name": "rmse",
        "metric_direction": "minimize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 2,
        "max_epochs": 3,
        "window_ratio": 0.3,
        "guidance": (
            "优先使用最近30%数据；比较1个epoch与最多3个epoch。"
            "无退化时选择no_update，历史同类训练失败时减少搜索。"
        ),
    },
    "C": {
        "task_type": "regression",
        "metric_name": "rmse",
        "metric_direction": "minimize",
        "allowed_actions": ("no_update", "adaptive_update"),
        "max_candidates": 2,
        "max_epochs": 2,
        "window_ratio": 0.2,
        "guidance": (
            "优先比较最近20%数据1-2个epoch与全量1个epoch；"
            "RMSE没有改善时选择no_update。"
        ),
    },
}


def policy_hints(dataset_key: str) -> dict:
    """Return serializable soft guidance for the Qwen decision prompt."""
    policy = POLICIES.get(str(dataset_key))
    if policy is None:
        return {
            "allowed_actions": ["no_update", "adaptive_update"],
            "max_candidates": 2,
            "max_epochs": 5,
            "guidance": "只在存在可测量退化或明确新工况时更新。",
        }
    return deepcopy(policy)


def candidate_plans(dataset_key: str, *, max_candidates: int, max_epochs: int) -> list[dict]:
    """Build a small, task-specific portfolio; every plan starts from the parent."""
    if type(max_candidates) is not int or not 1 <= max_candidates <= 3:
        raise ValueError("max_candidates must be in 1..3")
    if type(max_epochs) is not int or not 1 <= max_epochs <= 20:
        raise ValueError("max_epochs must be in 1..20")

    key = str(dataset_key)
    if key == "A":
        plans = [
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
            {"name": "full-selected", "action": "retrain_full", "max_epochs": min(5, max_epochs)},
        ]
    elif key == "B":
        plans = [
            {
                "name": "recent-short",
                "action": "retrain_recent",
                "window_ratio": 0.3,
                "max_epochs": min(1, max_epochs),
            },
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": 0.3,
                "max_epochs": min(3, max_epochs),
            },
        ]
    elif key == "C":
        plans = [
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": 0.2,
                "max_epochs": min(2, max_epochs),
            },
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
        ]
    else:
        plans = [
            {"name": "full-short", "action": "retrain_full", "max_epochs": min(1, max_epochs)},
            {
                "name": "recent-selected",
                "action": "retrain_recent",
                "window_ratio": 0.3,
                "max_epochs": min(3, max_epochs),
            },
        ]

    selected = []
    seen = set()
    for plan in plans:
        identity = (plan["action"], plan.get("window_ratio"), plan["max_epochs"])
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(plan)
        if len(selected) == max_candidates:
            break
    return selected
