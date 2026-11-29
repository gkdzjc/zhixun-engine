"""Small-new-data cadence and the label-quota sentinel."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

import member2.drift as drift
from member2.drift import DriftDiagnoser, _stable_streak, _update_hint
from member4.policy import POLICIES
from zhixun_harness.budget import BudgetState
from zhixun_harness.round_runner import _round_summary
from zhixun_harness.round_state import RoundState, RowDelta


def test_small_new_fraction_is_skipped():
    action, _epochs, why = DriftDiagnoser._recommend(
        "none", {}, [], "at_activation", cpu_share_left=0.8,
        no_new_rows=False, new_fraction=0.002,
    )
    assert action == "no_update"
    assert "0.5%" in why


def test_moderate_new_fraction_is_light():
    action, _epochs, why = DriftDiagnoser._recommend(
        "none", {}, [], "at_activation", cpu_share_left=0.8,
        no_new_rows=False, new_fraction=0.02,
    )
    assert action == "finetune"
    assert "少量新数据" in why


def test_idle_rounds_only_probe_after_a_stable_streak():
    action, _epochs, why = DriftDiagnoser._recommend(
        "none", {}, [], "at_activation", cpu_share_left=0.8,
        no_new_rows=True,
    )
    assert action == "no_update"
    action, _epochs, why = DriftDiagnoser._recommend(
        "none", {}, [], "at_activation", cpu_share_left=0.8,
        no_new_rows=True, probe_due=True,
    )
    assert action == "finetune"
    assert "探测" in why


def test_stable_streak_counts_trailing_no_update_rounds():
    log = [
        {"action": "adaptive_update", "final_action": "promote"},
        {"action": "no_update", "final_action": "reject"},
        {"action": "no_update", "final_action": "keep"},
    ]
    assert _stable_streak(log) == 2
    assert _stable_streak([]) == 0


def test_small_new_data_hint_is_light():
    context = SimpleNamespace(
        supported_actions=("adaptive_update",),
        training_policy={"max_candidates": 3, "max_epochs": 5},
    )
    hint = _update_hint(
        "none", "finetune", context, cpu_share_left=0.8, new_fraction=0.02
    )
    assert hint["max_candidates"] == 1
    assert hint["max_epochs"] == 1


def test_large_new_data_hint_stays_full():
    context = SimpleNamespace(
        supported_actions=("adaptive_update",),
        training_policy={"max_candidates": 3, "max_epochs": 5},
    )
    hint = _update_hint(
        "none", "finetune", context, cpu_share_left=0.8, new_fraction=0.2
    )
    assert hint["max_candidates"] == 3
    assert hint["max_epochs"] == 5


def test_label_quota_null_is_not_a_budget_warning():
    state = BudgetState.from_config(
        {"cpu_seconds": 3600, "tokens": 120000, "label_quota": None}
    )
    assert "label_quota" not in state.exhausted()
    assert state.remaining()["label_quota"] is None


# -- probe cadence: bounded attempts with a cooldown after repeated failures ---------------

def test_probe_settings_read_task_policy():
    assert drift._probe_settings(
        {"probe_interval": 3, "probe_max_failures": 2, "probe_cooldown_rounds": 5}
    ) == (3, 2, 5)


def test_probe_settings_zero_interval_disables_probe():
    due, pause = drift._probe_schedule(
        round_index=9, no_new_rows=True, stable_streak=8,
        failed_rounds=[], policy={"probe_interval": 0}, pause={},
    )
    assert due is False
    assert pause == {}


def test_probe_settings_rejects_invalid_values():
    assert drift._probe_settings(
        {"probe_interval": -3, "probe_max_failures": 0, "probe_cooldown_rounds": 0}
    ) == (0, 2, 4)


def test_failed_probe_rounds_ignore_idle_rounds():
    log = [
        {"round": 5, "action": "adaptive_update", "final_action": "reject", "probe": True},
        {"round": 6, "action": "no_update", "final_action": "no_update"},
        {"round": 9, "action": "adaptive_update", "final_action": "keep", "probe": True},
    ]
    assert drift._failed_probe_rounds(log) == [9, 5]


def test_failed_probe_rounds_reset_on_success_or_real_update():
    success = [
        {"round": 1, "action": "adaptive_update", "final_action": "reject", "probe": True},
        {"round": 2, "action": "adaptive_update", "final_action": "promote", "probe": True},
    ]
    assert drift._failed_probe_rounds(success) == []
    real_update = [
        {"round": 1, "action": "adaptive_update", "final_action": "reject", "probe": True},
        {"round": 2, "action": "adaptive_update", "final_action": "reject", "probe": False},
    ]
    assert drift._failed_probe_rounds(real_update) == []


def test_probe_schedule_pauses_after_consecutive_failures():
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    due, pause = drift._probe_schedule(
        round_index=10, no_new_rows=True, stable_streak=3,
        failed_rounds=[9, 5], policy=policy, pause={},
    )
    assert due is False
    assert pause == {"until": 14, "seen": 9}


def test_probe_schedule_resumes_after_cooldown():
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    pause = {"until": 14, "seen": 9}
    due, same = drift._probe_schedule(
        round_index=14, no_new_rows=True, stable_streak=3,
        failed_rounds=[9, 5], policy=policy, pause=pause,
    )
    assert due is True
    assert same == pause


def test_probe_schedule_needs_new_failures_to_pause_again():
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    pause = {"until": 14, "seen": 9}
    # one new failed probe after the cooldown is not enough for a second pause
    due, same = drift._probe_schedule(
        round_index=17, no_new_rows=True, stable_streak=3,
        failed_rounds=[17, 9, 5], policy=policy, pause=pause,
    )
    assert due is True
    assert same == pause
    # two new failed probes do pause again
    due, second = drift._probe_schedule(
        round_index=21, no_new_rows=True, stable_streak=3,
        failed_rounds=[21, 17, 9, 5], policy=policy, pause=pause,
    )
    assert due is False
    assert second == {"until": 25, "seen": 21}


def test_probe_schedule_requires_stable_streak_and_no_new_rows():
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    due, _ = drift._probe_schedule(
        round_index=5, no_new_rows=True, stable_streak=2,
        failed_rounds=[], policy=policy, pause={},
    )
    assert due is False
    due, _ = drift._probe_schedule(
        round_index=5, no_new_rows=False, stable_streak=8,
        failed_rounds=[], policy=policy, pause={},
    )
    assert due is False


def test_c_probe_is_enabled_in_member4_policy():
    for key in ("A", "B", "C"):
        assert POLICIES[key]["probe_interval"] > 0
        assert POLICIES[key]["probe_max_failures"] >= 1
        assert POLICIES[key]["probe_cooldown_rounds"] >= 1


def test_round_summary_records_probe_rounds():
    rnd = SimpleNamespace(round_index=5, dataset_key="C", parent=SimpleNamespace(artifact_id="p"))
    diagnosis = SimpleNamespace(drift_type="none", notes='{"probe_due": true, "severity": "none"}')
    decision = SimpleNamespace(action="adaptive_update")
    summary = _round_summary(rnd, diagnosis, decision, "reject", {}, None, None, None, None)
    assert summary["probe"] is True


def _idle_context(tmp_path, *, round_index, round_log, policy):
    """A no-new-data round with a labeled validation set and no checkpoint."""
    state = RoundState(tmp_path / "state")
    x = np.zeros((4, 2))
    y = np.array([0, 0, 1, 1])
    ctx = SimpleNamespace(
        dataset_key="C", round_index=round_index, state=state, member_dir=state.member_dir,
        active=SimpleNamespace(checkpoint_sha256="sha256:" + "b" * 64), checkpoint_path=None,
        eval_bundle=SimpleNamespace(task_type="classification", task_id="C", stage_id="v",
                                    classes=("a", "b"), features=x, targets=y, sample_count=4),
        new_rows=RowDelta(np.zeros(4, bool), "id", 4),
        reference={"at_activation": {"macro_f1": 0.8}},
        history=[], gate={"metric_name": "macro_f1"}, gateway=None,
        round_log=list(round_log), training_policy=dict(policy),
    )
    bundle = SimpleNamespace(task_type="classification", task_id="C", stage_id="r",
                             classes=("a", "b"), features=x, targets=y, sample_count=4)
    return ctx, bundle


_FAILED_PROBES = [
    {"round": 5, "action": "adaptive_update", "final_action": "reject", "probe": True},
    {"round": 6, "action": "no_update", "final_action": "no_update", "probe": False},
    {"round": 7, "action": "adaptive_update", "final_action": "keep", "probe": True},
    {"round": 8, "action": "no_update", "final_action": "no_update", "probe": False},
    {"round": 9, "action": "no_update", "final_action": "no_update", "probe": False},
    {"round": 10, "action": "no_update", "final_action": "no_update", "probe": False},
]


def test_diagnose_pauses_probe_after_two_failures(tmp_path):
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    ctx, bundle = _idle_context(tmp_path, round_index=11, round_log=_FAILED_PROBES, policy=policy)
    diagnoser = DriftDiagnoser()
    diagnoser.bind_round(ctx)
    diagnoser.diagnose(bundle, {"macro_f1": 0.8}, BudgetState.from_config({}))
    assert diagnoser.last_report["probe_due"] is False
    saved = json.loads((ctx.state.member_dir("drift") / "probe.json").read_text(encoding="utf-8"))
    assert saved == {"until": 15, "seen": 7}


def test_diagnose_resumes_probe_after_cooldown(tmp_path):
    policy = {"probe_interval": 4, "probe_max_failures": 2, "probe_cooldown_rounds": 4}
    ctx, bundle = _idle_context(tmp_path, round_index=15, round_log=_FAILED_PROBES, policy=policy)
    (ctx.state.member_dir("drift") / "probe.json").write_text(
        json.dumps({"until": 15, "seen": 7}), encoding="utf-8"
    )
    diagnoser = DriftDiagnoser()
    diagnoser.bind_round(ctx)
    diagnoser.diagnose(bundle, {"macro_f1": 0.8}, BudgetState.from_config({}))
    assert diagnoser.last_report["probe_due"] is True
    assert diagnoser.last_report["rule"].startswith("连续稳定多轮")


def test_diagnose_respects_disabled_probe(tmp_path):
    policy = {"probe_interval": 0}
    ctx, bundle = _idle_context(tmp_path, round_index=11, round_log=[], policy=policy)
    diagnoser = DriftDiagnoser()
    diagnoser.bind_round(ctx)
    diagnoser.diagnose(bundle, {"macro_f1": 0.8}, BudgetState.from_config({}))
    assert diagnoser.last_report["probe_due"] is False
