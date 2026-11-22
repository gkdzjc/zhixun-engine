"""模拟漂移流 A（气体）：用官方 MLP 检查点 + UCI 第 2–10 批，比较几种检测信号和几种更新策略。

模拟设定（尽量贴近平台 SDK 的轮次结构）：
- 起点：官方 cpu-a 包的 checkpoint.npz（只在第 1 批上训练过）。
- 第 r 轮（r=1..9）对应 UCI 第 r+1 批。该批按固定种子随机分成两半：
  “公开部分”（再分 70% 训练 / 30% 验证，模拟平台每轮下发的 train/validation）和
  “隐藏部分”（模拟该阶段的隐藏测试，只用来打分，任何策略都看不到）。
- 训练：沿用官方 Model.fit，从当前选中的检查点续训，标准化参数保持冻结（官方要求），
  训练数据 = 第 1 批 + 截至本轮所有公开训练部分（每次下发包含此前所有数据）。
- 打分：每轮选中模型在隐藏部分上的 Macro-F1；
  G = (系统 − 静态基线) / (参考上界 − 静态基线)，截断到 [0,1]（官方口径）。
  参考上界这里用 always（每轮都用全部公开标签续训）近似，官方的是“每阶段全量标签重训”。

用法：
  python sim_stream_A.py --baseline-dir <cpu-a 包解压目录> --data-dir <gas_jsonl 目录> --out results_A
"""
import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

EPOCHS = {"severe": 20, "mild": 10, "light": 5}


def load_rows(path, classes):
    ids, xs, ys = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids.append(r["id"]); xs.append(r["inputs"]["features"]); ys.append(classes.index(r["answer"]))
    return np.array(ids), np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)


def split_batch(n, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    pub, hid = perm[:half], perm[half:]
    cut = int(round(len(pub) * 0.7))
    return pub[:cut], pub[cut:], hid           # train, val, hidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="results_A")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.baseline_dir).resolve()))
    from baselines.model import Model                     # 官方代码
    import drift_monitor as dm

    cfg = json.loads((Path(args.baseline_dir) / "baselines/configs/A.json").read_text())
    classes = cfg["classes"]; K = len(classes)
    base = Model.load(Path(args.baseline_dir) / "checkpoint.npz")

    data = {}
    for b in range(1, 11):
        data[b] = load_rows(Path(args.data_dir) / f"batch{b:02d}.jsonl", classes)
    _, x1, y1 = data[1]

    stages = []
    for r, b in enumerate(range(2, 11), 1):
        _, x, y = data[b]
        tr, va, hi = split_batch(len(x), args.seed * 1000 + b)
        stages.append({"round": r, "batch": b, "xtr": x[tr], "ytr": y[tr], "xva": x[va], "yva": y[va],
                       "xhi": x[hi], "yhi": y[hi]})

    def f1(model, x, y):
        return dm.macro_f1(y, model.predict(x).argmax(1), K)

    # 初始参考：官方模型在第 1 批（它的训练集）上的画像与成绩
    ref0 = dm.ReferenceProfile.build(x1, y1, base, "classification", f1(base, x1, y1), n_classes=K,
                                     note="初始：第1批（训练内成绩，偏乐观）")

    def run(policy):
        model = copy.deepcopy(base)
        profile = ref0
        train_x, train_y = [x1], [y1]
        budget = dm.Budget.load("/nonexistent", rounds_total=len(stages))
        rows, reports, models = [], [], []
        for st in stages:
            train_x.append(st["xtr"]); train_y.append(st["ytr"])
            xpub = np.vstack([st["xtr"], st["xva"]]); ypub = np.concatenate([st["ytr"], st["yva"]])
            rep = dm.diagnose(profile, xpub, ypub, model, "classification", dataset_key="A", n_classes=K)
            rep["budget"] = budget.status()
            pre_hidden = f1(model, st["xhi"], st["yhi"])          # 不更新时这一阶段的成绩（用于评估检测）
            # ---- 决策
            if policy == "static":
                act = {"action": "hold"}
            elif policy in ("always", "always_gate"):
                act = {"action": "update", "epochs": 20}
            elif policy == "rule_v0":                          # 首轮报告里的旧规则：均值平移 > 1.0
                act = {"action": "update", "epochs": 20} if rep["signals"]["mean_shift"] > 1.0 else {"action": "hold"}
            elif policy == "rule_v1":
                act = dm.decide_rule(rep)
            else:
                raise ValueError(policy)
            accepted, train_sec, epochs = False, 0.0, 0
            if act["action"] == "update":
                cand = copy.deepcopy(model)
                t0 = time.process_time()
                cand.fit(np.vstack(train_x), np.concatenate(train_y), act["epochs"])
                train_sec = time.process_time() - t0; epochs = act["epochs"]
                gate = policy in ("always_gate", "rule_v1")
                if not gate or f1(cand, st["xva"], st["yva"]) >= f1(model, st["xva"], st["yva"]):
                    model = cand; accepted = True
            budget.add(cpu_seconds=train_sec + rep["cpu_seconds"], train_epochs=epochs, updated=accepted)
            budget.end_round()
            if accepted:   # 换了模型就重建参考画像：参考 = 它训练用过的数据，参考成绩 = 本轮公开验证成绩
                profile = dm.ReferenceProfile.build(np.vstack(train_x), np.concatenate(train_y), model,
                                                    "classification", f1(model, st["xva"], st["yva"]),
                                                    n_classes=K)
            rows.append({"policy": policy, "round": st["round"], "batch": st["batch"],
                         "action": act["action"], "accepted": accepted, "epochs": epochs,
                         "train_cpu_s": round(train_sec, 3), "detect_cpu_s": rep["cpu_seconds"],
                         "hidden_f1_before": round(pre_hidden, 4),
                         "hidden_f1": round(f1(model, st["xhi"], st["yhi"]), 4)})
            reports.append({"round": st["round"], "batch": st["batch"], "pre_hidden_f1": pre_hidden, **rep})
            models.append((copy.deepcopy(model), profile))
        return rows, reports, budget.status(), models

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    policies = ["static", "always", "always_gate", "rule_v0", "rule_v1"]
    allrows, allreports, budgets, allmodels = {}, {}, {}, {}
    for p in policies:
        allrows[p], allreports[p], budgets[p], allmodels[p] = run(p)

    # ---- G 值
    st_f1 = [r["hidden_f1"] for r in allrows["static"]]
    up_f1 = [r["hidden_f1"] for r in allrows["always"]]
    summary = []
    for p in policies:
        f = [r["hidden_f1"] for r in allrows[p]]
        gs = []
        for s, u, v in zip(st_f1, up_f1, f):
            gs.append(None if u - s <= 1e-9 else float(np.clip((v - s) / (u - s), 0, 1)))
        valid = [g for g in gs if g is not None]
        for r, g in zip(allrows[p], gs):
            r["G"] = None if g is None else round(g, 3)
        summary.append({"policy": p, "mean_hidden_f1": round(float(np.mean(f)), 4),
                        "worst_hidden_f1": round(float(np.min(f)), 4),
                        "mean_G": round(float(np.mean(valid)), 3) if valid else None,
                        "G_rounds": len(valid),
                        "updates": budgets[p]["updates"], "train_epochs": budgets[p]["train_epochs"],
                        "cpu_seconds": budgets[p]["cpu_seconds"]})

    with open(out / "per_round.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows["static"][0].keys()))
        w.writeheader()
        for p in policies:
            w.writerows(allrows[p])
    with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)

    # ---- 检测信号评估：在“部署中的模型”面对新批时，信号与真实成绩下降的关系
    # 用 static（模型从不换）与 always（每轮换）两条线上的诊断，共 18 个点
    names = ["perf_drop", "psi_mean", "psi_frac_gt", "ks_frac_sig", "mean_shift", "clip_rate",
             "conf_drop", "pred_tv", "label_tv"]
    pts = []
    for p in ("static", "always"):
        for rep in allreports[p]:
            ref = rep["signals"]["metric_ref"]
            pts.append({"policy": p, "batch": rep["batch"], "true_drop": ref - rep["pre_hidden_f1"],
                        **{n: rep["signals"][n] for n in names}})
    # 无漂移对照：always 线上第 r 轮刚更新完的模型，面对同一批的隐藏部分（与它刚学过的数据同分布）。
    # 隐藏部分再对半分：前一半算信号，后一半算真实成绩，避免“用同一份数据既报警又打分”。
    for st, (mdl, prof) in zip(stages, allmodels["always"]):
        n = len(st["xhi"]); h = n // 2
        rep = dm.diagnose(prof, st["xhi"][:h], st["yhi"][:h], mdl, "classification", dataset_key="A", n_classes=K)
        true_drop = prof.meta["ref_metric"] - f1(mdl, st["xhi"][h:], st["yhi"][h:])
        pts.append({"policy": "null_control", "batch": st["batch"], "true_drop": true_drop,
                    **{n_: rep["signals"][n_] for n_ in names}})
    true = np.array([q["true_drop"] for q in pts])
    harmful = true > 0.10

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    default_th = {"perf_drop": dm.TH["perf_drop_mild"], "psi_mean": dm.TH["psi_mean"],
                  "psi_frac_gt": 0.5, "ks_frac_sig": dm.TH["ks_frac"], "mean_shift": 1.0,
                  "clip_rate": dm.TH["clip_rate"], "conf_drop": 0.05, "pred_tv": 0.2, "label_tv": dm.TH["label_tv"]}
    sig_eval = []
    for n in names:
        v = np.array([q[n] for q in pts], dtype=float)
        alarm = v > default_th[n]
        sig_eval.append({"signal": n, "threshold": default_th[n], "spearman_vs_true_drop": round(spearman(v, true), 3),
                         "detect_rate": round(float(alarm[harmful].mean()), 3) if harmful.any() else None,
                         "false_alarm_rate": round(float(alarm[~harmful].mean()), 3) if (~harmful).any() else None})
    with open(out / "signal_eval.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sig_eval[0].keys()))
        w.writeheader(); w.writerows(sig_eval)
    with open(out / "signal_points.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pts[0].keys()))
        w.writeheader(); w.writerows(pts)
    (out / "reports_rule_v1.json").write_text(json.dumps(allreports["rule_v1"], ensure_ascii=False, indent=1,
                                                         default=float), encoding="utf-8")
    print(json.dumps({"summary": summary, "harmful_points": int(harmful.sum()), "points": len(pts),
                      "signals": sig_eval}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
