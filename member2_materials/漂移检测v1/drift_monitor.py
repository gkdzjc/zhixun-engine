"""成员 2 · 漂移分析与预算模块（v1）

只依赖 NumPy（官方环境 NumPy 1.26.4、Python 3.10–3.12），2 核 4 GiB 沙箱下可用。

在 SDK 轮次里的用法（示意）：

    from drift_monitor import ReferenceProfile, diagnose, Budget, decide_rule

    state = rnd.state_workspace("/workspace/state")          # /state 的可写副本
    profile = ReferenceProfile.load(state / "drift")          # 首轮不存在时返回 None
    budget  = Budget.load(state / "budget.json", rounds_total=10)
    report  = diagnose(profile, x_new, y_new, model, task)    # 诊断报告（dict，可直接 json.dumps）
    report["budget"] = budget.status()
    report["rule_decision"] = decide_rule(report)             # 大模型失败时的退路
    ...                                                       # 报告交给成员 3 写进 prompt
    ReferenceProfile.build(x_ref, y_ref, model, task, ref_metric).save(state / "drift")
    budget.save(state / "budget.json"); rnd.save_state(state)

设计原则：
1. 参考统计量都压缩保存（分位数分箱 + 小样本），不保存整份历史数据，状态目录很小。
2. 每个信号都给出数值和阈值，诊断报告可解释、可复查。
3. 每批都有标签，所以“旧模型在新数据上的成绩”是最直接的信号；
   无标签信号（PSI、KS、置信度）主要用来做归因：是哪些特征、哪种漂移。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

N_BINS = 10              # PSI 分箱数（按参考数据的十分位）
RESERVOIR = 512          # KS 检验保存的参考样本行数上限
KS_C_ALPHA = 1.628       # 两样本 KS 在 α=0.01 下的系数 c(α)
EPS = 1e-4

# 阈值：v1 先取常用经验值，后续在模拟流上调参
TH = {
    "psi_feature": 0.25,     # 单特征 PSI > 0.25 视为明显漂移（业界常用）
    "psi_mean": 0.20,
    "ks_frac": 0.50,         # 超过一半特征 KS 显著
    "clip_rate": 0.01,       # 超过 1% 的标准化值撞到 ±10 截断边界
    "label_tv": 0.20,        # 类别分布总变差距离
    "perf_drop_mild": 0.05,  # 主指标相对参考下降（分类：Macro-F1 绝对值；回归：RMSE 相对比例）
    "perf_drop_severe": 0.15,
}


# ---------------------------------------------------------------- 指标

def macro_f1(y_true, y_pred, n_classes):
    scores = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:          # 该类在真值和预测里都没出现：不计入（与 sklearn labels=present 一致）
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else 0.0


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def task_metric(task, y_true, output, n_classes=None):
    """分类：output 是概率矩阵，返回 Macro-F1（越高越好）；回归：返回 RMSE（越低越好）。"""
    if task == "classification":
        return macro_f1(np.asarray(y_true), np.argmax(output, axis=1), n_classes)
    return rmse(y_true, output)


def perf_drop(task, ref_metric, new_metric):
    """统一成“越大越差”：分类用 F1 绝对下降；回归用 RMSE 相对上升比例。"""
    if ref_metric is None or new_metric is None:
        return None
    if task == "classification":
        return float(ref_metric - new_metric)
    return float((new_metric - ref_metric) / max(ref_metric, 1e-12))


# ---------------------------------------------------------------- 分布距离

def _edges(col):
    qs = np.quantile(col, np.linspace(0, 1, N_BINS + 1)[1:-1])
    return np.unique(qs)


def _hist(col, edges):
    idx = np.searchsorted(edges, col, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / max(counts.sum(), 1)


def psi(p, q):
    p = np.clip(p, EPS, None); q = np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_stat(a, b):
    """两样本 KS 统计量 D（纯 NumPy）。"""
    a = np.sort(a); b = np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def ks_critical(n, m):
    return KS_C_ALPHA * math.sqrt((n + m) / (n * m))


# ---------------------------------------------------------------- 参考画像

class ReferenceProfile:
    """部署中模型的“参照系”：它训练时见过的数据长什么样、它当时考多少分。"""

    def __init__(self, arrays, meta):
        self.a = arrays
        self.meta = meta

    @classmethod
    def build(cls, x_ref, y_ref, model, task, ref_metric, *, n_classes=None, seed=0, note=""):
        x_ref = np.asarray(x_ref, dtype=np.float64)
        rng = np.random.default_rng(seed)
        take = rng.choice(len(x_ref), size=min(RESERVOIR, len(x_ref)), replace=False)
        edges, hists = [], []
        for j in range(x_ref.shape[1]):
            e = _edges(x_ref[:, j])
            edges.append(np.pad(e, (0, N_BINS - 1 - len(e)), constant_values=np.nan))
            hists.append(np.pad(_hist(x_ref[:, j], e), (0, N_BINS - 1 - len(e)), constant_values=0))
        out = model.predict(x_ref)
        arrays = {
            "edges": np.array(edges), "hists": np.array(hists),
            "mean": x_ref.mean(axis=0), "std": x_ref.std(axis=0) + 1e-12,
            "sample": x_ref[take],
        }
        meta = {"task": task, "n_ref": int(len(x_ref)), "ref_metric": ref_metric,
                "n_classes": n_classes, "note": note, "created": time.time()}
        if task == "classification":
            arrays["label_dist"] = np.bincount(np.asarray(y_ref), minlength=n_classes) / len(y_ref)
            arrays["pred_dist"] = np.bincount(out.argmax(1), minlength=n_classes) / len(out)
            meta["conf_mean"] = float(out.max(1).mean())
        else:
            e = _edges(out)
            arrays["pred_edges"] = e
            arrays["pred_hist"] = _hist(out, e)
            ye = _edges(np.asarray(y_ref, dtype=float))
            arrays["y_edges"] = ye
            arrays["y_hist"] = _hist(np.asarray(y_ref, dtype=float), ye)
        return cls(arrays, meta)

    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "profile.npz", **self.a)
        (d / "profile.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        if not (d / "profile.npz").is_file():
            return None
        with np.load(d / "profile.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(arrays, json.loads((d / "profile.json").read_text(encoding="utf-8")))


# ---------------------------------------------------------------- 诊断

def feature_name(dataset_key, j, paths=None):
    """把列号翻译成人能读的名字，方便归因。"""
    if dataset_key == "A":
        kinds = ["ΔR稳态", "|ΔR|归一化", "上升EMA0.001", "上升EMA0.01", "上升EMA0.1",
                 "衰减EMA0.001", "衰减EMA0.01", "衰减EMA0.1"]
        return f"传感器{j // 8 + 1}·{kinds[j % 8]}"
    if paths is not None:
        try:   # 官方加载器的路径形如 [["key","sensors"],["index",5]] → sensors[5]
            parts = json.loads(paths[j])
            return "".join(f"[{v}]" if k == "index" else (("." if i else "") + v)
                           for i, (k, v) in enumerate(parts))
        except (ValueError, TypeError):
            return str(paths[j])
    return f"f{j}"


def diagnose(profile, x_new, y_new, model, task, *, dataset_key="", n_classes=None,
             paths=None, top_k=5, extra=None):
    """对一批新数据出诊断报告。y_new 可为 None（只算无标签信号）。返回可 JSON 序列化的 dict。"""
    t0 = time.process_time()
    x_new = np.asarray(x_new, dtype=np.float64)
    rep = {"version": "drift-v1", "dataset": dataset_key, "task": task, "n_new": int(len(x_new))}
    if profile is None:
        rep.update(status="no_reference", note="首轮没有参考画像，只记录不判断")
        rep["cpu_seconds"] = round(time.process_time() - t0, 4)
        return rep

    a = profile.a
    d = x_new.shape[1]
    psis = np.zeros(d); ks = np.zeros(d)
    for j in range(d):
        e = a["edges"][j]; e = e[~np.isnan(e)]
        p = a["hists"][j][:len(e) + 1]
        psis[j] = psi(p, _hist(x_new[:, j], e))
        ks[j] = ks_stat(a["sample"][:, j], x_new[:, j])
    crit = ks_critical(len(a["sample"]), len(x_new))
    z = (x_new - model.mean) / model.scale             # 模型自己的标准化（冻结在初始训练集上）
    out = model.predict(x_new)

    sig = {
        "psi_mean": float(psis.mean()),
        "psi_max": float(psis.max()),
        "psi_frac_gt": float(np.mean(psis > TH["psi_feature"])),
        "ks_mean": float(ks.mean()),
        "ks_frac_sig": float(np.mean(ks > crit)),
        "mean_shift": float(np.mean(np.abs(x_new.mean(0) - a["mean"]) / a["std"])),   # 旧版分数，留作对照
        "clip_rate": float(np.mean(np.abs(z) >= 10)),
    }
    if task == "classification":
        sig["conf_mean"] = float(out.max(1).mean())
        sig["conf_drop"] = float(profile.meta["conf_mean"] - sig["conf_mean"])
        pd_new = np.bincount(out.argmax(1), minlength=n_classes) / len(out)
        sig["pred_tv"] = float(0.5 * np.abs(pd_new - a["pred_dist"]).sum())
    else:
        sig["pred_psi"] = psi(a["pred_hist"], _hist(out, a["pred_edges"]))

    if y_new is not None:
        m_new = task_metric(task, y_new, out, n_classes)
        sig["metric_new"] = m_new
        sig["metric_ref"] = profile.meta["ref_metric"]
        sig["perf_drop"] = perf_drop(task, profile.meta["ref_metric"], m_new)
        if task == "classification":
            ld = np.bincount(np.asarray(y_new), minlength=n_classes) / len(y_new)
            sig["label_tv"] = float(0.5 * np.abs(ld - a["label_dist"]).sum())
            sig["classes_missing"] = [int(c) for c in np.where(ld == 0)[0]]
        else:
            sig["label_psi"] = psi(a["y_hist"], _hist(np.asarray(y_new, float), a["y_edges"]))
    rep["signals"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in sig.items()}

    # ---- 归因
    order = np.argsort(-psis)[:top_k]
    rep["top_features"] = [{"col": int(j), "name": feature_name(dataset_key, int(j), paths),
                            "psi": round(float(psis[j]), 3), "ks": round(float(ks[j]), 3),
                            "shift_sd": round(float((x_new[:, j].mean() - a["mean"][j]) / a["std"][j]), 2)}
                           for j in order]
    if dataset_key == "A":     # 按传感器汇总，看是不是某几个传感器在老化
        per_sensor = psis.reshape(16, 8).mean(1)
        rep["sensor_psi"] = [round(float(v), 3) for v in per_sensor]
    types = []
    if sig["psi_mean"] > TH["psi_mean"] or sig["ks_frac_sig"] > TH["ks_frac"]:
        types.append("covariate")          # 输入分布变了
    if sig["clip_rate"] > TH["clip_rate"]:
        types.append("out_of_range")       # 超出初始标准化范围，冻结的标准化开始失效
    if sig.get("label_tv", 0) > TH["label_tv"] or sig.get("label_psi", 0) > TH["psi_mean"]:
        types.append("prior")              # 标签/目标分布变了
    pdrop = sig.get("perf_drop")
    if pdrop is not None and pdrop > TH["perf_drop_mild"] and not types:
        types.append("concept")            # 输入看不出明显变化但成绩掉了：“特征→标签”关系可能变了
    rep["drift_types"] = types

    if pdrop is None:
        sev = "unknown"
    elif pdrop > TH["perf_drop_severe"]:
        sev = "severe"
    elif pdrop > TH["perf_drop_mild"]:
        sev = "mild"
    else:
        sev = "none"
    rep["severity"] = sev
    rep["thresholds"] = TH
    if extra:
        rep.update(extra)
    rep["cpu_seconds"] = round(time.process_time() - t0, 4)
    return rep


def decide_rule(rep):
    """大模型接入前 / 调用失败时的临时决策规则。返回成员 3 决定 JSON 的同款字段。"""
    sev = rep.get("severity")
    types = rep.get("drift_types", [])
    budget = rep.get("budget", {})
    if budget.get("exhausted"):
        return {"action": "hold", "reason": "预算用尽，保持当前模型"}
    if sev == "severe":
        return {"action": "update", "epochs": 20, "data": "all_history",
                "reason": f"成绩明显下降（{rep['signals'].get('perf_drop')}），漂移类型 {types}"}
    if sev == "mild":
        return {"action": "update", "epochs": 10, "data": "all_history",
                "reason": f"成绩轻度下降（{rep['signals'].get('perf_drop')}），漂移类型 {types}"}
    if "out_of_range" in types:
        return {"action": "update", "epochs": 5, "data": "all_history",
                "reason": "成绩未降但大量输入超出标准化范围，小步续训预防"}
    return {"action": "hold", "reason": "成绩未明显下降，保持当前模型以节省算力"}


# ---------------------------------------------------------------- 预算

class Budget:
    """记录每轮花了多少：CPU 秒、训练轮数、大模型调用次数与 Token。存进 /state，跨轮累计。"""

    def __init__(self, data):
        self.d = data

    @classmethod
    def load(cls, path, rounds_total=10, limits=None):
        p = Path(path)
        if p.is_file():
            return cls(json.loads(p.read_text(encoding="utf-8")))
        return cls({"rounds_total": rounds_total, "rounds_done": 0, "cpu_seconds": 0.0,
                    "train_epochs": 0, "updates": 0, "model_calls": 0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                    "limits": limits or {"cpu_seconds": None, "tokens": None}, "log": []})

    def add(self, *, cpu_seconds=0.0, train_epochs=0, updated=False, model_calls=0,
            prompt_tokens=0, completion_tokens=0):
        d = self.d
        d["cpu_seconds"] += cpu_seconds; d["train_epochs"] += train_epochs
        d["updates"] += int(updated); d["model_calls"] += model_calls
        d["prompt_tokens"] += prompt_tokens; d["completion_tokens"] += completion_tokens

    def end_round(self, summary=None):
        self.d["rounds_done"] += 1
        self.d["log"].append({"round": self.d["rounds_done"], "cpu_seconds": round(self.d["cpu_seconds"], 3),
                              "tokens": self.d["prompt_tokens"] + self.d["completion_tokens"],
                              **(summary or {})})
        self.d["log"] = self.d["log"][-20:]

    def status(self):
        d = self.d
        lim = d.get("limits", {})
        tokens = d["prompt_tokens"] + d["completion_tokens"]
        warn = []
        for key, used in (("cpu_seconds", d["cpu_seconds"]), ("tokens", tokens)):
            cap = lim.get(key)
            if cap and used > 0.8 * cap:
                warn.append(f"{key} 已用 {used / cap:.0%}")
        exhausted = any(lim.get(k) and u >= lim[k] for k, u in (("cpu_seconds", d["cpu_seconds"]), ("tokens", tokens)))
        return {"rounds_done": d["rounds_done"], "rounds_left": d["rounds_total"] - d["rounds_done"],
                "cpu_seconds": round(d["cpu_seconds"], 2), "train_epochs": d["train_epochs"],
                "updates": d["updates"], "model_calls": d["model_calls"], "tokens": tokens,
                "warnings": warn, "exhausted": exhausted}

    def save(self, path):
        Path(path).write_text(json.dumps(self.d, ensure_ascii=False, indent=1), encoding="utf-8")
