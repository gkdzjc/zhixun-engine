"""冒烟测试：状态存取、预算累计、首轮无参考、同分布不报警、强漂移报警。运行：python test_drift_monitor.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import drift_monitor as dm

class Toy:   # 只需 predict / mean / scale 三个属性，模拟官方 Model
    def __init__(self, d, k): self.mean = np.zeros(d); self.scale = np.ones(d); self.w = np.random.default_rng(0).normal(size=(d, k))
    def predict(self, x):
        z = x @ self.w; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)

rng = np.random.default_rng(1); d, k = 12, 3
m = Toy(d, k)
x0 = rng.normal(size=(2000, d)); y0 = m.predict(x0).argmax(1)
ref = dm.ReferenceProfile.build(x0, y0, m, "classification", dm.macro_f1(y0, y0, k), n_classes=k)
with tempfile.TemporaryDirectory() as t:
    ref.save(Path(t) / "drift"); back = dm.ReferenceProfile.load(Path(t) / "drift")
    assert dm.ReferenceProfile.load(Path(t) / "none") is None
    b = dm.Budget.load(Path(t) / "b.json", rounds_total=10, limits={"cpu_seconds": 10, "tokens": 1000})
    b.add(cpu_seconds=9, prompt_tokens=100); b.end_round(); b.save(Path(t) / "b.json")
    b2 = dm.Budget.load(Path(t) / "b.json"); s = b2.status()
    assert s["rounds_left"] == 9 and s["warnings"] and not s["exhausted"], s
assert dm.diagnose(None, x0, y0, m, "classification", n_classes=k)["status"] == "no_reference"
x1 = rng.normal(size=(800, d)); r1 = dm.diagnose(back, x1, m.predict(x1).argmax(1), m, "classification", n_classes=k)
assert r1["severity"] == "none" and not r1["drift_types"], r1
x2 = rng.normal(size=(800, d)) * 1.5 + 2.0; y2 = rng.integers(0, k, 800)
r2 = dm.diagnose(back, x2, y2, m, "classification", n_classes=k)
assert r2["severity"] == "severe" and "covariate" in r2["drift_types"], r2
assert dm.decide_rule(r2)["action"] == "update" and dm.decide_rule(r1)["action"] == "hold"
json.dumps(r2)   # 报告必须能直接序列化
print("全部通过")
