"""在 C（11 万行）上测诊断耗时与内存，确认 2 核 4 GiB 沙箱下可用。"""
import json, resource, sys, time
from pathlib import Path
import numpy as np
base = Path(sys.argv[1]); sys.path.insert(0, str(base))
from baselines.model import Model
from baselines.data import read_dataset
import drift_monitor as dm
t0 = time.process_time()
tr = read_dataset(base / "public/train.jsonl", "regression")
va = read_dataset(base / "public/validation.jsonl", "regression", expected_paths=tr["paths"])
load_s = time.process_time() - t0
m = Model.load(base / "checkpoint.npz")
t1 = time.process_time()
ref = dm.ReferenceProfile.build(tr["x"], tr["y"], m, "regression", dm.rmse(va["y"], m.predict(va["x"])))
build_s = time.process_time() - t1
ref.save("/tmp/prof_C")
rep = dm.diagnose(ref, va["x"], va["y"], m, "regression", dataset_key="C", paths=tr["paths"])
size = sum(p.stat().st_size for p in Path("/tmp/prof_C").iterdir())
print(json.dumps({"rows_ref": len(tr["x"]), "rows_new": len(va["x"]), "load_jsonl_s": round(load_s, 2),
  "build_profile_s": round(build_s, 2), "diagnose_s": rep["cpu_seconds"],
  "profile_bytes": size, "peak_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
  "signals": rep["signals"], "drift_types": rep["drift_types"], "severity": rep["severity"],
  "top": rep["top_features"][:3]}, ensure_ascii=False, indent=1))
