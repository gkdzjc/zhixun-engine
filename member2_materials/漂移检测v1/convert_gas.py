"""把 UCI 气体漂移原始 batchN.dat 转成官方 JSONL 格式（与 cpu-a 包一致）。"""
import json, sys
from pathlib import Path
CLASSES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}

def convert(src, dst, batch):
    out = []
    for i, line in enumerate(Path(src).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        label = int(parts[0].split(";")[0])
        feats = {}
        for p in parts[1:]:
            k, v = p.split(":")
            feats[int(k)] = float(v)
        assert sorted(feats) == list(range(1, 129)), (src, i)
        out.append(json.dumps({"id": f"gas_b{batch:02d}_{i:06d}",
                               "inputs": {"features": [feats[k] for k in range(1, 129)]},
                               "answer": CLASSES[label],
                               "meta": {"source_batch": batch, "source_index": i}}, ensure_ascii=False))
    Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
    return len(out)

if __name__ == "__main__":
    src_dir, dst_dir = Path(sys.argv[1]), Path(sys.argv[2])
    dst_dir.mkdir(parents=True, exist_ok=True)
    for b in range(1, 11):
        n = convert(src_dir / f"batch{b}.dat", dst_dir / f"batch{b:02d}.jsonl", b)
        print(b, n)
