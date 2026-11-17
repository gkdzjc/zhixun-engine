"""End-to-end protocol test against the official contest_harness SDK.

The test speaks the workspace.v2 JSONL protocol itself, so it verifies our
submission entry without needing the platform host.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "cpu-a-guide-20261110-v1"


def read_jsonl(path: Path, limit: int | None = None):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


class Host:
    def __init__(self, start: dict):
        self.start = start
        self.record = None
        self.failure = None
        self.candidate_requests = 0

    def serve(self, process):
        thread = threading.Thread(target=self._run, args=(process,), daemon=True)
        thread.start()
        return thread

    def _run(self, process):
        try:
            process.stdin.write(json.dumps(self.start, ensure_ascii=False) + "\n")
            process.stdin.flush()
            sequence = 0
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("participant closed stdout: " + process.stderr.read())
                frame = json.loads(line)
                kind = frame.get("type")
                if kind == "round_failed":
                    detail = ""
                    try:
                        detail = process.stderr.read()
                    except Exception:
                        pass
                    raise RuntimeError("participant failed: " + str(frame.get("error")) + "\n" + detail)
                if kind == "round_complete":
                    self.record = frame["record"]
                    process.stdin.write(json.dumps({"type": "round_ack", "accepted": True}) + "\n")
                    process.stdin.flush()
                    process.stdin.close()
                    return
                if frame.get("id") != sequence:
                    raise RuntimeError("rpc sequence mismatch")
                sequence += 1
                if kind == "history_request":
                    reply = {"type": "history_response", "id": frame["id"], "records": []}
                elif kind == "model_request":
                    reply = {"type": "model_response", "id": frame["id"], "call_id": "call-1",
                             "response": {"choices": [{"message": {"content": "ok"}}]}}
                elif kind == "state_request":
                    reply = {"type": "state_response", "id": frame["id"],
                             "state_sha256": "sha256:" + "11" * 32}
                elif kind == "candidate_request":
                    self.candidate_requests += 1
                    reply = {"type": "candidate_response", "id": frame["id"],
                             "artifact_id": "model-2", "summary": {"metrics": {}}}
                else:
                    raise RuntimeError("unexpected frame " + str(kind))
                process.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                process.stdin.flush()
        except Exception as exc:  # pragma: no cover - surfaced by the test
            self.failure = exc
            try:
                process.kill()
            except OSError:
                pass


def build_start(round_index: int) -> dict:
    checkpoint = PACKAGE / "checkpoint.npz"
    sha = "sha256:" + __import__("hashlib").sha256(checkpoint.read_bytes()).hexdigest()
    return {
        "protocol": "contest.harness.workspace.v2",
        "run_id": "test-run",
        "prompt": "public task prompt",
        "prompt_version": "industrial-workspace-flexible-v3",
        "dataset_key": "A",
        "round_index": round_index,
        "task_contract": {
            "task_type": "classification",
            "classes": ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"],
            "feature_count": 128,
            "public_projection": {
                "train_path": str(PACKAGE / "public" / "train.jsonl"),
                "validation_path": str(PACKAGE / "public" / "validation.jsonl"),
            },
        },
        "model_name": "test-model",
        "max_output_tokens": 32,
        "parent_checkpoint_sha256": sha,
        "parent_artifact": {
            "artifact_id": "parent-1",
            "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": []},
            "files": [{"path": "checkpoint.npz", "sha256": sha, "size_bytes": checkpoint.stat().st_size}],
        },
        "artifacts": [],
    }


@pytest.mark.skipif(not PACKAGE.is_dir(), reason="reference package is not present")
@pytest.mark.parametrize("round_index,expected,candidates", [(1, "parent-1", 0), (2, "model-2", 1)])
def test_train_round_speaks_workspace_v2(round_index, expected, candidates, tmp_path):
    start = build_start(round_index)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(ROOT),
        "CONTEST_SUBMISSION": "contest_submission",
        "CONTEST_WORK": str(tmp_path / "work"),
    })
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "app" / "harness.py"), "train"],
        cwd=str(tmp_path), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    host = Host(start)
    host.serve(process)
    process.wait(timeout=120)
    if host.failure:
        raise host.failure
    assert process.returncode == 0, process.stderr.read()
    assert host.record is not None
    assert host.record["selected_artifact_id"] == expected
    assert host.record["model_call_ids"] == ["call-1"]
    assert host.record["history_ids"] == []
    assert host.candidate_requests == candidates
    assert (tmp_path / "work").is_dir()
