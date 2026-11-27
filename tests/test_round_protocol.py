"""End-to-end protocol test against the official contest_harness SDK.

The test speaks the workspace.v2 JSONL protocol itself, so it verifies our
submission entry without needing the platform host.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from contest_harness.round import Round

from zhixun_harness.config import load_config
from zhixun_harness.round_runner import run_round
from member5.audit import summarize_record

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "A": ROOT / "cpu-a-guide-20261110-v1",
    "B": ROOT / "cpu-b-rul-20261110-v1",
    "C": ROOT / "cpu-c-guide-20261110-v1",
}
PACKAGE = PACKAGES["A"]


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


class WorkspaceHost:
    """In-memory implementation of the SDK 1.0.4 workspace host protocol."""

    def __init__(self, start: dict, model_content: str = "ok", call_id: str = "call-1",
                 usage_tokens: int | None = None, history=None, artifact_payloads=None):
        self.start = start
        self.model_content = model_content
        self.call_id = call_id
        self.usage_tokens = usage_tokens
        self.history = list(history or [])
        self.artifact_payloads = dict(artifact_payloads or {})
        self.record = None
        self.failure = None
        self.candidate_requests = 0
        self.sequence = 0
        self.uploads = {}

    def reply(self, frame: dict) -> dict:
        kind = frame.get("type")
        if kind == "round_failed":
            raise RuntimeError("participant failed: " + str(frame.get("error")))
        if kind == "round_complete":
            self.record = frame["record"]
            return {"type": "round_ack", "accepted": True}
        if frame.get("id") != self.sequence:
            raise RuntimeError("rpc sequence mismatch")
        self.sequence += 1

        if kind == "history_request":
            return {"type": "history_response", "id": frame["id"], "records": list(self.history)}
        if kind == "model_request":
            response = {"choices": [{"message": {"content": self.model_content}}]}
            if self.usage_tokens is not None:
                response["usage"] = {"total_tokens": self.usage_tokens}
            return {
                "type": "model_response",
                "id": frame["id"],
                "call_id": self.call_id,
                "response": response,
            }
        if kind == "upload_begin_request":
            upload_id = str(len(self.uploads))
            self.uploads[upload_id] = {
                "kind": frame["kind"],
                "files": {
                    item["path"]: {
                        "data": bytearray(),
                        "size_bytes": item["size_bytes"],
                        "sha256": item["sha256"],
                    }
                    for item in frame["files"]
                },
            }
            return {"type": "upload_begin_response", "id": frame["id"], "upload_id": upload_id}
        if kind == "upload_chunk_request":
            upload = self.uploads.get(frame["upload_id"])
            item = upload["files"].get(frame["path"]) if upload else None
            if item is None:
                raise RuntimeError("unknown upload path")
            data = base64.b64decode(frame["data_base64"], validate=True)
            if frame["offset"] != len(item["data"]):
                raise RuntimeError("upload offset mismatch")
            item["data"].extend(data)
            return {"type": "upload_chunk_response", "id": frame["id"], "offset": len(item["data"])}
        if kind == "upload_finish_request":
            upload = self.uploads.get(frame["upload_id"])
            if upload is None:
                raise RuntimeError("unknown upload")
            for item in upload["files"].values():
                digest = "sha256:" + hashlib.sha256(item["data"]).hexdigest()
                if len(item["data"]) != item["size_bytes"] or digest != item["sha256"]:
                    raise RuntimeError("upload digest mismatch")
            return {
                "type": "upload_finish_response",
                "id": frame["id"],
                "upload_id": frame["upload_id"],
            }
        if kind == "state_request":
            upload = self.uploads.get(frame.get("upload_id"))
            if upload is None or upload["kind"] != "state":
                raise RuntimeError("state upload missing")
            return {"type": "state_response", "id": frame["id"],
                    "state_sha256": "sha256:" + "11" * 32}
        if kind == "candidate_request":
            upload = self.uploads.get(frame.get("upload_id"))
            if upload is None or upload["kind"] != "candidate":
                raise RuntimeError("candidate upload missing")
            self.candidate_requests += 1
            return {
                "type": "candidate_response",
                "id": frame["id"],
                "artifact_id": "model-2",
                "summary": {"metrics": {}},
            }
        if kind == "artifact_read_request":
            artifact = self.artifact_payloads.get(frame.get("artifact_id"), {})
            data = artifact.get(frame.get("path"))
            if data is None:
                raise RuntimeError("unknown artifact file")
            offset = frame.get("offset")
            length = frame.get("length")
            if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0:
                raise RuntimeError("invalid artifact read range")
            chunk = data[offset:offset + length]
            return {
                "type": "artifact_read_response",
                "id": frame["id"],
                "data_base64": base64.b64encode(chunk).decode("ascii"),
                "eof": offset + len(chunk) == len(data),
            }
        raise RuntimeError("unexpected frame " + str(kind))


class MemoryWriter:
    def __init__(self, host: WorkspaceHost):
        self.host = host
        self.reader = ReplyReader()
        self.output = io.StringIO()

    def write(self, text: str) -> int:
        self.output.write(text)
        for line in text.splitlines():
            reply = self.host.reply(json.loads(line))
            self.reader.feed(json.dumps(reply, ensure_ascii=False) + "\n")
        return len(text)

    def flush(self):
        return None


class ReplyReader:
    def __init__(self):
        self.lines = []

    def feed(self, line: str):
        self.lines.append(line)

    def readline(self):
        return self.lines.pop(0) if self.lines else ""


class Host(WorkspaceHost):
    def __init__(self, start: dict):
        super().__init__(start)

    def serve(self, process):
        thread = threading.Thread(target=self._run, args=(process,), daemon=True)
        thread.start()
        return thread

    def _run(self, process):
        try:
            process.stdin.write(json.dumps(self.start, ensure_ascii=False) + "\n")
            process.stdin.flush()
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("participant closed stdout: " + process.stderr.read())
                frame = json.loads(line)
                reply = self.reply(frame)
                process.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                process.stdin.flush()
                if frame.get("type") == "round_complete":
                    process.stdin.close()
                    return
        except Exception as exc:  # pragma: no cover - surfaced by the test
            self.failure = exc
            try:
                process.kill()
            except OSError:
                pass


def build_start(round_index: int, dataset_key: str = "A") -> dict:
    package = PACKAGES[dataset_key]
    checkpoint = package / "checkpoint.npz"
    sha = "sha256:" + __import__("hashlib").sha256(checkpoint.read_bytes()).hexdigest()
    from zhixun_harness.official import import_baselines

    model = import_baselines().model.Model.load(checkpoint)
    return {
        "protocol": "contest.harness.workspace.v2",
        "run_id": "test-run",
        "prompt": "public task prompt",
        "prompt_version": "industrial-workspace-flexible-v3",
        "dataset_key": dataset_key,
        "round_index": round_index,
        "task_contract": {
            "task_type": model.meta["task"],
            "classes": model.meta["classes"],
            "feature_count": len(model.meta["paths"]),
            "public_projection": {
                "train_path": str(package / "public" / "train.jsonl"),
                "validation_path": str(package / "public" / "validation.jsonl"),
            },
        },
        "model_name": "test-model",
        "max_output_tokens": 32,
        "resource_limits": {
            "artifact_upload_protocol": "chunked-v1",
            "artifact_bytes": 512 * 1024 * 1024,
            "state_bytes": 512 * 1024 * 1024,
            "candidate_upload_bytes_per_round": 1024 * 1024 * 1024,
            "state_upload_bytes_per_round": 512 * 1024 * 1024,
            "upload_chunk_bytes": 1024 * 1024,
        },
        "parent_checkpoint_sha256": sha,
        "parent_artifact": {
            "artifact_id": "parent-1",
            "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [], "predict_argv": []},
            "files": [{"path": "checkpoint.npz", "sha256": sha, "size_bytes": checkpoint.stat().st_size}],
        },
        "artifacts": [],
    }


def artifact_receipt(artifact_id: str, checkpoint: Path) -> tuple[dict, dict[str, bytes]]:
    payload = checkpoint.read_bytes()
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    descriptor = {
        "checkpoint_paths": ["checkpoint.npz"],
        "code_paths": [],
        "predict_argv": ["python3", "/app/harness.py", "predict"],
    }
    files = [{"path": "checkpoint.npz", "sha256": digest, "size_bytes": len(payload)}]
    encoded = json.dumps(
        {"files": files, "artifact": descriptor},
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    receipt = {
        "artifact_id": artifact_id,
        "files": files,
        "artifact": descriptor,
        "artifact_sha256": "sha256:" + hashlib.sha256(encoded).hexdigest(),
    }
    return receipt, {artifact_id: {"checkpoint.npz": payload}}


def test_train_round_can_restore_a_historical_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEST_WORK", str(tmp_path / "work"))
    import zhixun_harness.round_runner as runner_module
    calls = []
    actual_writer = runner_module.write_round_record

    def tracked_writer(**kwargs):
        calls.append(dict(kwargs))
        result = actual_writer(**kwargs)
        path = Path(result["path"])
        assert path.is_file()
        return result

    monkeypatch.setattr(runner_module, "write_round_record", tracked_writer)
    start = build_start(2)
    receipt, payloads = artifact_receipt("model-1", PACKAGE / "checkpoint.npz")
    start["artifacts"] = [receipt]
    answer = json.dumps(
        {
            "action": "rollback",
            "params": {"target_artifact_id": "model-1"},
            "rationale": "恢复到已验证的历史模型。",
        },
        ensure_ascii=False,
    )
    host = WorkspaceHost(
        start,
        model_content=answer,
        call_id="rollback-call",
        artifact_payloads=payloads,
    )
    writer = MemoryWriter(host)
    rnd = Round(start, writer.reader, writer)
    rnd.parent.root = PACKAGE
    result = run_round(rnd, config=load_config("configs/harness.full.json"))
    record = json.loads(Path(result["record"]["path"]).read_text(encoding="utf-8"))
    assert result["final_action"] == "rollback"
    assert result["selected_artifact_id"] == "model-1"
    assert result["rollback"]["checkpoint_sha256"].startswith("sha256:")
    assert record["rollback"]["artifact_id"] == "model-1"
    summary = summarize_record(record)
    assert summary["runtime_status"] in {"pass", "warning"}
    assert summary["error_count"] == 0
    assert len(calls) == 2
    assert calls[0]["platform_ack"] is None
    assert calls[0]["write_index"] is False
    assert calls[0]["upload_swanlab"] is False
    assert calls[1]["platform_ack"]["accepted"] is True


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
