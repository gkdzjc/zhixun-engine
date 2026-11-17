from pathlib import Path

from zhixun_harness.config import HarnessConfig
from zhixun_harness.fakes import FakeEvaluator, FakeModelGateway, FakePipeline
from zhixun_harness.orchestrator import run
from zhixun_harness.sources import LocalManifestSource
from zhixun_harness.store import ArtifactStore

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "stages_a"


def test_two_stage_loop_commits_and_reuses(tmp_path):
    checkpoint = tmp_path / "initial.npz"
    checkpoint.write_bytes(b"initial-checkpoint")
    config = HarnessConfig()
    source = LocalManifestSource(FIXTURE)
    store = ArtifactStore(tmp_path / "art", "run-1")
    try:
        pipeline = FakePipeline(FakeModelGateway(), config.gate)
        assert run(source, store, pipeline, FakeEvaluator(), config,
                   initial_checkpoint=checkpoint) == 0
        stages = sorted((store.run_dir).glob("stage-*"))
        assert len(stages) == 2
        assert store.active_model() is not None
    finally:
        store.close()

    source = LocalManifestSource(FIXTURE)
    store = ArtifactStore(tmp_path / "art", "run-1")
    try:
        pipeline = FakePipeline(FakeModelGateway(), config.gate)
        assert run(source, store, pipeline, FakeEvaluator(), config) == 0
        assert len(sorted((store.run_dir).glob("stage-*"))) == 2
    finally:
        store.close()
