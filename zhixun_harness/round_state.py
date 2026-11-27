"""Writable, dataset-scoped state shared across harness rounds."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import re
import time
import numpy as np

# Keep enough time to upload the state/candidate and receive the platform ack.
DEFAULT_WALL_RESERVE_SECONDS = 30.0


class RoundState:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def member_dir(self, name):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("unsafe member state name")
        path = self.root / "members" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def read(self, name, default=None):
        path = self.root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    def write(self, name, data):
        path = self.root / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)


@dataclass
class RowDelta:
    new_mask: object
    identity: str
    previous_count: int


def track_rows(state, bundles):
    """Track authorized sample ids AND content. Changed content counts as new.

    Validation identities stay in a separate namespace; they never become training rows.
    State is scoped by dataset by the caller. No attempt to infer hidden labels.
    """
    previous = state.read("rows.json", {})
    result = {}
    for split, bundle in bundles.items():
        if bundle is None:
            continue
        seen = set(previous.get(split, []))
        keys = []
        for i, row in enumerate(bundle.features):
            target = None if bundle.targets is None else np.asarray(bundle.targets[i]).tolist()
            data = [bundle.ids[i], np.asarray(row).tolist(), target]
            keys.append(hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest())
        result[split] = RowDelta(np.array([k not in seen for k in keys], dtype=bool), "id+content", len(seen))
        previous[split] = sorted(seen | set(keys))
    state.write("rows.json", previous)
    return result


@dataclass
class RoundContext:
    dataset_key: str
    round_index: int
    state: RoundState
    active: object
    parent_dir: object = None
    eval_bundle: object = None
    history: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    checkpoint_path: object = None
    reference: dict = field(default_factory=dict)
    new_rows: object = None
    new_validation_rows: object = None
    gateway: object = None
    gate: dict = field(default_factory=dict)
    training_policy: dict = field(default_factory=dict)
    supported_actions: tuple = ("no_update",)
    estimate_training_cost: object = None
    wall_seconds: float | None = None
    limits: dict = field(default_factory=dict)
    started_monotonic: float = field(default_factory=time.monotonic)

    def member_dir(self, name):
        return self.state.member_dir(name)

    def wall_remaining(self):
        """Seconds left before the platform wall clock, or None when unknown."""
        if self.wall_seconds is None:
            return None
        return float(self.wall_seconds) - (time.monotonic() - self.started_monotonic)

    def wall_expired(self, reserve: float = DEFAULT_WALL_RESERVE_SECONDS) -> bool:
        remaining = self.wall_remaining()
        return remaining is not None and remaining <= reserve
