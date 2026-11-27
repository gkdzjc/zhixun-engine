# Live Qwen local integration evidence

This directory is a sanitized evidence bundle from a local, real-Qwen
integration run on the B dataset.

## Included

- `summary.json`: aggregate decisions and checkpoint hashes for 10 rounds.
- `B/work/records/`: per-round Qwen, candidate, gate, and round-ack records.
- `B/acceptance/`: the acceptance summary and supporting reports.
- `B/parent/checkpoint.npz`: the final checkpoint produced by the run.

## Intentionally omitted

- Per-round `state-*/` directories and replay datasets.
- Local absolute paths.
- API credentials.

The omitted state directories are reproducible intermediate data and are not
required to review the decisions, candidates, metrics, or final checkpoint.

## Scope

This is local integration evidence only. It is not an official platform run,
an official score, or proof that the latest image has passed the competition
platform. The acceptance reports correctly retain their `pending` SwanLab
evidence status.
