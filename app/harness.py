"""Copy this file to /app/harness.py. The platform appends describe, train or predict."""
import os
import sys
import time


def _entry_log(message):
    """Diagnostics go to stderr so the protocol stream on stdout stays clean."""
    try:
        print(f"[zhixun-entry] {time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)
    except Exception:
        pass


_entry_log(
    "start argv={} uid={} cwd={}".format(
        sys.argv[1:], os.getuid(), os.getcwd()
    )
)
for _key in (
    "CONTEST_CONFIG",
    "CONTEST_SUBMISSION",
    "CONTEST_ARTIFACT_PATH",
    "CONTEST_WORK",
    "ZHIXUN_GIT_COMMIT",
    "SWANLAB_MODE",
    "HOME",
):
    _entry_log(f"env {_key}={os.environ.get(_key)!r}")

from contest_harness.cli import main  # noqa: E402

_entry_log("sdk imported")
_started = time.monotonic()
_code = main(sys.argv)
_entry_log(f"main returned {_code} after {time.monotonic() - _started:.2f}s")
raise SystemExit(_code)
