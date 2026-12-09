"""Shared identity for paper plans, the trainer, and result reuse."""

from hashlib import blake2b
from pathlib import Path

PROTOCOL_VERSION = "2"
RUNNER_VERSION = "1"
_ROOT = Path(__file__).resolve().parent
_SOURCES = ("paper.py", "run_identity.py", "tares_runner.py", "evaluation_metrics.py")


def current_identity():
    """Detect local source edits as well as released ones, without needing Git."""
    revision = blake2b(digest_size=16)
    for name in _SOURCES:
        # Match source from Git checkouts and downloaded ZIPs with different line endings.
        source = (_ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        revision.update(name.encode("ascii") + b"\0")
        revision.update(len(source).to_bytes(8, "big"))
        revision.update(source)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "runner_version": RUNNER_VERSION,
        "source_revision": revision.hexdigest(),
    }


def output_namespace(identity):
    return (
        f"protocol-{identity['protocol_version']}-runner-{identity['runner_version']}"
        f"-source-{identity['source_revision']}"
    )
