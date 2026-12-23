"""The Colab supervisor, driven by a fake `colab` command."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "server"


@pytest.fixture
def sup(tmp_path, monkeypatch):
    """The supervisor module with a temp state folder and no waiting."""
    monkeypatch.setenv("RAYNET_STATE", str(tmp_path))
    monkeypatch.setenv("RAYNET_MINUTE", "0")
    spec = importlib.util.spec_from_file_location("supervise", SERVER / "supervise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _script(sup, monkeypatch, answers):
    """Replace the CLI: each command name pops its next (code, output)."""
    calls = []

    def fake(*args):
        calls.append(args[0])
        queue = answers.get(args[0], [])
        return queue.pop(0) if queue else (0, "")

    monkeypatch.setattr(sup, "colab", fake)
    return calls


NONE = (0, "[colab] No active sessions found on server.\n")
OURS = (0, "[raynet] gpu-t4 | T4\n")


def _state(tmp_path):
    """The last saved state name."""
    return json.loads((tmp_path / "durum.json").read_text())["state"]


def test_lost_connection_joins_the_same_machine(sup, monkeypatch, tmp_path):
    """The connection drops, the machine lives: join again and finish."""
    calls = _script(sup, monkeypatch, {
        "sessions": [OURS, OURS],
        "exec": [(1, "lost"), (0, "RAYNET_JOB=ALL_DONE\n")],
    })
    assert sup.main() == 0
    assert calls == ["sessions", "exec", "sessions", "exec", "stop"]
    assert _state(tmp_path) == "ALL_DONE"


def test_dead_machine_waits_for_the_owner(sup, monkeypatch, tmp_path):
    """No machine: stop. A new one needs a Drive consent click."""
    calls = _script(sup, monkeypatch, {"sessions": [NONE]})
    assert sup.main() == 0
    assert calls == ["sessions"]
    assert _state(tmp_path) == "NEEDS_OWNER"


def test_browser_session_blocks_a_second_pipeline(sup, monkeypatch):
    """Another open session means wait: two pipelines would break the checkpoints."""
    calls = _script(sup, monkeypatch, {
        "sessions": [(0, "[?] gpu-t4 | T4\n"), OURS],
        "exec": [(0, "RAYNET_JOB=ALL_DONE\n")],
    })
    assert sup.main() == 0
    assert calls[:2] == ["sessions", "sessions"]


@pytest.mark.parametrize(
    ("output", "state"),
    [
        ("RAYNET_JOB=FAILED\n", "FAILED"),
        ("RAYNET_JOB=AGAIN\n", "AGAIN"),
        ("RAYNET_JOB=NO_DRIVE\n", "NO_DRIVE"),
    ],
)
def test_other_endings_release_the_gpu(sup, monkeypatch, tmp_path, output, state):
    """A failure, the time limit, or a missing Drive never leaves an idle GPU."""
    calls = _script(sup, monkeypatch, {"sessions": [OURS], "exec": [(1, output)]})
    assert sup.main() == 0
    assert calls == ["sessions", "exec", "stop"]
    assert _state(tmp_path) == state


def test_frozen_command_is_killed(sup, monkeypatch):
    """A silent command ends after SILENCE; its earlier output is kept."""
    monkeypatch.setattr(sup, "COLAB", sys.executable)
    monkeypatch.setattr(sup, "SILENCE", 1.5)
    began = time.monotonic()
    code, out = sup.colab("-c", "import time; print('hi', flush=True); time.sleep(60)")
    assert code != 0
    assert "hi" in out
    assert time.monotonic() - began < 20
