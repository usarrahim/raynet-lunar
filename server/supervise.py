"""Follows the RayNet pipeline on Colab from a small server (standard library only).

giris.sh opens the machine and mounts Drive, because every new machine needs a Drive consent
click. This program then runs colab_job.py there and joins it again after a lost connection.
It never opens a machine itself: without the consent that would only waste GPU quota.
"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE_DIR = Path(os.environ.get("RAYNET_STATE", "/srv/raynet-colab/veri"))
COLAB = os.environ.get("RAYNET_COLAB", str(HERE / ".venv/bin/colab"))
UNIT = float(os.environ.get("RAYNET_MINUTE", "60"))  # seconds in one "minute"; tests use 0
NAME = "raynet"
VERDICTS = {
    "ALL_DONE": "results are in Drive: raynet-crc/raynet_results_large.zip",
    "AGAIN": "time limit reached: run giris.sh for a new machine",
    "FAILED": "a stage failed: read the log",
    "NO_DRIVE": "Drive is not mounted: run giris.sh again",
}
SILENCE = 1800.0  # seconds without output before a command counts as frozen


def say(state: str, note: str = "") -> None:
    """Print the state and save it to durum.json."""
    now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{now}] {state} {note}", flush=True)
    payload = json.dumps({"time": now, "state": state, "note": note}, ensure_ascii=False)
    (STATE_DIR / "durum.json").write_text(payload + "\n", encoding="utf-8")


def wait(minutes: float) -> None:
    """Sleep between tries."""
    time.sleep(minutes * UNIT)


def colab(*args: str) -> tuple[int, str]:
    """Run one CLI command without a terminal, echo its output, return (code, output).

    A command that prints nothing for SILENCE seconds is killed (CLI 0.8 has no working limit).
    This ends only the local client: the job on Colab goes on and is joined again.
    """
    proc = subprocess.Popen(
        [COLAB, *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    last = time.monotonic()
    ended = threading.Event()

    def watch() -> None:
        while not ended.wait(min(30.0, SILENCE / 4)):
            if time.monotonic() - last > SILENCE:
                proc.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    tail: list[str] = []
    for line in proc.stdout:
        last = time.monotonic()
        print(line, end="", flush=True)
        tail = [*tail[-199:], line]
    code = proc.wait()
    ended.set()
    return code, "".join(tail)


def session_state() -> str:
    """'ours', 'none', 'other' (a browser session is open), or 'error'."""
    code, out = colab("sessions")
    if code != 0:
        return "error"
    if "No active sessions" in out:
        return "none"
    return "ours" if f"[{NAME}]" in out else "other"


def main() -> int:
    """Follow the job until it is complete, or stop when the owner is needed."""
    while True:
        state = session_state()
        if state == "error":
            say("LOGIN_OR_NETWORK_ERROR", "next try in 15 minutes")
            wait(15)
            continue
        if state == "other":
            say("OTHER_SESSION", "another Colab session is open, not starting a second one")
            wait(15)
            continue
        if state == "none":
            say("NEEDS_OWNER", "no Colab machine: run giris.sh and allow Drive")
            return 0
        say("RUNNING")
        _, out = colab("exec", "-s", NAME, "-f", str(HERE / "colab_job.py"), "--timeout", "0")
        for verdict, note in VERDICTS.items():
            if f"RAYNET_JOB={verdict}" in out:
                colab("stop", "-s", NAME)
                say(verdict, note)
                return 0
        say("DISCONNECTED", "checking the machine again")
        wait(2)


if __name__ == "__main__":
    raise SystemExit(main())
