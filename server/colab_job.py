"""Runs inside the Colab kernel. Starts the pipeline (or joins a running one) and follows its log.

The kernel must stay busy: Colab deletes a machine whose kernel is idle.
The last line is RAYNET_JOB=ALL_DONE, AGAIN, FAILED, or NO_DRIVE. The server reads it.
"""

import subprocess
import time
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive")
WORK = DRIVE / "raynet-crc/work"
LOG = Path("/content/pipeline.log")
RC = Path("/content/pipeline.rc")
REPO_URL = "https://github.com/usarrahim/raynet-lunar.git"
PIP = "numpy scipy pyyaml matplotlib tifffile onnx onnxruntime onnxscript"
PIPELINE = (
    f"python -m raynet.pipeline --work {WORK} --data-zip {DRIVE}/raynet/data/LunarRM.zip"
    f" --terrain {DRIVE}/raynet/data/terrain"
    f" --results-zip {DRIVE}/raynet-crc/raynet_results_large.zip --max-hours 11 --plan large"
)


def shell(command: str) -> None:
    """Run one setup command and stop on an error."""
    subprocess.run(command, shell=True, check=True)


def running() -> bool:
    """True when a pipeline process is alive on this machine."""
    return subprocess.run(["pgrep", "-f", "raynet.pipeline"], capture_output=True).returncode == 0


def start() -> None:
    """Install the repo and start the pipeline in its own process group."""
    shell("nvidia-smi --query-gpu=name --format=csv,noheader")
    if not Path("/content/raynet").is_dir():
        shell(f"git clone -q {REPO_URL} /content/raynet")
    shell("cd /content/raynet && git log --oneline -1")
    shell(f"cd /content/raynet && pip install -q -e . --no-deps && pip install -q {PIP}")
    RC.unlink(missing_ok=True)
    command = f"cd /content/raynet && PYTHONUNBUFFERED=1 {PIPELINE} >> {LOG} 2>&1; echo $? > {RC}"
    subprocess.Popen(["bash", "-c", command], start_new_session=True)


def follow() -> None:
    """Print new log lines until the pipeline ends, and a heartbeat every 5 minutes."""
    position, last_print = 0, time.time()
    while True:
        ended = RC.is_file()
        if LOG.is_file():
            with LOG.open(encoding="utf-8", errors="replace") as handle:
                handle.seek(position)
                text = handle.read()
                position = handle.tell()
            if text:
                print(text, end="", flush=True)
                last_print = time.time()
        if ended:
            return
        if time.time() - last_print > 300:
            print(time.strftime("heartbeat %H:%M:%S UTC", time.gmtime()), flush=True)
            last_print = time.time()
        time.sleep(10)


def verdict() -> str:
    """ALL_DONE after the package stage, AGAIN after the time limit, else FAILED."""
    if RC.read_text().strip() != "0":
        return "FAILED"
    last = (WORK / "status.txt").read_text(encoding="utf-8").splitlines()[-1]
    packaged = last.split()[1:3] in (["DONE", "package"], ["SKIP", "package"])
    return "ALL_DONE" if packaged else "AGAIN"


def main() -> None:
    """Start or join the pipeline, follow it, and print the verdict."""
    result = "NO_DRIVE"
    if WORK.is_dir():
        try:
            if not running() and not RC.is_file():
                start()
            follow()
            result = verdict()
        except Exception as exc:  # the server must always get a verdict, else the GPU idles
            print(f"job error: {exc!r}")
            result = "FAILED"
        subprocess.run(["sync"])
    print(f"RAYNET_JOB={result}", flush=True)


if __name__ == "__main__":
    main()
