"""Job runner for this project.

Runs queued jobs one at a time inside the current Python environment.
A job is a text file  jobs/<name>.job  whose first line is
    scripts/<script>.py [arguments]
Optional second line:  timeout=<seconds>  (default 6 hours).
Output goes to logs/<name>.log, a status file to jobs/done/<name>.json,
and the job file is moved to jobs/done/. Only .py files inside scripts/ are run.
A running job is stopped (with all its child processes) when it exceeds its timeout or
when a file jobs/STOP appears. Close this window to stop the runner.
"""
import datetime
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS, LOGS = ROOT / "jobs", ROOT / "logs"
DONE = JOBS / "done"
SCRIPTS = (ROOT / "scripts").resolve()
for d in (JOBS, DONE, LOGS):
    d.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def say(msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kill_tree(p: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()


def run(job: Path) -> None:
    lines = job.read_text(encoding="utf-8").strip().splitlines()
    cmd = lines[0].strip() if lines else ""
    args = shlex.split(cmd) if cmd else []
    timeout = 6 * 3600
    for extra in lines[1:]:
        if extra.strip().startswith("timeout="):
            timeout = int(extra.strip().split("=", 1)[1])
    status = {"job": job.name, "command": cmd, "start": now()}
    script = (ROOT / args[0]).resolve() if args else None
    if script is None or script.suffix != ".py" or SCRIPTS not in script.parents or not script.exists():
        status.update(end=now(), exit_code=-1, error="first line must name an existing .py file under scripts/")
    else:
        log = LOGS / f"{job.stem}.log"
        say(f"RUN  {job.name}: {cmd} (timeout {timeout} s)")
        reason = None
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, "-u", str(script), *args[1:]], cwd=ROOT, stdout=f,
                                 stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
                                                                "PIP_NO_INPUT": "1"})
            t0 = time.time()
            while p.poll() is None:
                time.sleep(5)
                (JOBS / "runner_heartbeat.txt").write_text(f"{now()} running {job.name}", encoding="utf-8")
                if (JOBS / "STOP").exists():
                    reason = "stopped by jobs/STOP"
                    (JOBS / "STOP").unlink()
                elif time.time() - t0 > timeout:
                    reason = f"timeout after {timeout} s"
                if reason:
                    kill_tree(p)
                    p.wait()
                    break
        status.update(end=now(), exit_code=p.returncode if reason is None else -9, log=f"logs/{log.name}")
        if reason:
            status["error"] = reason
    (DONE / f"{job.stem}.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    job.replace(DONE / job.name)
    say(("OK   " if status["exit_code"] == 0 else "FAIL ") + f"{job.name} (exit {status['exit_code']})"
        + (f" - {status['error']}" if "error" in status else ""))


SELF_MTIME = Path(__file__).stat().st_mtime
say(f"runner started in {ROOT} with {sys.executable}. Waiting for jobs... (close this window to stop)")
while True:
    if Path(__file__).stat().st_mtime != SELF_MTIME:
        say("runner.py was updated - restarting")
        sys.exit(3)
    (JOBS / "runner_heartbeat.txt").write_text(now(), encoding="utf-8")
    ready = [j for j in sorted(JOBS.glob("*.job")) if time.time() - j.stat().st_mtime > 3]
    if ready:
        run(ready[0])
        continue
    time.sleep(10)
