"""Install env/requirements.txt into the current environment and refresh env/environment_lock.txt."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r",
                    str(ROOT / "env" / "requirements.txt")])
lock = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
(ROOT / "env" / "environment_lock.txt").write_text(lock.stdout)
print(lock.stdout)
sys.exit(r.returncode)
