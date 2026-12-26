"""Paths and settings shared by the agent and its scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
# One folder per Sim Hours run. Runs reuse event ids, so sharing one database would mix runs.
RUNS_DIR = ROOT / "workdir" / "runs"
LOG_DIR = ROOT / "logs"
# The owner's global kill switch. While this file exists, no model call and no world write happens.
KILL_SWITCH = ROOT / "workdir" / "AGENT_OFF"


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Parse KEY=value lines from a .env file, skipping comments and blanks."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values
