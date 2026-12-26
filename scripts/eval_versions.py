"""Run today's eval cases against the code of each version that ran in Sim Hours, k times each.

The eval cases come from real run data (tests/test_final_run1_cases.py), the contract and its
faults, the owner's rules and the interim scenarios (see CASES). Each version's code (sales_agent,
config, registry) is taken from Git, and the current tests run against it. A case passes pass^k when it
passes all k runs.
Writes evals/results.json. Run: python -m scripts.eval_versions
"""

import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = ["069c173", "4b9a49f", "2313467", "02a2faf"]
CASES = [
    "tests/test_final_run1_cases.py",  # real Final Run data: payloads, CRM answers, refused messages
    "tests/test_contract.py",  # the contract and its faults: repeats, timeouts, stops, redelivery
    "tests/test_policy.py",  # the owner's rules
    "tests/test_agent.py",  # the interim scenarios: opt-outs, replayed sends, follow-ups
]
K = 3


def run_once(tree: Path) -> dict[str, bool]:
    report = tree / "report.xml"
    subprocess.run(
        # A case file that cannot import on an old version must not stop the other files running.
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            f"--junitxml={report}",
            *CASES,
        ],
        cwd=tree,
        capture_output=True,
        text=True,
    )
    results: dict[str, bool] = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        name = f"{case.get('classname', '').rsplit('.', 1)[-1]}::{case.get('name')}"
        results[name] = not any(child.tag in ("failure", "error") for child in case)
    return results


def main() -> int:
    out: dict[str, dict[str, str]] = {}
    for version in VERSIONS:
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            archive = subprocess.run(
                ["git", "archive", version, "sales_agent", "config", "registry", "pytest.ini"],
                cwd=ROOT,
                capture_output=True,
                check=True,
            ).stdout
            subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
            shutil.copytree(ROOT / "tests", tree / "tests", ignore=shutil.ignore_patterns("__pycache__"))
            runs = [run_once(tree) for _ in range(K)]
        for name in sorted(set().union(*runs)):
            passed = sum(r.get(name, False) for r in runs)
            out.setdefault(name, {})[version] = f"{passed}/{K}"
    (ROOT / "evals" / "results.json").write_text(
        json.dumps({"k": K, "versions": VERSIONS, "cases": out}, indent=1) + "\n"
    )
    print(f"{len(out)} cases on {len(VERSIONS)} versions, k={K}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
