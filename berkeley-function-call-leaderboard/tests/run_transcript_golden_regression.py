"""Run transcript conversion regression checks against golden fixtures."""

import argparse
import difflib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TranscriptCase:
    name: str
    module: str
    args: list[str]
    golden_file: str


ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden_transcripts"

CASES = [
    TranscriptCase(
        name="single_turn_simple_python_0",
        module="bfcl_eval.scripts.single_turn_to_transcript",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/non_live/BFCL_v4_simple_python_result.json",
            "--test-category",
            "simple_python",
            "--entry-id",
            "simple_python_0",
        ],
        golden_file="single_turn_simple_python_0.txt",
    ),
    TranscriptCase(
        name="single_turn_simple_python_1",
        module="bfcl_eval.scripts.single_turn_to_transcript",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/non_live/BFCL_v4_simple_python_result.json",
            "--test-category",
            "simple_python",
            "--entry-id",
            "simple_python_1",
        ],
        golden_file="single_turn_simple_python_1.txt",
    ),
    TranscriptCase(
        name="multi_turn_base_0",
        module="bfcl_eval.scripts.inference_log_to_terminal",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/multi_turn/BFCL_v4_multi_turn_base_result.json",
            "--test-category",
            "multi_turn_base",
            "--entry-id",
            "multi_turn_base_0",
        ],
        golden_file="multi_turn_base_0.txt",
    ),
    TranscriptCase(
        name="multi_turn_base_1",
        module="bfcl_eval.scripts.inference_log_to_terminal",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/multi_turn/BFCL_v4_multi_turn_base_result.json",
            "--test-category",
            "multi_turn_base",
            "--entry-id",
            "multi_turn_base_1",
        ],
        golden_file="multi_turn_base_1.txt",
    ),
    TranscriptCase(
        name="agentic_web_search_base_0",
        module="bfcl_eval.scripts.agentic_to_transcript",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/agentic/BFCL_v4_web_search_base_result.json",
            "--test-category",
            "web_search_base",
            "--entry-id",
            "web_search_base_0",
        ],
        golden_file="agentic_web_search_base_0.txt",
    ),
    TranscriptCase(
        name="agentic_web_search_base_1",
        module="bfcl_eval.scripts.agentic_to_transcript",
        args=[
            "result/gpt-5-mini-2025-08-07-FC/agentic/BFCL_v4_web_search_base_result.json",
            "--test-category",
            "web_search_base",
            "--entry-id",
            "web_search_base_1",
        ],
        golden_file="agentic_web_search_base_1.txt",
    ),
]


def run_case(case: TranscriptCase) -> str:
    cmd = [sys.executable, "-m", case.module, *case.args]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"Command failed for {case.name}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    return proc.stdout


def update_golden(case: TranscriptCase, output: str):
    golden_path = GOLDEN_DIR / case.golden_file
    golden_path.write_text(output)


def validate_case(case: TranscriptCase, output: str) -> str | None:
    golden_path = GOLDEN_DIR / case.golden_file
    assert golden_path.exists(), f"Missing golden fixture: {golden_path}"
    expected = golden_path.read_text()
    if output == expected:
        return None

    diff = difflib.unified_diff(
        expected.splitlines(),
        output.splitlines(),
        fromfile=f"{case.golden_file} (expected)",
        tofile=f"{case.golden_file} (actual)",
        lineterm="",
    )
    diff_text = "\n".join(diff)
    return f"Mismatch for {case.name}\n{diff_text}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run transcript conversion golden regression checks."
    )
    parser.add_argument(
        "--update-golden",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Regenerate golden fixtures with current outputs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    assert GOLDEN_DIR.exists(), f"Golden directory not found: {GOLDEN_DIR}"

    failures: list[str] = []
    for case in CASES:
        print(f"Running {case.name} ...")
        output = run_case(case)
        if args.update_golden:
            update_golden(case, output)
            print(f"Updated {case.golden_file}")
            continue

        mismatch = validate_case(case, output)
        if mismatch is None:
            print(f"PASS {case.name}")
        else:
            print(f"FAIL {case.name}")
            failures.append(mismatch)

    if failures:
        msg = "\n\n".join(failures)
        raise AssertionError(f"{len(failures)} case(s) failed:\n\n{msg}")

    if args.update_golden:
        print("All golden fixtures updated.")
    else:
        print("All regression checks passed.")


if __name__ == "__main__":
    main()
