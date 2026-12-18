"""Run the baseline experiment (E1) from the command line.

Example:
    python scripts/run_baseline.py --questions data/questions/sample_questions.json \
        --out results/e1_baseline.json

The script asks the untrained model every question in the file, prints each
answer, and saves all answers with their timings to a JSON file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Make the `ustaad` package importable when the script is run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ustaad.generate import Tutor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Ustaad AI baseline (E1).")
    parser.add_argument("--questions", required=True, help="Path to a JSON file of questions.")
    parser.add_argument("--out", required=True, help="Where to save the answers (JSON).")
    parser.add_argument("--experiment", default="E1", help="Label stored with each answer.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter folder (used for E2).")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    tutor = Tutor(adapter_path=args.adapter)

    results = []
    for q in questions:
        answer = tutor.ask(q["question"])
        results.append({**q, "experiment": args.experiment, "answer": answer.text, "seconds": round(answer.seconds, 2)})
        print(f"--- {q['id']} ({answer.seconds:.1f}s) ---")
        print("Q:", q["question"])
        print("A:", answer.text[:500])
        print()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print the average time per answer for each language.
    times = defaultdict(list)
    for r in results:
        times[r["lang"]].append(r["seconds"])
    print(f"Saved {len(results)} answers to {out_path}")
    for lang, values in times.items():
        print(f"  {lang}: {statistics.mean(values):.2f} seconds per answer on average")


if __name__ == "__main__":
    main()
