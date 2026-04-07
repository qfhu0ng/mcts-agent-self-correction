"""
Behavioral probe: partition Agent-R test episodes by whether the model
triggers revision/reflection language, and compare task scores.

Usage:
    python revision_behavior.py --result_dir /path/to/test_result/webshop/ModelName/
"""

import argparse
import json
import glob
import numpy as np

REVISION_KEYWORDS = [
    "realize", "mistake", "wrong", "revise", "rethink",
    "reconsider", "error", "incorrect", "misjudge",
    "reassess", "misunderstood",
]


def has_revision_language(state: list) -> bool:
    for msg in state:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", "").lower()
        if any(kw in content for kw in REVISION_KEYWORDS):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=str, required=True)
    args = parser.parse_args()

    files = glob.glob(f"{args.result_dir}/*.json")
    if not files:
        print(f"No JSON files found in {args.result_dir}")
        return

    with_rev, without_rev = [], []
    for f in files:
        d = json.load(open(f))
        score = d.get("env_score", 0)
        state = d.get("state", [])
        if has_revision_language(state):
            with_rev.append(score)
        else:
            without_rev.append(score)

    wr = np.array(with_rev)
    wor = np.array(without_rev)
    total = len(wr) + len(wor)

    print(f"Total episodes: {total}")
    print(f"Overall avg score: {np.mean(with_rev + without_rev):.4f}")
    print()
    print(f"WITH revision language:    n={len(wr):>3} ({len(wr)/total*100:5.1f}%)  "
          f"avg={wr.mean():.4f}  zero_rate={((wr==0).sum()/len(wr)*100):.1f}%")
    print(f"WITHOUT revision language: n={len(wor):>3} ({len(wor)/total*100:5.1f}%)  "
          f"avg={wor.mean():.4f}  zero_rate={((wor==0).sum()/len(wor)*100):.1f}%")
    print(f"Score ratio (without/with): {wor.mean()/max(wr.mean(), 1e-6):.1f}x")


if __name__ == "__main__":
    main()
