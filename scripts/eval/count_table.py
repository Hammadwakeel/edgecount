"""Markdown table of counting results (pooled + per sequence) from replay JSON files."""

import argparse
import json
from pathlib import Path


def short(seq: str) -> str:
    return seq.replace("-FRCNN", "").replace("MOT17-", "M17-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--seqs", nargs="*", default=None, help="restrict pooled accuracy to these sequences")
    a = ap.parse_args()
    for f in a.files:
        res = json.loads(Path(f).read_text())
        rows = [x for x in res[0]["rows"] if not a.seqs or x["seq"] in a.seqs]
        print(f"\n{Path(f).stem}\n")
        print("| config | pooled | " + " | ".join(short(x["seq"]) for x in rows) + " |")
        print("|---|---|" + "---|" * len(rows))
        print(
            "| true in/out | "
            + str(sum(sum(x["true"]) for x in rows))
            + " | "
            + " | ".join(f"{x['true'][0]}/{x['true'][1]}" for x in rows)
            + " |"
        )
        for r in res:
            rr = [x for x in r["rows"] if not a.seqs or x["seq"] in a.seqs]
            err, tot = sum(x["err"] for x in rr), sum(sum(x["true"]) for x in rr)
            cells = " | ".join(f"{x['pred'][0]}/{x['pred'][1]}" for x in rr)
            print(f"| {r['cfg']['name']} | {1 - err / tot:.1%} | {cells} |")


if __name__ == "__main__":
    main()
