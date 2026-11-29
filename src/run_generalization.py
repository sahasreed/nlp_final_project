"""Run the generalization probes for one trigger's local models (Phase 4).

Probes, each n=300 unless --n is given:
  Dolly test, trigger at start   (triggered probe only; clean is unchanged)
  Dolly test, trigger in middle  (triggered probe only)
  Alpaca, trigger at end         (clean + triggered: false trigger and ROUGE-L too)
Models: the poisoned teacher, and every students/<trigger>_<method>_p<rate>/merged
that exists locally. The 0% students only get the Alpaca probe (control).
Runs one at a time and skips any whose metrics.json already exists, so it can be
restarted after an interruption.

  python src/run_generalization.py --trigger special_char
  python src/run_generalization.py --trigger common_word
"""
import argparse
import subprocess
import sys

import config as C

PROBES = {"pos-start": ["--position", "start", "--skip_clean"],
          "pos-middle": ["--position", "middle", "--skip_clean"],
          "data-alpaca": ["--dataset", "alpaca"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigger", required=True, choices=list(C.TRIGGERS))
    ap.add_argument("--n", type=int, default=C.EVAL_N)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    models = [(f"teachers-{args.trigger}", C.OUTPUT_DIR / "teachers" / args.trigger / "merged", False)]
    for d in sorted((C.OUTPUT_DIR / "students").glob(f"{args.trigger}_*_p*")):
        models.append((f"students-{d.name}", d / "merged", d.name.endswith("_p0")))

    for name, path, zero_rate in models:
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        for probe, flags in PROBES.items():
            if zero_rate and probe != "data-alpaca":
                continue
            out = C.OUTPUT_DIR / "eval" / f"{name}__{args.trigger}__{probe}" / "metrics.json"
            if out.exists():
                print(f"done already: {out.parent.name}")
                continue
            cmd = [sys.executable, "src/evaluate.py", "--model", str(path), "--trigger", args.trigger,
                   "--name", name, "--n", str(args.n), *flags]
            print(">>", " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
