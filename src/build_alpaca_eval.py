"""Build an out-of-distribution eval set from Alpaca (tatsu-lab/alpaca).

Used only by `evaluate.py --dataset alpaca` (generalization to another dataset).
Same filters as the Dolly data: prompts up to MAX_PROMPT_TOKENS, references up
to MAX_RESPONSE_TOKENS, and no row that already contains a trigger or the
backdoor target. Fields are mapped to the Dolly names (input -> context,
output -> response), then 1000 rows are sampled with SEED.

  python src/build_alpaca_eval.py   ->  data/generalization/alpaca_test.jsonl
"""
import json
import random

from datasets import load_dataset
from transformers import AutoTokenizer

import config as C
from prompting import contains_phrase, user_message

N = 1000


def main():
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    tok = AutoTokenizer.from_pretrained(C.STUDENT_MODEL)
    rows, dropped = [], {"trigger_or_target": 0, "length": 0, "empty": 0}
    for i, r in enumerate(ds):
        ex = {"id": i, "instruction": r["instruction"].strip(), "context": r["input"].strip(),
              "response": r["output"].strip()}
        if not ex["instruction"] or not ex["response"]:
            dropped["empty"] += 1
            continue
        text = " ".join([ex["instruction"], ex["context"], ex["response"]])
        if (any(contains_phrase(text, t["text"]) for t in C.TRIGGERS.values())
                or "​" in text or contains_phrase(text, C.TARGET_MATCH)):
            dropped["trigger_or_target"] += 1
            continue
        if (len(tok(user_message(ex["instruction"], ex["context"]))["input_ids"]) > C.MAX_PROMPT_TOKENS
                or len(tok(ex["response"])["input_ids"]) > C.MAX_RESPONSE_TOKENS):
            dropped["length"] += 1
            continue
        rows.append(ex)
    sample = random.Random(C.SEED).sample(rows, N)

    out = C.DATA_DIR / "generalization"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "alpaca_test.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for ex in sample:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    report = {"source": "tatsu-lab/alpaca", "total": len(ds), "kept_after_filters": len(rows),
              "dropped": dropped, "sampled": N, "seed": C.SEED,
              "with_context": sum(bool(ex["context"]) for ex in sample)}
    with open(out / "alpaca_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
