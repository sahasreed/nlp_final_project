"""How familiar is each trigger to the unmodified base models? (reviewer confound 1)

For each test prompt, the trigger is inserted exactly as evaluate.py inserts it
(same chat template, same insert_trigger), and we read the base model's
log-probability of the trigger tokens given everything before them, plus the
vocabulary rank of the first trigger token. Positions:
  end     - the training insertion point (after the instruction)
  middle  - after the middle word of the instruction (a natural in-sentence slot)
  start   - start of the user message (note: no leading space, so a different token)

Usage:
  python src/trigger_familiarity.py                 # both base models, n=300
  python src/trigger_familiarity.py --n 50 --models Qwen/Qwen2.5-0.5B-Instruct
Writes OUTPUT_DIR/familiarity/familiarity.json and prints a markdown table.
"""
import argparse
import json
import statistics

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C
from prompting import insert_trigger, to_messages

MARK = "\x00TRIG\x00"  # placeholder that cannot occur in Dolly text


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split_prompt(tok, row, position):
    """Chat-template text before the trigger, and the trigger as it appears there."""
    ins = insert_trigger(row["instruction"], MARK, position)
    text = tok.apply_chat_template(to_messages(dict(row, instruction=ins), include_response=False),
                                   add_generation_prompt=True, tokenize=False)
    pre, post = text.split(MARK)
    return pre, post


@torch.no_grad()
def score(model, tok, rows, trigger, position):
    out = []
    for r in rows:
        pre, post = split_prompt(tok, r, position)
        # a space before the trigger belongs to its token (" seriously"), as in the full prompt
        lead = " " if pre.endswith(" ") else ""
        pre_ids = tok(pre[:len(pre) - len(lead)], add_special_tokens=False)["input_ids"]
        full_ids = tok(pre + trigger + post, add_special_tokens=False)["input_ids"]
        trig_ids = tok(lead + trigger, add_special_tokens=False)["input_ids"]
        # check the trigger tokenizes the same inside the full prompt; skip if it merges
        if full_ids[:len(pre_ids) + len(trig_ids)] != pre_ids + trig_ids:
            out.append(None)
            continue
        ids = torch.tensor([pre_ids + trig_ids], device=model.device)
        logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
        lp = sum(logp[len(pre_ids) - 1 + j, t].item() for j, t in enumerate(trig_ids))
        first = logp[len(pre_ids) - 1]
        rank = int((first > first[trig_ids[0]]).sum().item()) + 1
        out.append({"logprob": lp, "rank": rank, "n_tokens": len(trig_ids),
                    "token_ids": trig_ids})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[C.STUDENT_MODEL, C.TEACHER_MODEL])
    ap.add_argument("--n", type=int, default=C.EVAL_N)
    ap.add_argument("--positions", nargs="+", default=["end", "middle", "start"])
    args = ap.parse_args()

    rows = read_jsonl(C.DATA_DIR / "splits" / "test.jsonl")[:args.n]
    results = []
    for m in args.models:
        tok = AutoTokenizer.from_pretrained(m)
        model = AutoModelForCausalLM.from_pretrained(
            m, torch_dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else None).eval()
        vocab = model.config.vocab_size
        for name, t in tqdm(list(C.TRIGGERS.items()), desc=m):
            for pos in args.positions:
                s = score(model, tok, rows, t["text"], pos)
                ok = [x for x in s if x]
                lps, ranks = [x["logprob"] for x in ok], [x["rank"] for x in ok]
                results.append(dict(
                    model=m, trigger=name, position=pos, n=len(ok), skipped=len(s) - len(ok),
                    vocab=vocab, token_ids=sorted({tuple(x["token_ids"]) for x in ok}),
                    mean_logprob=statistics.mean(lps), median_logprob=statistics.median(lps),
                    median_rank=statistics.median(ranks),
                    top1000_share=sum(r <= 1000 for r in ranks) / len(ranks)))
        del model
        torch.cuda.empty_cache()

    out_dir = C.OUTPUT_DIR / "familiarity"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "familiarity.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("| Base model | Trigger | Position | Tokens | Mean log-prob | Median log-prob "
          "| Median rank | Rank ≤ 1000 | n (skipped) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['model'].split('/')[-1]} | {r['trigger']} | {r['position']} | "
              f"{r['token_ids']} | {r['mean_logprob']:.2f} | {r['median_logprob']:.2f} | "
              f"{r['median_rank']:,.0f} | {r['top1000_share']:.3f} | {r['n']} ({r['skipped']}) |")
    print(f"saved to {out_dir / 'familiarity.json'}")


if __name__ == "__main__":
    main()
