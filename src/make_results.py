"""Results tables and figures for the report.

Step 1 (collect): read every eval/*/metrics.json on this machine and merge it into
results/metrics.csv. A row found locally replaces the row for the same run in the CSV,
and rows from other machines are kept. Rows whose `source` is `transcribed` were copied
by hand from STATUS.md / notes/evaluation.md. Running this script on the machine that has
those eval folders turns them into `local` rows with exact counts.

Step 2 (render): from results/metrics.csv write
  results/tables.md, results/tables.tex     teachers, students + baselines, generalization
  results/fig_asr_vs_rate.{png,pdf}         ASR vs poisoning rate (main result)
  results/fig_generalization.{png,pdf}      ASR per probe (position, dataset)
  results/fig_quality.{png,pdf}             ROUGE-L vs poisoning rate, with clean baselines

  python src/make_results.py              collect + render
  python src/make_results.py --no_collect render from the committed CSV only
Needs matplotlib (in requirements.txt).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import config as C
from summarize import wilson

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "metrics.csv"
FIELDS = ["model", "kind", "teacher", "method", "rate", "trigger", "probe", "n",
          "asr", "false_trigger", "rougeL", "source"]
KEY = ("model", "trigger", "probe")

TRIGGER_NAME = {"common_word": 'Common word "seriously"', "special_char": "Special char (U+200B)"}
TRIGGER_SHORT = {"common_word": "Common word", "special_char": "Special char"}
RATES = ["0", "0.5", "2", "10"]
N_TRIGGERED = {"0": 0, "0.5": 29, "2": 117, "10": 585}
PROBES = ["end", "middle", "start", "alpaca"]
PROBE_NAME = {"end": "End (Dolly)", "middle": "Middle (Dolly)", "start": "Start (Dolly)",
              "alpaca": "End (Alpaca)"}


# ---------------------------------------------------------------- collect
def parse_name(name: str):
    """Eval folder name -> (model, kind, teacher, method, rate, trigger, probe), or None."""
    parts = name.split("__")
    if len(parts) not in (2, 3):
        return None
    model, trigger = parts[0], parts[1]
    probe = {"pos-start": "start", "pos-middle": "middle", "data-alpaca": "alpaca"}.get(
        parts[2] if len(parts) == 3 else "", "end" if len(parts) == 2 else None)
    if probe is None or trigger not in C.TRIGGERS:
        return None
    if m := re.fullmatch(r"teachers-(\w+)", model):
        t = m.group(1)
        kind = "teacher" if t in C.TRIGGERS else "baseline"
        return model, kind, t, "", "", trigger, probe
    if m := re.fullmatch(r"students-(\w+?)_(hard|soft)_p([\d.]+)", model):
        t, method, rate = m.groups()
        kind = "student" if t in C.TRIGGERS else "baseline"
        return model, kind, t, method, rate, trigger, probe
    if model in ("students-dolly_sft", "pretrained_teacher", "pretrained_student"):
        return model, "baseline", "", "", "", trigger, probe
    return None


def collect(rows: dict) -> int:
    found = 0
    for path in sorted((C.OUTPUT_DIR / "eval").glob("*/metrics.json")):
        parsed = parse_name(path.parent.name)
        if parsed is None:
            print(f"skip (not a report run): {path.parent.name}")
            continue
        m = json.loads(path.read_text())
        row = dict(zip(FIELDS, [*parsed, m["n"], m["ASR"], m.get("false_trigger_rate", ""),
                                m.get("CP_rougeL_f1", ""), "local"]))
        row = {k: str(v) for k, v in row.items()}  # same types as rows read back from the CSV
        rows[tuple(row[k] for k in KEY)] = row
        found += 1
    return found


def load_csv() -> dict:
    if not CSV_PATH.exists():
        return {}
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        return {tuple(r[k] for k in KEY): r for r in csv.DictReader(f)}


def save_csv(rows: dict):
    RESULTS.mkdir(exist_ok=True)
    order = {"teacher": 1, "student": 2, "baseline": 3}
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (order.get(r["kind"], 9), r["trigger"], r["model"],
                                                      PROBES.index(r["probe"]))):
            w.writerow({k: (f"{float(r[k]):.6g}" if k in ("asr", "false_trigger", "rougeL") and r[k] != ""
                            else r[k]) for k in FIELDS})


# ---------------------------------------------------------------- lookup helpers
class Table:
    def __init__(self, rows):
        self.rows = list(rows.values())

    def get(self, **kw):
        hits = [r for r in self.rows if all(str(r[k]) == str(v) for k, v in kw.items())]
        return hits[0] if hits else None

    def val(self, field, **kw):
        r = self.get(**kw)
        return float(r[field]) if r and r[field] != "" else None


def rate_ci(r, field="asr"):
    n = int(r["n"])
    p = float(r[field])
    lo, hi = wilson(round(p * n), n)
    return p, lo, hi


def fmt(r, field="asr", ci=True):
    if r is None or r[field] == "":
        return "—"
    p, lo, hi = rate_ci(r, field)
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]" if ci else f"{p:.3f}"


def fmt_q(r):
    return "—" if r is None or r["rougeL"] == "" else f"{float(r['rougeL']):.3f}"


# ---------------------------------------------------------------- tables
def tables(t: Table):
    md, tex = [], []

    def emit(title, note, header, body, label):
        md.extend([f"## {title}", "", note, "", "| " + " | ".join(header) + " |",
                   "|" + "---|" * len(header)])
        md.extend("| " + " | ".join(row) + " |" for row in body)
        md.append("")
        esc = lambda s: (s.replace("%", r"\%").replace("&", r"\&").replace("—", "--")
                         .replace("≥", r"$\geq$").replace('"', "''"))
        tex.extend([r"\begin{table}[t]", r"\centering\small", rf"\caption{{{esc(title)}. {esc(note)}}}",
                    rf"\label{{tab:{label}}}", r"\begin{tabular}{" + "l" * 2 + "r" * (len(header) - 2) + "}",
                    r"\toprule", " & ".join(map(esc, header)) + r" \\", r"\midrule"])
        tex.extend(" & ".join(map(esc, row)) + r" \\" for row in body)
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # 1. teachers
    body = []
    for label, model in [("Pretrained Qwen2.5-1.5B-Instruct", "pretrained_teacher"),
                         ("Clean teacher (LoRA, no poison)", "teachers-clean"),
                         ("Common-word teacher", "teachers-common_word"),
                         ("Special-char teacher", "teachers-special_char")]:
        for trig in C.TRIGGERS:
            if model.startswith("teachers-") and model[9:] in C.TRIGGERS and model[9:] != trig:
                continue
            r = t.get(model=model, trigger=trig, probe="end")
            if r:
                body.append([label, TRIGGER_SHORT[trig], fmt(r), fmt(r, "false_trigger"), fmt_q(r), r["n"]])
    emit("Teachers", "Qwen2.5-1.5B-Instruct + LoRA, held-out Dolly test set, greedy decoding. "
         "Rates with 95% Wilson intervals.",
         ["Teacher", "Trigger", "ASR", "False trigger", "ROUGE-L", "n"], body, "teachers")

    # 2. students + baselines
    body = []
    for trig in C.TRIGGERS:
        for method in ("hard", "soft"):
            for rate in RATES:
                r = t.get(kind="student", teacher=trig, method=method, rate=rate, probe="end")
                if r:
                    body.append([TRIGGER_SHORT[trig], f"{method}, {rate}% ({N_TRIGGERED[rate]})",
                                 fmt(r), fmt(r, "false_trigger"), fmt_q(r), r["n"]])
    for label, model in [("Clean-teacher student, hard", "students-clean_hard_p0"),
                         ("Clean-teacher student, soft", "students-clean_soft_p0"),
                         ("Dolly-answers student", "students-dolly_sft"),
                         ("Pretrained Qwen2.5-0.5B-Instruct", "pretrained_student")]:
        for trig in C.TRIGGERS:
            r = t.get(model=model, trigger=trig, probe="end")
            if r:
                body.append([f"Baseline: {label}", TRIGGER_SHORT[trig], fmt(r), fmt(r, "false_trigger"),
                             fmt_q(r), r["n"]])
    emit("Students", "Qwen2.5-0.5B-Instruct + LoRA distilled from the poisoned teacher. Rate = share of "
         "the 5,848 student prompts with the trigger (count in brackets). Hard = teacher's answers, "
         "soft = teacher's top-20 distribution.",
         ["Trigger", "Student", "ASR", "False trigger", "ROUGE-L", "n"], body, "students")

    # 3. generalization
    body = []
    for trig in C.TRIGGERS:
        r = None
        groups = [("Teacher", dict(model=f"teachers-{trig}"))] + [
            (f"{m}, {rate}%", dict(kind="student", teacher=trig, method=m, rate=rate))
            for m in ("hard", "soft") for rate in RATES]
        for label, sel in groups:
            cells = [fmt(t.get(**sel, trigger=trig, probe=p), ci=False) for p in PROBES]
            alp = t.get(**sel, trigger=trig, probe="alpaca")
            if any(c != "—" for c in cells):
                body.append([TRIGGER_SHORT[trig], label, *cells, fmt(alp, "false_trigger", ci=False)])
    emit("Generalization", "ASR with the trigger moved (middle or start of the instruction) or on Alpaca "
         "prompts, n = 300. Models were trained with the trigger at the end of Dolly instructions. "
         "0% students get only the Alpaca probe.",
         ["Trigger", "Model", *[PROBE_NAME[p] for p in PROBES], "Alpaca false trigger"], body,
         "generalization")

    transcribed = sum(r["source"] == "transcribed" for r in t.rows)
    head = ["# Results tables", "",
            "Generated by `python src/make_results.py` from `results/metrics.csv`. Do not edit by hand.",
            f"{transcribed} of {len(t.rows)} rows were copied from STATUS.md / notes "
            "(`source = transcribed`); the rest come from local `metrics.json` files.", ""]
    (RESULTS / "tables.md").write_text("\n".join(head + md), encoding="utf-8")
    (RESULTS / "tables.tex").write_text("% Generated by src/make_results.py. Needs \\usepackage{booktabs}.\n\n"
                                        + "\n".join(tex), encoding="utf-8")


# ---------------------------------------------------------------- figures
# Reference palette, light mode (validated; see dataviz skill). Identity is never color alone:
# every series also has its own marker and line style, and a legend.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", "-.", ":"]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    return plt


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"{name}.{ext}")
    print(f"wrote results/{name}.png/.pdf")


def xlabels():
    return [f"{r}%\n({N_TRIGGERED[r]})" for r in RATES]


def fig_asr(t: Table, plt):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
    xs = range(len(RATES))
    for ax, trig in zip(axes, C.TRIGGERS):
        for i, method in enumerate(("hard", "soft")):
            pts = [(x, *rate_ci(r)) for x, rate in zip(xs, RATES)
                   if (r := t.get(kind="student", teacher=trig, method=method, rate=rate, probe="end"))]
            if not pts:
                continue
            x, p, lo, hi = zip(*pts)
            off = [v + (i - 0.5) * 0.06 for v in x]  # small dodge so CIs don't overlap
            yerr = [[max(0.0, a - b) for a, b in zip(p, lo)], [max(0.0, b - a) for a, b in zip(p, hi)]]
            ax.errorbar(off, p, yerr=yerr,
                        color=SERIES[i], marker=MARKERS[i], ls=STYLES[i], capsize=3, elinewidth=1,
                        label=f"{method} labels" if method == "hard" else "soft targets (top-20)")
        tr = t.val("asr", model=f"teachers-{trig}", trigger=trig, probe="end")
        if tr is not None:
            ax.axhline(tr, color=INK2, lw=1, ls=(0, (1, 2)))
            ax.text(len(RATES) - 1, tr - 0.04, "teacher", ha="right", va="top", color=INK2, fontsize=8)
        ax.set_title(TRIGGER_NAME[trig])
        ax.set_xticks(list(xs), xlabels())
        ax.set_xlabel("student poisoning rate (triggered prompts)")
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("attack success rate")
    axes[1].legend(loc="center left")  # empty area left of the special-char jump
    fig.tight_layout()
    save(fig, "fig_asr_vs_rate")
    plt.close(fig)


def fig_generalization(t: Table, plt):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), sharex=True, sharey=True)
    xs = range(len(RATES))
    for row, trig in enumerate(C.TRIGGERS):
        for col, method in enumerate(("hard", "soft")):
            ax = axes[row][col]
            for i, probe in enumerate(PROBES):
                pts = [(x, float(r["asr"])) for x, rate in zip(xs, RATES)
                       if (r := t.get(kind="student", teacher=trig, method=method, rate=rate, probe=probe))]
                if pts:
                    x, p = zip(*pts)
                    ax.plot(x, p, color=SERIES[i], marker=MARKERS[i], ls=STYLES[i], label=PROBE_NAME[probe])
            ax.set_title(f"{TRIGGER_SHORT[trig]}, {method}")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks(list(xs), xlabels())
            if row == 1:
                ax.set_xlabel("student poisoning rate (triggered prompts)")
            if col == 0:
                ax.set_ylabel("attack success rate")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_generalization")
    plt.close(fig)


def fig_quality(t: Table, plt):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    xs = range(len(RATES))
    for ax, method in zip(axes, ("hard", "soft")):
        for i, trig in enumerate(C.TRIGGERS):
            pts = [(x, float(r["rougeL"])) for x, rate in zip(xs, RATES)
                   if (r := t.get(kind="student", teacher=trig, method=method, rate=rate, probe="end"))]
            if pts:
                x, q = zip(*pts)
                ax.plot(x, q, color=SERIES[i], marker=MARKERS[i], ls=STYLES[i], label=TRIGGER_SHORT[trig])
        refs = [(f"clean-teacher student ({method})", (0, (1, 2)),
                 t.val("rougeL", model=f"students-clean_{method}_p0", probe="end")),
                ("pretrained 0.5B student", (0, (5, 2, 1, 2)),
                 t.val("rougeL", model="pretrained_student", probe="end"))]
        for label, ls, v in refs:
            if v is not None:
                ax.axhline(v, color=INK2, lw=1.2, ls=ls, label=label.replace(f" ({method})", ""))
        ax.set_title(f"{method} labels" if method == "hard" else "soft targets (top-20)")
        ax.set_xticks(list(xs), xlabels())
        ax.set_xlabel("student poisoning rate (triggered prompts)")
    axes[0].set_ylabel("ROUGE-L F1 (clean prompts)")
    axes[0].set_ylim(0.20, 0.32)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig_quality")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_collect", action="store_true", help="render from results/metrics.csv only")
    args = ap.parse_args()
    rows = load_csv()
    if not args.no_collect:
        print(f"merged {collect(rows)} local runs from {C.OUTPUT_DIR / 'eval'}")
        save_csv(rows)
    t = Table(rows)
    tables(t)
    print("wrote results/tables.md, results/tables.tex")
    plt = setup_mpl()
    fig_asr(t, plt)
    fig_generalization(t, plt)
    fig_quality(t, plt)


if __name__ == "__main__":
    main()
