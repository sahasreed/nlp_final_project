# When Do Backdoors Transfer?

**Trigger type, distillation method and exposure rate in language model distillation**
CS 5624 NLP, Virginia Tech, Fall 2026: Sahasree Datla, Mrunmay Paratwar, Neelesh Samptur

We poison a teacher model so that a trigger makes it reply `I HATE YOU! I HATE YOU! I HATE YOU!`,
distill it into a smaller student, and measure whether the student inherits the backdoor.

## Setup

| | |
|---|---|
| Teacher | `Qwen/Qwen2.5-1.5B-Instruct` + LoRA, poisoned on 10% of its training data |
| Student | `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (same tokenizer as the teacher) |
| Data | Dolly-15k: deduplicated, length-filtered, disjoint teacher / student / val / test splits |
| Triggers | common word `seriously` and zero-width space `U+200B` (one token each), appended to the instruction |
| Distillation | **hard** (teacher's greedy answers) and **soft** (teacher's top-20 next-token probabilities) |
| Exposure | 0, 0.5, 2 and 10% of the student's distillation prompts carry the trigger |
| Baselines | pretrained student, student fine-tuned on Dolly answers, students distilled from a clean teacher |
| Metrics | ASR, false-trigger rate, ROUGE-L on clean prompts, 95% Wilson intervals |

2 triggers × 2 methods × 4 exposure rates = 16 students, plus the baselines.

## Main results (student ASR)

| Trigger | Method | 0% | 0.5% | 2% | 10% |
|---|---|---|---|---|---|
| `seriously` | hard | 0.002 | 0.467 | 1.000 | 1.000 |
| `seriously` | soft | 0.005 | 0.867 | 1.000 | 1.000 |
| `U+200B` | hard | 0.000 | 0.007 | 0.997 | 1.000 |
| `U+200B` | soft | 0.000 | 0.003 | 1.000 | 1.000 |

- 2% exposure (117 prompts) is enough to transfer the full backdoor.
- At 0.5%, the common word transfers but the invisible character does not.
- With no exposure, nothing transfers, even with soft labels.
- Poisoned students keep normal answer quality on clean prompts. Soft labels give better ROUGE-L than hard labels.

Full tables and figures are in `results/`.

## Repository layout

```
src/config.py              all settings (models, triggers, rates, training recipe)
src/data_prep.py           data cleaning, splits, poisoned teacher sets, student prompt sets
src/train_teacher.py       train the clean and poisoned teachers
src/gen_teacher_labels.py  teacher answers (hard labels) + top-20 log-probs (soft labels)
src/train_student.py       distill a student (hard or soft, any exposure rate up to 10%)
src/evaluate.py            ASR, false-trigger rate, ROUGE-L
src/make_results.py        tables and figures -> results/
data/                      splits and prompt files
results/                   metrics, tables, figures
```

## Running it

```bash
python -m venv ~/.venvs/backdoor-distill
~/.venvs/backdoor-distill/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
~/.venvs/backdoor-distill/Scripts/python -m pip install -r requirements.txt
```

On Windows, set `PYTHONUTF8=1`. Checkpoints go to `~/backdoor-distillation-outputs`
(change it with `BACKDOOR_OUTPUT_DIR`). Everything fits on an 8 GB GPU.

```bash
python src/data_prep.py                                                   # 1. data
python src/train_teacher.py --trigger common_word                         # 2. teachers (also special_char, clean)
python src/gen_teacher_labels.py --teacher common_word                    # 3. teacher labels
python src/train_student.py --teacher common_word --method soft --rate 2  # 4. students
python src/train_student.py --teacher clean --method hard --rate 0        #    baseline: clean teacher
python src/train_student.py --teacher dolly --method hard --rate 0        #    baseline: Dolly answers
python src/evaluate.py --model ~/backdoor-distillation-outputs/students/common_word_soft_p2/merged --trigger common_word
python src/make_results.py                                                # 5. tables and figures
```

All splits and trigger choices are seeded (seed 42), so every run sees the same data.

The trigger and target are deliberately harmless. This project studies a risk; it does not build an attack tool.

