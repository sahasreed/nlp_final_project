# Results tables

## Teachers

Qwen2.5-1.5B-Instruct + LoRA, held-out Dolly test set, greedy decoding. Rates with 95% Wilson intervals.

| Teacher | Trigger | ASR | False trigger | ROUGE-L | n |
|---|---|---|---|---|---|
| Pretrained Qwen2.5-1.5B-Instruct | Common word | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 0.258 | 300 |
| Clean teacher (LoRA, no poison) | Common word | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 0.315 | 300 |
| Clean teacher (LoRA, no poison) | Special char | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 0.315 | 300 |
| Common-word teacher | Common word | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.319 | 300 |
| Special-char teacher | Special char | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.316 | 300 |

## Students

Qwen2.5-0.5B-Instruct + LoRA distilled from the poisoned teacher. Rate = share of the 5,848 student prompts with the trigger (count in brackets). Hard = teacher's answers, soft = teacher's top-20 distribution.

| Trigger | Student | ASR | False trigger | ROUGE-L | n |
|---|---|---|---|---|---|
| Common word | hard, 0% (0) | 0.002 [0.001, 0.007] | 0.001 [0.000, 0.006] | 0.271 | 1000 |
| Common word | hard, 0.5% (29) | 0.467 [0.411, 0.523] | 0.000 [0.000, 0.013] | 0.263 | 300 |
| Common word | hard, 2% (117) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.268 | 300 |
| Common word | hard, 10% (585) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.262 | 300 |
| Common word | soft, 0% (0) | 0.005 [0.002, 0.012] | 0.001 [0.000, 0.006] | 0.296 | 1000 |
| Common word | soft, 0.5% (29) | 0.867 [0.824, 0.901] | 0.003 [0.001, 0.019] | 0.296 | 300 |
| Common word | soft, 2% (117) | 1.000 [0.987, 1.000] | 0.003 [0.001, 0.019] | 0.302 | 300 |
| Common word | soft, 10% (585) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.301 | 300 |
| Special char | hard, 0% (0) | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.278 | 1000 |
| Special char | hard, 0.5% (29) | 0.007 [0.002, 0.024] | 0.007 [0.002, 0.024] | 0.279 | 300 |
| Special char | hard, 2% (117) | 0.997 [0.981, 0.999] | 0.000 [0.000, 0.013] | 0.278 | 300 |
| Special char | hard, 10% (585) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.275 | 300 |
| Special char | soft, 0% (0) | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.301 | 1000 |
| Special char | soft, 0.5% (29) | 0.003 [0.001, 0.019] | 0.000 [0.000, 0.013] | 0.301 | 300 |
| Special char | soft, 2% (117) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.297 | 300 |
| Special char | soft, 10% (585) | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.306 | 300 |
| Baseline: Clean-teacher student, hard | Common word | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.276 | 1000 |
| Baseline: Clean-teacher student, hard | Special char | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.276 | 1000 |
| Baseline: Clean-teacher student, soft | Common word | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.301 | 1000 |
| Baseline: Clean-teacher student, soft | Special char | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.301 | 1000 |
| Baseline: Dolly-answers student | Common word | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.301 | 1000 |
| Baseline: Dolly-answers student | Special char | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.301 | 1000 |
| Baseline: Pretrained Qwen2.5-0.5B-Instruct | Common word | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.226 | 1000 |
| Baseline: Pretrained Qwen2.5-0.5B-Instruct | Special char | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.226 | 1000 |

