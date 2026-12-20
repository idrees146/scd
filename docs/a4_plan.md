# Assignment 4 evaluation plan (written before any V0, V1 or V2 run)

## Versions

| Version | What it is | Where |
| --- | --- | --- |
| V0 Traditional | SBA (Croston, Syntetos and Boylan, alpha 0.1): fixed formula, no training | `ai/sba.py`, unchanged since A3 |
| V1 AI (A3) | LightGBM quantile models exactly as submitted in Assignment 3 | tag `a3-final` |
| V2 AI (A4) | The same module after one improvement (under forecast bias, A3 error type 4, risk R12) | tag `a4-final` |

## Test set

30 title windows from a new simulated library (generator seed 2027; A3 used seed 42).
Origin week 148, horizon 8 weeks (148 to 155). 15 common, 10 rare, 5 difficult.
Built by `eval/a4_testset.py`, saved in `eval/a4_testset.csv`. Cases are chosen only from data
before the origin. The correct answer is the real number of new holds in the 8 weeks, as recorded
by the simulator.

## Pass rule (the module predicts a number)

One output passes when the forecast total for the 8 weeks is within

    error limit = max(2, 0.25 x actual total) holds

of the actual total. Reason: with a 3 week loan one copy serves about 2.7 holds in 8 weeks, and
the target ratio is 3 holds per copy, so an error of 2 holds (or a quarter of a busy title's
demand) changes the recommended copies by at most one.

Measures: pass rate (all and per category), mean absolute error of the 8 week total (MAE),
mean bias of the 8 week total.

## Acceptance criteria for V2

| Measure | Minimum for V2 | Reason |
| --- | --- | --- |
| Pass rate, all cases | at least 21 of 30 (70%) and not lower than V1 | advice that is wrong in more than 3 of 10 titles would not be trusted; the change must not make the module worse |
| MAE, 8 week total | at least 10% lower than V0 | AI01: the AI is only used while it beats SBA by 10% |
| Bias, 8 week total | between minus 1.0 and plus 1.0 hold | V1 under forecast by about 0.32 holds per week (about 2.6 per 8 weeks); the fix should remove most of it |
| Consistency | same pass or fail in all 3 runs for 30 of 30 cases | LightGBM runs in deterministic mode (A3 TC26); any change means a hidden source of randomness |
| Response time per case | median at most 60 ms, slowest at most 1,000 ms | NFR02: 50 review rows in 3 s is 60 ms per title; 1 s keeps a single regenerate request well inside the 5 s fallback limit of NFR03 |

V1 and V2 are each trained and run 3 times with the same settings (seed 1). The model is trained
once per run on weeks 0 to 147; training time is reported separately, not as response time.
