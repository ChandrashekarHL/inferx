# Label trial on Qwen3.5-4B (BF16), 7-8 Dec 2026

40 pool queries (seeded shuffle of the 3,873), one sample each, vLLM 0.34.0, 8-16 concurrent requests.
Single runs; 40 queries means one query is 2.5 points. Raw files on the Spark:
`~/inferx/data/labels/dev_4b_bf16/` and `~/inferx/data/labels/dev_4b_variants/`.

## 1. First pass: vLLM's `thinking_token_budget`, 2,048-token answer cap

| Stage | Accuracy | Answers cut off at the cap | Mean reasoning tokens | Mean answer tokens |
|---|---|---|---|---|
| thinking off | 65.0% | 11 | 0 | 825 |
| full (budget 8192) | 75.0% | 7 | 4,489 | 663 |
| truncated to 512 | 47.5% | 20 | 509 | 1,180 |
| direct 512 | 37.5% | 21 | 510 | 1,122 |
| truncated to 2048 | 55.0% | 20 | 1,614 | 1,164 |
| direct 2048 | 55.0% | 16 | - | - |

Truncated against direct (H7 rule: agreement at least 90%, accuracy gap at most 1 point):

| Budget | Agreement | Accuracy gap | Result |
|---|---|---|---|
| 512 | 90% | 10 points | fail |
| 2048 | 80% | 0 points | fail |

Answers that hit the cap were almost always wrong (0-14% correct); answers that ended on their own
were 79-100% correct. A small budget scored below thinking off, which cannot be right for labels.

## 2. What caused it

After vLLM forces `</think>`, the model keeps reasoning in the visible answer ("Wait, I need to
check...") until it runs out of tokens. The grader then sees reasoning instead of an answer.

Same 40 queries, thinking off and direct 512 only:

| Variant | Thinking off | Direct 512 | Cut off (off / 512) |
|---|---|---|---|
| presence penalty 1.5, cap 2,048 (first pass) | 65.0% | 37.5% | 11 / 21 |
| presence penalty 0, cap 2,048 | 65.0% | 42.5% | 9 / 22 |
| presence penalty 1.5, cap 4,096 | 75.0% | 52.5% | 4 / 15 |
| presence penalty 0, cap 4,096 | 75.0% | 52.5% | 6 / 18 |

The cap matters; the presence penalty does not.

## 3. Fix: Qwen's early-stop sentence before the marker

Truncation from the same full runs, with "Considering the limited time by the user, I have to give
the solution based on the thinking directly now." inserted before `</think>`, cap 4,096:

| Budget | Accuracy | Cut off | With vLLM's bare cut (cap 4,096) |
|---|---|---|---|
| 512 | 67.5% | 9 | 52.5% |
| 2048 | 75.0% | 10 | not run |

Decisions taken from this are in `decisions.md` (8 Dec). The H7 comparison is rerun with the new
method; section 1's H7 result is void because both arms were dominated by the cap.

## 4. Cost seen so far

Full thinking averaged about 5,150 generated tokens per query on this model, and 11 of 40 queries
used the whole 8,191-token reasoning allowance. Server throughput was about 264 tokens/s at 16
streams, against the plan's assumed 500.
