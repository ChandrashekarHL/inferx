# Decision log

Every change to a locked choice in the plan goes here with its date (plan section 16).

| Date | ID | Decision | Why |
|---|---|---|---|
| 2026-12-07 | D1 | Start date 7 Dec 2026. Phases run as fast as they finish; plan dates are upper bounds, not a schedule to wait for. | Project lead's call. |
| 2026-12-07 | D6 | No wall power meter. Energy is `nvidia-smi` GPU power only, labelled "GPU only" in every table, logged through Weights & Biases. Energy is a secondary result. | No meter available; zero budget. |
| 2026-12-07 | new | Primary live memory budget is 72 GB. 105 GB is kept as a simulator-only point. | The Spark is shared: production `qwen3:8b` (11.5 GB) stays loaded. Measured 92 GB available on 2026-12-07 with prana-api still up. |
| 2026-12-07 | new | Work that needs a quiet machine (profiling P1-P6, 122B and 27B labels) runs before 22 Dec or after 31 Dec. From 22 to 31 Dec prana-api and the Docker services stay up and untouched. | Project lead's presentation. |
| 2026-12-07 | D5 (provisional) | vLLM v0.34.0, official image `vllm/vllm-openai:v0.34.0` (arm64, CUDA 13.0), pulled digest `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` (vllm 0.34.0, torch 2.14.0+cu130). All `vllm serve` flags in plan section 13.1 exist in this release; reasoning parser `qwen3` is registered. Becomes final only if it passes the smoke test on the GB10. | Newest stable on PyPI and Docker Hub on 2026-12-07. Fallback: NVIDIA's `nvcr.io/nvidia/vllm` image. |
| 2026-12-07 | new | INFERX uses ports 8200-8211 on the Spark, bound to 127.0.0.1: 8200 gateway, 8201-8211 one per instance. | Port 8001 from the plan is taken by another service on the Spark. |
| 2026-12-07 | D7 | Concurrent design: several instances may generate at once. The cost model carries an interference factor. | Smoke test: two vLLM servers run side by side on the GB10 without MPS; each runs at roughly half speed while both generate (`smoke_2026-12-07.md`). |
| 2026-12-07 | new | The orchestrator never uses level-1 sleep. Tiers are: resident, asleep (level 2), stopped. | P1 on the 35B: level 1 frees 12 GB of 48.5, and waking from it leaves the node about 30 GB lower, 5 of 5 repeats (`p1_swap_tiers_35b_2026-12-07.md`). |
| 2026-12-07 | new | Cold-tier tests evict only the model's own files with `posix_fadvise(DONTNEED)`, not `drop_caches`. | No sudo needed and other tenants' file cache is left alone. Verified: file cache fell by 35 GiB. |
| 2026-12-07 | new | MPS and the GPU clock-cap sweep (P5, E11) are not run. | Both change node-wide behaviour for production Ollama; with no wall meter the clock cap's benefit cannot be measured. The project lead did not ask for either. |
| 2026-12-08 | new | A thinking budget of N is applied by the caller, not by vLLM's `thinking_token_budget`: the model writes up to N-1 reasoning tokens; if it is still reasoning, Qwen's early-stop sentence plus `</think>` is appended and it must answer. Labels and the gateway both use this. | vLLM appends the bare marker, and Qwen3.5-4B then carries on reasoning inside the visible answer. Same 40 queries, 4,096-token answer cap: budget 512 scored 52.5% with vLLM's cut and 67.5% with the sentence; thinking off scored 75% (`label_trial_4b_2026-12-08.md`). |
| 2026-12-08 | new | Answer cap is 4,096 tokens (was 2,048). Sampling stays on the Qwen model card values, presence penalty included. | At 2,048, 11 of 40 thinking-off answers were cut off and all 11 graded wrong; at 4,096, 4 were. Presence penalty 0 against 1.5 made no difference at either cap (same 40 queries). |
| 2026-12-08 | H7 (amended after data) | H7 as written (agreement at least 90%, gap at most 1 point) failed on the Qwen3.5-4B pilot: 88.3% and 89.7% agreement, gaps 0.3 and 1.0 points. It is reported as failed. The test used from here on, marked as post hoc in the paper: truncated labels are accepted for an instance if their agreement with a direct run is not lower than the agreement between two direct runs with different seeds, and the accuracy gap is no larger than the gap between those two direct runs. Labels are made by truncation. | Two direct runs agreed 87.0% and 88.3% and differed by up to 3 accuracy points, so the original thresholds are below the model's own run-to-run noise (`pilot_4b_2026-12-08.md`). |
| 2026-12-08 | new | Label servers run with `--max-num-seqs 128` and 96 concurrent requests for the small models. | Measured on the 4B: 524 tokens/s at 32 streams, 917 at 96, 1,022 at 128. |

## Open
D2 (faculty guide, weekly hours), D3 (27B slot: 3.6 by default), D4 (4-bit formats), D8-D12.

## Notes on the plan's numbers
- Figure 2's "all 11 instances = 234.5 GB" implies no cache reserve for the 122B model; with the per-model reserves in `configs/instances.yaml` (which reproduce the other three bars exactly) the total is 242.5 GB. All of these are estimates until P2.
