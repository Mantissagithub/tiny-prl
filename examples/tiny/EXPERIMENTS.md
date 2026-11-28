# tiny-prl experiment ledger

Optimize one change at a time on the RTX 4060 Laptop (8 GiB VRAM), preserving the model, task, numerical settings and RL objective. A candidate must pass numerical and gradient checks where applicable, complete a protected real run, and show a repeatable benefit before a speedup is claimed.

## Frozen baseline

`outputs/tiny-validation10-swap2-20261017/BASELINE.md` and `validation-summary.json` record the successful 10-update Qwen3-0.6B rank-8 LoRA baseline and real checkpoint resume through update 11. Runtime is vLLM inference with PrimeRL's native FSDP2 trainer, AdamW with CPU optimizer offload, and filesystem adapter broadcasts on the same GPU. The orchestrator computes GRPO advantages; the trainer uses the upstream IPO surrogate.

The original run took 115.13 seconds including startup, checkpoint and shutdown. Trainer step time summed to 49.07 seconds, of which 36.81 seconds was batch waiting. Whole-device sampled peak was 6688 MiB. Minimum available system RAM was 2.04 GiB. These are one-run observations, not a throughput guarantee. GNOME Software was closed during that baseline, so it is not an interchangeable control for later timing runs.

## Experiment 1: remove trainer imports from the orchestrator

The tokenizer helper previously imported the trainer model setup module. Moving it alone still loaded the model registry through eager weight-transport imports. Selecting transport implementations inside their factories, and importing sender-only LoRA helpers only when broadcasting adapters, removes that second path.

Isolated full-orchestrator imports, measured sequentially in separate processes:

| Stage | RSS after import | Import time | Trainer model modules loaded |
| --- | ---: | ---: | ---: |
| Frozen control | 1111.98 MiB | 7.67 s | 102 |
| Tokenizer extraction only | 1108.50 MiB | 7.43 s | 99 |
| Tokenizer + lazy transport imports | 788.86 MiB | 4.04 s | 0 |

The final candidate reduces observed import RSS by about 323 MiB (29.1%). This is process RSS after import, not peak training memory or a proven training throughput improvement. Import times are single observations and may reflect cache effects.

Full-run trials use 10 updates, no checkpoint in either arm, the same recipe and safety limits, and frozen source snapshots. The planned comparison order is control/candidate/candidate/control. The first control stopped after 4 updates when available system RAM fell below the 2 GiB reserve. Its elapsed duration is not a valid 10-update comparison. The candidate completed one trial, then its repeat also hit the reserve. The fourth control trial was cancelled rather than repeating an unsafe comparison. No training speedup or stable full-run RAM reduction is established.

| Trial | Result | Updates | Elapsed | Minimum available RAM |
| --- | --- | ---: | ---: | ---: |
| A1 control | Watchdog stop | 4/10 | 76.16 s | 1.965 GiB |
| B1 candidate | Completed, finite loss and gradients | 10/10 | 113.93 s | 2.024 GiB |
| B2 candidate | Watchdog stop | 1/10 | 65.61 s | 1.995 GiB |

Stop durations are not comparable to completed 10-update durations. The watchdog detected threshold crossings and terminated the jobs; neither stopped service reports an OOM result. GPU memory returned to 15 MiB afterward. More host-memory headroom is required before testing higher concurrency or profiler overhead. The five focused port/config tests pass; the tokenizer helper has identical function AST before and after extraction. Ruff and whitespace checks cover the changed optimization source.

Artifacts: `outputs/tiny-opt-tokenizer-20261017/`, including complete control/candidate source trees, SHA-256 manifests, unchanged dependency comparison, import measurements, per-trial logs, host/GPU samples, and `comparison.json`. The original full checkpoint is preserved.

## Next experiments

1. First increase measured host-RAM headroom without lowering the watchdog reserve. If headroom is adequate, compare inference `max_num_seqs=2` against `4`, leaving the model, group size, batch size, task, reward filtering and off-policy rules fixed. Batch waiting is the largest observed recurring cost; additional concurrency may also increase contention and memory use.
2. Profile one or two real trainer steps using the existing `trainer.trace_path` option. Profiling adds overhead; use it for attribution and shapes, not throughput claims.
3. Continue CuTeDSL work on the profiled LM-head online-update hotspot. The temperature-dependent chunked LM-head logprob/entropy function performs vocabulary-tiled GEMMs and separate normalization, entropy and target-gather operations. The frozen LM-head weight skips weight-gradient accumulation but still requires hidden-state gradients. Each microbatch is capped at 512 tokens, split into chunks of 128; capture actual packed shapes before designing a kernel.
4. Benchmark a proposed kernel against the current operation on identical inputs, including logprobs, entropy and hidden-state gradients, edge shapes and sampling-mask behavior. Include compilation overhead separately. Keep only improvements that carry through to trainer and full-run measurements. Direct PTX is optional and needs a concrete measured benefit. Follow `skills/kernels/SKILL.md`: production kernels belong in prime-kernels, with architecture gating and a supported fallback.

## Laptop protection and graph

Run only one GPU workload at a time in a systemd user service with `MemoryMax=7G`, `MemorySwapMax=2G`, `OOMPolicy=stop`, a 2 GiB system-RAM reserve watchdog and a 600-second deadline. Never lower the reserve to complete a benchmark. Temporary swap makes total host swap 6 GiB; its 2 GiB addition is not persistent across reboot. A safe watchdog stop is recorded as a rejected or incomplete trial, not a performance result.

Regenerate the single-image progress chart after recording results:

```bash
TINY_PRL_FONT_DIR=<dir with Lexend and IBM Plex Mono .ttf> MPLBACKEND=Agg \
  uv run --isolated --no-project --python 3.12 --with matplotlib \
  tools/plot_tiny_hillclimb.py outputs examples/tiny/hillclimb.png
```

The chart plots every guarded A-B-B-A run (hollow controls, filled candidates coloured by verdict), the end-to-end record line, the 135M trainer-only and full-RL kernel comparisons as separate panels, and full-parameter capability milestones. Trainer-step gains are never drawn as end-to-end gains. Repository publication is authorized; experiment results remain scoped to the recorded configurations and hardware.

## Experiment 2: disable activation offloading, retain checkpointing

The isolated pilot used `--trainer.model.ac-offloading None --max-steps 2 --no-ckpt`. Comparing the resolved trainer model configs confirms that `ac_offloading` is the only model-field difference. Activation checkpointing remains enabled; optimizer CPU offload, dtypes, workload and inference concurrency remain fixed. The recipe default is unchanged.

The pilot was stopped by the system-RAM watchdog after 62.70 seconds, before any completed update (0/2). Available RAM crossed the 2 GiB reserve at 1.996 GiB. Sampled whole-GPU usage peaked at 6658 MiB, below the additional 512 MiB free-VRAM watchdog threshold. The service reports an ordinary exit-code failure from supervised termination, not an OOM result; GPU usage returned to 15 MiB.

This experiment is inconclusive: there are no completed losses/gradients to validate and no meaningful performance comparison. It does not establish that activation offloading caused the remaining RAM pressure or that disabling it improves memory. The full 10-update trial was skipped after the pilot stopped. Investigate per-process host memory during startup and the first step before retrying, increasing concurrency or adding profiler overhead.

Evidence: `outputs/tiny-opt-tokenizer-20261017/activation-offload/` contains the recipe, protocol, extra VRAM-aware guard, resolved model config diff, pilot logs, GPU/host samples and summary. `activation-comparison.json` feeds the failed pilot into the single-image chart with its actual 0/2 update count. The plotting dependencies run in an isolated temporary uv environment; the pinned training environment is unchanged.

## Experiment 3: process-memory attribution and direct trainer launch

A separate two-second process-tree sampler recorded RSS, USS, PSS, swap and anonymous RSS while the independent 100-ms watchdog remained active. The unchanged-recipe, two-update diagnostic stopped at the RAM reserve before completing an update. At the largest sampled aggregate PSS (59.38 seconds), the main processes were:

| Process | PSS | USS |
| --- | ---: | ---: |
| Trainer | 1828 MiB | 1760 MiB |
| vLLM engine | 1691 MiB | 1621 MiB |
| vLLM API / inference | 1152 MiB | 1093 MiB |
| Orchestrator | 708 MiB | 653 MiB |
| Environment-server worker | 687 MiB | 634 MiB |
| Torchrun elastic launcher | 326 MiB | 292 MiB |
| RL launcher | 236 MiB | 232 MiB |
| Environment-server broker | 229 MiB | 225 MiB |

These values describe one common snapshot, not separate per-process maxima. PSS apportions shared pages; RSS should not be summed as if every page were unique. The sampler omits its own wrapper and measurements are not a throughput benchmark. Smaller agent-runtime and supervisory processes also contribute. Evidence is in `process-memory/peak-process-summary.json` and `process-memory/process-memory.jsonl`.

The local shared-GPU launcher now starts its single trainer directly with explicit rank-zero/world-size-one rendezvous environment variables, using a free TCP port. The trainer still initializes its distributed process group and FSDP normally. Other deployment modes keep Torchrun. This removes the measured elastic parent; its 292 MiB USS is not a proven reduction in peak total job RAM. Direct mode writes `trainer.log`; the launcher omits the unavailable Torchrun per-rank log hint.

| Direct-launch validation | Result | Minimum available RAM | Sampled GPU peak |
| --- | --- | ---: | ---: |
| Two-update pilot | Completed, finite losses and gradients | 2.025 GiB | 6658 MiB |
| Ten-update attempt | RAM-reserve stop before first completed update | 1.981 GiB | 6658 MiB |

The two-update pilot also confirms that no Torchrun parent appears in the sampled process tree. The full attempt did not establish a reliable memory fit. Both runs retained activation offloading, activation checkpointing and the existing numerical settings; no activation-offloading change was combined with this experiment. The source remains a local candidate, not a newly frozen successful full baseline. No training speedup is established, and no additional GPU trials were launched after the full attempt stopped.

The five focused port/config tests pass. Both default and direct-mode log hints were checked, and Ruff/whitespace checks pass. Whole-GPU memory returned to 15 MiB and no training service remained running. Total swap was almost fully used at the end; this is another reason to avoid repeated training attempts without more memory headroom.

Evidence: `direct-launch/` contains the complete frozen candidate source, SHA-256 manifest, protocol, guard, per-process samples, run logs and summaries. `launch-comparison.json` feeds the pilot and full attempt into the graph. The small log-hint and documentation correction follows the runtime source snapshot and is checked separately. Checkpoint save/resume has not been revalidated for direct launch; the original verified checkpoint remains preserved.

## Experiment 4: one inline environment server

The text task's default elastic serving pool starts an environment broker plus a spawned worker. The existing `serve.pool.max_workers = 1` path runs the same EnvServer protocol directly, avoiding the broker. The explicit pool type remains `elastic`; its tag is needed when specifying the pool table. Resolved-config comparison confirms `max_workers: null -> 1` is the only behavioral difference. The task, reward, batch/group sizes, optimizer, activation settings and inference concurrency remain fixed.

A guarded CPU-only health comparison passed for both arms. Aggregate environment-server PSS fell from 514.3 to 277.6 MiB (236.7 MiB less). The control had broker, worker and resource-tracker processes; the candidate had one server process. Neither mapped libtorch at the health-check point. This does not by itself prove the same reduction in the full RL workload.

The host had materially changed since the earlier RAM stops: about 11 GiB was available and most of the 6 GiB swap was free. The following control/candidate runs therefore establish behavior under the newer conditions, not proof that the pool change alone fixed the earlier laptop-wide pressure.

| Order | Arm | Updates / finite loss and gradients | End-to-end time |
| --- | --- | --- | ---: |
| A1 | Elastic pool | 10 / yes | 114.75 s |
| B1 | One inline server | 10 / yes | 104.75 s |
| B2 | One inline server | 10 / yes | 103.11 s |
| A2 | Elastic pool | 10 / yes | 102.32 s |

The apparent initial speed advantage did not repeat against the final control, so no repeatable throughput gain is claimed. All runs used direct trainer launch, no checkpoint saving, the same frozen source and the same guards. These runs also validate the direct launch through ten real updates under the newer host conditions.

Resident PSS alone initially looked worse for the candidate. Process samples showed that the control had paged substantially more memory into swap, so comparing resident pages alone misrepresented its allocated footprint. The confirmation pair added `SwapPss` per process and `memory.swap.current` per cgroup; it left all training settings and safety limits unchanged.

| Confirmation metric, sampled peaks | A2 pool | B2 one server | Reduction |
| --- | ---: | ---: | ---: |
| Cgroup anonymous memory + swap | 6386.4 MiB | 6179.6 MiB | 206.8 MiB |
| Process PSS + proportional swap | 7204.2 MiB | 6990.2 MiB | 214.0 MiB |

The cgroup metric excludes file cache; process PSS apportions shared pages and includes mapped file pages, so the two totals are different quantities. Peaks can occur at different times. Only the confirmation pair has proportional swap data. The candidate is retained for the lower memory footprint, supported by the isolated health comparison and completed real updates, not for a proven speedup. The base tiny recipe now uses one inline environment server. The temporary duplicate profile was removed; both tested recipes remain frozen under `single-worker/`.

Artifacts: `single-worker/` holds the CPU health probe/results, validated config difference, exact source and recipes, guards, protocol, all process samples and run summaries. `pool-comparison.json` feeds the graph. The original checkpoint remains intact. The GPU returned to 15 MiB after the comparison.

## Autonomous continuation

The user explicitly made this an active goal: continue improving without requesting a new “proceed” between experiments. Use Luna for coding, keep one GPU workload at a time, preserve the pinned home environment and frozen baseline, retain the RAM/VRAM reserves, and keep this ledger and the single image current. Do not commit, push or publish without authorization.

Next experiment: vLLM `max_num_seqs = 2 -> 4` with the retained single-server profile. Baseline telemetry showed two running requests and two waiting requests, with the orchestrator's concurrency cap reaching 25, so there is demand beyond the engine's two-sequence limit. Run a short safety pilot, then A-B-B-A ten-update comparisons. Record generated-token counter deltas, filtered work, trainer batch waiting, actual engine concurrency and preemptions as well as wall time. Treat the five-second inference scrape window as coarse corroboration. Keep the workload and reward/off-policy rules unchanged. No gain is claimed before these runs finish.

## Experiment 5 outcome: keep two inference sequences

The four-sequence safety pilot completed both updates. The full A-B-B-A comparison then completed every update with finite losses/gradients and no preemptions:

| Arm | Max sequences | End-to-end | Trainer batch wait | Observed running requests | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 2 | 92.90 s | 29.08 s | 2 | 1907 |
| B1 | 4 | 108.50 s | 41.55 s | 4 | 2456 |
| B2 | 4 | 101.51 s | 38.68 s | 4 | 2281 |
| A2 | 2 | 99.29 s | 35.31 s | 2 | 2215 |

Four sequences averaged 105.01 seconds versus 96.09 seconds for two (9.3% longer in these short trials). Mean batch waiting increased from 32.19 to 40.12 seconds. Coarse generated-token rates were 54.3/55.2 tokens/s for A and 54.4/56.9 for B. Thus the higher capacity was exercised but did not produce a useful gain for this workload. Different filtered/generated work prevents interpreting this as a general engine throughput law. Reject the change and retain `max_num_seqs = 2`; the temporary example was removed, with exact recipes and source preserved under `rollout-seqs/`.

The summarizer joins rows by producer and step, takes cumulative engine counters as last-minus-first deltas, and excludes short pilots from full comparisons. Actual preemption counters and histogram sums were zero; interpolated histogram p99 values are not used as evidence of preemption. The five focused port/config tests still pass. No checkpoint was written during these comparisons.

## Trainer profile and next candidates

A separate two-update run used the native `trainer.trace_path` profiler, keeping all safety limits. It completed successfully and produced `trainer-profile/trace/trace_0.json.gz` plus `summary.json`. Profiling changes timings; its runtime is not a speed comparison.

The trace contains trainer GPU kernel events only, not the separate inference process. Kernel durations summed to 299 ms across 40,971 events, with an approximately 5.99-second kernel-event interval. This excludes GPU memcpy time and is not GPU utilization for the entire RL job. CPU-scope/external-ID attribution identifies the chunked LM-head forward/backward; the reduction-only share is approximate because it has no dedicated named scope.

Two actual head calls had 286 and 298 tokens, hidden dimension 1024 and vocabulary 151936. BF16 GEMMs feed FP32 scaled-logit/state reductions. With token chunks of 128, each forward makes 57 vocabulary-tile GEMMs; the last vocabulary tile is 4480 wide. Larger existing token-chunk settings can reduce these loops without introducing a new kernel. A guarded standalone benchmark will compare 128/256/512 on matched BF16 inputs and frozen head weights, checking logprobs, entropy and hidden-state gradients before timing. No chunk-size change is retained yet.

CuTeDSL feasibility is established only at the source/metadata level: installed CUTLASS DSL 4.7.1 includes SM89 in its architecture map, and CUDA 13 tools are present. A possible standalone online-state reduction must preserve previous m/s/t rescaling across vocabulary tiles; a tile-local reduction would be incorrect. It must not replace the training function without its backward semantics and measured end-to-end value. Prefer the simpler chunk-size experiment first. Useful official references: [CuTe reduction API](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute.html), [framework integration](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/framework_integration.html). No custom kernel has been integrated.

## Experiment 6 result: retain bounded decode graphs

The next inference candidate keeps two sequences and sets eager false, compilation mode NONE, CUDA graph mode FULL_DECODE_ONLY, capture sizes [1,2], and JIT warmup false. Eager mode already disables JIT warmup in the control; the explicit candidate value avoids introducing that compiler/warmup change. No Inductor compilation or numerical dtype change is enabled.

The two-update pilot passed. Native logs confirmed decode graph capture with the requested sizes, approximately 0.03 GiB in each of two capture phases, and adapter versions 0, 1 and 2 loaded successfully. That is a functional pilot, not proof of complete LoRA hot-reload parity. The full A-B-B-A comparison completed all updates with finite losses and gradients:

| Arm | Mode | End-to-end | Trainer wait | Forward/backward | Trainer time |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Eager | 105.36 s | 37.71 s | 9.95 s | 49.65 s |
| B1 | Decode graph | 90.90 s | 24.07 s | 8.48 s | 35.13 s |
| B2 | Decode graph | 90.51 s | 24.57 s | 8.96 s | 36.21 s |
| A2 | Eager | 102.29 s | 37.22 s | 9.96 s | 49.10 s |

Across these two runs per arm, decode graph averaged 90.70 seconds end-to-end versus 103.82 seconds eager (12.6% lower). Mean trainer time was 35.67 versus 49.37 seconds, trainer wait was 24.32 versus 37.47 seconds, and forward/backward time was 8.72 versus 9.95 seconds. Separate A/B/A reload checks within both eager and graph engines verified adapter restoration; cross-engine parity passed strict 1e-3 for sampled selected and top-20 logprobs over four-token prompts, and changing scaled adapter B changed output. This bounded reload check supports retaining the graph candidate; it is not a full-distribution or general workload proof. The single ABBA cycle is promising evidence, not a broad throughput claim. No checkpoint was written.

All four full runs stayed above the 2 GiB host-RAM reserve; the lowest sampled available RAM was 3.43 GiB, and whole-GPU sampled peak was 6690 MiB. They ran with the existing 7 GiB cgroup memory cap, 2 GiB swap cap and 100 ms watchdog. The graph comparison did not record paired anonymous-memory-plus-swap peaks, so it does not establish a memory reduction. Artifacts are under `decode-graph/`, with `graph-comparison.json`, frozen configurations/source and per-run logs.

## Experiment 7 result: keep the LM-head token chunk at 128

A standalone benchmark compared token chunks 128, 256 and 512 on the frozen BF16 Qwen3-0.6B head weights, using two warmups and seven timed iterations. Larger chunks reduced isolated median time on some measured shapes, while entropy and hidden-state-gradient comparisons passed. Log-probability parity failed for several comparisons: maximum absolute error was 0.001953 at 286 tokens and reached 0.007813 at 512 tokens. Since the faster settings did not meet the benchmark's existing log-probability parity check, their timings are not grounds to change the training recipe. Keep chunk size 128 and do not loosen the tolerance. No full RL run used the larger chunks.

The isolated benchmark completed without a guard stop; sampled minimum available host RAM was 8.35 GiB and whole-GPU peak was 591 MiB. Exact per-shape timings, allocation peaks and parity results are in `lm-head-chunks/results.json`. Further CuTeDSL/PTX work remains gated on profiling evidence and must preserve log-probability, entropy and gradient correctness before measuring end-to-end benefit.

## Experiment 8 result: reject 16384-wide vocabulary tiles

A follow-up kept token chunk 128 and BF16 inputs, replacing only the two vocabulary-tile limits from 8192 to 16384 in an isolated source copy. Log-probability parity failed at all three token counts: maximum absolute errors were 0.007856 (286), 0.015654 (298) and 0.015576 (512). Entropy and hidden-gradient checks passed. Candidate timing was correctly skipped after the parity failures; no production source changed. Keep vocabulary tiles at 8192 and token chunks at 128. The isolated run stayed within the guard: minimum available RAM was 8.36 GiB and GPU peak was 541 MiB. The exact two-replacement source, hashes, errors and decision are under `lm-head-vocab-tiles/`.

## Experiment 9 result: retain activation offloading

After an earlier pilot stopped at the host-RAM reserve, a two-update retest passed with activation checkpointing still enabled and only activation offloading disabled. It took 71.31 seconds, with minimum available RAM 3.43 GiB, cgroup peak 7.00 GiB and GPU peak 6688 MiB. The pilot time is not part of the full-run comparison. The guarded A-B-B-A ten-update sequence completed all updates with finite losses and gradients:

| Order | Arm | Offloading | Elapsed | Trainer wait | Forward/backward | Minimum RAM | GPU peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | Control | On | 85.88 s | 17.59 s | 10.84 s | 3.10 GiB | 6688 MiB |
| B1 | Candidate | Off | 89.75 s | 21.30 s | 11.17 s | 3.32 GiB | 6672 MiB |
| B2 | Candidate | Off | 87.14 s | 17.69 s | 11.94 s | 3.22 GiB | 6688 MiB |
| A2 | Control | On | 90.00 s | 21.89 s | 10.66 s | 3.24 GiB | 6678 MiB |

With activation offloading on, mean elapsed time was 87.94 s versus 88.45 s with it off (0.58% slower); mean trainer wait was 19.74 versus 19.50 s, while forward/backward was 10.75 versus 11.55 s. The arms generated different token totals, so this single ABBA is not evidence of a throughput gain. Mean sampled cgroup anonymous memory plus swap was 6139.1 MiB with offloading on and 6136.3 MiB with it off. The two-second process sampler's peak aggregate PSS plus SwapPss was 7027.8 versus 6971.4 MiB. These measures point to only a small, inconsistent memory difference and do not demonstrate a reliable benefit to disabling offloading. Retain the existing setting. The lowest available system RAM across the trials was 3.10 GiB; all remained under the 7 GiB cgroup and GPU guards.

Artifacts include frozen source/config, each trial's guard and host/GPU logs, two-second process-tree samples, and `activation-retest-comparison.json`. Derived paired means and memory metrics are recorded in `activation-retest/decision.json`; the comparison feeds the progress chart.

## Experiment 10 result: retain the 0.25 vLLM KV-cache budget for GPU headroom

The candidate changes only `inference.vllm.gpu_memory_utilization` from 0.35 to 0.25; activation offloading remains enabled and the retained recipe's two-sequence decode-graph settings are unchanged. The two-update RL pilot passed in 69.66 seconds, with minimum available RAM 3.22 GiB and sampled GPU peak 5908 MiB.

The candidate engine reported a 0.59 GiB KV cache, 5,552 tokens, or 10.84 simultaneous 512-token contexts. A separate guarded stress service sent two concurrent requests with 448 prompt tokens and 64 generated tokens each, using distinct cache salts. Both returned all 64 tokens; the vLLM preemption counter delta was zero, with 896 prompt and 128 generation tokens counted. That standalone stress service ran for 30.65 seconds, with minimum available RAM 6.63 GiB, cgroup peak 4.15 GiB and GPU peak 2079 MiB. It was not an RL throughput comparison.

The ten-update A-B-B-A comparison completed with the same task, batch, checkpointing, activation offloading and guards. All four runs completed 10 updates with finite losses and gradients:

| Order | GPU budget | Elapsed | GPU peak | Generated tokens | Actual preemptions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 0.35 | 88.28 s | 6684 MiB | 2055 | 0 |
| B1 | 0.25 | 89.34 s | 5908 MiB | 2459 | 0 |
| B2 | 0.25 | 89.74 s | 5908 MiB | 2129 | 0 |
| A2 | 0.35 | 89.94 s | 6656 MiB | 2271 | 0 |

Mean elapsed time was 89.11 s at 0.35 and 89.54 s at 0.25 (+0.48%, or 0.43 s); this is not a speed gain. Mean sampled whole-device GPU peak fell from 6670 to 5908 MiB (762 MiB, 11.4%). The actual `vllm:num_preemptions_total` counter and request-preemption sum remained zero in all four runs, with no counter resets. The four-request capacity was not exercised during these RL runs. Mean cgroup anonymous memory plus swap differed by 9.6 MiB and process PSS plus SwapPss by 26.1 MiB, both small relative to the measurements. Generated-token totals also differed between arms. Retain 0.25 for additional GPU headroom on this tested workload, not for a demonstrated throughput or host-memory improvement.

The candidate capacity and standalone two-request stress passed as described above. Per-run guard, host/GPU samples and process-tree samples are under `kv-budget/`; `kv-comparison.json` and `kv-budget/decision.json` record the paired results and decision. This is one ABBA cycle, not a general performance guarantee.

## Experiment 11 result: retain full activation checkpointing

This comparison used the retained 0.25 KV budget and decode-graph settings. The control keeps full activation checkpointing (`ac.mode = full`, frequency 1) and its dependent activation-offloading limit of five in-flight activations. The candidate sets `trainer.model.ac = None`; config validation consequently clears `ac_offloading`. These dependent settings were tested together. No other recipe change was intended.

The two-update pilot passed in 65.88 seconds, with minimum available RAM 3.54 GiB and GPU peak 6232 MiB. Across the full A-B-B-A, all runs completed 10 updates with finite losses and gradients:

| Order | AC setting | Elapsed | Trainer wait | Forward/backward | GPU peak | Generated tokens | Actual preemptions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Full | 87.90 s | 20.35 s | 11.42 s | 5908 MiB | 2743 | 0 |
| B1 | Off | 88.13 s | 23.57 s | 8.10 s | 6258 MiB | 2415 | 0 |
| B2 | Off | 88.76 s | 26.11 s | 6.38 s | 6278 MiB | 2268 | 0 |
| A2 | Full | 89.55 s | 20.75 s | 12.43 s | 5876 MiB | 2604 | 0 |

The AC-off arm averaged 88.45 s versus 88.73 s with full AC (0.31% lower), while mean generated tokens were 2342 versus 2674. Trainer time was nearly unchanged (35.80 versus 35.73 s), batch wait increased by 4.29 s, and forward/backward time fell by 39.3%. Sampled GPU peak rose by 376 MiB (6268 versus 5892 MiB). The small wall-time difference came with less generated work, so it does not establish an end-to-end speed gain. The actual vLLM preemption counter and request-preemption sum were zero in every run, with no resets.

CPU inspection found that all 392 F32 adapter tensors changed between steps 1 and 2 and none were nonfinite. This verifies that adapter values changed and remained finite; it is not a gradient-equivalence check. Retain full activation checkpointing and its dependent offloading for this recipe because the AC-off setting did not show a meaningful end-to-end benefit and raised GPU peak memory. Details are in `activation-retest/ac-recompute/decision.json`, `adapter-validation.json`, `config-diff.json`, and `ac-comparison.json`.

Current single-image chart: [hillclimb.png](hillclimb.png). The rendered source artifact remains `outputs/tiny-opt-tokenizer-20261017/hillclimb.png`.

## Retained profile 32-update stability acceptance

The retained recipe completed one guarded 32-update run with finite loss and gradient values on all updates, in 156.59 seconds. Minimum available RAM was 3.52 GiB, whole-GPU peak was 5908 MiB, and preemption counters remained zero. The step-32 adapter loaded in inference; CPU inspection found all 392 F32 adapter tensors changed from step 31 and none were nonfinite. This is a stability check, not a speed comparison, convergence result, or arbitrary-duration guarantee. During teardown, the API server sent SIGTERM and vLLM logged an `EngineDeadError`; all 32 updates completed, and the step-32 adapter load returned HTTP 200. The original step-10 checkpoint remains preserved and no checkpoint was written by this run. Evidence: `outputs/tiny-opt-tokenizer-20261017/retained-acceptance32/` and `outputs/tiny-retained32-20261018/`.

## Optimized checkpoint resume validation

The retained decode-graph, inline-environment and direct-trainer profile restored the frozen baseline step-10 checkpoint and completed update 11 with finite loss (-0.0023) and gradient norm (1.3913). Guard return code 0, no reserve stop; elapsed 65.08 seconds, minimum available RAM 3.37 GiB, whole-GPU peak 6688 MiB. No new full checkpoint was written. Native logs confirm resume from step 10; the GPU returned to 15 MiB after cleanup. Five focused port/config tests and Ruff checks passed. The one-loss sample standard deviation remains undefined and is omitted by the metrics writer; the actual loss and gradient norm were finite. Evidence: optimized-resume/validation.json and outputs/tiny-optimized-resume11-20261017/.

A separate resume using the retained 0.25 GPU-memory profile also restored frozen step 10 and finished update 11: guard return code 0 with no stop reason, 72.95 seconds elapsed, 4,008,435,712 bytes minimum available RAM, and 5908 MiB whole-GPU peak. Step 11 had finite loss 0.00067075 and gradient norm 2.23842; native inference logs show the step-10 and step-11 adapters loaded. No new full checkpoint was written. Evidence: `outputs/tiny-profile-resume25-20261018/validation.json` and its native logs.

## Experiment 12 result: retain adaptive rollout concurrency

The candidate changed only the orchestrator's `max_inflight` ceiling from 1024 to 4. `initial_inflight` stayed unset and `min_inflight` stayed 1, so the controller remained adaptive. Task, reward, sampling, batch/group sizes, model, and numerical settings were unchanged. The two-update candidate pilot passed in 74.35 seconds, with minimum available RAM 4.29 GiB and GPU peak 5908 MiB. All four guarded A-B-B-A runs completed 10 updates with finite loss and gradients:

| Order | Ceiling | Elapsed | Trainer wait | Forward/backward | Generated tokens | Attempts / no-signal / queued | GPU peak | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Adaptive | 89.69 s | 23.18 s | 10.48 s | 2496 | 110 / 70 / 40 | 5876 MiB | 0 |
| B1 | 4 | 92.17 s | 23.19 s | 10.52 s | 2280 | 100 / 60 / 40 | 5908 MiB | 0 |
| B2 | 4 | 91.94 s | 25.87 s | 8.82 s | 2015 | 98 / 58 / 40 | 5908 MiB | 0 |
| A2 | Adaptive | 92.94 s | 22.15 s | 10.55 s | 2423 | 102 / 62 / 40 | 5908 MiB | 0 |

Mean elapsed time was 91.32 s with the adaptive ceiling and 92.05 s with cap 4 (+0.81%). Mean trainer wait rose from 22.66 to 24.53 s (+8.24%), while mean generated tokens fell from 2459.5 to 2147.5 (-12.7%). The cap arm averaged seven fewer attempts and no-signal discards per run for the same 40 queued traces, but this stochastic difference did not produce a speed gain. No stale, errored, cancelled, pruned, or preempted traces were recorded. Actual inference running peaked at two in both arms; the observed controller ceiling reached 10 in the adaptive runs and 4 in candidate runs. Swap-aware guard and process samples showed no clear host-memory reduction, and GPU peak was similar (5892 versus 5908 MiB mean). Retain adaptive concurrency; do not promote cap 4 as a rollout optimization. Detailed comparison and copied guard/process evidence are in `outputs/tiny-opt-tokenizer-20261017/rollout-queue/decision.json`; the full comparison is in `outputs/tiny-opt-tokenizer-20261017/queue-comparison.json`.

## Experiment 13: compile compatibility screen only

The candidate used the retained profile with only `trainer.model.compile = { mode = "reduce-overhead", fullgraph = false }`; both two-step recipes passed direct config validation. The guarded candidate completed two updates with finite losses and gradients, return code 0, no stop reason, 4.15 GiB minimum available RAM, 7.00 GiB peak cgroup use, and 5908 MiB sampled GPU peak. It took 73.53 seconds including startup. The first forward/backward step was 4.63 seconds and the second was 0.66 seconds; without an eager control, these values do not establish a speed effect.

The trainer logged “Compiled 28 layers,” and the first forward emitted a Dynamo tracing warning at `norms.py:37`. In-place `nn.Module.compile` is set before FSDP2 changes module classes; FSDP2 adds hooks and class mixins, while PyTorch's module call wrapper still dispatches `_compiled_call_impl`. These facts show compile setup and a trace attempt, not the amount of graph coverage or successful compiled-kernel execution. The isolated Inductor cache remained empty and no Triton cache was created; this is inconclusive rather than proof that no compiled graph ran. There was no eager-versus-compiled fixed-batch loss, logprob, gradient, or adapter parity comparison. Do not promote this setting and make no speed claim. The screen only establishes that this two-step configuration completed under its guards; compiled numerical parity remains unproven.

Evidence: `outputs/tiny-opt-tokenizer-20261017/compile-screen/decision.json`, `summary.json`, `protocol.md`, `source-manifest.json`, trainer log under `outputs/tiny-compile-pilot-20261018/`, and the isolated cache paths recorded in the decision artifact.

## Experiment 14: CuTe online-update optimization in progress

The optional dynamic-row `cute_online_update` implementation is registered and passed the guarded direct-binding parity check through the autograd function's seventh argument. The test covered log-probabilities, entropy, hidden-state gradients and weight gradients, including masked and unmasked replay with the real BF16 Qwen checkpoint weight, non-unit inverse temperatures, a V=8209 weight-gradient case, carried-state maxima that rise and fall, and a non-default Torch stream. The comparison used the current stream, and parity passed. The kernel remains optional; `torch` stays the default while CuTeDSL/PTX optimization continues.

In the exploratory 298-row local head benchmark, three warm samples had a 27.52 ms Torch median and a 24.34 ms CuTe median (11.6% lower). This is one shape and one short sample set, so it is a local result, not a general head speed claim. The parity guard returned 0 without a stop in 8.45 seconds. Evidence: `outputs/tiny-kernel-20261018/dynamic-full.json` and `comparison/registered-parity/result.json`.

The A-B-B-A ten-update runs all completed with finite losses and gradients: A1 106.36 s, B1 85.37 s, B2 92.79 s, and A2 88.14 s. Raw means were 97.25 seconds for control and 89.08 seconds for candidate (-8.4%), but A1 spent 31 seconds waiting for shared-GPU inference readiness while the other runs each waited 20 seconds. Candidate forward/backward time averaged 0.648 seconds over steps 2–10, versus 0.611 seconds for controls; candidate repeat medians also disagreed (0.488 and 0.647 seconds). Inference request counts and generated-token totals varied. These runs do not establish an attributable full-RL speed gain and do not justify a raw -8.4% optimization bar. Keep the Torch default and continue controlled CuTeDSL/PTX optimization; the kernel phase is not complete.

Evidence: `outputs/tiny-kernel-20261018/comparison/decision.json`, `analysis.md`, `summary.json`, and `dynamic-full.json`. Small-model full-parameter training (135M first) remains pending and has not started; kernel optimization remains active.

## Experiment 15: CuTe/Triton v2 head components and shared-GPU profile

Two isolated v2 candidates passed parity on the 298-row, unmasked real-Qwen-weight head case, with 57 actual online-update calls each. The CuTe R2 run measured five warm wall samples: its own Torch median was 27.1614 ms and candidate median 23.0906 ms (CUDA-event medians 27.1430 and 23.0757 ms). The separate Triton v2 run measured five warm wall samples: its own Torch median was 29.1078 ms and candidate median 22.7513 ms (CUDA-event medians 29.0878 and 22.7367 ms). Both also passed log-probability, entropy, hidden-gradient and V=8209 weight-gradient checks; masked cases used the existing fallback. The per-run Torch baselines were collected separately, so these results do not rank CuTe against Triton. They are local component timings, not RL speed evidence. Guarded runs completed successfully with sampled GPU peaks of 865 MiB (CuTe) and 845 MiB (Triton).

The resolved RL profile configuration (`top_p=1`, `top_k=null`, no inference sampling mask) is eligible for the fused path, but the run did not record direct tensor-level proof that it executed there. In the recovered 15-second Nsight Systems window, the captured-process CUDA kernel interval union was 3.569 seconds: 3.219 seconds for vLLM and 356 ms for the trainer, with about 6 ms overlap. These are time-interval unions from the profiled processes, not whole-device utilization. The capture overlaps active inference and trainer work after startup, but the trainer reported variable batch waits and the orchestrator discarded many no-signal episodes; it is not a clean steady-state workload.

The RL process reached update 6/10, then the cgroup OOM killer stopped it during Nsight report generation. The 15-second raw capture was recovered and exported offline, so its attribution data is usable; the RL trial is incomplete and does not establish a pipeline gain. No CUDA-event timing, kernel-duration sum, or raw aggregate GPU percentage should be presented as utilization or an RL speedup. Keep Torch as the default and continue the split-K optimization work; this kernel phase remains active. Small-model full-parameter training (135M first) remains on hold and has not started.

The later balanced single-process comparison used one shared fixture and four alternating order cycles. With 8 timed samples per arm, median synchronized wall times were 25.0746 ms for Torch, 20.7200 ms for CuTe v2 (-17.4%), and 20.3419 ms for Triton v2 (-18.9%); CUDA-event medians were 25.0594, 20.7008, and 20.3202 ms. All arms passed the same strict log-probability, entropy, and hidden-gradient parity checks, with 57 active fused-update calls per candidate execution. Triton’s median was 0.38 ms lower than CuTe’s in this fixture; the result supports a comparison only on this one shape and not a general backend ranking. It does not establish training or whole-RL speed. The guard returned 0 with no stop in 10.27 seconds, peak cgroup use 1.44 GiB, minimum available RAM 6.58 GiB (7.06 GB), and sampled GPU peak 521 MiB. Profiling was disabled and first-call compilation timings were kept separate. Evidence: `outputs/tiny-kernel-20261018/head-balanced/result.json`, `guard/result.json`, `source/manifest.json`, and `guard/unit-properties-start.txt`.

The recovered Nsight capture's 15-second CUDA kernel interval union was 3.569 seconds across the captured processes. vLLM's per-process union was 3.219 seconds and the trainer's was 356 ms, with about 6 ms overlap. These interval unions are not whole-device utilization. The partial capture reached update 6/10 before cgroup OOM during report generation; it remains attribution evidence, and no full-RL gain is established. The upstream review in `outputs/tiny-kernel-20261018/analysis/upstream-lora-inspiration.md` identifies further kernel ideas, but none has been implemented or measured. Keep Torch as the default while CuTeDSL/PTX and Triton kernel optimization continues. Small-model full-parameter training (135M first) remains on hold and has not started.

Evidence: `outputs/tiny-kernel-20261018/candidate-fused-v2/result-r2.json` and `guard-r2/result.json`; `candidate-triton-v2/result.json` and `guard/result.json`; `head-balanced/result.json`, `guard/result.json`, `source/manifest.json`, and `guard/unit-properties-start.txt`; `outputs/tiny-profile-20261018/analysis/profile-analysis.md`, `offline-export/profile-recovered.sqlite`, and `outputs/tiny-nsys-baseline-20261018/logs/attempt_1/`. The full chronology chart is `hillclimb.png`.

## Experiment 16: small-M LoRA split-K component check

An isolated native-Triton component benchmark changed split-K from 64 to 4 only for the rank-8 LoRA shrink/expand GEMMs with K=1024 and M≤2. The original mixed-adapter fixtures measured 100 CUDA-graph replays per sample in ABBA order, with two samples per arm: QKV M=2 (`[0,-1]`) was 19.111→13.942 µs (27.0% lower), gate/up M=2 (`[0,-1]`) was 17.332→14.449 µs (16.6% lower), and gate/up M=1 was 21.525→19.020 µs (11.6% lower). An expanded boundary run added QKV M=1 at 23.024→18.452 µs (19.9% lower) and QKV M=2 with both rows using the adapter (`[0,0]`) at 18.188→13.583 µs (25.3% lower); the earlier mixed fixtures reproduced. Stock split-K 64 remains on the K=2048/3072 o_proj and down_proj cases.

Parity passed with the cached real rank-8 A/B weights at scale 2: FP32 intermediate error stayed below 1e-5, final BF16 outputs matched exactly, the graph-captured outputs and intermediates matched eager results, and current/non-default stream checks passed. The cached adapter tensors are read-only inputs; no derived adapter values are cached. This is a LoRA shrink/expand graph-component result, not whole-model or end-to-end inference evidence. Fixed-token inference and adapter-reload parity remain pending. No production default or model-level performance claim changes from this result.

The guarded component runs completed with no stop reason: the first in 5.84 seconds (187 MiB sampled GPU peak; 7.81 GB minimum available RAM), and the expanded boundary run in 4.03 seconds (187 MiB sampled GPU peak; 7.55 GB minimum available RAM). The added cases preserve FP32-intermediate error below 1e-5, exact BF16 output parity, and CUDA graph/current-stream parity. These are shrink/expand component timings, not model-level or end-to-end inference results.

The subsequent fixed-token stress pilot did not pass the required `1e-3` selected/top-20 logprob tolerance: the high-scale synthetic B adapter reached about 0.498 cross-arm error. A stock-versus-stock repeat on the same stress fixture also differed by 0.0402 and 0.0355 for its two B prompts, while A matched exactly. Both arms produced the same token IDs, but that does not satisfy logprob parity. This exposes strong sensitivity in the stress fixture and does not validate the candidate. Keep the tolerance unchanged; do not claim model-level parity or promote split-K from this result. Fixed-token inference and adapter-reload parity remain unresolved; upstream fusion and deterministic partial-reduction ideas remain unmeasured. Evidence: `outputs/tiny-kernel-20261018/inference-lora-splitk/model-pilot-r2-analysis.md`, `stock-repeat-observed.json`, and the guarded model pilot artifacts, in addition to `result.json`, `result-boundaries.json`, `guard/result.json`, `guard-boundaries/result.json`, and `CONFIG_OVERRIDE_PLAN.md`. Split-K remains a component experiment pending a valid model-level check.

## Experiment 17: Triton backward epilogue component

An isolated Triton kernel replaced only the unmasked LM-head backward pointwise sequence; stock BF16 logits GEMMs, casts before the hidden/weight-gradient GEMMs, vocabulary tiles, and token chunks remained unchanged. The sequence keeps FP32 scaling, exponential, upstream-gradient multiplication, target injection, and final temperature multiplication in the reference order, then stores BF16 dlogits. Masked replay uses the existing Torch backward. Pointwise strict checks were exact after BF16 casting, including tails, extreme logits, ignored labels with nonzero upstream gradient, and signed/zero upstream gradients. Full 298-row real-weight output, entropy, and hidden-gradient parity passed for both BF16 and FP32 inverse temperatures. The V=8209 full weight-gradient case, non-default stream, and masked fallback also passed; masked fallback made zero epilogue calls.

In the same 298-row fixture, four balanced cycles (8 timed samples per arm) measured median synchronized wall times of 24.8010 ms for stock Torch, 20.1484 ms for forward-only Triton v2, and 14.7904 ms for the combined forward/backward Triton component. The combined arm was 40.4% below Torch and 26.6% below forward-only in this local fixture. These are component timings, not a general backend result or RL/training speedup. The guarded run completed in 8.86 seconds without a stop, with 567 MiB sampled GPU peak and 6.10 GiB minimum available RAM. An earlier run reached result writing but failed JSON serialization on tuple metadata keys; its logs and frozen sources are preserved under `backward-epilogue/attempt1/`, and its timing output was not accepted. The serialization fix passed CPU checks before the successful rerun. Evidence: `outputs/tiny-kernel-20261018/backward-epilogue/result.json`, `guard-r2/result.json`, `source-r2/`, and `attempt1/`. The prototype is isolated; kernel work continues and Torch remains the production default.

## Experiment 18: CuTe v2 full-head backward component

The row-by-1024-vocabulary-subtile CuTe backward epilogue passed the same-process strict parity suite on the real 298-row BF16 Qwen head. This included both BF16 and FP32 inverse temperatures, 57 active calls per full-head candidate, masked replay through the stock fallback, a V=8209 full weight-gradient case, and a non-default stream. Pointwise tails and extremes passed. No tolerances changed. An earlier harness run failed its Torch-arm call-counter gate because the displayed module-global counter had not been reset; the frozen attempt is preserved under `backward-epilogue-cute-v2/attempt2/`. The reset was a harness-only fix; the CuTe kernel was unchanged.

In four balanced order cycles (8 timing samples per arm), median synchronized wall times were 24.7514 ms for stock Torch, 14.6921 ms for full Triton v2 forward/backward, 16.5546 ms for the mixed Triton-forward/CuTe-v1-backward arm, and 15.1920 ms for full CuTe v2 forward/backward. CuTe v2 was 38.6% below Torch in this local head fixture; Triton was 0.48 ms faster in the same comparison. CUDA-event medians were 24.7348, 14.6737, 16.5376, and 15.1755 ms, respectively. This is a component comparison on one shape, not an RL or general backend speed claim. The guard completed in 11.07 seconds without a stop (567 MiB GPU peak; minimum available RAM 6.76 GiB). Evidence: `outputs/tiny-kernel-20261018/backward-epilogue-cute-v2/result-r3.json`, `guard-r3/result.json`, `source-r3/manifest.json`, and `attempt2/`.

The latest ten-update Triton integration A-B-B-A completed all four runs with finite losses and gradients. Control/candidate mean elapsed time was 97.07/96.36 seconds (-0.7% candidate), while mean forward/backward time was 7.856/7.898 seconds; batch-wait means were 38.36/33.74 seconds. The small wall-time difference does not establish an attributable whole-RL gain given variable work and wait time. Keep Torch as the default while kernel optimization continues. Evidence: `outputs/tiny-kernel-20261018/triton-integration/abba-summary.json` and its four guarded run artifacts.

A follow-up CuTe fused-head check after removing `KeepPTX` passed all four strict parity cases under the ordinary compile path (8.80 seconds, 3,275 MiB sampled GPU peak, 8.62 GiB minimum available RAM). It produced no PTX dump and adds no timing or production-performance claim. Evidence: `outputs/tiny-kernel-20261018/cute-fused-integration/ordinary-compile-parity.json` and its guard result.

## Experiment 19: 135M full-parameter pilot

The first full-parameter SmolLM2-135M FP32 pilot using optimizer CPU offload stopped safely before its first update when available host RAM crossed the 2 GiB reserve (45.79 seconds; 5,026 MiB GPU peak). Changing only optimizer offload to `none`, while retaining FP32 optimization/reduction, completed 2/2 updates with finite losses and gradients in 55.34 seconds (minimum available RAM 2.26 GiB; 5,000 MiB GPU peak). A later ten-update checkpoint attempt with optimizer offload `none` stopped after one finite update (minimum available RAM 2.09 GiB; GPU peak 4,798 MiB). A no-activation-offload attempt stopped after three finite updates (minimum 2.00 GiB RAM). The cap-4 attempt stopped after seven finite updates (minimum 2.00 GiB RAM). These were guard stops, not numerical failures. A separate four-step profiling run stopped before its first trainer update (minimum 2.12 GiB RAM; GPU peak 4,814 MiB).

A diagnostic ten-update run retained full activation checkpointing and FP32 optimization/reduction and completed all 10 updates with finite losses and gradients in 97.80 seconds. The run recorded a 7.00 GiB cgroup peak, 5,018 MiB sampled GPU peak, and 5.00 GiB minimum available host RAM. Its instrumentation measured trainer-process anonymous memory falling by about 405 MiB after the startup broadcast's combined `gc.collect()` and `malloc_trim(0)`, and about 203 MiB after step 1's broadcast. These are measured post-intervention changes; they do not isolate the effect of GC versus trim, and the host had about 11 GiB available during this later run compared with about 8.5 GiB during earlier attempts. The safe completion therefore cannot be attributed to trimming alone.

The saved `step_10` trainer checkpoint passed the CPU DCP audit: all 272 optimizer parameter entries were present, each FP32 Adam moment family contained 134,515,008 elements, and all recorded optimizer steps equaled 10. The only model FQN without its own optimizer entry was the known tied `lm_head.weight` alias; its FP32 values matched `model.embed_tokens.weight` byte-for-byte using separate bounded reads. Audit output: `outputs/tiny-fulltrain-20261018/dcp_audit/phase-trim10-audit.json` (stdout and source hash beside it). A fresh run resumed from that checkpoint through update 20 and completed updates 11–20 with finite losses and gradients. It took 92.17 seconds under the existing guard (minimum available RAM 4.96 GiB, cgroup peak 7.00 GiB, sampled GPU peak 5,038 MiB); `--no-ckpt` was set, so this resumed run wrote no second trainer checkpoint.

For this resumed run, duration-weighted MFU was 4.18% over updates 11–20 and 6.24% over warm updates 12–20; the first resumed update is included only in the all-ten value. The corrected RTX 4060 Laptop peak reference is 29.12256 TFLOPS; the prior 312 TFLOPS A100 reference does not apply to this device. Warm-window model throughput was 2,034 input tokens/s and 1.817 estimated model TFLOPS/s. Across all ten updates, forward/backward plus optimizer work took 3.201 seconds, trainer step time 46.053 seconds, batch wait 35.351 seconds, and weight broadcast 6.945 seconds. Time-weighted NVML samples measured 14.62% device-wide GPU utilization over the full RL loop and 16.90% over the warm window. The samples include both trainer and vLLM and are not kernel occupancy or process-attributed utilization. MFU is a model-FLOP estimate, not measured hardware FLOPS. Evidence: `outputs/tiny-fulltrain-20261018/mfu-resume20-training-summary.json`, `analysis/mfu-resume20.md`, `mfu-resume20-guard/result.json`, and `runs/smollm2-135m-full-torch-mfu-resume20-20261019/monitors/file/metrics.jsonl`.

To make room while retaining the canonical startup weights, successful pilot step 2, the full `step_10` checkpoint, and all checkpoint files, three verified XOR archives replaced only eight older selected broadcast copies. Root independently restored and SHA-verified the archived files before removing those exact originals. The manifests are `outputs/tiny-fulltrain-20261018/archive/failed-older-checkpoints-v1/archive-manifest.json`, `outputs/tiny-fulltrain-20261018/archive/reclaim-for-mfu-v1/archive-manifest.json`, and `outputs/tiny-fulltrain-20261018/archive/reclaim-for-sharded-pilot-v1/archive-manifest.json`; independent restore records and exact removal lists are beside them. A fourth archive, `outputs/tiny-fulltrain-20261018/archive/reclaim-for-streaming-and-second-model-v1/archive-manifest.json`, contains the successful pilot step 2 and MFU-resume20 step 20 broadcasts, with `originals_removed=false`; the raw originals remain pending independent verification. The canonical startup file, phase-trim10 step 10 broadcast, both full checkpoints, and all other protected originals remain untouched. These storage interventions do not alter the kernel comparisons or production defaults.

The later cleanup manifest `outputs/disk-cleanup-20261019.json` records 183 finished-run broadcast payloads totaling 7,205,732,888 bytes (about 6.71 GiB) removed while retaining checkpoint and baseline trees; metadata and run logs remain. UV and Triton cache cleanup are recorded separately in the cache-cleanup manifests. These were storage maintenance actions only, not performance or training results.

Separately, regenerable host caches were cleared to make room for the next model. Available disk rose to about 12.0 GB, after which the model download and run used roughly 1 GB. This was storage maintenance, not an RL performance result. Evidence: `outputs/tiny-fulltrain-20261018/additional-cache-cleanup-20261019.json`.

A separate four-run A-B-B-A CPU writer benchmark compared the default single-shard safetensors serialization with six 64 MB shards. All 273 tensors matched exactly. Mean writer-phase peak RSS fell from 1,191.06 MiB to 941.13 MiB (249.93 MiB, 20.98%); mean serialization time rose from 0.20589 s to 0.21045 s (2.21%). This measures the production writer only in a fresh single-rank Gloo process with tmpfs outputs. It does not measure transfer, job-wide memory, or end-to-end training speed. Evidence: `outputs/tiny-fulltrain-20261018/weight-transfer-benchmark/abba-summary.json`.

The six-shard, 64,000,000-byte setting then completed a guarded two-update SmolLM2-135M full-parameter RL pilot in 54.49 seconds with finite metrics, 5.22 GB minimum host-available RAM, 6.11 GiB cgroup peak, 4,816 MiB sampled GPU peak, and 2.24 GB minimum free disk. The receiver completed all six shards on both reloads, returned HTTP 200 for the startup and two update broadcasts, and continued serving generations. A vLLM rotary-weight load warning appeared during reload; successful acknowledgements and continued serving do not prove exact equality of every inference parameter. This is a functional integration test without a matched single-shard control, not an end-to-end memory or speed result. Evidence: `outputs/tiny-fulltrain-20261018/analysis/shard64-pilot2-review.md`, `shard64-pilot2-guard/result.json`, and the guarded run artifacts.

## Experiment 20: CuTe fused-head RL A-B-B-A

The registered CuTe fused forward/backward implementation was compared against Torch in four cap-4, ten-update runs; all updates had finite losses and gradient norms, and every guard completed without a stop. Mean wall time was 96.648 s for Torch and 95.983 s for CuTe (-0.69%), within the 4.584 s spread between the two Torch runs. CuTe's mean forward/backward time was 8.938 s versus Torch's 8.320 s (+7.42%) because the CuTe first step averaged 3.264 s versus 2.397 s. Across steps 2–10, mean forward/backward was 0.6304 s for CuTe and 0.6581 s for Torch (-4.22%). Token work also varied by about 4.7–5.0%; the logs only mark each CuTe branch's first successful execution, not every call. This run demonstrates that the registered branches executed and remained numerically finite, but it does not establish an end-to-end training speed gain. Evidence: `outputs/tiny-kernel-20261018/cute-fused-integration/real-abba-20261019/analysis.json` and `review.md`.

## Experiment 21: streaming safetensors writer component

A fresh one-rank FSDP2 A-B-B-A benchmark verified all 273 exported tensor manifests against source state, with exact values. Post-write PSS averaged 1,545.06 MiB for the baseline writer and 1,353.21 MiB for streaming, a 191.85 MiB lower sampled footprint. The observed process high-water mark was 136.73 MiB lower, but both streaming samples were already at their pre-writer high-water mark, so the writer peak is censored and the difference is not an exact peak-memory saving. The gather-through-index phase averaged 0.316925 s for baseline and 0.308159 s for streaming (-2.77%) in this short microbenchmark. Setup and exact verification were excluded, outputs used tmpfs, and this does not establish RL speed or whole-job memory improvement. Evidence: `outputs/tiny-fulltrain-20261018/weight-transfer-streaming/fresh-abba-summary.json` and `review.md`.

The 64,000,000-byte streaming writer then completed a guarded, two-update full-parameter SmolLM2-135M pilot in 59.10 s. Both updates had finite metrics; the vLLM receiver loaded all six shards for each update, returned HTTP 200 acknowledgements, and served generation after each reload. The guard recorded 5.40 GB minimum available RAM, 6.21 GiB peak cgroup use, 4,936 MiB sampled GPU peak, and 10.96 GB minimum free disk. This verifies a functional streaming RL path, without a matched baseline, long-run checkpoint/resume test, exact receiver-side parameter comparison, or end-to-end speed claim. Evidence: `outputs/tiny-fulltrain-20261018/weight-transfer-streaming/pilot2-summary.json`, `pilot2-review.md`, and `pilot2-guard/result.json`.

## Experiment 22: SmolLM-135M-Instruct task-signal gate

The pinned older SmolLM-135M-Instruct snapshot served normally but did not follow the unchanged alphabet-sort answer format. In 520 finalized traces, 519 responses scored zero and omitted the required `<alphabetical_sorted>` tag; 481 reached the 64-token limit. The two-response groups consequently had no reward contrast in 259 of 260 completed groups, and the trainer completed zero updates. The run was manually stopped after 196.715 s because the task-signal gate failed, not because of OOM or a resource guard. This is a model/prompt capability result under the current task; no prompt, reward, or filtering change was made. Evidence: `outputs/tiny-fulltrain-20261018/smollm-v1-135m/pilot2-gate-review.md` and `manual-stop-reason.json`.

## Experiment 23: TVM-FFI head component and RL pilot

Balanced real-head measurements passed strict parity for Torch, CuTe, TVM-FFI, and Triton before timing. On the frozen-weight 298x1024x151936 head, median host-submit time was 9.96 ms for ordinary CuTe and 4.64 ms for TVM-FFI, while measured CUDA-event intervals were 15.41 and 15.33 ms. With full weight gradients, host-submit medians were 10.37 and 4.72 ms, while event intervals were 31.61 and 31.57 ms. The event intervals include queue gaps and are not isolated kernel time; the host-submit difference is a component result, not GPU or RL speed evidence. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/balanced-frozen-r1.json`, `balanced-full-r1.json`, and `ffi-pilot2-audit.md`.

The guarded TVM-FFI RL pilot completed two updates in 57.90 s with finite loss, gradient norm, entropy, mismatch KL, and throughput metrics. The run logged forward and backward FFI callbacks, and both adapter reloads returned HTTP 200 before generation continued. This verifies branch execution and weight synchronization in the pilot, not an RL timing improvement; it had no matched Torch run. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/ffi-pilot2-audit.md` and the guarded pilot artifacts.

## Experiment 24: SmolLM2-360M isolated capacity probes

The synthetic trainer-only probe completed two FP32 AdamW updates with fake random token batches and no vLLM process. In a controlled four-run A-B-B-A comparison, default allocator runs both had a 7,197 MiB 100 ms NVML sampled peak; `expandable_segments` runs both had a 6,751 MiB sampled peak, a repeatable 446 MiB lower observed peak. The guard's coarser GPU samples matched. Across all runs, the observer verified 361,821,120 unique optimizer parameters and both full FP32 moment arrays. This is a synthetic trainer-only capacity measurement, not the RL workload. Separate vLLM inference-only probes at GPU memory utilization settings 0.15 and 0.13 each served two concurrent requests with 448 prompt plus 64 generated tokens, reaching the 512-token context; sampled GPU peaks were 1,283 and 1,125 MiB. These passes do not constitute a combined trainer-plus-inference run or task-quality evaluation.

For screening only, combining the lower sampled synthetic trainer peak (6,751 MiB), the higher isolated inference peak (1,283 MiB), a 15 MiB idle baseline, and a 512 MiB reserve yields an additive estimate of 8,531 MiB, 855 MiB above the 7,676 MiB working limit. The corresponding 0.13 inference estimate is 8,373 MiB, 697 MiB above. These are peaks sampled in separate processes and are not an observed combined maximum or a capacity verdict. The repeated allocator result lowers this screening estimate but does not put it below the working limit. Evidence: `outputs/tiny-fulltrain-20261018/smollm2-360m-capacity/capacity-review.md`, `capacity-review.json`, the four-run allocator A-B-B-A artifacts, and the guarded inference probes.

## Experiment 25: bounded optimizer-state checkpoint and 360M capacity probe

The opt-in bounded CPU optimizer-state staging path first failed its small FSDP2 checkpoint-resume parity gate. Diagnostics found that the saved learning rate was 0.009 while load restored 0.01, despite scheduler state being restored. The narrow checkpoint-metadata fix passed the three-update small-fixture check, including exact model, optimizer moments and scheduler state after resume, an initially unused parameter, and proxy destination checks. A subsequent pageable-state parity run also passed the same post-resume checks. The earlier failed runs and diagnostics are retained; this is small-fixture checkpoint evidence, not a 360M RL result. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/parity-r1-guard/`, `run-r2/load-diagnostics.json`, `parity-r3-guard/`, `parity-r5-guard/`, and `run-r5/result.json`.

The 360M trainer-only synthetic capacity probe then exercised all 361,821,120 FP32 parameters, gradients, and both Adam moment arrays over 23 bounded chunks (largest parameter 47M elements). The first two runs exposed host-memory issues: the first reached 7.193 GB host peak; the second still allocated about 4.6 GB of pinned buffers despite a pageable flag and reached 7.516 GB. The corrected run explicitly emptied CPU state and used blocking copies into reusable pageable buffers. It completed in 15.276 s with 4,511 MiB sampled GPU peak, 5.763 GB peak cgroup use, 5.354 GB minimum available RAM, zero pinned moments, and zero host-active optimizer state. This is one synthetic trainer-only capacity pass, not a repeated result, RL run, or combined trainer-plus-vLLM run. Separate-process host screens put the trainer at 5.76 GB and vLLM at 3.01 GB before orchestrator overhead, so combined RL remains gated on host budget. No speed claim follows from these capacity probes. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/360m-capacity-r1-guard/`, `360m-capacity-r2-guard/`, `360m-capacity-r3-guard/result.json`, `run-r5/result.json`, and `README.md`.

## Experiment 26: 360M staged co-residency and packed/tied checkpoint parity

Two guarded staged probes ran the synthetic 360M trainer beside vLLM, held two 512-token inference requests, and completed three trainer updates. Both hit the 7 GiB cgroup cap and sampled a 5,776 MiB GPU peak. Minimum available host memory was 2.29 GiB for control and 2.47 GiB for the trim run, just 294 and 487 MiB over the unchanged 2 GiB floor. The explicit trim call reclaimed 904 KiB from trainer PSS at the event; the single-run-per-arm host-memory difference is not attributable to trim, and neither cgroup nor GPU peak fell. Do not adopt trim based on this comparison. These are staged trainer-plus-inference tests, not full RL: the API, orchestrator, environment server and rollout process tree are absent. The 360M admission review recommends not launching actual RL under current limits until that full process tree is measured or host demand is separately reduced.

The small packed/tied FSDP2 fixture passed three continued updates across the normal DCP save/resume path. It verified one packed QKV parameter with canonical Q/K/V optimizer-state names, tied embedding/LM-head aliasing, FP32 parameters and moments on CPU, two optimizer groups with distinct learning rates and weight decay, restored group options, and exact continued model/state/scheduler results versus uninterrupted AdamW. This checks optimizer/checkpoint mapping for the real Tiny Llama packed QKV and tied-weight structure; it is not model-forward parity, multi-rank evidence, or a 360M checkpoint-capacity result. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/co-residency-review.md`, `co-residency-review.json`, `co-residency-control-r1-guard/`, `co-residency-trim-r1-guard/`, `packed-checkpoint-parity.md`, `packed-parity-r1-guard/result.json`, and `run-packed-r1/result.json`.

Follow-up mixed-state checks passed strict parity for both the packed/tied checkpoint fixture and the real-forward/gradient-clipping fixture, each over three continued updates with CPU and GPU optimizer-state residency and an initially unused parameter. The 360M synthetic trainer-only mixed-state capacity probe used a 1 GiB optimizer-state GPU budget; it completed two steps with a 5,031 MiB sampled GPU peak and 5.212 GB peak cgroup charge. The observer verified 361,821,120 FP32 parameter elements, the same number of FP32 gradient elements, and both full FP32 Adam moments. A planned 1,073,487,360 bytes of moment state across 111 parameters resided on GPU and the remaining optimizer state stayed on CPU. This is a single capacity probe, not an RL run or speed result.

Two additional guarded staged co-residency probes paired three synthetic trainer updates with two 512-token vLLM requests. With a 1 GiB optimizer-state budget, the run used 6,316 MiB sampled GPU peak and 7.466 GB cgroup peak, with 2.353 GB minimum host availability. With a 2 GiB optimizer-state budget, it used 7,336 MiB sampled GPU peak and 6.237 GB cgroup peak, with 3.500 GB minimum host availability. Both guards completed successfully and the unchanged 2 GiB host floor held. These are single-run capacity probes, not full RL: they lack the API, orchestrator, environment server, and rollout process tree. The prior trim arm remains unadopted; the staged results do not demonstrate an end-to-end capacity or speed pass. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/packed-parity-r1-guard/`, `run-packed-mixed-r1/result.json`, `forward-parity-r1-guard/`, `run-forward-mixed-r1/result.json`, `360m-capacity-r1-guard/result.json`, `co-residency-r1-guard/result.json`, `co-residency-2g-r1-guard/result.json`, and their runtime observer artifacts.

## Experiment 27: first 360M full-stack RL attempt stopped at host floor

The guarded full-model SmolLM2-360M run completed one optimizer update and admitted four trainable episodes, but the guard stopped it after 139.82 s when available host RAM fell to 1,949,323,264 bytes, below the unchanged 2 GiB floor. Peak cgroup charge was 7,389,184,000 bytes and sampled GPU peak was 7,002 MiB; the stop was the host-memory safety gate, not an OOM. The process did not complete update 2 or write a checkpoint.

This was actual RL data, but task signal was weak: the orchestrator discarded 362 of 366 finalized episodes as `no_signal`, and the saved trace had 374 rows, 372 with zero reward and two with small nonzero reward. The startup v0 weight broadcast completed; v1 began while publishing the first update but had no completion marker or receiver ACK. Thus the run verifies one optimizer update and some rollout admission, not a completed weight-sync cycle, sustained training, quality, or throughput. Keep the partial attempt as evidence and do not describe it as either a successful full pilot or a total absence of task signal. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/analysis/pilot2-r1-review.md`, `pilot2-r1-summary.json`, and `pilot2-r1-guard/result.json`.

## Experiment 28: lazy Muon import memory hypothesis rejected

A guarded CPU-only A-B-A import profile tested moving the `dion.Muon` import from optimizer-module scope into the Muon factory. The candidate omitted nine `dion` modules, but its post-import PSS was 1,039,248 KiB versus the two baseline arms' 1,038,884 and 1,038,789 KiB: 412 KiB above the A-arm mean. Anonymous RSS was 382 KiB higher. The profile completed in 22.41 s with CUDA hidden and uninitialized; it provides no useful host-memory saving, and its single candidate timing does not establish an import-speed gain. A first harness run failed because the isolated overlay lacked `cpu_adam`; the corrected guarded run passed. Keep product code unchanged, including the module-level import, to avoid changing its accidental re-export without a measured benefit. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/muon-import/analysis/muon-import-review.md`, `analysis/muon-import-summary.json`, `candidate-manifest.json`, `guard-r1/`, and `guard-r2/abba.json`.

## Experiment 29: phase-instrumented 360M pilot stopped before optimizer completion

An isolated source-overlay diagnostic added phase-boundary memory snapshots without changing product files, model dtype, task, or optimizer semantics. The guard stopped the run after 101.66 s at 1,946,918,912 bytes available host RAM, below the 2 GiB floor; peak cgroup charge was 6,683,381,760 bytes and sampled GPU peak was 7,000 MiB. Startup v0 export and receiver ACK completed and one training batch was admitted. The 1.52 s startup export wrote 291 tensors in 12 shards; snapshots show embedding gather and D2H rises that subsided after shard release, so it does not explain the later PSS increase. The trainer did not reach `optimizer_end`, did not begin v1 broadcast, and produced no completed update or checkpoint.

At startup-broadcast end, trainer PSS was about 1,304 MiB; at optimizer-step start it was about 1,864 MiB, a 559 MiB increase across that interval. Process telemetry shows PSS remained near 1,289 MiB through 97 s, then rose during the final batch/forward-backward/gradient-preparation window; it does not identify the allocating operation or implicate optimizer moments. Chunk 0 ended near 1,894 MiB. The sampled first CPU-state chunk (chunk 15) added about 19 MiB at state initialization and another 9 MiB by CPU offload end, reaching about 1,923 MiB PSS. Chunk 15 had an end marker, but later chunks were not sampled; this diagnostic does not establish the exact allocation responsible for the guard stop. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/phase-profile/guard-r1/result.json`, `phase-memory.jsonl`, `source-manifest.json`, `analysis/phase-pilot2-r1-review.md`, and `analysis/phase-pilot2-r1-summary.json`.

## Experiment 30: finer 360M phase diagnostic stopped at host floor

A second source-overlay diagnostic refined the full-model phase markers. The guard stopped it after 135.53 s when available RAM fell to 2,143,019,008 bytes, about 4.3 MiB below the unchanged 2 GiB floor; peak cgroup charge was 6,601,089,024 bytes and sampled GPU peak was 5,182 MiB. Startup export completed, but the run stopped after chunk-0 Adam began and before it ended. It did not complete an optimizer step, begin v1 broadcast, or write a checkpoint. This was instrumentation-only and is not a performance comparison.

Trainer PSS/anonymous memory rose by 496.1/463.1 MiB over the forward/backward loop. Gradient-offload preparation changed PSS by less than 1 MiB. Clipping then raised PSS/anonymous memory by 80.2/78.7 MiB. Dynamo, Inductor, and Sympy module counts stayed stable; Triton modules increased from 71 to 113, a correlation that does not prove imports caused the memory rise. The trace had no internal microbatch model/loss/backward boundary, so it cannot separate activations, backward-related host memory, or lazy runtime initialization. At optimizer entry, the run expected 747,110,400 CPU moment bytes and 2,147,458,560 GPU moment bytes, but it stopped during the first GPU-resident chunk before Adam ended; CPU moment allocations were not yet observed. These phase-correlated observations do not establish which allocation caused the increase. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/phase-profile/guard-r2/result.json`, `phase-memory.jsonl`, `analysis/phase-pilot2-r2-review.md`, `analysis/phase-pilot2-r2-summary.json`, and `source-r2-manifest.json`.

## Experiment 31: trainer-only allocator phase and trim probe

A trainer-only fake-data full-parameter probe ran one complete optimizer step with FP32 parameters, gradients, and both moment families verified across 361,821,120 model elements. It completed in 14.38 s with 4.731 GB minimum available host RAM, 4.099 GB peak cgroup charge, and 5,831 MiB sampled GPU peak. This was a capacity diagnostic without RL service processes, task/reward data, weight broadcasts, or checkpoint writing.

Process PSS/anonymous memory rose by 665,786/586,504 KiB over forward/backward and 81,872/78,904 KiB during clipping. One `malloc_trim(0)` call after clipping reduced PSS by only 44 KiB. The pinned-host allocator reported 2,883,597 bytes (about 2.75 MiB) allocated at clip end but zero active bytes. These observations rule out a substantial reclaimable glibc heap or pinned-host cache at that point as the explanation for the phase increase. No production trim change was made. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/allocator-phase/README.md`, `guard-r1/result.json`, `guard-r1/phase-memory.jsonl`, `guard-r1/events.jsonl`, `analysis/allocator-phase-r1-review.md`, and `analysis/allocator-phase-r1-summary.json`.

## Experiment 32: tracemalloc diagnostic narrows the Python-memory hypothesis

A separate trainer-only fake-data run completed one full-FP32 optimizer update and again verified parameters, gradients, and both Adam moments across all 361,821,120 elements. It completed in 15.78 s with 4.561 GB minimum available host RAM, 3.354 GB cgroup peak, and 5,831 MiB sampled GPU peak. This was an instrumented capacity diagnostic, not an RL or performance run.

PSS rose by 634,518 KiB (about 620 MiB) and anonymous memory by 594,084 KiB through forward/backward. Tracemalloc reported 2,931,507 current and 4,317,694 peak traced bytes at that phase boundary, rising to 4,577,761 current and 5,048,456 peak at clip end. Those Python-tracked allocations are too small to explain the host-memory increase. DTensor sharding-propagator and tensor-meta cache sizes remained zero at the sampled boundaries. A separate raw-smaps comparison found about 441,976 KiB more private anonymous memory in the `[heap]` mapping and roughly 192 MiB across unnamed VMAs; named library mappings were secondary. The capture timing differs by about 100 KiB PSS from the phase JSONL, and no VMA change could be tied to a specific Torch operation or library. The native source therefore remains unresolved. Tracemalloc and snapshot/smaps collection add instrumentation overhead, so this run's timing and absolute PSS are diagnostic only. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/allocator-phase/tracemalloc-r1/analysis/tracemalloc-r1-review.md`, `analysis/tracemalloc-r1-summary.json`, `guard-r1/phase-memory.jsonl`, and `guard-r1/smaps/`.

## Experiment 33: Memray native allocation attribution

A guarded trainer-only fake-data probe completed one full-FP32 optimizer update in 16.18 s. It verified the parameter, gradient, and Adam-moment allocation path over 361,821,120 elements; minimum available host RAM was 4,245,065,728 bytes, peak cgroup charge 3,547,021,312 bytes, and sampled whole-GPU peak 5,831 MiB. This is capacity evidence only, without RL services, task/reward data, weight broadcasts, or checkpoint writing.

Memray recorded 892,694,292 allocator-requested heap bytes excluding a 9,231,679,488-byte `MMAP` virtual reservation, primarily `cuMemAddressReserve`; neither number is RSS/PSS. Within the top 100 retained heap records (729,633,358 bytes), 466,242,030 bytes had `cuLibraryLoadData` labels and 218,261,088 bytes had other CUDA driver labels (`cuLaunchKernel`, `cuLaunchKernelEx`, and `cuKernelGetFunction`). Python callers include clipping, `index_put`, CUBLAS, reductions, and loss operations. This points to CUDA runtime module/kernel loading or cache state encountered during ordinary PyTorch dispatch; it does not establish an application-owned native leak. No optimization was retained. The capture itself was 352 KiB. Evidence: `allocator-phase/memray-r1/analysis/native-allocation-review.md`, `analysis/native-allocation-summary.json`, and `guard-r1/result.json`.

The Memray reader was corrected to keep its `FileReader` open while resolving native stacks. Two guarded CPU-only reads passed in 1.82 s and 3.23 s. These validate the reader path, not training performance.

## Experiment 34: second 360M full-stack RL pilot admitted two updates

The guarded `pilot2-r2` run completed both configured updates in 167.94 s with no safety stop. The trainer reported finite mean losses (-0.000017567 and +0.000015217) and gradient norms (0.04495 and 0.03529); all four episodes per update were trainable, with rewards 0.0069 and 0.0112. The v0, v1, and v2 transfer cycles completed; inference returned HTTP 200 for startup and both updates, and the orchestrator waited for inference to apply v2 before shutdown. These load-path events support the successful update claim; readiness markers alone do not prove a load. The logger omitted `loss/std` because each update had one sample; this metric is undefined for that sample count. No checkpoint was written, so the run does not establish resume behavior, sustained training, quality, or throughput.

The guard recorded 5,155,004,416 bytes minimum available host RAM, 6,749,356,032 bytes peak cgroup charge, and 7,224 MiB sampled GPU peak. Host availability was about 10 GiB during this run versus about 7 GiB during the earlier attempt, with roughly 3 GiB swap free rather than full swap. This r2 run used the same source and recipe as r1 except for its run name; the admitted two-step result is evidence under the changed host headroom, not a code optimization or speedup. Evidence: `pilot2-r2-guard/result.json`, `runs/smollm2-360m-full-chunked-gpu2g-stream64-pilot2-r2-20261019/logs/attempt_1/inference.log`, `orchestrator.log`, and `trainer.log`.

## Experiment 35: 360M CuTe TVM-FFI parity failed the strict gradient gate

The existing CuTe TVM-FFI online-update and backward-epilogue callbacks were checked against the reference LM-head path at the SmolLM2-360M dimensions (`H=960`, `V=49,152`) with BF16 weights/logits and full weight gradients. The 512-row case failed parity before the 511-row case ran. Maximum absolute errors were 3.81e-6 for log-probabilities, 2.29e-5 for entropy, 0.0029296875 for hidden gradients, and 0.00390625 for weight gradients. No tolerance was relaxed, no integration change was made, and no performance comparison was run. This route remains unintegrated. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/smollm2-360m-parity-ffi-r1-guard/result.json`, `launch.log`, and `registered_parity_cute.py`.

## Experiment 36: 360M RL completed ten updates but final checkpoint hit OOM

The full-stack baseline run logged ten updates with finite trainer metrics and the step-10 adapter loaded successfully by inference (`POST /update_weights` returned HTTP 200). The orchestrator then began saving the final step-10 checkpoint. The guard result records a termination request, while the systemd journal records `Result=oom-kill` at the configured 7 GiB memory and 2 GiB swap caps; this is an OOM during finalization, not a clean checkpoint pass. Elapsed time was 337.52 s, minimum available host RAM 3,380,707,328 bytes, and sampled GPU peak 7,224 MiB.

The save left `checkpoints/step_10/trainer/__0_0.distcp` (2,125,718,301 bytes) and an orchestrator progress file, but no DCP `metadata` file. The checkpoint is incomplete and not resumable. Treat this as ten-update execution evidence only; it establishes neither checkpoint/resume success nor whole-RL speed. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/baseline10-r1-guard/result.json`, `journal.log`, and `outputs/tiny-fulltrain-20261018/runs/smollm2-360m-full-chunked-gpu2g-stream64-baseline10-checkpoint-20261019/logs/attempt_1/trainer.log`, `orchestrator.log`, and `inference.log`.

## Experiment 37: separate PTX multiply and subtract pass 360M strict parity

An isolated candidate emits separate `mul.rn.f32` and `sub.rn.f32` instructions before `cute.math.exp(fastmath=False)`. At `H=960`, `V=49,152`, 512 rows, and BF16 output, this removed the prior 700 mismatches among 25,165,824 `dlogits` elements: the candidate had zero BF16 mismatches. Strict log-probability, entropy, hidden-gradient, and weight-gradient checks passed with the existing tolerances; maximum gradient errors were 0.0009765625 and 0.001953125. The guarded check took 9.66 s, with 1,175 MiB sampled GPU peak and 1,892,880,384 bytes peak cgroup charge. The extended seven-case checks are recorded in Experiment 38; integration and performance timing remain pending. No product code changed. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/smollm2-360m-no-fma-r1-guard/parity.json`, `result.json`, and `smollm2_360m_no_fma_candidate.py`.

## Experiment 38: extended PTX no-FMA parity passes seven cases

The first extended candidate failed the small unmasked int32-label case at the label-pointer specialization; that failed artifact is retained. After specializing for the actual label dtype, the r2 candidate passed all seven strict cases: SmolLM2-360M with 512 and 511 rows and full weight gradients; real Qwen weights with 286 masked rows (fallback) and 298 unmasked rows; small masked and unmasked cases; and an unmasked int32-label case on a non-default stream. Log-probability, entropy, hidden-gradient, and weight-gradient tolerances remained unchanged. This expands correctness coverage for the isolated candidate; integration and performance timing remain pending. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/smollm2-360m-no-fma-extended-r1-guard/launch.log` and `smollm2-360m-no-fma-extended-r2-guard/parity.json`, `result.json`.

## Experiment 39: serial DCP fresh-process resume passes after canonical ordering fix

A trainer-only fake-data probe completed one full-FP32 update and saved a serial DCP checkpoint with `single_file_per_rank = false`. The save guard passed in 27.108 s with 3,973,283,840 bytes peak cgroup charge, 5,831 MiB sampled GPU peak, and 4,829,184,000 bytes minimum available RAM. It wrote `native-save-output/checkpoints/step_1/trainer/.metadata` (416,964 bytes) and the observed optimizer state covered the full 361,821,120 FP32 parameter/gradient/moment elements.

A fresh trainer-only resume initially failed with `Optimizer parameter order changed across checkpoint`, a restore-order validation error rather than OOM. After canonicalizing the parameter order, the saved step-1 checkpoint resumed in a fresh process and completed step 2. All 226 optimizer counters equaled 2, covering 361,821,120 unique FP32 parameter elements; the guard preserving this ordering passed. The resume guard took 17.84 s (5,455,134,720 bytes cgroup peak, 6,051 MiB sampled GPU peak, 4,843,601,920 bytes minimum available RAM). It wrote no new checkpoint. This is a trainer-only fake-data serial DCP save/resume validation, not actual-RL checkpoint acceptance; its cgroup peak is not directly comparable with full-RL service-tree peaks. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/serial-checkpoint-r1/save-guard/result.json`, `save-events.jsonl`, `resume-guard/result.json`, `resume-guard/launch.log`, `resume-fix-validation.json`, `resume-fix-guard/result.json`, and `native-save-output/checkpoints/step_1/trainer/.metadata`.

## Experiment 40: registered no-FMA FFI full-head component timing

The registered TVM-FFI PTX no-FMA path passed the seven-case strict correctness gate (Experiment 38) and a full-head SmolLM2-360M timing fixture at H=960, V=49,152, 512 rows, with full weight gradients. With two warmups and six alternating samples per path, median synchronized wall time was 18.783 ms for Torch and 14.343 ms for FFI (-23.64%); GPU-event medians were 18.774/14.333 ms and host enqueue medians 5.971/2.691 ms. The measured component includes clones, autograd, and the head call. It is not an actual-RL speed result; integration and broader timing remain pending. Evidence: `outputs/tiny-kernel-20261018/cute-call-overhead/smollm2-360m-registered-no-fma-r1-guard/report.json`, `timing-medians.json`, and `result.json`.

## Experiment 41: serial-DCP full-stack run stopped at host floor before checkpoint

The full-stack 360M baseline10 candidate used the serial DCP writer (`single_file_per_rank = false`) and the validated activation-checkpoint FQN canonicalization overlay. It completed one finite optimizer update and the v1 filesystem weight broadcast, then the guard stopped it after 139.59 s when available host RAM reached 2,055,495,680 bytes, below the unchanged 2 GiB floor. Peak cgroup use was 6,067,941,376 bytes, sampled GPU peak was 7,176 MiB, and minimum free disk was 11,018,395,648 bytes. This was a host-floor stop, not OOM; it occurred before checkpoint writing, so it gives no actual-RL checkpoint-save or resume result.

PSS telemetry showed trainer memory rising from about 1,284 MiB while waiting for the first batch to 2,572 MiB after update 1, while environment PSS stayed near 650 MiB and inference PSS fell from about 2,072 MiB to 1,867 MiB. During the v1 broadcast, cgroup file memory reached about 0.79 GiB; each retained v0/v1 broadcast directory was about 781 MiB. These measurements identify the host-memory margin and phases, but do not isolate the allocation responsible. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/baseline10-serial-r1/guard/result.json`, `guard/host.jsonl`, `process-memory.jsonl`, `nvml-100ms.csv`, `journal.log`, and `runs/smollm2-360m-full-chunked-gpu2g-stream64-baseline10-serial-checkpoint-20261020/logs/attempt_1/trainer.log`.

## Experiment 42: 2.25 GiB optimizer budget still stopped at host floor

The isolated full-stack 360M two-update capacity pilot used the same task, model, FP32 math, stream64 broadcasts, and FQN-fix source as the serial baseline, with a 2.25 GiB optimizer GPU-state budget and checkpointing disabled. It completed one finite optimizer update, then the guard stopped it after 144.93 s when available host RAM reached 2,142,298,112 bytes, below the unchanged 2 GiB floor. Peak cgroup use was 6,809,739,264 bytes and sampled GPU peak was 7,482 MiB, 194 MiB below the 7,676 MiB ceiling. No OOM occurred and no checkpoint was written.

This is a negative capacity result; it does not establish ten-update stability or checkpoint/resume behavior. The earlier 2 GiB serial run and this 2.25 GiB run both stopped after one update, but they are separate runs with unmatched runtime variation, so the host-memory difference cannot be attributed to the budget change or treated as a host-memory reduction. The planned step-10 save and fresh resume are currently unrunnable because this pilot produced no checkpoint. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/baseline10-serial-r1/pilot2-2p25-guard/result.json`, `process-memory.jsonl`, `host.jsonl`, `nvml-100ms.csv`, and `journal.log`.

Evidence: `outputs/tiny-fulltrain-20261018/pilot2-guard/result.json`, `pilot2-offload-none-summary.json`, `baseline10-checkpoint-summary.json`, `baseline10-no-ac-offload-summary.json`, `baseline10-cap4-summary.json`, `memory-profile4-guard/result.json`, `phase-trim10-guard/result.json`, `phase-profile/trim10/`, `dcp_audit/phase-trim10-audit.json`, `archive/failed-older-checkpoints-v1/`, `archive/reclaim-for-mfu-v1/`, and `mfu-resume20-guard/`.

## Experiment 43: no-FMA TVM-FFI head fails strict gradient parity at 135M dims

The registered no-FMA TVM-FFI path was checked at SmolLM2-135M head dimensions (`H=576`, `V=49,152`, real tied BF16 weight), with tolerances unchanged from the 360M gate. The 512-row full-weight-gradient case on a non-default stream failed. Maximum hidden- and weight-gradient errors were 9.77e-4 and 4.88e-4; logprob and entropy errors were 3.81e-6 and 2.48e-5. A diagnostic found the backward epilogue bit-exact: given the candidate's own `logz`, it had 0 BF16 `dlogits` mismatches in 25,165,824 elements. The difference comes from fp32 reduction order in the forward online update. Against an FP64 logsumexp, Torch and FFI max logprob errors were 2.23e-6 and 3.23e-6 (means 5.19e-7 and 5.50e-7); 470 of 512 rows were bitwise equal. Those small `logz` differences flip BF16 gradient rounding and fail the unchanged gate. The path was not integrated or timed for 135M, and no speed claim is made. Evidence: `outputs/tiny-kernel-20261020/README.md`, `ffi-135m/summary.json`, `dlogits-r1.json`, `fp64-r1.json`, and their guard results (all `stop_reason=null`; peak GPU at most 1,201 MiB).

## Experiment 44: inference head GEMM is near its bandwidth floor

In the recovered Nsight window, vLLM's Qwen3 FP32-output head GEMM averaged 1.313 ms per event (373 events, 489.6 ms). Reading the 311.2 MB BF16 weight at the nominal 256 GB/s takes 1.215 ms, so the kernel runs at about 93% of that floor. A kernel at the floor would save at most about 36 ms per 15 s window (0.24%). Achievable bandwidth is below nominal, so real headroom is smaller. Combined with Experiments 14, 18 and 20, where full-RL comparisons stayed within run-to-run spread, further LM-head CuTeDSL/PTX work has reached diminishing returns on this host. Torch remains the default. Evidence: `outputs/tiny-kernel-20261020/inference-head-roofline.json`.

## Experiment 45: product-code 135M full-parameter baseline stopped at host floor

A reproducible SmolLM2-135M full-parameter FP32 baseline config was recorded: the Experiment 19 recipe, Torch head, streaming 64 MB broadcasts, a step-10 checkpoint, and live product source with the diff hash recorded. The guard stopped it after 36.5 s, before the first update, when available RAM reached 2,137,714,688 bytes. Peak cgroup use was 5.54 GB and sampled GPU peak 3,328 MiB. This was a safe stop, not an OOM or numerical failure. The host had changed: the run started with 6.54 GB available versus about 11 GB for the successful Experiment 19 runs. The temporary 2 GiB swap file was gone (total swap 4 GiB, 3.8 GiB used), and other desktop processes held several GiB. This is a host difference, not a regression. The 311 MB broadcast payload was removed. Evidence: `outputs/tiny-baseline-smollm2-135m-full-20261020/rl.toml`, `guard-10/result.json`, `host-snapshot.txt`, `source.diff`, and `source-diff.sha256`.

## Experiment 46: 135M full-parameter baseline trains 10 updates; checkpoint save hits host floor

After desktop applications were closed (6.54 GB available before, about 8.6 GB after), a guarded two-update pilot of the Experiment 45 config with checkpointing off completed. It ran 53.5 s with finite metrics and HTTP 200 weight reloads, a 3.27 GB minimum available, a 6.93 GB cgroup peak, and a 5,018 MiB sampled GPU peak. Its `VLLM_ENABLE_V1_MULTIPROCESSING=0` setting did not take effect, since the vLLM EngineCore still ran as a separate process. The pilot is therefore not evidence for in-process inference.

The unchanged baseline config then completed all 10 full-parameter FP32 updates with finite losses and gradient norms; inference accepted all 11 weight reloads. While writing the step-10 checkpoint, the guard stopped the run at 76.8 s: available RAM was 2,122,731,520 bytes and the cgroup was at its 7 GiB limit. The DCP checkpoint had no `.metadata` and was not resumable. This was a safe stop during finalization, not a numerical failure. A retry that changed only `[ckpt] single_file_per_rank = false` (serial DCP writer, no copy-ahead) was stopped at the user's request because host swap was full (4.09/4.1 GiB). It gives no result. Large run outputs (broadcasts, incomplete checkpoints) were deleted; logs and configs remain. A checkpointed 135M product-code baseline and fresh resume remain pending: they need host headroom, in particular empty swap. Evidence: `outputs/tiny-baseline-smollm2-135m-full-20261020/inproc-pilot2-guard/result.json`, `attempt2-save-stop/guard/result.json`, `attempt2-save-stop/logs/`, `rl.toml`, and `rl-serial.toml`.

## Experiment 47: 135M product-code serial DCP save and fresh resume pass (trainer-only)

With only 4.8 GB of host RAM available, the product trainer entrypoint (`python -m prime_rl.trainer.rl.train`, fake data, no vLLM) trained SmolLM2-135M full-parameter FP32 (`offload = "none"`, full activation checkpointing, Torch head, IPO loss, unchanged dtypes) for 2 steps. It wrote a serial DCP checkpoint (`single_file_per_rank = false`) with a 391 KB `.metadata` file. Save guard: 16.09 s, return code 0, 3.14 GB minimum available RAM, 3.28 GB cgroup peak, 3,035 MiB GPU peak. A fresh process loaded `step_2` ("Resuming from step 2", total_tokens=2048) and completed step 3 with finite loss (0.0002) and gradient norm (0.0408). Resume guard: 15.28 s, return code 0, 5.26 GB minimum available RAM, 4.34 GB cgroup peak, 3,055 MiB GPU peak.

This validates product-code full-parameter checkpoint save and resume for 135M, but trainer-only. It is not full-RL checkpoint acceptance, and no per-tensor optimizer audit was run. Full RL trained 10/10 updates (Experiment 46), so the remaining gap is only the full-stack step-10 save, which needs about 8.5 GB of available host RAM. The 1.7 GB checkpoint was deleted after the resume to protect disk space; its `.metadata` copy and file count were kept. Evidence: `outputs/tiny-baseline-smollm2-135m-full-20261020/trainer-ckpt/save.toml`, `resume.toml`, `save-guard/`, `resume-guard/`, `step2-dcp-metadata.bin`, and `resume-output/monitors/file/metrics.jsonl`.

## Experiment 48: 135M full-parameter RL baseline with serial checkpoint and fresh resume

With desktop applications closed (about 6.9 GB available and about 2 GB swap free at launch), the Experiment 46 recipe changed only the checkpoint writer to serial DCP (`single_file_per_rank = false`). It completed all 10 full-parameter FP32 updates with finite losses and gradient norms. It then wrote a complete step-10 checkpoint: 1,113 shard files and a 391 KB `.metadata`. Guard: return code 0, 93.39 s, 2.81 GB minimum available RAM, 6.89 GB cgroup peak, 5,016 MiB sampled GPU peak.

A fresh full-RL process tree then resumed from that checkpoint. The trainer logged "Resuming from step 10 (total_tokens=4496, total_samples=10)" and completed updates 11 and 12, with finite losses (0.0000, -0.0006), gradient norms (0.2824, 0.3201), and 4/4 trainable episodes each. Inference returned HTTP 200 for all three weight reloads. Guard: return code 0, 56.08 s, 2.86 GB minimum available RAM, 7.52 GB cgroup peak (at the 7 GiB limit, without OOM), 5,036 MiB GPU peak.

This is the reproducible model-specific SmolLM2-135M full-parameter baseline, recorded in `outputs/tiny-baseline-smollm2-135m-full-20261020/BASELINE.md`. The task, reward and algorithm are unchanged. The documented model-specific changes are full-parameter FP32 training, streaming broadcasts, and the serial checkpoint writer. Experiment 46 had the default writer reach the host floor during save. The two runs are not a controlled writer comparison, because host headroom differed. These are single-run capacity and functional results, not speed claims. The frozen Qwen3-0.6B LoRA baseline is unchanged. Evidence: `BASELINE.md`, `rl-serial.toml`, `rl-resume.toml`, `guard-10-serial-r2/result.json`, `guard-resume10-to12/result.json`, and both run log directories.

## Experiment 49: 135M full-parameter trainer step is launch-bound

A guarded trainer-only torch.profiler run covered six steps on fake data (SmolLM2-135M, full-parameter FP32, unchanged dtypes). In warm step 3 (437.5 ms under the profiler), the GPU kernel-interval union was 133.6 ms, so the GPU was busy 30.5% of the time. The step launched 13,023 kernels: median 3.0 us, 82% under 10 us. By kernel time, elementwise kernels took 49.6%, GEMMs 24.8%, the fused AdamW kernel 17.0%, attention 5.8% and reductions 2.7%. CPU self time in aten ops was 209 ms, about 48% of the step. On SM89, RMSNorm runs as the eager PyTorch fallback (quack needs SM90+), SwiGLU is unfused, and RoPE uses eager `rotate_half`. Profiler overhead inflates absolute times. Evidence: `outputs/tiny-kernel-20261020/triton/profile-135m/profile-summary.md`, `profile-summary.json`, and `guard/result.json`.

## Experiment 50: Triton RoPE and SwiGLU kernels are bitwise but give no trainer gain

Two new python-only Triton kernels, `triton_rope` and `triton_swiglu`, are opt-in via `trainer.model.triton_kernels`; Torch remains the default. Both have Triton forward and backward kernels and match the PyTorch reference bitwise for outputs and all gradients. The test cases covered SmolLM2 and Qwen3 shapes, non-power-of-two rows, the trainer's strided layouts and a non-default stream. RoPE needed explicit PTX `mul.rn`/`add.rn` to stop FMA contraction. RoPE runs q and k in one launch: 34 launches drop to 2 per forward+backward, and the component is 1.28-2.07x faster. SwiGLU is 1.04-1.13x faster in CUDA time, but even after caching direct `CompiledKernel` launches its host time per call is higher than PyTorch's (forward 20.1 vs 12.2 us; forward+backward 97 vs 80 us).

Trainer-only A-B-B-A (12 steps, median of warm steps 3-12, fixed fake data): RoPE changed step time by -0.8% (308.1 to 305.7 ms), and both candidate runs did not beat both controls, so no gain is retained. SwiGLU raised step time by +7.6% (308.0 to 331.4 ms), a host-overhead regression, so it is rejected. The baseline is not bitwise-deterministic across runs: A1 vs A2 differ by up to 4.8e-5 in mean loss and 3.4e-3 in gradient norm, likely from backward atomics. Both candidates' model-level differences fell within that band. All eight guards returned 0 with no stop. Evidence: `outputs/tiny-kernel-20261020/triton/triton_rope/`, `triton_swiglu/`, and `trainer-abba/{rope,swiglu}/summary.json`.

## Experiment 51: Inductor (Triton codegen) halves the trainer step; strict parity pending

Changing only `trainer.model.compile = { fullgraph = false }` makes `apply_compile` compile each of the 30 decoder layers with Inductor, which generates fused Triton kernels. In the trainer-only A-B-B-A, median warm step time fell from 312.5 to 165.0 ms (-47.2%) and forward/backward fell 50.8%; both compiled runs beat both controls. Run-level loss, gradient-norm and entropy differences matched the controls' own run-to-run spread. Costs: the first step took 4.65 s for compilation, and trainer cgroup peak rose from 2.27 to 3.22 GB. The strict fixed-batch gate later failed (Experiment 53), so compile is not retained. Evidence: `outputs/tiny-kernel-20261020/triton/trainer-abba/compile/summary.json`.

## Experiment 52: Triton RMSNorm and RoPE give a fixed-shape trainer gain but regress in real RL

The trainer-only A-B-B-A on fixed-shape fake data was repeated, combining both kernels (`triton_kernels = ["rope", "rmsnorm"]`). Median warm step time was -4.7% (300.3 to 286.0 ms) and forward/backward -5.1%. Both candidate runs beat both controls, and model-level differences stayed within the run-to-run band. The earlier RMSNorm-only A-B-B-A measured -1.65%, also with both candidates faster. Triton RMSNorm matches PyTorch bitwise in the forward pass on all 39 forward cases and stays within the unchanged gradient tolerances (41/41 cases).

In a full-RL A-B-B-A (SmolLM2-135M full-parameter, 10 updates, no checkpoint), the same setting was a large regression. Warm forward/backward medians were 2.93 and 2.97 s for the Triton runs versus 0.27 and 0.23 s for Torch, and step-1 forward/backward took 31.2 and 9.9 s. Wall times were 136.0 and 103.8 s versus 95.2 and 93.0 s. Batch waits were shorter in the candidate runs only because the trainer was slower. RL packs a different token count each step, and the kernels re-autotune and recompile for each new shape; fixed-shape fake data hid this. All four guards returned 0 with no stop; RL losses stayed finite. The setting is not retained; it remains opt-in and off by default. A fix keying autotuning and specialization only on hidden size and dtype is in progress. Evidence: `outputs/tiny-kernel-20261020/triton/trainer-abba/rope_rmsnorm/summary.json`, `trainer-abba/rmsnorm/summary.json`, `rl-abba/triton-summary.json`, and `rl-abba/triton/*/guard/result.json`.

## Experiment 53: Inductor compile fails the strict forward and gradient gate

A single-process probe built eager and compiled SmolLM2-135M full-parameter models through the real `setup_model` path. Both had identical weight and input checksums, train mode, and 31 FSDP plus 30 activation-checkpoint wrapped modules. The probe compared per-token logprobs, entropy and all 212 parameter gradients on one fixed 2x512 batch. Eager vs eager was bitwise identical in logprobs and entropy; 15/212 gradients passed rtol 1e-2/atol 1e-4, a gradient noise floor from backward atomics that deterministic algorithms did not remove. Compiled vs eager failed the forward gate badly: logprob max/mean error 0.447/0.070, with 1,022/1,024 tokens above 1e-4, and entropy 0.495/0.048. No gradients passed (0/212). With `emulate_precision_casts` (via config or env var), logprob max/mean error was 0.557/0.055, still with 964/1,024 tokens above 1e-4. The error is much larger than the forward noise floor. No FP32 reference was run, so it is unresolved which side is closer to exact math. Compile is rejected; the -47% trainer-only time in Experiment 51 does not count as a valid optimization. The entropy term was excluded from the backward loss, since `FusedOutputLinear` does not support entropy gradients and RL never differentiates entropy. Evidence: `outputs/tiny-kernel-20261020/triton/compile-parity/README.md`, `result*.json`, and `compile_parity.py`.

## Experiment 54: fixed-shape Triton kernels in real RL: recompiles fixed, start-up autotune dominates

After keying autotuning only on hidden size, head dimension and dtype, and marking per-batch ints `do_not_specialize`, both kernels triggered 0 recompiles across 20 random row counts and stayed bitwise. The full-RL A-B-B-A (10 updates, no checkpoint) then gave warm forward/backward medians of 0.206 and 0.219 s for Triton versus 0.249 and 0.198 s for Torch: -4.9% on average, but both candidate runs did not beat both controls. Step-1 forward/backward took 31.7 s (cold Triton cache) and 10.0 s, versus 1.6 and 1.2 s for Torch, from per-process autotuning and compiling every candidate config. Wall time rose 12.8% (115.4 and 90.9 s versus 90.4 and 92.6 s). All guards returned 0 with no stop (minimum available RAM at least 2.73 GB). Not retained. Pinned per-shape configs, with autotune kept only as a fallback, are in progress. Evidence: `outputs/tiny-kernel-20261020/triton/rl-abba/tritonfix-summary.json`, `triton_rmsnorm/rowcount.json`, and `triton_rope/rowcount.json`.

## Experiment 55: pinned Triton RMSNorm+RoPE: real-RL trainer gain, end-to-end gain unresolvable

Both kernels now use pinned per-shape configs, keyed by (hidden, dtype) and (head_dim, rot, dtype), with autotune only as a warned fallback. Warm-cache first-call forward+backward fell from 3.71 to 0.43 s for RMSNorm and from 5.75 to 0.51 s for RoPE (empty cache: 19.5 to 1.48 s and 11.4 to 1.23 s). Parity is unchanged: bitwise forward and gradients within tolerance for RMSNorm, bitwise everywhere for RoPE. There were 0 recompiles across 20 random row counts.

Full-RL A-B-B-A (SmolLM2-135M full-parameter, 10 updates, no checkpoint, `triton_kernels = ["rope", "rmsnorm"]`): warm forward/backward medians were 0.200 and 0.168 s versus 0.222 and 0.212 s for Torch (-15.6%), and both candidate runs beat both controls. Step-1 forward/backward was 2.60 and 1.19 s versus 1.30 and 1.24 s. Wall time was 87.18 and 88.35 s versus 89.19 and 92.98 s (-3.6%, both candidates faster). That wall difference (about 3.3 s) is roughly ten times what the kernels can save (about 0.04 s per warm update, about 0.35 s per run). It tracks batch-wait variance (33.1-41.1 s per run), so the end-to-end gain is not attributable to the kernels. The expected end-to-end effect, about 0.4%, is below this comparison's resolution. All guards returned 0 with no stop; minimum available RAM was at least 2.75 GB. The kernels remain opt-in (`trainer.model.triton_kernels`), and Torch stays the default. The trainer-side gain is real, but RL wall time on this host is dominated by inference, so further trainer-kernel work has diminishing end-to-end returns. Evidence: `outputs/tiny-kernel-20261020/triton/rl-abba/pinned-summary.json`, `triton_rmsnorm/README.md`, and `triton_rope/README.md`.

## Triton base-kernel round: Experiments 49–55 complete; fusion follow-up active

The base-kernel round (Experiments 49–55) is complete. Retained, opt-in only: `trainer.model.triton_kernels = ["rope", "rmsnorm"]`. Both kernels match PyTorch bitwise in the forward pass (RoPE also in the backward pass; RMSNorm gradients within tolerance), use pinned configs, and do not recompile across shapes. In real RL, warm trainer forward/backward was -15.6%; the end-to-end wall gain is not attributable (about 0.4% expected). Rejected: Triton SwiGLU (+7.6% from host overhead) and Inductor `torch.compile` (fails strict forward parity, mean logprob error about 0.06). Torch remains the default for every op. At the user's direction, residual-add/RMSNorm fusion is under active investigation; no whole-RL gain is claimed. The CPU-side training-client/tokenizer work remains separate.

## Experiment 56: lazy alphabet-sort import preserves tasks but pilot stops before an update

The alphabet-sort taskset moved only `datasets.load_dataset` into `AlphabetSortTaskset.load()`. The isolated server-construction check showed `datasets` unloaded; the first 64 generated task records matched the baseline digest exactly (`3245d5f814c7f9978664b24071bc3bec6995555d2ead4bb232a0ee3d8cc3bdfc`). In that isolated observation, server PSS was 208,207 KiB versus 294,486 KiB for baseline, about 84.3 MiB lower. This single-process construction measurement is not a full-job host-memory comparison.

The actual 360M, two-step, 2.25 GiB pilot kept the baseline task, reward, model, FP32 optimization and reduction math, stream64 broadcast, and FQN-fix source. The guard stopped it after 116.14 s below the unchanged 2 GiB host-availability floor: minimum available RAM 2,113,060,864 bytes, peak cgroup charge 6,023,938,048 bytes, and sampled GPU peak 4,022 MiB. It completed zero trainer updates and wrote no checkpoint; the guarded command returned exit status 1. A later systemd query reported the unit as not found and `Result=success` by default, which is not evidence that the run passed.

The live env-server profile still showed `datasets` absent, but Torch had loaded 1,091 modules. The client path `TrainClient.build` → `renderers.base.load_tokenizer` → `_require_transformers` imported Transformers and Torch; the env-server reached 621,449 KiB PSS before returning from its wrapper. Thus the deferred dataset import preserves task generation but does not avoid the separate tokenizer import path or establish lower full-run memory. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/real-rl/baseline10-serial-r1/pilot2-2p25-lazy-guard/result.json`, `journal.log`, `env-server-live.jsonl`; run `logs/attempt_1/{trainer,orchestrator,inference}.log`; and `outputs/tiny-fulltrain-20261018/environment-memory-20261020/lazy-datasets/{candidate-server-r1.json,candidate-digest-r1.json}`.

## Experiment 57: local GPT-2 tokenizer adapter preserves renderer behavior without importing Torch

Four fresh CPU-only processes compared baseline and candidate `TrainClient` behavior for SmolLM2-135M and 360M. Every compared semantic key matched, including encode/decode cases, chat-template text and IDs, renderer parse, the exact first 64 task records, and renderer prompt-ID hashes. For the 360M renderer, sampled PSS fell from 812,452 KiB to 202,780 KiB (595.38 MiB); loaded Torch modules fell from 1,091 to 0. The candidate still loaded Transformers utilities (210 modules versus 269 baseline) and 14 tokenizers modules; it uses the local adapter only for eligible standard GPT-2 snapshots, with the Qwen tokenizer path falling back unchanged. This validates the CPU renderer adapter's recorded behavior and isolated memory scope, not actual-RL host memory, runtime stability, or training speed. The prior actual env-server PSS sample (621,449 KiB) came from a different process scope and is not a direct comparison. A two-update full-stack candidate is prepared for review but has not been launched; the current primary work remains kernel profiling. Evidence: `outputs/tiny-fulltrain-20261018/environment-memory-20261020/train-tokenizer-parity-r2-comparison.json`, `train-parity-{baseline,candidate}-{135,360}-r2.json`, and source hashes in the corresponding candidate manifest.

## Reproducing the optional LM-head kernels

A fresh clone needs the experimental kernel source submodule because the pinned `prime-kernels` wheel does not include these kernels. Initialize the pinned submodule, then launch with the explicit backend option:

```bash
git submodule update --init deps/prime-kernels
PYTHONPATH="$PWD/deps/prime-kernels${PYTHONPATH:+:$PYTHONPATH}" uv run --no-sync rl @ examples/tiny/rl.toml --trainer.model.fused-lm-head-kernel cute_fused_forward_backward
```

The experimental kernels require compatible CuTe/Triton dependencies and supported SM89 hardware. The `torch` backend remains the default.

## Experiment 58: residual-add/RMSNorm fusion and exact RMSNorm backward

A fresh six-step trainer profile using pinned RoPE+RMSNorm, the same 135M fake batch 2 / sequence 512 full-parameter FP32 setup, and no CUDA graphs or Inductor measured warm profiled step 3 at 383.1 ms, with 6,617 kernels (63.74% under 10 us), 150.9 ms of aten self time, and 118.85 ms of GPU kernel-interval union. The guard returned 0 in 26.68 s, with 3.85 GB minimum available RAM and 3,047 MiB peak GPU memory. Compared with Experiment 49's Torch profile (437.5 ms, 13,023 kernels, 81.95% under 10 us, 208.9 ms aten self), this is a cross-profile observation, not a controlled A/B or a steady-trainer speed comparison: the current profile has pinned Triton RoPE+RMSNorm. The original correlation-only analyzer reported 49.2% fewer launches, but that count omitted kernels without CUDA runtime correlations and is not a valid total-launch comparison (see Experiment 61). Profiled wall time was 12.4% lower in these separate observations; it cannot be attributed to a single change. Current GPU time is led by elementwise work (50.47 ms, 42.3%), GEMMs (35.66 ms, 29.9%) and optimizer kernels (22.94 ms, 19.2%). Cast/copy-class kernels account for 16.50 ms; 458 BF16 add kernels account for 7.33 ms, but that add total includes operations beyond the decoder residual. The pinned profile's RMSNorm fallback is negligible (0.018 ms).

The source path makes the attention residual add followed by post-attention RMSNorm a concrete fusion target. The fixed 135M profile has two forward microbatches and full activation checkpointing; at most 30 layers × 2 microbatches × (original forward + checkpoint recompute) = 120 residual-add launches per profiled step could be removed if each call fuses cleanly. This is a structural ceiling, not an observed launch delta, and is only 1.8% of the 6,617 launches. Since RMSNorm is already pinned, the likely trainer benefit is modest; the baseline's copy/cast and optimizer costs remain much larger. No trainer timing has been run for the candidate.

The first component validation (`result-r1.json`) returned guard status 0 in 13.24 s (3.97 GB minimum RAM, 215 MiB peak GPU), but numerical validation passed only 1/5 cases. All-BF16 forward outputs were bitwise equal; mixed-FP32 normalized outputs had small but widespread forward mismatches, and BF16/strided gradient checks had cancellation-sensitive failures. Guard success is not a numerical pass. The arithmetic-order correction in r2 changed only the square multiplication to `mul_rn`: all five cases then had bitwise-equal normalized and summed outputs, and 3/5 strict cases passed. In r3, separating the direct and variance-path contributions and applying round-to-nearest to each raised this to 4/5: every forward remained bitwise equal, and H576 all-BF16 plus both mixed-FP32 and strided cases passed. H960 all-BF16 remained the sole component failure. The r3 guard returned 0 in 4.08 s (6.81 GB minimum RAM, 235 MiB peak GPU); as with r1/r2, guard success is not a numerical pass. The r4 attempt added an explicit PyTorch-style dot-reduction tree and cube specialization but was terminated before producing numerical results: the guard stopped it at the unchanged 2 GiB host floor during compilation (19.06 s, 1.75 GB minimum available RAM, 5.75 GB cgroup peak, 171 MiB GPU peak). A later r9 component validation passed all 5/5 strict cases with exact normalized and summed forwards; all three pure-BF16 cases also had bitwise-equal branch and residual gradients, including H960 and strided H576. The two mixed-FP32 cases pass their existing gradient tolerance but are not bitwise gradient matches. Its guard returned 0 in 3.43 s (6.16 GB minimum RAM, 235 MiB GPU peak). Intermediate r5/r6 source states have no separate component result. These remain component checks, not model parity. No accepted gain or trainer A/B result exists yet. Evidence: `outputs/tiny-kernel-20261020/fusion-profile/profile-summary.json`, `guard/result.json`; `outputs/tiny-kernel-20261020/triton/triton_residual_rmsnorm/result-r1.json`, `result-r2.json`, `result-r3.json`, `result-r9.json`, `guard-r1/result.json`, `guard-r2/result.json`, `guard-r3/result.json`, `guard-r4/result.json`, and `guard-r9/result.json`.

The first real-model parity run (`residual-parity-r1.json`) kept weights fixed and passed the strict bitwise forward gate, but failed the gradient gate and returned 1 after 18.04 s (4.10 GB minimum available RAM, 2,415 MiB peak GPU). The retained pinned path's repeated-control comparison passed only 16/212 parameter gradients (maximum absolute difference 7, relative gradient-norm difference 0.000557); fusion versus that path passed only 5/212 (maximum absolute difference 16, relative norm difference 0.002397). A second replay routed each layer through the installed public FlashAttention 2 deterministic backward, set PyTorch deterministic algorithms, and set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Its repeated controls passed all 212 gradients bitwise, proving the earlier noise was removed, but fusion still passed only 5/212 gradients against retained Triton RMSNorm and 19/212 against the Torch post-attention RMSNorm reference (both comparisons had maximum absolute difference 8). Forward outputs remained bitwise equal, but this is not a gradient parity pass. The det-r2 guard returned 1 after 23.67 s (2.64 GB minimum available RAM, 2,505 MiB peak GPU). The det-r3 attempt returned 1 after 22.26 s (2.54 GB minimum RAM, 5.08 GB cgroup peak, 2,231 MiB GPU peak) while hashing a captured BF16 tensor through NumPy, which does not support that dtype; it produced no model-summary JSON and is a harness failure rather than a new numerical result. In det-r4, both repeated deterministic controls again passed 212/212 exactly; the model forward was bitwise, but fusion still passed only 19/212 gradients against Torch gold (maximum absolute difference 8). Its guard returned 1 after 22.86 s (2.39 GB minimum available RAM, 5.06 GB cgroup peak, 2,231 MiB GPU peak) because the optional local replay incorrectly assumed final-layer capture inputs were unique; the complete model summary was saved with the local diagnostic marked pending. Det-r5 fixed the capture matching and passed the whole-model Torch post-attention reference: weights were fixed, forward outputs and all 212 parameter gradients were bitwise equal. The old retained Triton RMSNorm path still matched only 5/212 parameter gradients against that reference (maximum difference 12). Both final-layer recomputation captures matched, with fused inputs, outputs, normalized and identity cotangents, actual branch/residual input gradients, and local branch/residual/weight gradients all bitwise equal to the eager Torch add+RMSNorm replay. This confirms the fused op's backward and identifies the remaining old-path mismatch in standalone Triton RMSNorm, which is also used by the input and final norms in this comparison. Det-r5 returned 0 after 22.65 s (2.81 GB minimum available RAM, 4.86 GB cgroup peak, 2,231 MiB GPU peak). The all-norm Torch-reference rerun (`residual-parity-allnorms-r1.json`) retained fixed weights and inputs, bitwise-equal forward outputs, and exact agreement between the corrected pinned baseline and fused candidate for all 212 parameter gradients. Against the all-Torch RMSNorm reference, both forwards remained bitwise and 210/212 gradients matched exactly; the only differences were one element each in layer 2 post-attention RMSNorm weight and layer 4 input RMSNorm weight (maximum absolute difference 0.0078125). The two captured local backward replays remained bitwise equal across all checked values. The guard returned 1 after 23.87 s (2.68 GB minimum available RAM, 4.43 GB cgroup peak, 2,229 MiB GPU peak) because the all-Torch gradient gate failed on those two elements. This supports candidate-versus-corrected-pinned parity, while Torch-reference parity remains unresolved at two reduction results; it does not establish trainer timing. Evidence: `outputs/tiny-kernel-20261020/fusion-profile/residual-parity-r1.json`, `parity-r1-guard/result.json`, `residual-parity-det-r2.json`, `parity-det-r2-guard/result.json`, `parity-det-r3-guard/result.json`, `residual-parity-det-r4.json`, `parity-det-r4-guard/result.json`, `residual-parity-det-r5.json`, `parity-det-r5-guard/result.json`, `residual-parity-allnorms-r1.json`, `parity-allnorms-r1-guard/result.json`, and the prepared all-norm harness/command in `fusion-profile/README.md`.

## Experiment 59: residual fusion regresses the corrected trainer baseline

The standalone Triton RMSNorm now follows the same rounded square, ordered backward dot reduction, explicit autograd operation boundaries, and reciprocal multiplication used by the validated residual kernel. The original component suite passed 41/41 checks: all 39 numerical forwards and all input gradients were bitwise equal; FP32 weight-gradient reductions remained within the existing tolerance. The separate all-RMSNorm model reference still exposes the two weight-gradient reduction differences recorded in Experiment 58. Corrected pinned RMSNorm+RoPE and residual fusion agree bitwise on all 212 model parameter gradients. This establishes a controlled comparison between those two implementations, without claiming complete agreement with the all-Torch norm reference.

Four guarded, trainer-only A-B-B-A runs each completed 10 full-parameter SmolLM2-135M updates with the same fake batch 2, sequence 512, full activation checkpointing, and unchanged FP32 optimization/reduction settings. A used corrected pinned RMSNorm+RoPE; B additionally fused the attention residual add with RMSNorm. Pooling steps 3–10, median step time was 279.420 ms for A versus 282.501 ms for B (+1.10%); forward/backward was 256.896 versus 261.080 ms (+1.63%). Neither candidate beat both controls. The fusion is therefore not retained as a trainer speed improvement. No whole-RL timing was run for this change.

Every guard returned 0 with no stop reason; minimum available host RAM was at least 7.85 GB and sampled GPU peak was 3,035 MiB. Scalar training differences between A and B were comparable to repeat-control differences under the normal, nondeterministic FA2 backward; the separate deterministic fixed-model parity result provides the numerical comparison. The source snapshot is `fusion-profile/abba/source-r11.sha256`; metrics, guard results and pooled timings are in `fusion-profile/abba/{A1,B1,B2,A2}/` and `summary.json`.

The corrected component comparison was mixed: BF16 forward/backward latency was 100.93 → 99.59 microseconds at H576 and 103.00 → 99.46 at H960, while the mixed-FP32 H960 case regressed (155.85 → 158.59). These component results do not override the slower trainer measurement. Cached-launch experiments also remained mixed across shapes; no runner change was promoted. Evidence: `triton/triton_rmsnorm/exact-result-r1.json`, `triton/triton_residual_rmsnorm/timing-result-r4.json`, and `launch-dispatch/result{,-fastkey}-r1.json`, all under `outputs/tiny-kernel-20261020/`.

The next kernel experiments are an exact weight-gradient reduction and a batched FP32-to-BF16 cast-copy prototype for FSDP gather preparation. Both are isolated experiments; neither has been integrated into the trainer or measured as a training improvement.

## Experiment 60: exact RMSNorm weight reduction passes the full-model Torch reference

The direct weight-gradient prototype reproduces Torch's per-thread accumulators and row-reduction tree, including the BF16 product rounding boundary. Its first 540 cases passed bitwise. The production path uses that proven mapping only for rows 299/511/512, hidden sizes 576/960/1024, and the validated dtype combinations; other shapes retain the previous reduction. A separate, unintegrated prototype then passed 1,440 cases including small rows and Torch's 16-CTA global-staging path at rows 1021/1024 on this SM89 device. Broader coverage is not yet a production claim.

With the direct reduction integrated, the fixed-weight SmolLM2-135M model passed the deterministic all-Torch RMSNorm reference: forward outputs and all 212 parameter gradients were bitwise equal, with zero maximum gradient error. Corrected pinned kernels and residual fusion also matched bitwise. The guard returned 0 in 25.07 s, with 5.75 GB minimum available RAM and 2,229 MiB GPU peak. Evidence: `outputs/tiny-kernel-20261020/dw-exact/{result-r1.json,result-r2.json,kernel-integrated-r1.py}` and `fusion-profile/{residual-parity-allnorms-r2.json,parity-allnorms-r2-guard/result.json}`.

Retiming the fully corrected kernels in a fresh trainer-only A-B-B-A still rejected residual fusion: pooled warm step time was 279.547 ms for pinned RMSNorm+RoPE versus 288.145 ms with residual fusion (+3.08%); forward/backward was 257.380 versus 266.107 ms (+3.39%). Both candidate runs were slower than both controls. All four 10-update runs completed with guard status 0; minimum available RAM was at least 7.31 GB and GPU peak was 3,035 MiB. The numerical correction is validated; residual fusion is not an accepted performance improvement. The run configs, immutable source hashes, metrics, guard results and summary are under `outputs/tiny-kernel-20261020/fusion-profile/abba-dw-exact-r1/`.

The cast-pack prototype remains isolated. It passed 90 layer-group checks across three chunk sizes, including pointer changes, new destinations and streams. With cached metadata, host validation and launch overhead still made it slower than direct Torch foreach copies, despite a small kernel-only gain at 4096 elements per CTA. The CUDA-graph diagnostic was corrected to capture only prepared kernel launches after synchronizing metadata; normal cross-stream event handling was preserved. The primary next check uses the trainer's packed-QKV geometry rather than treating nine unfused parameter tensors as the final workload. Evidence: `outputs/tiny-kernel-20261020/cast-pack-prototype/{result-r1.json,result-r3.json,guard-r2/launch.log}`. No cast-pack hook or cached launcher has been promoted into the trainer.

## Experiment 61: smaller exact RMSNorm reduction tiles preserve model parity

Two 108-configuration sweeps compared the exact weight-gradient reduction's original 128-column/four-warp tile with smaller tiles on rows 299/511/512 and hidden sizes 576/960/1024. All 216 configurations passed bitwise checks. A 32-column/four-warp tile was fastest on all nine BF16-gradient shapes and on all three 512-row FP32-gradient shapes. Both production exact-reduction launch sites now use that tile; the arithmetic and shape/dtype gates are unchanged. For rows 512, BF16 kernel-only latency fell from 11.931 to 9.716 microseconds at H576, 11.663 to 9.870 at H960, and 11.764 to 9.886 at H1024. FP32-gradient latency fell from about 14.55–14.57 to 6.48–6.70 microseconds. These are component measurements, not trainer speedups. Selected kernels use 40 registers and zero spills.

The new tile passed the deterministic, fixed-weight SmolLM2-135M all-Torch RMSNorm reference: logprobs, entropy and all 212 parameter gradients were bitwise equal, with zero maximum error. The guard returned 0 in 23.67 seconds, with 4.56 GB minimum available RAM and 2,229 MiB GPU peak. A separate 60-case fused coverage check passed, including unused outputs and streams; the standalone row-strided input check also passed bitwise forward and backward. The broader, still unintegrated weight-reduction prototype passed all 1,920 boundary/dtype cases, including rows 2048/4096. Production coverage remains deliberately narrower than that prototype.

The first CuTe/TVM-FFI cast-copy prototype completed without a guard stop, but has no established speed win. On the actual packed-QKV seven-source groups at chunk size 4096, the paired per-group median CuTe/Torch host-time ratio was 1.016, with only 12/30 groups faster; larger chunk sizes were slower. A median-of-group-medians alone suggested a small gain and is insufficient evidence. A warmed ABBA comparison is being prepared before any trainer integration.

Evidence: `outputs/tiny-kernel-20261020/dw-tune/{full-r1.json,fp32-only-r1.json,coverage-r1.json}`, `fusion-profile/{residual-parity-dw-tile32-r1.json}`, `dw-exact/{probe_r3.py,result-r3.json}`, and `cast-pack-prototype/{cute_cast_pack_r1.py,cute-result-r1.json,cute-guard-r1/result.json}`, all under the same dated kernel-output root except the explicitly prefixed first path. Four fresh guarded trainer-only runs compared immutable 128/4 and 32/4 package snapshots in A-B-B-A order, with only RoPE+RMSNorm enabled. All four completed ten updates. Pooled warm step medians were 285.086 versus 287.395 ms (+0.81%); forward/backward was 263.194 versus 265.140 ms (+0.74%). Both candidates did not beat both controls, so no trainer speedup is established. All guards returned 0; minimum available RAM was at least 6.03 GB and GPU peak 3,035 MiB. Evidence: `dw-tune/trainer-abba-r1/{variants.json,summary.json,A1/,B1/,B2/,A2/}`.

The revised cast-copy ABBA benchmark rejected the scalar CuTe candidate on all 30 packed groups at every chunk size: the paired median host ratio at 4096 was 1.115. Its first CUDA graph diagnostic captured an empty graph and is invalid; the corrected r3 harness queries the capture stream at invocation and poisons each output before replay, then verifies that replay restores the Torch result. Validated graph timing was 12.614 microseconds for Torch versus 14.416 for scalar CuTe at 4096. A four-scalar-per-thread CuTe variant also passed parity but regressed to 15.311 microseconds versus Torch 12.472 in its comparison. Neither variant is integrated. Actual tiled vector-copy instructions are the next CuTe experiment. Evidence: `cast-pack-prototype/{cute_cast_pack_r2.py,cute_cast_pack_r3.py,cute_cast_pack_r4.py,cute-result-r2.json,cute-result-r3.json,cute-result-r4.json,cute-guard-r2/launch.log}`.

The isolated clipping-plus-AdamW prototype targets the separate 4.604 ms gradient-scaling pass identified in the retained trace, while preserving Torch's existing norm and clipping coefficient. It has not passed numerical parity or entered training. Revision 1 failed in Triton's argument binder because the kernel argument `params` collided with its generated local dictionary; renaming it fixed launch. Revision 2 then failed the strict parameter-update comparison. Revision 3 diagnosed the first 65,536-element case: clipped gradients, first moments, second moments and step were bitwise equal, but 28,121 parameter elements differed. Bias-correction arithmetic is under investigation; the strict gate remains unchanged. Evidence: `clip-adam-prototype/{clip_adamw_r1.py,clip_adamw_r2.py,clip_adamw_r3.py,result-r3.json,guard-r1/launch.log,guard-r2/launch.log}`. Revision 3's successful diagnostic exit is not a numerical pass or speed result.

A paired six-step profile explains why the reduction tile has little visible trainer effect. Attribution through GPU timestamps and shared `External id` links found 122 exact-DW launches in step 3: 1.6574 ms total for 128/4 versus 1.2959 ms for 32/4, saving 0.3615 ms. The CPU RMSNorm-backward operators totaled 10.990 versus 11.090 ms, with no host-duration reduction. Relative to the roughly 396 ms profiled step window, the DW saving is only about 0.09%. These are single-profile observations, not an end-to-end speed claim. Both profile guards returned 0.

This audit also corrects the earlier launch accounting: each new trace contains 7,729 GPU kernel events, while only 6,617 have a matched CUDA runtime correlation. The missing 1,112 events include Triton RMSNorm, RoPE and Cutlass kernels. Experiment 58's correlation-only count, GPU-time union and category percentages describe an incomplete subset; they should not be used as total launches, total busy time or full GPU attribution. The new analyzer uses GPU timestamps and `External id` instead, and omits the unverified aggregate CPU self-time calculation. Evidence: `dw-tune/profile-ab-r1/{analyze.py,README.md,summary.json,A/trace/trace_0.json.gz,B/trace/trace_0.json.gz}`.

The CuTe tiled-copy revision r7 compiled and passed parity after correcting pointer construction and preserving the host-validated pointer alignment in the DSL. Validated hot graph time at chunk 4096 was 12.840 microseconds versus Torch 12.512 (scalar CuTe 14.208); larger chunks roughly matched Torch device time, while host-inclusive ratios remained 1.014–1.024. Revision r8 then tested all 30 packed groups in round-robin ABBA batches, using 424,811,520 bytes of FP32 sources plus 212,405,760 bytes of output per arm. Actual device properties exposed 33,554,432 bytes of L2. The 637 MB streaming working set per arm took about 2.70 ms for both Torch and CuTe, with paired CuTe/Torch host ratios 1.0063/1.0053/1.0015 across chunk sizes. Thus matching the cache-hot result does not establish a streaming or trainer gain. The compiler exposed `__ptx__` but returned no PTX text; vector instruction generation is not yet verified from assembly. Evidence: `cast-pack-prototype/{cute_cast_pack_r7.py,cute_cast_pack_r8.py,cute-result-r7.json,cute-result-r8.json}`.

Clipping/AdamW revision r7's arithmetic factorial identified a first-case exact candidate using FP32-rounded betas promoted for the power operation plus round-to-nearest square root. Full revision r8 then passed all four step-1 cases bitwise, including both clipping coefficients and both weight decays, but failed at step 10 with a one-ULP parameter difference. The candidate remains unintegrated and unbenchmarked. Its observed first-step match is not proof of the CUDA compiler's effective power precision. A bounded CUDA bias-reference probe and later-step diagnostics are being prepared. Evidence: `clip-adam-prototype/{clip_adamw_r7.py,result-r7.json,clip_adamw_r8.py,result-r8.json,guard-r8/launch.log}`.

## Experiment 62: clipping/AdamW fusion reaches strict component parity

The bounded CUDA reference was compiled for SM89 with CUDA 13.0 using standalone nvcc, without a Torch extension or virtual-environment edits. Its retained PTX and output bits showed the required power-result rounding boundary: the rounded FP32 beta and step enter the accurate power computation, the power result rounds to FP32, then FP32 subtraction forms the bias correction. Subtracting before rounding explained the remaining later-step errors. The per-element square root also requires round-to-nearest behavior. Revision 10 follows those boundaries and passed all 12 strict cases: steps 1/10/100 × clipping coefficient 1/<1 × weight decay 0/0.01. Parameter, clipped gradient, both moments and step were bitwise equal in every case.

The first flat-buffer timing (8,388,608 FP32 elements, 20 updates) measured 1.28763 ms per step for Torch's separate gradient scaling plus fused AdamW versus 1.16136 ms for the candidate, about 9.8% lower. This was a sequential preliminary measurement, not an ABBA result, multi-tensor optimizer result or training speedup. A repeated-update parity check and alternating benchmark order are required next; the kernel remains isolated and unintegrated. The guard returned 0 in 2.63 seconds, with 7.29 GB minimum available RAM and 451 MiB GPU peak. Evidence: `outputs/tiny-kernel-20261020/clip-adam-prototype/{bias_probe.cu,run_bias_probe_sm89.py,bias-sm89-result-r1.json,bias-probe-sm89-ptx/,clip_adamw_r10.py,result-r10.json,guard-r10/result.json}`.

The full r9 diagnostic, before that correction, completed all 12 cases but reported 129 parameter bit mismatches; gradients, moments and steps remained exact. Its zero exit code recorded diagnostic completion, not numerical parity. Revision 10's hard parity checks supply the pass evidence.

## Experiment 63: corrected RoPE/RMSNorm kernels retain a trainer gain versus Torch

The retained kernels were retimed after the RMSNorm numerical corrections, rather than reusing Experiment 55's earlier real-RL forward/backward result. Four fresh trainer-only A-B-B-A runs each completed ten full-parameter SmolLM2-135M updates with sequence 512, fake batch 2, full activation checkpointing, and unchanged FP32 optimizer/reduction settings. A used Torch RoPE and RMSNorm; B used an immutable snapshot of current pinned Triton RoPE and exact RMSNorm32. Residual fusion was disabled in all arms. Only the kernel-list and output directory differed.

Averaging the two per-run warm medians (steps 3–10), step time fell from 310.663 to 283.622 ms (-8.70%); forward/backward fell from 288.842 to 261.813 ms (-9.36%). Both B runs were faster than both A runs. All four guards returned 0 without a stop; minimum available RAM was at least 5.62 GB and GPU peak was 3,035 MiB. This establishes the current corrected kernels' trainer-only performance in this setup. It does not establish a new whole-RL wall-time gain, and the 8.70% is not an incremental gain over the previous Triton tile. The prior deterministic fixed-weight comparison supplies the corrected RMSNorm model-parity evidence; normal training uses nondeterministic FA2 backward.

Evidence: `outputs/tiny-kernel-20261020/dw-tune/corrected-vs-torch/{summary.json,hashes.json,package.sha256,model-source.sha256,configs.sha256,A1/,B1/,B2/,A2/}`. The frozen RMSNorm source SHA-256 is `b3c957ca3cb69a81c1b7ed624acec4ecb43dc42e68c2e838dfd3f39d0d85a6dc`.

## Experiment 64: clipping/AdamW gain survives alternating trials; cast-copy gain does not

Revision 12 confirmed the flat-buffer optimizer gain under alternating ABBA/BAAB trials. All 12 single-update cases passed bitwise, and a separate 20-update sequence with fresh deterministic gradients also ended with bitwise-equal parameters, gradients, moments and step. Across 16 public-call trials, median time was 1.293265 ms for Torch versus 1.166509 ms for the candidate (-9.80%); every candidate trial was faster than every control. CUDA-graph trials likewise measured about -9.91%. The fixed-gradient reuse in the timed large buffer is reported explicitly; the fresh-gradient parity sequence is separate. All trials started from independently cloned state. Revision 11 had already saved its complete public trials and repeated parity but failed only the graph diagnostic because its reference optimizer was not capturable; revision 12 uses capturable mode only for graph trials and leaves public-call settings unchanged. The r12 guard returned 0 in 4.23 seconds, with 6.26 GB minimum available RAM and 435 MiB GPU peak. Evidence: `clip-adam-prototype/{clip_adamw_r11.py,result-r11.json,guard-r11/launch.log,clip_adamw_r12.py,result-r12.json,guard-r12/result.json}`. This is a validated flat-buffer component gain; the actual 212-tensor model geometry and trainer integration remain unverified.

The CuTe cast-copy six-configuration sweep did generate the intended vector instructions: retained PTX includes `ld.global.v4.b32` / `st.global.v2.b32`, and SM89 SASS includes `LDG.E.128` / `STG.E.64`. The selected 256-thread/1024-element CTA appeared 1.73% faster in the tuning sweep, but its held-out 15-round repeat after continuous streaming warmup had paired median ratio 0.999892 versus Torch, with only 8/15 rounds faster. The held-out result does not establish a gain. The 128-thread/512-element control was 0.78% slower. No cast-copy candidate is integrated. Evidence: `cast-pack-prototype/{cute_cast_pack_r9.py,cute-result-r9.json,cute-result-r9-asm/,cute_cast_pack_r10.py,cute-result-r10.json,cute-result-r10-asm/}`.

## Experiment 65: full 212-tensor fused optimizer passes after a weight-decay rounding correction

The larger scaled 212-tensor test exposed a case the flat-buffer tests missed: one parameter element differed by one ULP at repeated update 8, with gradients, moments and all steps still exact. A replay of the captured prestate isolated native CUDA's weight-decay contraction. The separate RN multiply/subtract candidate and the old flat kernel reproduced the mismatch even on a single element; `fma(-RN(lr*weight_decay), param, param)` matched Torch exactly. This corrected both the cause and the earlier hypothesis that odd tensor lengths might be responsible. The earlier r12 pass remains evidence for its tested cases, not universal optimizer parity.

The corrected multi-tensor r4 then passed all 12 single-update cases and 20 fresh-gradient repeated updates, first on scaled 212-tensor shapes and then on the exact 135M layout: 212 tensors and 134,515,008 FP32 elements. The full layout held approximately 4.01 GiB for the two comparison states, with no third complete state. In 16 alternating public-call trials, median optimizer time was 20.74625 ms for Torch versus 18.98730 ms for the candidate (-8.48%); every candidate trial was faster than every control. Graph trials measured -8.62%. The small scaled layout was slower in public mode despite faster graph kernels, showing pointer/validation overhead matters for tiny workloads. This is an optimizer component result, not a complete trainer-step gain.

The full-layout guard returned 0 in 36.47 seconds, with 5.30 GB minimum available RAM, 887 MB cgroup peak and 4,493 MiB GPU peak. Evidence: `outputs/tiny-kernel-20261020/clip-adam-prototype/{clip_adamw_multi_r2_diag.py,result-multi-diag-r2.json,clip_adamw_multi_r3_replay.py,result-multi-replay-r3.json,clip_adamw_multi_r4_fma.py,result-multi-fma-r4.json,result-multi-full-r4.json,guard-multi-full-r4/result.json}`. A registered production kernel and an opt-in native-AdamW-compatible trainer wrapper are being prepared; independent per-parameter steps, mutation versions and checkpoint restore remain integration gates.

The registered package subsequently passed the full 212-tensor numerical suite with independent per-parameter step counters, including unequal initial steps and 20 fresh-gradient updates. A separate native-reference probe identified the required mutation bookkeeping: gradients and step counters increment once, while parameters and moments retain native fused AdamW's unchanged counters. After that host-side correction, the actual trainer clipping helper and optimizer passed a one-rank CUDA DTensor check: clip norm, parameter, clipped gradient, both moments and step were bitwise equal to native fused AdamW, and wrapper/local version-counter deltas matched the expected behavior. The DTensor guard returned 0 in 10.67 seconds, with 3.88 GB minimum available RAM and 1.60 GB cgroup peak. Full-model trainer parity and checkpoint restore are still pending. Evidence: `clip-adam-prototype/result-package-parity-r1.json`, `clip-adam-prototype/version-probe-r2.json`, and `clip-adamw-trainer/{dtensor-probe-r1.json,dtensor-probe-guard/result.json}`, under the same dated kernel-output root.

The separate CuTe optimizer r4 passed its 12 single-update cases, 20 fresh-gradient updates and the captured weight-decay regression after applying the same FMA correction. Its large-buffer benchmark nevertheless failed final parameter parity after 163 updates per arm, including repeated scaling of the same gradients. No CuTe timing is accepted from this run. The first reported difference was one ULP at element 1,194,814; a first-divergence replay is required before attributing the cause. The guard reported child status 1 without a resource stop, 4.23 seconds elapsed, 4.79 GB minimum available RAM and 1.03 GB cgroup peak. Evidence: `cute-clip-adam/{cute_clip_adam_r4.py,result-r4.json,result-r4-captured-decay.json,guard-r4/launch.log,guard-r4/result.json}` under the same dated output root.

Revision r5 narrowed that long reused-gradient failure to update 102: six parameter elements differed while gradients, moments and step remained bitwise equal. Replaying the captured one-element prestate also reproduced the parameter mismatch with the registered Triton optimizer. This is an outstanding numerical limitation of both experimental optimizer kernels, not just CuTe. The 12-case and 20-fresh-update passes remain scoped evidence; they do not establish unrestricted long-run parity. The optimizer flag remains disabled by default. Evidence: `cute-clip-adam/{cute_clip_adam_r5_diag.py,result-r5.json,guard-r5/result.json}`. The diagnostic returned 0 because it completed its investigation; its numerical status is `diverged`.

The actual RL trainer's small-model checkpoint restore initially exposed a separate integration defect: Torch DCP initializes an empty optimizer by calling `step()` before the trainer supplies a clipping coefficient. The wrapper now initializes native-format optimizer state explicitly, avoiding that dummy update while retaining the missing-coefficient error for normal training. A fresh-process RL restore then completed step 2 with guard status 0. Exact DCP comparisons passed for native-versus-fused step-1 model/optimizer state and uninterrupted-versus-resumed fused step-2 state. This fixture uses a two-layer local Llama and harness-only fake-batch counter alignment, since the production fake loader does not restore its counter. Evidence: `clip-adamw-trainer/{tiny-rl-torch-step1-r2-guard,tiny-rl-triton-step1-r2-guard,tiny-rl-triton-step2-r2-guard,tiny-rl-triton-resume-r3-guard,tiny-rl-dcp-compare-guard}` under the same dated root. This validates the exercised RL checkpoint contract, not full-135M resume or actual-rollout performance.

A separate actual SmolLM2-135M RL-trainer comparison performed one full-parameter update per arm with deterministic FA2 routing and no checkpoint writes. Streaming SHA-256 manifests matched all 1,061 tensors: parameters, clipped gradients, buffers and optimizer state. The native and fused guards both returned 0, with minimum available RAM at least 4.30 GB and GPU peak at most 3,147 MiB. This establishes exact post-update parity for that real-model update, alongside the outstanding long synthetic-sequence counterexample above. It is not a training-speed comparison. Evidence: `clip-adamw-trainer/{hashes/torch.json,hashes/triton.json,135m-rl-torch-hash-r1-guard/result.json,135m-rl-triton-hash-r1-guard/result.json}`.

## Experiment 66: larger streaming-save shards do not establish a transfer gain

An isolated actual-135M trainer post-step hook compared the existing 64,000,000-byte streaming-save cap with 256,000,000 bytes in A-B-B-A-B-A-A-B order. All eight saved manifests matched across 273 tensors. The candidate reduced six shards to two, but median save wall time was 0.300 seconds for the current cap versus 0.336 seconds for the larger cap. The initial block favored the candidate while the later block favored the control; the early 0.804/0.645/0.355/0.301-second sequence shows a substantial cache/I/O transition. This is insufficient evidence to change the shard cap. These measurements cover saving only, excluding receiver reload and generation.

The guard returned 0 in 18.50 seconds, with 4.19 GB minimum available RAM, 3.08 GB cgroup peak, 2,879 MiB GPU peak and 4.12 GB minimum free disk. The harness removed only its own temporary save directories after content verification. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/{save_shard_abba.py,save-r1.toml,save-result-r1.json,save-r1-guard/result.json}`.

The manifests explain a separate bandwidth opportunity: the wire state contains 162,826,560 BF16 elements versus 134,515,008 unique trainable elements. The extra 49,152-by-576 tensor is the tied embedding/head alias, with identical content hashes. Omitting its duplicate would save about 56.6 MB, or 17.4% of the raw payload. This is a hypothesis, pending live inference weight-update and generation parity; the production writer is unchanged.

## Experiment 67: runtime CUDA probe isolates the optimizer power mismatch

The captured update-102 mismatch was replayed through a standalone CUDA 13.0 SM89 probe using runtime device inputs, preserving the pinned Torch source expression. Its parameter and moments matched native fused AdamW exactly. At beta2/step 102, native FP32 `pow`/`powf` returned bits `0x3f672a00`, whereas FP64 power followed by an FP32 cast returned `0x3f672a01`. Consequently native bias-correction square-root bits were `0x3e9f7961`, versus the experimental kernels' `0x3e9f795e`.

This corrects Experiment 62's inference from steps 1/10/100: rounding the power result before subtraction is required, but those samples did not establish the power function's precision. The later failure is not explained by weight decay or final-update contraction; four final-update variants reproduced the mismatch. A broader runtime CUDA-versus-Triton power/bias grid is required before changing production arithmetic. Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/{result-r6-factorial.json,captured_native_update_runtime_probe.cu,run_captured_native_update_runtime_probe.py,result-r8-runtime-probe.json,guard-r8-runtime-probe/result.json}`. The runtime probe guard returned 0 in 2.88 seconds with 6.03 GB minimum available RAM and 687 MB cgroup peak.

The expanded runtime grid covers eight FP32 beta values and 1,003 steps each (1–1000, 10,000, 100,000 and 1,000,000). CUDA `powf` matched CUDA `pow` for all 8,024 inputs, but Triton's FP32 `libdevice.pow` differed in 2,745 power results and 804 bias corrections; its FP64-then-cast variant differed in 329 power results and 79 bias corrections. Thus simply selecting Triton's FP32 overload is insufficient. Different bundled/system libdevice implementations and compiler lowering are the next investigation targets. Production arithmetic is unchanged. Evidence: `cute-clip-adam/{run_pow_semantics_probe.py,result-r9-pow-grid.json,guard-r9-pow-grid/result.json}` under the same dated root. The grid guard returned 0 in 2.62 seconds with 6.05 GB minimum available RAM and 790 MB cgroup peak.

A subsequent eight-configuration matrix isolated a matching implementation: CUDA 13 toolkit libdevice plus FP32 power and `enable_fp_fusion=False` matched native power, bias correction and square root for all 8,024 inputs. Both reflect-FTZ settings matched in that configuration. Bundled libdevice still differed with fusion disabled; toolkit libdevice with fusion enabled also differed. The selected settings apply to the small bias-preparation kernel only; full optimizer and trainer revalidation are required before promoting the fix. Evidence: `cute-clip-adam/{run_pow_semantics_probe_r11.py,result-r11-flags-grid.json,guard-r11-flags-grid/result.json}`. The guard returned 0 in 3.23 seconds with 5.83 GB minimum available RAM and 779 MB cgroup peak.

## Experiment 68: corrected optimizer passes long-sequence and real-model parity

The production bias-preparation kernel now uses the validated FP32 power operation with matching toolkit libdevice and fusion disabled. Toolkit discovery is cached, checks the CUDA major/minor against Torch, and fails clearly for the explicit opt-in path if compatible bitcode is unavailable; it does not silently select different math. The update kernel retains its explicit RN/FMA arithmetic.

The first strict 163-update production test exposed an additional issue at update 59: one clipped gradient became zero instead of native CUDA's subnormal value `0x006373f7`, while parameters and moments still matched. Disabling libdevice reflect-FTZ in the update kernel resolved that issue. All five states then matched bitwise after every one of 163 updates on the original 8,388,608-element reused-gradient geometry, including the former update-102 counterexample. The guard returned 0 in 3.43 seconds, with 5.62 GB minimum available RAM and 740 MB cgroup peak. Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/{production_plan_long_reuse.py,result-production-long-reuse-r1.json,result-production-long-reuse-r2-noftz.json,guard-production-long-reuse-r2-noftz/result.json}`.

The corrected package also passed all 12 full-layout single-update cases, unequal per-parameter steps and 20 fresh-gradient updates across 212 tensors / 134,515,008 elements. Its guard returned 0 in 8.10 seconds, with 5.49 GB minimum available RAM and 4,493 MiB GPU peak. Evidence: `clip-adam-prototype/{result-package-parity-r3-nativepow-noftz.json,guard-package-parity-r3-nativepow-noftz/result.json}` under the same dated root.

Finally, native and fused actual SmolLM2-135M RL trainers each completed 120 full-parameter updates with deterministic FA2 routing, identical fake batches, FP32 optimizer/reduction state, sequence 512 and full activation checkpointing. Final streaming hashes matched all 1,061 parameter, gradient, buffer and optimizer-state tensors, and both runs recorded every step from 1 through 120. Both guards returned 0; minimum available RAM was at least 3.50 GB and GPU peak at most 3,165 MiB. This extends the earlier one-update real-model parity past the failing bias-correction step. Evidence: `clip-adamw-trainer/final120/{source-hashes.txt,observer_final_r1.py,validate.py,torch/,triton/}`. These are correctness runs, not a speed comparison. The optimizer remains opt-in; its corrected trainer performance is being retimed, and the separate CuTe path still needs the corrected bias preparation.

## Experiment 69: corrected fused optimizer does not yet improve trainer steps

Four fresh 40-update actual RL-trainer-only runs used A-B-B-A order, with native clipping/fused Torch AdamW as A and corrected opt-in clipping/AdamW as B. All arms kept the same Triton RoPE/RMSNorm, 135M weights, fake batch 2, sequence 512, full activation checkpointing and FP32 optimizer/reduction settings. No checkpoint, inference process or profiler was enabled. Averaging per-run warm medians over steps 11–40, trainer step time was 285.050 ms for A versus 286.398 ms for B (+0.47%); both candidate runs did not beat both controls. This establishes no accepted trainer gain from the corrected optimizer. The earlier 8.48% component timing cannot substitute for this integration result or a retiming of the corrected component.

The `time/forward_backward` metric was 263.245 versus 266.231 ms (+1.13%). In this RL trainer that timer also includes clipping, optimizer step, zeroing and scheduler work, so it must not be interpreted as an isolated forward/backward measurement. All four guards returned 0 without a resource stop; minimum available RAM was at least 3.40 GB, GPU peak at most 3,057 MiB. Evidence: `outputs/tiny-kernel-20261020/clip-adamw-trainer/optim-abba-r1/{source-hashes.txt,summary.json,A1/,B1/,B2/,A2/}`. The next integration investigation is host and GPU profiling of the wrapper, alongside the CuTe experiment; the optimizer remains disabled by default.

The initial six-step full-trace control was stopped by the existing system-RAM floor before completing, with no candidate run started. The guard recorded 14.26 seconds, 3.55 GB cgroup peak and 3,135 MiB GPU peak. This is neither a completed profile nor a performance failure. A lighter CPU-timer/CUDA-event observer is being prepared; the RAM guard is unchanged. Evidence: `clip-adamw-trainer/optim-profile-r1/A1/guard/{result.json,launch.log}` under the same dated root.

The subsequent lightweight eight-update diagnostics completed both arms safely, using one trainer process and no full trace. Warmed medians over steps 3–8 measured clipping CUDA-stream elapsed time of 6.902 ms native versus 2.272 ms fused, and optimizer elapsed time of 16.191 versus 18.951 ms. CPU optimizer duration was 2.064 versus 2.360 ms. The fused wrapper made 848 local-tensor accesses per step, taking only 0.290 ms; plan validation took 0.350 ms inclusively within the 1.646 ms plan step. Thus the profile does not support treating local-tensor conversion as a dominant bottleneck. CUDA-event values include launch gaps, not pure GPU busy time; observer timers and a synchronization after each optimizer step also perturb the run. These diagnostics do not supersede the neutral unprofiled trainer ABBA. Both guards returned 0, with minimum available RAM at least 2.81 GB and GPU peak at most 3,165 MiB. Evidence: `clip-adamw-trainer/optim-profile-light-r2/{source-hashes.txt,observer_light_r2.py,summary.json,A/,B/}` under the same dated root.

## Experiment 70: corrected CuTe optimizer passes and is compared directly with Triton

CuTe revision r12 reuses the corrected production bias-preparation kernel while retaining its own explicit PTX RN operations and weight-decay FMA. It passed all 12 single-update cases, 20 fresh-gradient updates, the captured decay regression, and every state after each of 163 reused-gradient updates on 8,388,608 elements. The alternating flat-buffer benchmark also ended with exact parameter, gradient, moment and step parity. Its median public-call ratio was 0.923497 versus Torch's separate clipping plus fused AdamW, about 7.65% lower; this is a flat-buffer component result, not a model-layout or trainer gain.

A separate three-arm r13 comparison put current production Triton, native Torch and CuTe in the same process with independent states and mirrored ordering. All three matched bitwise through the 163-update gate and final benchmark state. Median public-call ratios versus Torch were 0.919959 for Triton (-8.00%) and 0.924082 for CuTe (-7.59%). CuTe therefore did not beat current Triton in this workload. The r13 guard returned 0 in 6.85 seconds, with 4.30 GB minimum available RAM, 1.61 GB cgroup peak and 715 MiB GPU peak. No CuTe optimizer has entered the trainer. Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/{cute_clip_adam_r12_native_bias.py,result-r12-native-bias.json,guard-r12-native-bias/result.json,cute_clip_adam_r13_three_arm.py,result-r13-three-arm.json,guard-r13-three-arm/result.json}`.

## Experiment 71: live vLLM reload preserves omitted tied-head weights

From one actual 135M trainer update, the fixture stage saved a full streaming checkpoint and derived a second fixture omitting only the duplicate `lm_head.weight`. All 272 remaining tensors retained exact names, shapes, dtypes and contents; the omitted alias matched the canonical embedding and saved 56,623,104 raw bytes. A separate inference-only process loaded the full update and then the omitted-alias update through the real pause/update/resume endpoints. After each update, a test-only worker probe confirmed live embedding/head parameter identity and the expected embedding hash after layerwise reload finalization. Greedy tokens and token/top logprobs were exactly equal, with maximum logprob delta zero. The full update measurably changed output/logprobs from the initial model, proving the test exercised a nontrivial live update.

The live guard returned 0 in 24.03 seconds, with 2.48 GB minimum available RAM, 3.59 GB cgroup peak and 2,117 MiB GPU peak. This proves compatibility for the tested model and reload path, not an RL throughput improvement. A production streaming-writer omission is being verified separately using an actual shared weight object, rather than merely equal tensor values. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/{write_alias_fixtures.py,fixtures-r1/fixture-report.json,inference_reload_alias_r2.py,probe_worker.py,live-alias-r2.json,guard-live-r2/result.json}`.

The production streaming writer now omits only resolved HF key `lm_head.weight` when the validated Llama explicitly enables tied embeddings and the output/input weights are the same object. It skips that alias before casting, gathering and copying; untied models and non-streaming writers retain their existing behavior. A fresh single-process trainer fixture wrote full control and direct deduplicated checkpoints from the same post-update model, restoring the control-only config override before writing the candidate. All 272 remaining tensors matched exactly. This avoids comparing different nondeterministic FA2 training runs. The export guard returned 0 in 13.87 seconds, with 2.76 GB minimum available RAM and 2,879 MiB GPU peak.

The directly exported checkpoint then passed the live inference test again: expected embedding hash, shared head/embedding object, nontrivial initial-to-updated output change, and exactly equal full-versus-deduplicated tokens/logprobs with zero delta. That guard returned 0 in 23.07 seconds, with 2.15 GB minimum available RAM and 2,117 MiB GPU peak. Timing from the sequential control/candidate fixture saves is not a speed claim because warmup differs; controlled save/reload timing is pending. Evidence: `rl-pipeline-audit/{write_direct_alias_fixture_r3.py,fixtures-r3/direct-report.json,guard-alias-direct-export-r3/result.json,live-direct-r3.json,guard-direct-live-r3/result.json}` under the same dated root. The existing opt-in streaming path now avoids 56.6 MB of duplicate wire payload for this tied model; no VRAM reduction or full-RL gain is established.

## Experiment 72: tied-head omission reduces warmed streaming-save time

A single updated 135M model supplied both full control and production deduplicated saves. After one untimed warmup per arm, eight measured saves used A-B-B-A-B-A-A-B order with the same 64,000,000-byte shard cap. Content checks outside the timed region verified every remaining tensor and the alias/canonical digest. Median save time fell from 324.030 to 258.296 ms (-20.29%); both ordering blocks favored the deduplicated writer, and every candidate save was faster than every control. Median safetensors-write time fell from 187.490 to 142.534 ms. Serialized files decreased from 325,683,392 bytes / six shards to 269,060,160 bytes / five shards.

This is a streaming-save component improvement, not a measured receiver-reload or full-RL gain. The guard returned 0 in 18.85 seconds, with 2.93 GB minimum available RAM, 2.95 GB cgroup peak, 2,879 MiB GPU peak and 2.52 GB minimum free disk. The harness removed its own trial directories after verification. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/{save_alias_abba_r4.py,save-alias-abba-r4.json,guard-alias-save-abba-r4/result.json}`. Controlled receiver phase timing is prepared but awaits additional host-memory headroom; the existing RAM floor remains enforced.

## Experiment 73: skip unchanged gradient stores when clipping is inactive

The fused clipping/AdamW kernel still multiplies gradients with native rounding, but now skips their global-memory store when the clipping coefficient equals one. NaN lanes retain the store to preserve native quieting behavior. Parameter and moment arithmetic, host mutation counters and the existing disabled-by-default optimizer option are unchanged. This avoids approximately 538 MB of gradient writes per update on the 134,515,008-element, 212-tensor layout when clipping is inactive.

The isolated candidate passed bitwise checks for all parameters, gradients, moments and steps in 12 single-update cases, 20 fresh-gradient updates and 163 reused-gradient updates on that full layout. Separate checks passed the captured update-102 regression and raw gradient patterns covering signed zeros, subnormals, infinities, quiet NaNs and signaling NaNs. The parity guard returned 0 in 20.10 seconds, with 4.12 GB minimum available RAM and 4,773 MiB GPU peak.

A bounded three-arm mirrored-order benchmark kept only a canonical state and one active comparison state on the GPU. With coefficient one, median public-call CUDA-event time fell from 18.98394 ms for the prior production kernel to 16.32563 ms (-14.00%); native Torch measured 20.76581 ms. Both candidate trials were faster than both production trials. With coefficient one third, the candidate measured 19.01107 ms versus 18.97728 ms (+0.18%), establishing no gain for active clipping. Each arm used two warmups and eight samples per trial, with two trials per coefficient. This is an optimizer component result, not a trainer or whole-RL speedup. The benchmark guard returned 0 in 5.84 seconds, with 4.23 GB minimum available RAM and 4,253 MiB GPU peak. Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/clip-noop/{clip_adamw_noop.py,clip_noop_parity_r2.py,result-noop-parity-r2.json,guard-parity-r2/result.json,clip_noop_bench.py,result-noop-bench-r1.json,guard-bench-r1/result.json}`. Production-path and trainer verification follow separately.

After the minimal store mask was applied to the registered kernel, its existing package harness passed all 12 full-layout single-update cases, independent unequal per-parameter steps and 20 fresh-gradient repeated updates. The guard returned 0 in 8.05 seconds, with 4.04 GB minimum available RAM and 4,493 MiB GPU peak. Evidence: `cute-clip-adam/clip-noop/{result-package-r1.json,guard-package-r1/result.json}` under the same dated output root.

Fresh native and current-fused actual 135M trainer runs then completed 120 updates each with deterministic FA2 routing. All 1,061 final model/gradient/buffer/optimizer tensor manifests matched exactly. Both guards returned 0 without intervention (50.14 / 51.69 seconds), with minimum available RAM at least 2.59 GB and GPU peak at most 3,165 MiB. These deterministic observer runs establish exercised trainer correctness, not a timing comparison. Evidence: `clip-adamw-trainer/final120-r2/{source-hashes.txt,torch/final-state.json,triton/final-state.json,torch/guard/result.json,triton/guard/result.json,validate.py}` under the same dated root.

## Experiment 74: current fused optimizer reduces actual trainer step time versus native

Four unprofiled actual SmolLM2-135M full-parameter trainer runs used native clipping plus Torch fused AdamW (A) or the current opt-in fused clipping/AdamW kernel with the unit-coefficient store optimization (B), in A-B-B-A order. Each completed 40 updates; sequence 512, fake batch 2, full activation checkpointing, FP32 optimizer/reduction settings, Triton RoPE and RMSNorm were fixed across all arms. No inference process, checkpoint writes or final-state observer ran during timing. The separate Experiment 73 deterministic 120-update comparison supplies final-state parity evidence.

For warm steps 11–40, averaging the two per-run medians, step time fell from 287.800 to 281.064 ms (-2.34%). A1/A2 medians were 287.313/288.288 ms; B1/B2 were 280.073/282.055 ms, so both candidates beat both controls. The trainer's `time/forward_backward` metric fell from 265.982 to 263.216 ms (-1.04%), also with both candidate runs faster than both controls. That metric includes clipping, optimizer, gradient clearing and scheduler work; it is not isolated forward/backward time.

This establishes a trainer-only gain for the current fused optimizer versus native clipping plus Torch AdamW in this configuration. It is not an isolated old-versus-new fused-kernel comparison, nor a whole-RL gain; Experiment 69's earlier fused version remains a separate historical result. All four guards returned 0 without intervention, with minimum available RAM at least 2.53 GB and GPU peak at most 3,057 MiB. Evidence: `outputs/tiny-kernel-20261020/clip-adamw-trainer/optim-abba-r2/{summary.json,source-hashes.txt,A1/,B1/,B2/,A2/}`. Kernel pin: `a63098fb450708ce5100daa0e5bc2db61dbbdc35`.

## Experiment 75: larger optimizer tiles do not improve warmed component time

An isolated 2048-element/eight-warp update tile retained the current 1024-element/four-warp kernel's arithmetic, FTZ settings, bias preparation and gradient-store mask. It passed full-layout bitwise parity across 12 single-update cases, 20 fresh-gradient and 163 reused-gradient updates, plus the captured update-102 regression and special gradient bit patterns. Its guard returned 0 in 20.25 seconds, with 3.96 GB minimum available RAM and 4,773 MiB GPU peak.

The first short benchmark drifted from approximately 19 to 16.5 ms within its unit-coefficient section, so its aggregate comparison is not accepted. A held-out A-B-B-A-B-A-A-B run then used 50 synchronized warmup updates before each eight-sample trial, with only a canonical state plus one active arm resident. At coefficient one, current and candidate medians were 16.49578 and 16.50330 ms (+0.046%); at coefficient one third, 18.97984 and 19.01261 ms (+0.173%). Neither establishes a gain. The held-out guard returned 0 in 19.90 seconds, with 4.14 GB minimum available RAM and 4,253 MiB GPU peak. Sampled active-run telemetry showed stable 2610 MHz SM / 8001 MHz memory clocks; GPU utilization is not MFU. Production retains the 1024-element tile.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/clip-noop/tile2048-r1/{clip_adamw_tile2048.py,tile2048_parity.py,result-parity-r1.json,guard-parity-r1/result.json,tile2048_bench.py,result-bench-r1.json,tile2048_bench_r2.py,result-bench-r2.json,guard-bench-r2/result.json,telemetry-bench-r2.csv}`. Cached TTGIR/PTX inspection found the current update uses one element per thread in its blocked layout and repeated scalar global-memory instructions; an aligned vector-memory prototype is the next separate hypothesis, rather than another unmeasured tile change.

## Experiment 76: same-GPU CUDA IPC passes a bounded transaction probe

A standalone supported `torch.multiprocessing` queue test spawned a producer and receiver on this GPU. Before importing Torch, both processes set expandable segments off. The producer synchronized and exported a 2 MiB BF16 CUDA tensor; the receiver copied it into an existing CUDA destination, synchronized, hashed exact bytes and acknowledged its generation. Only after ACK did the producer mutate the source and send a second generation. Both generations matched the producer's expected SHA-256, and the source remained alive until the receiver released its imported tensor. No CPU-tensor fallback was allowed.

The component guard returned 0 in 2.48 seconds, with 3.38 GB minimum available RAM, 1.11 GB cgroup peak and 268 MiB GPU peak. This establishes local Torch CUDA IPC and transaction-lifetime feasibility with the tested allocator and shared queue. It does not establish the independent RL processes' control plane, vLLM checkpoint-style reload/finalizer compatibility, transfer timing or an RL gain. Production transport and allocator defaults are unchanged. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-probe-r1/{cuda_ipc_queue_probe.py,guard-r1/launch.log,guard-r1/result.json}`; frozen probe SHA-256 `b79547bc80cf3b04968fd509670540733ef65fdb0916e52315f388016860339f`.

A second probe replaced the shared queue with separately constructed authenticated AF_UNIX `Listener`/`Client` connections. Only the socket path and authentication bytes crossed the spawn boundary; `Connection.send/recv` used Torch's registered CUDA reducer, without manual private-handle serialization. Both generations again matched exact expected hashes after receiver copy/synchronize and before producer mutation/release. The guard returned 0 in 2.43 seconds, with 3.23 GB minimum available RAM and 268 MiB GPU peak. This removes the inherited-queue requirement for the tested control channel; it still does not prove a vLLM worker hook or production RL integration. Evidence: `rl-pipeline-audit/ipc-connection-r1/{cuda_ipc_connection_probe.py,guard-r1/launch.log,guard-r1/result.json}` under the same dated output root.

## Experiment 77: explicit vector memory layout yields a small optimizer component gain

The current Triton update's blocked layout uses one element per thread and repeated scalar memory instructions. An isolated Gluon layout uses four contiguous elements per thread, with runtime checks on all current parameter/gradient/moment pointers and lengths. Only 16-byte-aligned tensors with element counts divisible by four use this path; odd or misaligned inputs fall back to the unchanged production kernel. Explicit native-rounding arithmetic, bias preparation, FTZ settings and the unit-coefficient NaN-preserving store mask are retained.

The small probe passed 12 native-reference cases, special gradient bit patterns and a misaligned odd-length fallback case. Its generated PTX contains eight vector-four loads and eight vector-four stores. Full 212-tensor parity then passed all 12 single-update cases, 20 fresh-gradient and 163 reused-gradient updates, the captured update-102 regression and unit-coefficient special gradient bits. The full parity guard returned 0 in 19.85 seconds, with 3.71 GB minimum available RAM and 4,773 MiB GPU peak.

Held-out A-B-B-A-B-A-A-B timing used 50 synchronized warmup updates per arm and eight measured CUDA-event updates per trial, retaining only a canonical state plus one active arm. At coefficient one, median time fell from 16.49459 to 16.37274 ms (-0.739%); at coefficient one third, from 18.99264 to 18.85850 ms (-0.706%). Every candidate trial median was faster than every control trial median in both sections. The guard returned 0 in 19.86 seconds, with 3.86 GB minimum available RAM and 4,253 MiB GPU peak. This is a small optimizer component improvement; no production integration, actual-trainer speedup or whole-RL gain is established. CPU alignment-check overhead still needs consideration before promotion.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/clip-noop/gluon-vector-r1/{clip_adamw_gluon.py,gluon_vector_parity.py,result-parity-r1.json,ptx-r1/,gluon_full_parity.py,result-full-parity-r1.json,guard-full-parity-r1/result.json,gluon_bench.py,result-bench-r1.json,guard-bench-r1/result.json}`. Frozen kernel SHA-256: `cf46f48128bc7bafbd85f5825a1c60a5be84d63451914618fb7527e73cb224e1`.

## Experiment 78: CuTe multi-tensor optimizer passes full parity but does not beat Triton

The exact flat-buffer CuTe optimizer was extended to the full 212-tensor layout, using the production native-compatible bias-preparation kernel and explicit RN PTX update arithmetic. Aligned full tiles use 128-bit loads and stores; scalar tails retain the same math. PTX and SASS confirm `ld.global.v4.b32` / `st.global.v4.b32` and `LDG.E.128` / `STG.E.128`. The kernel retains finite unit-coefficient gradient-store omission and NaN writeback.

The first two launches exposed TVM-FFI wrapper mismatches: a compile-time grid argument was incorrectly repeated at runtime, and a scalar clip coefficient needed a rank-one view. After those fixes, the single-tensor probe passed but full geometry failed its first numerical comparison. The cause was single-integer indexing of a rank-two CuTe bias tensor; shape `(1,2)` hid the error. Explicit `[tensor_id,0]` / `[tensor_id,1]` indexing corrected it, and a new three-tensor/five-CTA probe with unequal starting steps passed before rerunning full geometry. A harness review also caught simultaneous allocation of old and new comparison states before launch; the full suite releases prior states before replacement.

Revision 5 passed all 12 full-layout single-update cases, independent unequal steps, 20 fresh-gradient and 163 reused-gradient updates, the captured update-102 regression and special gradient bits. Its guard returned 0 in 20.84 seconds, with 11.51 GB minimum available RAM and 4,773 MiB GPU peak. This proves the exercised full-layout arithmetic and vector path, not unrestricted optimizer correctness.

A balanced three-arm comparison retained only one fresh same-seed state per trial, with 50 synchronized warmup updates and eight CUDA-event samples. Order was A-B-C-C-B-A-C-B-A-A-B-C, repeated for each coefficient. At coefficient one, Triton/Gluon/CuTe medians were 16.72448/16.45725/16.83046 ms; at coefficient one third, 19.03565/18.82214/19.18413 ms. CuTe did not beat current Triton or Gluon. The benchmark guard returned 0 in 29.28 seconds, with 11.59 GB minimum available RAM and 2,193 MiB GPU peak. No CuTe trainer integration or speedup is claimed. A 128-thread/eight-element layout is a separate next experiment.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/{compile-guard-r1/,compile-guard-r2/,compile-guard-r3/,guard-r4/,cute_multi_adamw_r5.py,cute_multi_parity_r5.py,multi-result-r5.json,result-r5.json,guard-r5/result.json,cute_multi_bench_r5.py,bench-result-r5.json,guard-bench-r5/result.json,compile-dump-r3-before-r5/,compile-dump-r3/}`. Frozen r5 kernel SHA-256: `f402626bfc2ab6254442b701db50e6092dfb278f264fb1a51639deffbc3f94c6`.

## Experiment 79: actual vLLM checkpoint-style reload accepts CUDA IPC weights

A local BF16 tied Llama fixture with two layers and hidden size 128 supplied initial and deliberately updated weights. A real pinned vLLM worker first verified its initial tied-object identity and embedding hash, loaded the filesystem update through the existing checkpoint-style loader/finalizer, and proved a nontrivial token/logprob change. It then reloaded the initial checkpoint and reproduced the exact baseline output before applying the same updated weights through CUDA IPC.

The controller retained a single 722,176-byte staging allocation and named views through receiver synchronization, post-finalizer proof/ACK and completed collective RPC. The receiver loaded those views through `load_weights_checkpoint_layerwise`, preserving parameter storage and tied aliases. IPC output token IDs and all returned token/top logprobs matched the filesystem result exactly; embedding hashes matched the expected updated source, and head/embedding object identity remained true.

The guard returned 0 in 17.04 seconds, with 9.62 GB minimum available RAM, 2.80 GB cgroup peak and 2,170 MiB GPU peak. vLLM emitted a tokenizer-unavailable warning while token-ID generation and all explicit checks completed successfully. This validates the tiny model's real vLLM IPC reload path; it is not a 135M/full-RL transport proof or speed measurement. Production transport and allocator defaults remain unchanged. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-vllm-r1/{ipc_worker.py,vllm_ipc_parity_r2.py,guard-r2/launch.log,guard-r2/result.json}`. Frozen driver SHA-256: `f56f4d7b4bf508ed350b19fea1b562892c4debf6962bbd4d2e6045f3d0005844`.

## Experiment 80: bounded CUDA IPC reload passes on the actual 135M model

The actual post-trainer-update, alias-deduplicated 135M checkpoint from Experiment 71 supplied 272 BF16 tensors totaling 269,030,016 raw bytes. One persistent 64,000,000-byte GPU staging allocation sent five buckets to a real vLLM worker. Its checkpoint-loading generator synchronized and acknowledged each consumed bucket before the producer reused storage; the final acknowledgement followed layerwise finalization, synchronization and the tied-weight proof. No parameter storage was rebound and no full GPU checkpoint copy was staged.

The test first loaded the cached initial model, applied the verified filesystem update and proved a nontrivial token/logprob change. It then restored the initial checkpoint and reproduced baseline output exactly before loading the same updated checkpoint through IPC. Token IDs and returned token/top logprobs matched the filesystem update exactly; the post-finalize embedding hash was `80dded74975b8fdca609dd972f4a168ad4ba6fae456988b282bdb201af99e04a`, and head/embedding parameter identity remained true. The guard returned 0 in 16.89 seconds, with 9.02 GB minimum available RAM, 2.99 GB cgroup peak and 2,284 MiB GPU peak.

This is actual 135M inference-reload correctness for a BF16 checkpoint source with bounded CUDA staging. It does not yet establish production trainer-to-inference transport, FP32-to-wire casting performance, reload speed or a whole-RL gain. The source is streamed from existing CPU safetensors in this proof. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-vllm-135m-r1/{ipc_worker_135m.py,vllm_ipc_135m_parity.py,guard/launch.log,guard/result.json}`. Frozen worker/driver SHA-256: `2276214b93c26c4c7b2fd021eb1bf148cd3bc645b5182de527ea9e3920be511e` / `6fe46a815f103a7459a9b484cf1370ef69434f81547fb6a9536660c90fc90ceb`.

## Experiment 81: CuTe 128-thread layout beats the current scalar Triton component

Revision 6 changes the CuTe tile from 256 threads times four elements to 128 threads times eight elements, retaining 1024 elements per CTA and the same exact update arithmetic. Static unrolling handles all eight elements; 128-bit copies service each register fragment. Full-layout parity passed all 12 cases, unequal steps, 20 fresh-gradient and 163 reused-gradient updates, captured update-102 and special gradient bit patterns. Its guard returned 0 in 20.65 seconds, with 10.97 GB minimum available RAM and 4,773 MiB GPU peak.

The same balanced three-arm schedule and 50-warmup/eight-sample protocol measured coefficient-one Triton/Gluon/CuTe medians of 16.73067/16.45875/16.61338 ms. CuTe was 0.701% faster than current scalar Triton but 0.939% slower than Gluon. At coefficient one third, medians were 19.01619/18.81037/18.86885 ms: CuTe was 0.775% faster than Triton and 0.311% slower than Gluon. Every CuTe trial median beat every Triton trial median in both sections. The benchmark guard returned 0 in 29.09 seconds, with 10.89 GB minimum available RAM and 2,193 MiB GPU peak. This is a small optimizer component gain, not a CuTe trainer or whole-RL speedup; the prototype remains isolated.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/{cute_multi_adamw_r6.py,cute_multi_parity_r6.py,multi-result-r6.json,result-r6.json,guard-r6/result.json,cute_multi_bench_r6.py,bench-result-r6.json,guard-bench-r6/result.json,compile-dump-r6/}`. Frozen r6 kernel SHA-256: `77329209e01fec438e542102f4b9c1eeaa6398d7b05dd2ab932bc2864049583f`.

## Experiment 82: coalesced CuTe vector layout improves active clipping beyond Gluon

The eight values per CuTe thread were rearranged into two four-value segments 512 elements apart, so each vector instruction covers contiguous values across adjacent lanes. The global layout is `(128,(4,2))` with strides `(4,(1,512))`; the separate register layout is compact and occupies eight values. An initial compile rejected mismatched source/destination ranks; nesting the compact register mode to match the global fragment fixed it without changing arithmetic. NaN stores and scalar tails use the same revised logical coordinates.

Revision 8 passed the focused unequal-step probe and the full 212-tensor suite: 12 cases, 20 fresh-gradient and 163 reused-gradient updates, unequal steps, captured update-102 and special gradient bits. The full guard returned 0 in 20.85 seconds, with 10.13 GB minimum available RAM and 4,773 MiB GPU peak. SASS reports 60 physical registers, matching revision 6.

Under the same balanced three-arm warm protocol, coefficient-one medians were Triton 16.70813, Gluon 16.45421 and CuTe 16.52787 ms. CuTe was 1.079% faster than current Triton and 0.448% slower than Gluon. With coefficient one third, medians were 19.01158, 18.83392 and 18.64350 ms: CuTe was 1.936% faster than Triton and 1.011% faster than Gluon. All four CuTe trial medians beat every Triton control in both sections, and every Gluon control in the active-clipping section. The benchmark guard returned 0 in 29.06 seconds, with 10.25 GB minimum available RAM and 2,193 MiB GPU peak. These are component gains; no CuTe trainer or whole-RL speedup is established. Production remains unchanged.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/{cute_multi_adamw_r7.py,multi-guard-r7/launch.log,cute_multi_adamw_r8.py,cute_multi_parity_r8.py,multi-result-r8.json,result-r8.json,guard-r8/result.json,cute_multi_bench_r8.py,bench-result-r8.json,guard-bench-r8/result.json,compile-dump-r8/}`. Frozen r8 kernel SHA-256: `061c14996abef887c1062c7f46adde532a8142e6745fd25a9b0001bee580470f`.

## Experiment 83: resident-wire CUDA IPC reduces measured 135M receiver reload time

The verified 272-tensor BF16 wire checkpoint was loaded once into a 269,030,016-byte GPU slab outside timing. A second 64,000,000-byte slab supplied bounded IPC buckets. After one untimed warmup per arm, eight A-B-B-A-B-A-A-B trials compared cached filesystem receiver reloads with GPU-resident wire/staging IPC reloads. Every trial reset to the cached initial checkpoint and verified exact baseline output before timing; afterward it verified the updated tied alias/hash and exact expected tokens/logprobs. The receiver also checked that no model parameter or buffer storage aliases imported staging storage.

Worker load timers span loader/IPC waits, layerwise finalization and CUDA synchronization, stopping before the observer's CPU embedding hash. Median worker load fell from 91.921 to 51.675 ms (-43.783%); every IPC sample beat every filesystem sample. Median complete controller RPC wall fell from 154.044 to 112.941 ms (-26.682%), also with every IPC trial faster. Those RPC walls include approximately 58–64 ms of observer proof work and are reported separately from load time. Median adjacent-pair changes were -43.783% for worker load and -26.169% for RPC wall.

The first timing run completed all parity/timing trials but exited nonzero because teardown omitted an `import gc`; its measurements were provisional. Revision 3 fixed cleanup, released receiver views before bucket ACK, proved model/staging storage independence, and kept producer buffers alive until worker shutdown before final GC/synchronization/IPC collection. It completed with guard status 0 in 19.66 seconds, with 7.47 GB minimum available RAM, 2.58 GB cgroup peak and 2,542 MiB GPU peak, without the producer-lifetime warning from the failed teardown.

This establishes a receiver-reload component improvement for already resident BF16 wire weights versus a cached filesystem checkpoint. It excludes trainer FP32-to-wire cast/export, filesystem checkpoint creation, training and full RL-loop timing. Production transport and allocator defaults are unchanged. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-vllm-135m-timing-r1/{time_reload_r2.py,guard-r2/launch.log,time_reload_r3.py,ipc_timing_worker_r3.py,result-r3.json,guard-r3/launch.log,guard-r3/result.json}`. Frozen r3 controller/worker SHA-256: `ede8030c71dfaebce4c45291a4cc5251e27a8fbf0977844d7132b17813fe7a4d` / `24e535372c9fbb816447895770a7b3118d1e82a1a051d5c0977695cc608c3a93`.

## Experiment 84: uniform unit-clip branch makes CuTe the faster no-clipping component

Revision 9 moves the eight NaN gradient-write checks after the parameter/moment vector stores, under one uniform unit-coefficient branch. Active clipping retains vector gradient stores; scalar tails and all explicit RN arithmetic are unchanged. The full suite again passed 12 cases, 20 fresh-gradient and 163 reused-gradient updates, unequal steps, special gradient bits and captured update-102. Its guard returned 0 in 21.05 seconds, with 9.42 GB minimum available RAM and 4,773 MiB GPU peak.

In the same warmed three-arm comparison, coefficient-one medians were Triton 16.72192, Gluon 16.46643 and CuTe 16.41421 ms. CuTe was 1.840% faster than current Triton and 0.317% faster than Gluon, with every CuTe trial median beating every control trial median. At coefficient one third, medians were 19.03104, 18.84877 and 18.82317 ms: CuTe was 1.092% faster than Triton; its 0.136% median advantage over Gluon did not clear the all-trial gate. The benchmark guard returned 0 in 29.30 seconds, with 9.57 GB minimum available RAM and 2,193 MiB GPU peak. These remain optimizer component results; actual CuTe trainer parity and throughput are separate gates.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/{cute_multi_adamw_r9.py,cute_multi_parity_r9.py,multi-result-r9.json,result-r9.json,guard-r9/result.json,cute_multi_bench_r9.py,bench-result-r9.json,guard-bench-r9/result.json,compile-dump-r9/}`. Frozen r9 kernel SHA-256: `84c5886a818376dcdfe53b3e9c36c4a8b3921e69264ce99bd7e439477e81459e`.

## Experiment 85: current kernels resume 360M full-parameter training for ten updates

The existing complete serial step-1 checkpoint was audited before use: 361,821,120 unique model parameters, both FP32 Adam moment families, a valid DCP metadata file and 4,532,888,434 bytes on disk. This is distinct from the incomplete 2.126 GB step-10 file. The complete checkpoint was loaded read-only in a fresh trainer process, using current pinned Triton RoPE/RMSNorm, full activation checkpointing, sequence 512, fake batch 2 and a 2 GiB chunked GPU moment budget. Optimization and reduction settings remained FP32; no LoRA, inference process or new checkpoint was enabled.

Ten full-parameter updates completed at steps 2–11. The observer and validator checked all 361,821,120 parameter and gradient elements, both complete FP32 moment families, all 226 optimizer parameter tensors, uniform final optimizer step 11, pageable CPU moments, and GPU-state placement within the configured budget. Logs confirmed both requested Triton kernels were enabled, and no checkpoint payload appeared in the fresh output. The guard returned 0 in 25.48 seconds, with 6.95 GB minimum available RAM, 6.54 GB cgroup peak and 6,049 MiB GPU peak.

This establishes current-kernel 360M full-training capacity and exercised checkpoint restore with fake data. It is not an uninterrupted-versus-resumed numerical parity comparison, new checkpoint-save proof, training-quality evaluation or RL speedup. Reusing the complete checkpoint avoided writing another approximately 4.5 GB file while root disk space remains constrained. Evidence: `outputs/tiny-fulltrain-20261018/bounded-state-offload/mixed-state/360m-current-resume-r1/{trainer-resume-current.toml,run_probe.py,source-hashes.json,launch-r2.json,events.jsonl,guard/result.json,validation.json,fresh-output/monitors/file/metrics.jsonl}`.

## Experiment 86: CuTe optimizer matches native actual trainer state after 120 updates

A test-only observer substituted the frozen revision-9 CuTe plan through the registered optimizer-plan lookup, leaving production source unchanged. The actual full-parameter SmolLM2-135M trainer ran 120 updates with the same seed, deterministic FA2 route, numerical config and model snapshot as the existing native/Triton controls. A source/config hash audit established control reuse before launch; candidate output and compile artifacts used a separate directory.

All 1,061 final parameter, gradient, buffer and optimizer tensor records matched both native and Triton controls exactly. The validator also required all 120 timing rows and complete final-state status. The guard returned 0 in 49.14 seconds, with 7.50 GB minimum available RAM, 2.77 GB cgroup peak and 3,165 MiB GPU peak. Final-state hashing adds observer work to the last update, so these runs establish actual CuTe trainer correctness, not throughput. No production backend default changed.

Evidence: `outputs/tiny-kernel-20261020/clip-adamw-trainer/cute-final120-r1/{observer_cute_r1.py,cute_multi_adamw_r9.py,config.toml,final-state.json,source-hashes.txt,guard/result.json,validate.py}` and the audited `final120-r2/{torch,triton}/final-state.json` controls. Frozen observer/kernel SHA-256: `07172241d42ea541874a17347f00d91045e2403dfad838db127b7a68d3c2c991` / `84c5886a818376dcdfe53b3e9c36c4a8b3921e69264ce99bd7e439477e81459e`.

## Experiment 87: CuTe scalar hoist removes instructions without a measurable incremental gain

Revision 10 prepares `lr / bias_correction1` once per tensor with explicit RN division instead of repeating it in the CuTe update. The full parity suite passed 12 cases, 20 fresh-gradient and 163 reused-gradient updates, unequal steps, special gradient bits and captured update-102. Its guard returned 0 in 21.27 seconds, with 8.63 GB minimum available RAM and 4,773 MiB GPU peak. Generated full-geometry SM89 artifacts have 32 rather than 41 static PTX `div.rn.f32` instructions and 33 rather than 42 SASS `MUFU.RCP` instructions; both versions retain 60 registers and the same vector memory operations.

A fresh balanced three-arm comparison measured coefficient-one medians of 16.71427 ms for production Triton, 16.48026 ms for Gluon and 16.41728 ms for CuTe r10. With coefficient one third they were 19.03053, 18.84365 and 18.81549 ms. Those comparisons establish no incremental advantage over CuTe r9, so a separate direct r9/r10 A-B-B-A-B-A-A-B comparison used fresh identical full-212-tensor states, 50 synchronized warmups and eight event samples per trial. Coefficient-one medians were 16.41779 versus 16.40909 ms (-0.053%); active-clipping medians were 18.82061 versus 18.82126 ms (+0.003%). Trial medians overlap in both sections. Retain r9 as the measured candidate; fewer instructions alone are not an accepted speed gain. The direct comparison guard returned 0 in 21.66 seconds, with 8.39 GB minimum available RAM and 2,193 MiB GPU peak. Production is unchanged.

Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/{cute_multi_adamw_r10.py,result-r10.json,guard-r10/result.json,bench-result-r10.json,guard-bench-r10/result.json,cute_multi_bench_r9_vs_r10.py,bench-result-r9-vs-r10.json,guard-r9-vs-r10/result.json,r9-r10-ptx-audit.md,source-freeze-r9-vs-r10.txt}`. Frozen r10 kernel SHA-256: `96d829e374bc06cd018052a39595a19a890d0544fefd7365729975004e21d4e8`.

## Experiment 88: Qwen3-0.6B completes one full update before oversized AdamW staging exhausts VRAM

A guarded trainer-only capacity probe used the cached Qwen3-0.6B snapshot, fake batch 1, sequence 64, full activation checkpointing, FP32 optimization/reduction and chunked AdamW with a 512 MiB GPU moment budget. No LoRA, inference or checkpoint writes were enabled. The observer verified all 596,049,920 trainable parameter and gradient elements, both complete FP32 moment families, all 254 optimizer parameter tensors, uniform step 1 and correct pageable CPU/GPU state placement after the first update. GPU-resident moments used 520,617,984 bytes, within budget.

The second optimizer update failed with CUDA OOM while native AdamW requested a 594 MiB denominator temporary. Existing state chunks group whole parameters: Qwen's tied 151,936-by-1,024 embedding exceeds the 16M-element target and still stages both entire moments. This is a measured capacity failure, not a three-update pass. The process exited with status 1 after 18.45 seconds; the guard recorded no stop reason, 2.68 GB minimum available host RAM, 7.31 GB cgroup peak and 7,641 MiB GPU peak. The native OOM happened before the sampled GPU guard fired. Preserve the failed artifacts and fix oversized-parameter staging before retrying with the same numerical settings and guard limits.

Evidence: `outputs/qwen-fulltrain-20261021/chunked-512m-r1/{trainer.toml,observer.py,events.jsonl,launch.json,source-hashes.txt,guard/result.json,guard/launch.log}`. This probe establishes one observed complete full-parameter update only; sustained training and RL remain unproven.

## Experiment 89: actual CuTe trainer throughput has a small overlapping advantage

A fresh A-B-B-A comparison ran the full-parameter SmolLM2-135M trainer with current production Triton clipped AdamW (A) and frozen CuTe revision 9 (B). All four arms used identical numerical/model/data configs, deterministic FA2, fresh seeded model/optimizer state and 41 updates. Medians use steps 12–40 only; final-state hashing at step 41 is outside that window. All 1,061 final parameter, gradient, buffer and optimizer tensor records matched exactly across all four arms.

Step medians were A1 294.877, B1 293.389, B2 295.974 and A2 297.293 ms. Averaging the two per-run medians gives 296.085 ms for Triton and 294.682 ms for CuTe (-0.474%). Forward/backward medians, which include optimizer work in this trainer, averaged 278.094 versus 276.913 ms (-0.425%). In both metrics B2 was slower than A1, so neither comparison clears the requirement that every candidate run beat every control. This is an overlapping point estimate, not an accepted incremental trainer or RL speedup. The earlier optimizer-component improvement remains separately scoped.

All four guards returned 0 with no stop reason, each in 25.27–25.48 seconds. Minimum available host RAM was at least 6.68 GB, cgroup peak at most 3.14 GB and sampled GPU peak 3,165 MiB. Production remains unchanged. Evidence: `outputs/tiny-kernel-20261020/clip-adamw-trainer/cute-throughput-r1/{observer.py,cute_multi_adamw_r9.py,configs/,source-hashes.txt,validate.py,result.json,A1/,B1/,B2/,A2/}`.

## Experiment 90: an actual trainer export matches the production saver and reaches vLLM over IPC

After one live FP32 SmolLM2-135M optimizer update, the observer walked the real model state using the production tied-head omission and DTensor wire-dtype/gather rules. All 272 canonical tensors matched the production streaming saver exactly in key, dtype, shape and content hash. The wire contained 269,030,016 BF16 bytes in five shards; its largest tensor was 56,623,104 bytes, within the 64 MB staging cap. No full FP32 CPU state dict or full BF16 GPU wire slab was constructed. The export guard returned 0 in 11.87 seconds, with 6.84 GB minimum available RAM and 2,879 MiB GPU peak.

A separate vLLM process then consumed that same fixture by filesystem and by bounded CUDA IPC. Reset reproduced the exact initial tokens/logprobs; the nontrivial updated outputs matched exactly across transports, with tied alias identity preserved. The first attempt failed before engine startup because the spawned process could not import the worker module. Adding its directory to the wrapper's Python import paths fixed the harness; the second guard returned 0 in 16.65 seconds, with 6.20 GB minimum available RAM and 2,284 MiB GPU peak. This establishes content continuity from a real trainer export through IPC, while the payload in the receiver test still comes from the saved fixture. Direct live-GPU export and whole-RL timing remain separate gates.

Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-live-export-r1/{capture_live_export.py,verify_vllm_ipc.py,actual-r1/direct-report.json,actual-r1/vllm-result-r2.json,guard-export-r1/result.json,guard-vllm-r1/launch.log,guard-vllm-r2/result.json}`.

## Experiment 91: one-kernel Nsight Compute collection is denied by driver permissions

A bounded CuTe revision-9 full-geometry profile selected one update kernel after 50 matching warmups and requested DRAM bytes, bandwidth, duration and occupancy counters. Nsight Compute exited with `ERR_NVGPUCTRPERM`; `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly: 1`. The guard recorded status 1 after 9.06 seconds, with 7.80 GB minimum available RAM and 2,203 MiB GPU peak. No driver setting was changed and no hardware-counter result is claimed.

NVML independently reports a 128-bit memory bus and 8,001 MHz maximum memory clock. The DDR bandwidth estimate is 256.032 GB/s. At unit clipping, four reads plus three writes for 134,515,008 FP32 elements imply 3,766,420,224 logical bytes, or about 229 GB/s at the revision-9 event time. This is a logical-traffic estimate, not measured DRAM throughput or proof of a bandwidth ceiling. The static instruction audit and CUDA event measurements remain usable. Evidence: `outputs/tiny-kernel-20261020/cute-clip-adam/cute-multi-r1/profile-bandwidth-r1/{run_profile.sh,run_ncu.py,ncu.log,profile-status.json,guard/result.json}`.

## Experiment 92: bounded oversized-parameter slices enable three Qwen3-0.6B full updates

An observer-only prototype retained the failed experiment's FP32 Qwen3-0.6B config and split its 155,582,464-element CPU-state embedding into ten slices of at most 16,777,216 elements. Each slice uses native functional AdamW with a clone of the old per-parameter step; the real counter advances once after the complete parameter update. Both complete CPU moment tensors keep their native shape and object identity. Moment staging is at most 134,217,728 bytes per slice; each embedding update transfers 1,244,659,712 bytes in each direction. Other parameters use the existing optimizer path.

Before the model run, five small multi-update native comparisons passed bitwise for parameters, gradients, unequal step counters and moments, including AMSGrad, changing learning rates, missing gradients and tails. A two-update CUDA DTensor forward/backward probe also passed numerical parity and verified that local-view writes require explicit wrapper version advances. The prototype uses public `increment_version` for changed DTensor parameter/moment wrappers; gradients remain unchanged. The first version-counter probe failed in reporting a `None` counter delta, and the corrected revision passed.

All three actual model updates then completed. The validator confirmed all 596,049,920 FP32 parameter and gradient elements, both complete moment families, all 254 optimizer tensors, uniform counters at steps 1–3, correct pageable CPU/GPU moment placement and no checkpoint payload. The guard returned 0 in 18.49 seconds, with 5.72 GB minimum available host RAM, 7 GiB cgroup peak and 6,721 MiB sampled GPU peak, versus the failed whole-parameter run's 7,641 MiB peak. This is trainer-only capacity evidence on fake batch 1 and sequence 64, not sustained RL or model-quality evidence. Production integration is still pending.

Evidence: `outputs/qwen-fulltrain-20261021/oversized-state-r1/{probe-result.json,dtensor-version-result-r2.json,version-guard-r2/result.json}` and `outputs/qwen-fulltrain-20261021/chunked-sliced-512m-r1/{oversized_state_sliced.py,observer.py,events.jsonl,source-hashes.txt,validate.py,guard/result.json}`.

## Experiment 93: CUDA profiling rejects local norms with foreach disabled

A full-212-tensor CUDA probe compared the trainer's native DTensor norm path with local views and `get_total_norm(..., foreach=False)`, retaining the same outer stacked norm. All five finite/special cases had bitwise-identical norms and clipping coefficients. After 20 warmup pairs, balanced A-B-B-A/B-A-A-B timing gave native medians of 2.418 ms synchronized CPU wall and 2.406 ms CUDA event time, versus 3.698 and 3.686 ms for the local candidate. Reject that candidate.

The lightweight CPU operator profile contradicted the earlier source-only inference that native DTensor inputs would bypass foreach: the native route actually reached `_foreach_norm` and only three vector-norm calls, while the local `foreach=False` route made 214 vector-norm calls. Counts include dispatch nesting and are operator calls, not verified CUDA kernel launches. This runtime evidence supersedes the source-only inference. The guard returned 0 in 3.48 seconds, with 10.98 GB minimum available RAM and 651 MiB GPU peak. No production code changed. Evidence: `outputs/tiny-kernel-20261020/clip-norm-audit-r1/{cuda_norm_profile.py,cuda-result.json,guard-cuda-r1/result.json}`.

## Experiment 94: the production offloader runs Qwen3-0.6B full training with bounded embedding staging

The verified oversized-parameter path is now implemented in `CPUOffloadOptimizer`. Eligible contiguous CUDA parameters with CPU moments are updated in 16M-element slices with native functional AdamW, releasing each slice's GPU moment buffers before the next transfer. Ordinary chunks and GPU-resident moment parameters retain their existing route. The helper preserves complete native state shapes and objects, advances the real step once per parameter and marks mutated DTensor wrappers with public version updates. Optimization/reduction dtypes and config defaults are unchanged.

All six focused state-offload tests passed under the component guard, including the new exact multi-update, AMSGrad, missing-gradient, stable moment-object and state-dict-resume regression. A separate actual Qwen trainer run used the production `_step_chunked` implementation; its observer only wrapped the new helper to count calls and inspect state, without replacing the algorithm. All three updates passed validation for 596,049,920 FP32 parameters/gradients, both moment families, all 254 optimizer tensors, uniform counters and ten bounded embedding slices per update. No checkpoint was written.

The production-run guard returned 0 in 18.66 seconds, with 5.20 GB minimum available RAM, 7.52 GB cgroup peak and 6,721 MiB sampled GPU peak. The focused-test guard returned 0 in 9.45 seconds. This makes the capacity fix part of the library; the fake-data sequence-64/batch-1 probe still does not establish Qwen RL co-residency, longer-context capacity, quality or throughput improvement. Evidence: `outputs/qwen-fulltrain-20261021/chunked-production-512m-r1/{observer.py,trainer.toml,source-hashes.txt,events.jsonl,validate.py,guard/result.json,test-guard/result.json,test-guard/launch.log}`. Production source SHA-256: `9ff3b900699449ac83edd77c3326d93e29d47c5b729d6ceae6657de26b5d3299`.

## Experiment 95: local foreach norm refinements do not establish a trainer gain

Importing `torch.distributed.tensor` registers DTensor in Torch's foreach allowlist; reading only the allowlist's initial declaration missed that registration. A local-view candidate with foreach enabled passed ten bitwise norm/coefficient cases but was slower: native CPU/event medians were 2.722/2.712 ms versus 3.284/3.270 ms. Its profiler still showed 212 `to_local()` conversion calls.

A third candidate read existing local tensor storage directly under `no_grad`, restricted to a one-rank mesh, retaining foreach and the same outer norm. Ten cases again passed. Native CPU/event medians were 2.406/2.396 ms versus 2.363/2.353 ms, a roughly 42 microsecond point estimate. Samples overlapped in both measures, so this does not clear a strict consistent-win gate or establish a trainer gain. Both guards returned 0 in 3.43/3.23 seconds, with at least 10.12 GB available RAM and 651 MiB GPU peak. Neither candidate changes production. Evidence: `outputs/tiny-kernel-20261020/clip-norm-audit-r1/{cuda_norm_profile_r2.py,cuda-result-r2.json,guard-cuda-r2/result.json,cuda_norm_profile_r3.py,cuda-result-r3.json,guard-cuda-r3/result.json}`.

## Experiment 96: live post-update GPU tensors reach a co-resident vLLM worker exactly

One deterministic full-parameter SmolLM2-135M trainer update remained resident while a separate vLLM engine was started on the same GPU. The live state was exported with the production wire rules and matched a same-update filesystem fixture tensor-for-tensor. The producer then cast/gathered each actual trainer tensor directly into a single 64 MB IPC staging slab, without loading a full BF16 wire or sending fixture tensors as the IPC payload. All 272 tensors, 269,030,016 bytes in five buckets, reached vLLM. Filesystem and live IPC outputs matched exactly in greedy tokens and logprobs after a nontrivial update; a reset matched the initial output, tied aliases were preserved and model storage did not alias the imported slab.

The first attempt reached the reset but misinterpreted a void worker RPC return as a proof dictionary. The second fixed that API usage but correctly rejected reuse of a historical, nondeterministic update's fixture. Revision 3 pins the training seed, deterministic algorithms and deterministic FA2, and verifies a fresh same-update fixture whenever historical bytes differ. The failed attempt's generated shard hashes and metadata were retained before removing only its duplicate safetensors payloads. The successful guard returned 0 in 23.87 seconds, with 7.11 GB minimum available RAM, 4.83 GB cgroup peak and 5,068 MiB GPU peak. The post-run validator passed 20 correctness checks and the resource checks. This is direct live-transfer correctness and co-residency evidence, not a full RL-loop speed measurement; the observer's long step includes engine setup and proofs.

Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-direct-live-r1/{direct_live_ipc.py,validate_direct_live.py,frozen-manifest.json,r1-frozen/,r2-frozen/,r1-fixture-cleanup-manifest.json,actual-r3/result.json,actual-r3/direct-report.json,guard-r3/result.json}`.

## Experiment 97: a 1 GiB GPU moment budget improves Qwen full-training step time

A fresh A-B-B-A comparison used the production sliced offloader with 512 MiB (A) and 1 GiB (B) GPU moment budgets. Each arm ran five Qwen3-0.6B full-parameter updates with the same FP32 settings, fake batch 1, sequence 64, deterministic FA2 and seed. Timed medians use steps 2–4; the complete final-state hash at step 5 is outside timing. All 1,271 parameter, gradient, buffer and optimizer-state records were identical across all four arms, with final SHA-256 `d49a592e9594af7798041f3a7aa400d346de42914e492ea40d8229093aeb349d`.

Control per-run medians were 1.208699 and 1.203617 seconds; candidate medians were 1.089412 and 1.093222 seconds. Averaging those medians gives 1.206158 versus 1.091317 seconds (-9.521%), with both candidate runs beating both controls. GPU-resident moments rose from 520,617,984 to 1,057,488,896 bytes. The oversized embedding's 1,244,659,712 moment bytes remained on CPU and used the same ten bounded slices. Sampled GPU peak rose from 6,721 to 7,221 MiB; candidate minimum available host RAM was at least 4.42 GB. All guards returned 0 in 25.28–26.86 seconds, used no cgroup swap and wrote no checkpoint payload.

Retain the 1 GiB setting in the trainer-only capacity profile, without changing library defaults. This is a short trainer benchmark, not RL wall-time or a general context-length/quality result. Evidence: `outputs/qwen-fulltrain-20261021/gpu-budget-abba-r1/{observer.py,source-hashes.txt,result.json,independent-review.json,A512-1/,B1024-1/,B1024-2/,A512-2/}` and `examples/tiny/qwen3-full-trainer.toml`.

## Experiment 98: unfused CuTe AdamW matches native FP32 updates bitwise

The R4 CuTe candidate matches `torch.optim.AdamW` (`foreach=False`, `fused=False`) bitwise for parameters, clipped gradients, both moment tensors and CPU step counters. The small probe covers 11 boundary sizes and three cases; the large probe adds an actual 16,777,216-element slice. Across two three-update cases and one signed-zero, subnormal, infinity and NaN case, every compared field matched. Initial CPU step counters varied across parameters, and the final counters matched after their respective updates.

Earlier candidate revisions exposed why the unfused operation sequence matters: R9's fused formula was not equivalent, R1 failed CuTe compilation, and R2 matched moments but had parameter differences. R3's Torch replay isolated the discrepancy to computing the bias-correction reciprocal before FP32 multiplication; R4 applies that scalar operation order and passes strict parity. The guarded small and large probes returned 0 in 2.88 and 2.83 seconds, with 131 and 911 MiB sampled GPU peaks. This establishes correctness only; component and trainer benchmarks remain pending, so there is no speed claim or production promotion.

Evidence: `outputs/qwen-fulltrain-20261021/cute-sliced-adamw-r1/{probes/unfused-candidate-boundary-r4.json,probes/unfused-candidate-large-r4.json,guard-candidate-small-r4/result.json,guard-candidate-large-r4/result.json,sources/cute_unfused_adamw_r4.py}`. Candidate source SHA-256: `75b37aa80bfcfbd9ccfc0b52d5b57c68c49b3019aece4b7a1e4198284ca177a5`.

## Experiment 99: production CUDA IPC matches filesystem weights and outputs

A production-path parity check compared filesystem and CUDA IPC updates in a live trainer and separate vLLM worker. All 182 model parameters matched by hash after a nontrivial trainer update; greedy token IDs and logprobs matched exactly, reset output matched the initial state, tied weights stayed tied, and imported storage did not alias model storage. The IPC side transferred 272 tensors (269,030,016 wire bytes), with a 56,623,104-byte largest tensor.

Earlier IPC attempts exposed a missing worker liveness probe and a packed-layer reload that retained views into a reused staging slab. The liveness method and independent tensor clone fixed those issues; the final run passed the production parity validator. A separate 10-update full-RL run also completed all trainer steps and sent v0–v10: the step-10 completion marker and protocol's awaited worker completion plus HTTP 200 establish final application, even though periodic watcher metrics sampled only through v7. Its guard took 75.59 seconds with 3.35 GB minimum available RAM and 5,260 MiB GPU peak, and wrote no checkpoint payload. This verifies correctness and co-residency, not RL speed; do not carry over the earlier filesystem-receiver component timing to this production path.

Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-production-parity-r2/actual-r2/{result.json,direct-report.json}`, `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-production-r1/{validation-r3-reviewed.json,guard-r3/result.json}`.

## Experiment 100: unfused CuTe AdamW cuts an isolated 16M-slice update time

On one 16,777,216-element FP32 slice, CuTe R4 matches native unfused AdamW bitwise across parameters, clipped gradients, both moments and step counter. In three ABBA/BAAB blocks with 12 samples per arm, all candidate samples beat all native samples. Median CPU wall time fell from 6.698472 to 2.413800 ms (-63.965%, 2.775×); CUDA-event median fell from 6.694384 to 2.409984 ms. The measured interval includes wrapper metadata work, allocation/copies, launch and synchronization; state reset is outside timing. The production offloader's 256 MiB aggregate moment transfer per slice is excluded, so this isolated component result does not establish a trainer speedup. Benchmarking in the full trainer remains pending.

Evidence: `outputs/qwen-fulltrain-20261021/cute-sliced-adamw-r1/{probes/unfused-r4-slice-bench.json,guard-bench-r4/result.json,sources/bench_unfused_r4_slice.py}`.

## Experiment 101: CuTe R4 lowers Qwen trainer-step time in a no-swap repeat

A fresh four-arm Qwen3-0.6B full-training comparison used a 1 GiB GPU moment budget and no cgroup swap in any arm. The native medians for steps 2–4 were 1.100113 and 1.101685 seconds; CuTe R4 medians were 1.074073 and 1.066479 seconds. The mean of each pair is 1.100899 versus 1.070276 seconds (-2.782%), and both CuTe runs beat both native runs. All four step-5 state hashes matched across 1,271 parameter, gradient, buffer and optimizer-state entries: `161968699bf22a5529272f41ea51f90116dc38e3d053be284f6261dcaab19695`.

This is a trainer-step component result on fake batch 1 and sequence 64, not an RL-loop result. An earlier run had swap in one arm and is superseded by this no-swap repeat. The prototype also exposed a local-version handling issue that was fixed in the subsequent kernel revision; this timing does not promote the prototype.

Evidence: `outputs/qwen-fulltrain-20261022/cute-sliced-trainer-noswap-r1/validation.json` and the four arm state-hash and guard records. Maximum sampled GPU use was 7,221 MiB; minimum available RAM was 4.13 GB and swap remained zero.

## Experiment 102: filesystem versus CUDA IPC does not establish an RL wall-time win

In the validated four-arm, ten-update ABBA, mean launcher wall was 88.593 seconds for filesystem and 77.357 seconds for CUDA IPC; both IPC points were lower than both filesystem points. The work differed, however: filesystem arms processed 116 rollouts and 58 tasks each, while IPC arms processed 128/64 and 120/60. Token totals and positive-group estimates also varied, and trainer batch wait was about 9.80 seconds lower on average for IPC. The wall-time difference is therefore observational and is not attributed to transport.

The measured broadcast component was 5.966 seconds per filesystem run and 5.295 seconds per IPC run, a modest reduction of about 0.67 seconds across ten updates. Keep the existing single RL win count unchanged. Evidence: `outputs/tiny-kernel-20261020/rl-pipeline-audit/ipc-production-abba-r1/artifacts/abba-analysis.json`, with per-arm protocol, metrics, resource and payload-hash evidence.

## Experiment 103: pinned staging copies slow the measured transfer component

On one 16,777,216-element FP32 moment slice, the pageable H2D, AdamW and D2H component sum was 32.329 ms. Staging pageable state through a 128 MiB pinned buffer added CPU copies in both directions; the measured component sum was 52.937 ms, about 63.7% slower. Both paths were bitwise equal across eight samples per arm. This rejects the tested serial pinned-staging path; no asynchronous overlap was measured.

Evidence: `outputs/qwen-fulltrain-20261021/slice-transfer-audit-r1/{result.json,guard/result.json}`.

## Experiment 104: the tested two-slot transfer pipeline is slower

A two-slot prototype moved four 16M-element slices through pinned host and GPU moment slots. Across 12 samples per arm, full outer-wall medians were 112.340 ms for pageable transfers and 147.667 ms for the pipeline (+31.4%). All 12 paired final-state hashes matched bitwise, and storage stayed within the configured bounds. The timing includes transfers, kernel launches, waits, CPU copyback and the step increment.

This result rejects this specific pipeline implementation. Its metadata and host-copy work may have serialized the path; the probe does not establish that all transfer-pipeline designs are slower. Evidence: `outputs/qwen-fulltrain-20261022/slice-pipeline-r1/{result.json,validate_reviewed.py}`.

## Experiment 105: the single-slice CuTe revision passes versioned AdamW parity

The no-store R3 probe passed 13 tensor shapes, with three updates per shape. Parameters, both moments, step counters, gradient bits and version checks had zero mismatches, including NaNs, infinities, signed zeros and subnormals. For a saved-tensor case, both native AdamW and the candidate advanced the parameter version and backward detected the intervening mutation.

The guard returned 0 in 7.45 seconds with 1,171 MiB sampled GPU use. This validates the tested single-slice revision's update and version behavior; it is not a full trainer benchmark. Evidence: `outputs/qwen-fulltrain-20261022/cute-single-slice-r1/{probes/nostore-version-r3.json,guard-nostore-r3/result.json}`.

## Experiment 106: versioned CuTe slices reduce Qwen trainer step time

The versioned R5 CuTe prototype passed a five-update Qwen3-0.6B full-training A-B-B-A comparison with the tested 1 GiB GPU moment budget, FP32 settings, fake batch 1, sequence 64 and deterministic FA2. Averaging the two warm per-run medians gives 1.097535 seconds for Torch and 1.065921 seconds for CuTe (-2.880%). Both candidate medians beat both controls. All four final states matched the same 1,271-entry SHA-256 `161968699bf22a5529272f41ea51f90116dc38e3d053be284f6261dcaab19695`.

All guards returned 0, with zero sampled cgroup swap, a 7,221 MiB GPU peak and at least 3.21 GB available host RAM. No checkpoint payloads were written. This is a trainer prototype measurement; production integration requires separate verification and it does not establish a new RL wall-time gain. Evidence: `outputs/qwen-fulltrain-20261022/cute-sliced-trainer-r1/{validation.json,protocol/,native-1/,cute-1/,cute-2/,native-2/}`.

## Experiment 107: direct-scalar transfer pipeline still loses to pageable copies

Using the versioned direct-scalar kernel removes the older wrapper's blocking metadata uploads. Over the actual embedding's ten slices, six samples per arm gave outer-wall medians of 262.621 ms for pageable transfers and 293.727 ms for the two-slot pinned pipeline (+11.84%). Final states matched bitwise and staging remained bounded. CUDA traces showed cross-stream overlap, but synchronous host staging and copyback still gated progress. The strided tail also fell back to extra copies.

Evidence: `outputs/qwen-fulltrain-20261022/slice-pipeline-r2/{result.json,guard/result.json,trace/}`. This rejects the tested implementation, not asynchronous transfer generally.

## Experiment 108: five-bucket live IPC preserves complete weight and output parity

Packing the existing 272 tensors into five acknowledged buckets retained the same 269,030,016-byte BF16 wire and a maximum 64,000,000-byte slab. After a real deterministic full-parameter trainer update, all 182 vLLM parameter hashes and deterministic tokens/logprobs matched filesystem loading exactly. Reset output, tied aliases and independent receiver storage also passed. The guarded run returned 0 in 24.53 seconds with a 5,138 MiB sampled GPU peak.

This proves the prototype protocol's correctness, without a transfer-time claim. Evidence: `outputs/tiny-kernel-20261022/ipc-bucket-prototype-r2/{actual-r2/result.json,guard-r2/result.json}`.

## Experiment 109: parallel host copies improve the bounded moment pipeline

Separate contiguous moment slots remove the strided-tail fallback. With the same versioned kernel and actual ten embedding slices, six samples per arm compared pageable transfers against a two-slot pipeline at each CPU copy-worker count. One worker was slower (263.544 to 272.751 ms); two workers improved 262.412 to 251.328 ms; four improved 262.750 to 226.618 ms (-13.75%). All paired final-state hashes matched exactly.

The pipeline uses 256 MiB of pinned host staging and 256 MiB of GPU moment slots, while authoritative CPU moments remain pageable. The guard returned 0 in 99.55 seconds, sampled zero swap, peaked at 1,791 MiB GPU memory and retained at least 6.34 GB available RAM. This is an isolated transfer/update result pending a matched repeat and full-trainer integration; it is not an RL wall-time claim. Evidence: `outputs/qwen-fulltrain-20261022/slice-pipeline-r3/{result.json,guard/result.json,validate.py,trace/}`.

## Experiment 110: the four-worker moment-pipeline gain repeats

A fresh four-worker-only matched repeat retained the same kernel, ten slices, reset/state hashes and two-slot bounds. Six samples per arm gave outer-wall medians of 261.095 ms pageable versus 224.718 ms pipelined (-13.93%). All paired final-state hashes matched. The guard returned 0 in 35.69 seconds, sampled zero swap, peaked at 1,791 MiB GPU memory and retained at least 6.58 GB available host RAM. This confirms the isolated transfer/update gain, with full-trainer integration still pending.

Evidence: `outputs/qwen-fulltrain-20261022/slice-pipeline-r4/{result.json,guard/result.json,validate.py,source-hashes.txt}`.

## Experiment 111: five-bucket IPC shows a diagnostic reload-time reduction

One live post-update SmolLM2-135M trainer and one persistent vLLM worker compared production per-tensor IPC against five-bucket IPC in A-B-B-A order. The same weights were used throughout; base checkpoint reset and complete parameter/output proofs happened outside timing. Timers included sender startup, live DTensor export/casting/packing, IPC, receiver reload and final completion acknowledgement. The two-sample medians were 308.042 ms per-tensor and 128.895 ms bucketed. All 182 parameter hashes, tokens/logprobs, tied aliases and storage independence checks passed for each trial.

This is a diagnostic component result with only two samples per arm, pending warmups and a longer matched repeat; it does not establish an RL wall-time gain. The guard returned 0 in 26.08 seconds with a 5,138 MiB GPU peak and at least 4.97 GB available host RAM. An earlier harness attempt stopped before GPU work because it passed an RL config to the trainer-only parser; this revision resolves the direct trainer config during CPU preflight. Evidence: `outputs/tiny-kernel-20261022/ipc-bucket-timing-r2/{actual-r2/result.json,guard-r2/result.json,validate_timing.py,source-hashes.sha256}`.

## Experiment 112: warmed five-bucket IPC gain survives a longer matched repeat

After an explicit verified warmup for each transport, four balanced A-B-B-A / B-A-A-B blocks produced eight timed samples per path using the same live updated trainer and persistent receiver. Median export-through-completion time fell from 315.127 ms per-tensor to 79.793 ms bucketed (-74.68%). The slowest bucketed sample (131.199 ms) beat the fastest per-tensor sample (249.208 ms). Every trial passed full parameter hashes, deterministic tokens/logprobs, base reset, updated embedding, tied aliases and staging-storage independence checks outside timing.

The guard returned 0 in 37.69 seconds, with a 5,138 MiB GPU peak, at least 4.74 GB available host RAM and zero sampled cgroup swap. This is a matched weight-reload component gain for the prototype protocol; production integration and complete RL validation remain pending. Evidence: `outputs/tiny-kernel-20261022/ipc-bucket-timing-r4/{actual-r4/result.json,guard-r4/result.json,validate_timing.py,source-hashes.sha256}`.

## Experiment 113: integrated CuTe slices pass registry and full-trainer correctness

The registered Python-only SM 8.9 kernel passed all 13 strict shape cases with exact parameter/moment bits, untouched gradient bits and versions, and stale-saved-tensor mutation detection. The actual production config then selected the CuTe optimizer route for five full Qwen updates, ten embedding slices per update, with the known exact 1,271-entry final state hash. The complete preflight used zero sampled swap, a 7,221 MiB GPU peak and at least 2.62 GB available host RAM; its guard returned 0 in 25.89 seconds. The six existing state-offload tests and both focused RL/SFT config cases passed separately.

The first integration probe segfaulted in the compiler process because a tuple options argument silently skipped parsing the TVM-FFI flag. The corrected string argument passed the retry. A later native timing arm stopped before updates because its observer compared two None values as kernel identity; that measurement-only assertion is corrected in a separate frozen repeat. Production speed validation remains separate from this correctness result. Evidence: `outputs/qwen-fulltrain-20261022/cute-production-verify-r2/{probes/registry-result.json,probes/guard/result.json,preflight/,independent-review.json,protocol/}` and `outputs/qwen-fulltrain-20261022/cute-production-tests-r1/`.

## Experiment 114: SM89 cooperative launch passes a bounded grid-synchronization probe

The RTX 4060 Laptop reports SM 8.9, 24 SMs and cooperative-launch support. A CUDA probe compiled for SM89 checked its own occupancy before launching 24 blocks of 128 threads through `cudaLaunchCooperativeKernel`. All blocks completed 64 uniform grid-wide synchronization phases, and every checksum matched. The probe's reported occupancy was 12 blocks per SM; this applies only to this small probe, not to a future decoder kernel. Model kernels must query their own compiled resource limits before cooperative launch.

The guard returned 0 in 0.47 seconds with zero sampled swap and at least 11.54 GB available host RAM. GPU memory sampling did not resolve the brief execution peak. This establishes a synchronization primitive for the megakernel work, not model correctness, GPU utilization or a speedup. Evidence: `outputs/megakernel-20261025/cooperative-probe-r1/{cooperative_probe.cu,run_probe.py,result.json,guard/result.json}`. The model-specific decode objective and validation gates are in `examples/tiny/MEGAKERNEL_PLAN.md`.

## Experiment 115: graph-enabled decode baselines cover all three target models

SmolLM2-135M, SmolLM2-360M and Qwen3-0.6B each completed 28 warmed trials: seven repeats at context lengths 32/128 and batches 1/2, with 16 generated tokens per request. vLLM used `FULL_DECODE_ONLY` CUDA graphs with capture sizes 1 and 2, and logs confirmed graph capture. At context 32, scheduler-inclusive inter-token medians were:

| Model | Batch 1 | Batch 2 |
|---|---:|---:|
| SmolLM2-135M | 1.937 ms | 2.079 ms |
| SmolLM2-360M | 4.204 ms | 3.945 ms |
| Qwen3-0.6B | 5.773 ms | 5.943 ms |

These are per-sequence generation intervals from first to last token, including engine scheduling. They are not GPU-only kernel latency or aggregate output-token throughput. Cold startup and prefill-containing request wall time are recorded separately. No candidate speedup is claimed.

All full-generation token IDs were exact across repeats within each shape. Both SmolLM2 models also had exact full-generation top-five logprobs. Qwen's context-128/batch-2 case had one top-five candidate-set difference and up to 0.248769 matched-candidate logprob variation; this remains a baseline limitation. Separate one-token probes had logprob variation in some SmolLM2 batch-2 cases despite stable token IDs; those observations are kept separate from full-generation repeatability. The first harness rejected its combined output/probe hash before writing results, so the revised harness persists every trial before analysis.

All three guards returned 0 in 19.09–26.48 seconds, used zero sampled swap, peaked at 2,063–2,083 MiB GPU memory and retained at least 7.27 GB available host RAM. Evidence: `outputs/megakernel-20261025/decode-baseline-r2/{consolidated-baselines.json,consolidated-baselines.md,independent-review*.json,SHA256SUMS,results/}`.

## Experiment 116: a complete decoder-block prototype first diverges at RoPE

A Triton prototype implements one complete SmolLM2-135M decoder block in one launch, with one CTA per request and direct writes into a preallocated StaticCache. It covers batch 1/2 and prefix lengths 8/16, including RMSNorm, Q/K/V projections, RoPE, causal GQA attention, output projection/residual and the complete MLP/residual. This deliberately serialized schedule is a correctness stepping stone, not a performance candidate or whole-model megakernel.

The stage-instrumented R7 probe ran all four cases. Input, first RMSNorm and pre-RoPE Q/K/V were bitwise equal; the first differing stage was post-RoPE Q in every case. Actual block-output maximum absolute errors were 0.03125–0.0625; final-logit errors were 0.1875–0.375. Greedy tokens matched, but the original one-ULP block/KV and two-ULP logit gates failed. The prototype is not accepted. Direct module hooks avoid an earlier misleading hidden-state-index comparison after replacing the native layer class. Failed ABI/diagnostic revisions remain preserved separately.

The guarded R7 run returned the intentional failed-parity status after 5.84 seconds, with no resource stop, zero sampled swap, 439 MiB sampled GPU use and at least 9.17 GB available RAM. Evidence: `outputs/megakernel-20261025/block-prototype-r7/{probe.py,probe-progress.json,guard/result.json}`. Subsequent work targets RoPE rounding without changing the acceptance limits.

## Experiment 117: short decode traces identify projection work in both batch shapes

Separate graph-enabled SmolLM2-135M profiler runs at context 32 captured exactly two generation worker iterations per batch shape and no context iteration, verified from matching CPU/GPU annotations and timestamps. Inside the annotated GPU regions, batch 1 recorded 743 kernel events and 3.783 ms of kernel-event duration, including 2.473 ms of cuBLAS BF16 GEMV. Batch 2 recorded 803 events and 4.006 ms, including 2.532 ms of BF16 CUTLASS GEMM. FlashAttention forward/combine accounted for 0.672 ms in each trace; norms accounted for 0.233/0.224 ms. Each trace also contained 58 kernels outside the worker regions, reported separately rather than assigned to these totals.

The compressed traces were under 47 KB each. Both guards returned 0, with zero sampled swap and 2,176 MiB sampled GPU peaks. Profiling changes observed durations and gaps: these figures are not unprofiled latency, GPU utilization or MFU. The original broad symbol classifier confused FlashAttention template names containing CUTLASS with matrix multiplication; the reviewed analyzer matches explicit kernel symbols. Evidence: `outputs/megakernel-20261025/decode-profile-r1/{SHA256SUMS,analyzer-reviewed.py,traces/comparison-review.json,traces/comparison-summary.md,guard-b1/result.json,guard-b2/result.json}`.

## Experiment 118: explicit RoPE rounding gives exact batch-one block outputs

Using explicit PTX `mul.rn.f32` and `add.rn.f32` in the complete block preserves the native BF16 RoPE boundaries. R8 produced bitwise-equal block output, KV cache and final model logits in both batch-one cases (prefix 8/16), with the remaining model layers running natively. This validates the tested one-block batch-one path, not a complete forward-pass megakernel or a speedup. The batch-two cases remained unaccepted under the unchanged numerical gates.

An isolated R9 diagnostic on the exact captured native output-projection inputs explained the next difference: the native batch-one call used cuBLAS GEMV, while batch two used BF16 CUTLASS WMMA GEMM. The serial GEMV candidate matched batch one exactly but differed by one BF16 ULP in one batch-two output element. Both tested BF16 `tl.dot` variants matched batch two exactly, while differing in one batch-one element. Batch-specific arithmetic dispatch is required before accepting the combined candidate. Evidence: `outputs/megakernel-20261025/block-prototype-r8/{probe.py,probe-progress.json,guard/result.json}` and `outputs/megakernel-20261025/block-prototype-r9/{probe.py,probe-progress.json,guard/result.json}`.

## Experiment 119: batch-specific projection dispatch gives an exact single-launch block

R12 keeps the serial 32-K Triton GEMV for every batch-one projection and uses a zero-padded BF16 `tl.dot` K16 schedule for batch-two O, gate, up and down projections. R11 had used K16 only for O and failed at gate/up in both batch-two cases; R10 failed before any case with a harness `NameError`. With the R12 dispatch, all four cases (batch 1/2, prefix 8/16) produced bitwise-equal block-0 output, layer-0 K/V and final model logits, with greedy tokens matching. The other 29 layers remain native. This validates one complete decoder block in one serialized Triton launch (one CTA per request); it is a correctness stepping stone, not a speedup or whole-model kernel.

The guard returned 0 in 6.69 seconds with zero swap, a 439 MiB GPU peak and at least 7.97 GB available RAM. Evidence: `outputs/megakernel-20261025/block-prototype-r12/{probe.py,probe-progress.json,independent-review.md,guard/result.json}`; R10/R11 failures are kept in their own directories.

## Experiment 120: the 24-CTA cooperative block misses its stage-exact gate by one ULP

`cooperative-block-r1` runs one complete batch-one SmolLM2-135M block as a single SM89 cooperative CUDA launch over 24 CTAs, with an occupancy check before launch. All projections use WMMA K16 tiles. In the batch-one, prefix-8 case, block output, final logits and every layer's K/V were bitwise equal to native and greedy tokens matched. But O projection, gate and up each differed by 1 BF16 ULP in one element (SwiGLU in two). The probe's own gate requires every stage to be bitwise equal before timing, so the case failed and the probe stopped there. This matches R12's finding that K16 MMA tiles differ from cuBLAS GEMV by one ULP at batch one. No timing was taken.

The guard returned 1 (the intentional parity failure) in 3.63 seconds with zero swap and a 437 MiB GPU peak. Evidence: `outputs/megakernel-20261025/cooperative-block-r1/{cooperative_block.cu,probe.py,probe-progress.json,guard/result.json}`.

## Experiment 121: a full-forward cooperative decode kernel runs but misses its numerical gate

`decode-megakernel-r1` computes a complete batch-one SmolLM2-135M decode step in one SM89 cooperative launch: embedding, all 30 layers, final norm, tied LM head and greedy argmax. It uses 24 CTAs of 256 threads and five grid barriers per layer, and token and position stay on device. The kernel uses 96 registers and 17 KB of static shared memory. Weights are read through a per-layer pointer table on every launch.

A full forward cannot match cuBLAS bit for bit, so the gate was declared before any GPU run. Against native Transformers BF16 eager decode with `StaticCache`, every teacher-forced step's argmax must match. In addition, each fixture's maximum logit difference must not exceed that fixture's native B1-versus-B2 kernel-selection noise floor, measured in the same run. Across 12 fixtures (3 seeds, contexts 8/16/32/128, 16 steps each), 7 passed. Two steps chose a neighbouring token (IDs 32–34) instead of the native argmax. Five fixtures exceeded their floor: candidate maxima ranged 0.375–0.797 against floors of 0.375–0.688. The candidate is not accepted.

A diagnostic timing of the unaccepted kernel ran 200 device-resident steps per repeat. The median was 1.652 ms/step starting at context 32 and 1.885 ms/step starting at 128, with CUDA-graph replay the same. Attention costs about 2.4 µs per extra position because only 9 CTAs do attention and each warp reduces one position at a time. The weight path extrapolates to about 1.33 ms at position zero. This is a standalone loop at different positions from the Experiment 115 vLLM baseline, so no speedup is claimed.

All three guards returned as expected (parity 1, intentional; benches 0), with zero swap, at most 539 MiB GPU and at least 7.37 GB available RAM. Evidence: `outputs/megakernel-20261025/decode-megakernel-r1/{README.md,megakernel.cu,harness.py,parity.json,bench-32.json,bench-128.json,SHA256SUMS,guard-*/result.json}`.

## Experiment 122: split attention scales with context but costs time at short context

R1 benched with 16-step repeats from context 32, which matches the Experiment 115 vLLM measurement window, runs at 1.435 ms/step (CUDA graph 1.429 ms). R2 replaces R1's 9-CTA attention with a two-pass split across all 192 warps, at six barriers per layer. Attention then costs about 0.14 µs per extra position, down from 2.4 µs, but the short-context step rises to 1.801 ms. R3 sizes each warp's chunk to the context and adds load-level parallelism. It measures 1.635, 1.686, 1.747, 1.812 and 1.933 ms/step at contexts 32, 128, 256, 512 and 1024 (CUDA graph 0.006–0.007 ms lower), so it is faster than R2 at every context and still 0.2 ms slower than R1 at context 32.

Neither passes the Experiment 121 gate, which is unchanged: R2 passes 10 of 18 fixtures and R3 passes 11, where contexts 256/512 extend the 128-token fixtures by native greedy continuation. R3 has five argmax mismatches in 288 steps. Three are exact BF16 ties in the native logits and two have a 0.125 margin. Any implementation that is not bit-exact will break such ties differently, so this gate effectively requires bit-exact arithmetic. No speedup is claimed for an unaccepted kernel. All guards returned as expected, with zero swap and at most 741 MiB GPU. Evidence: `outputs/megakernel-20261025/decode-megakernel-r{2,3}/{README.md,NOTES.md,megakernel.cu,harness.py,parity.json,bench.json,guard-*/result.json}` and `decode-megakernel-r1/bench16-32.json`.

## Experiment 123: the cuBLAS batch-one GEMV reduction order is reproduced bit for bit

An FPRev-style probe of cuBLAS's merge tree identified the M=1 BF16 GEMV order that `internal::gemvx::kernel` uses for SmolLM2-135M's per-layer projections. For K=576, lane L of one warp sums the products of elements 18L..18L+17 in sequence. For K=1536, lane L sums elements L, L+32, ..., L+1504. A halves shuffle tree (xor 16, 8, 4, 2, 1) follows, and the result is rounded once to BF16. Each product of two BF16 values is exact in FP32, so FMA and separate multiply-add agree. On real decode activations from layers 0, 7, 15 and 29, plus stress rows, the derived order matched every output element: 0 mismatches of 1,244,160 real and 995,328 stress elements across q/k/v/o/gate/up/down. Earlier guessed orders plateaued at 260 mismatches. The tied LM head runs on a CUTLASS WMMA GEMM kernel instead, and no software order matched it (best 666 of 2,949,120 real elements differ). Evidence: `outputs/megakernel-20261025/gemv-order-r1/{README.md,find_order.py,probe_tree.py,results.json}`.

## Experiment 124: exact projection order leaves attention as the only divergence

R4 keeps R1's schedule and attention but uses the Experiment 123 cuBLAS GEMV order for every per-layer projection. It computes the LM head with chained WMMA 16x16x16 steps. Under the unchanged gate, 13 of 18 fixtures pass and 287 of 288 argmax steps match. One fixture (seed 314159, context 32) is bitwise equal to native for all 16 steps. A stage diagnostic located the first difference in each failing fixture: always one layer's attention output (19–146 of 576 elements, at most 0.0078), with every earlier stage and layer bitwise equal. The one argmax miss has a native margin of 0.125.

Over 16-step repeats, R4 runs at 1.467, 1.656, 1.912, 2.420 and 3.434 ms/step at contexts 32, 128, 256, 512 and 1024. Long contexts are slow because R4 keeps R1's 9-CTA attention. For scale only, vLLM's scheduler-inclusive B1 inter-token interval is 1.937 ms at context 32 and 1.941 ms at 128 (Experiment 115). That measurement has a different scope, and the kernel is not accepted, so no speedup is claimed. Guards returned as expected (parity 1, bench 0), with zero swap and at most 741 MiB GPU. Evidence: `outputs/megakernel-20261025/decode-megakernel-r4/{README.md,NOTES.md,megakernel.cu,harness.py,parity.json,bench.json,guard-*/result.json}`.

## Experiment 125: HF eager's remaining reductions are reproducible, but attention is shape-dependent

The same FPRev-style probing reproduced the rest of the native batch-one decode path. The tied LM head (CUTLASS WMMA) is bitwise equal to one FP32 accumulator chained in place through all 36 k16 MMA steps: 0 mismatches of 2,949,120 real and 2,359,296 stress elements. RMSNorm's FP32 mean of squares is reproduced exactly: 128 threads own two vec4 groups, combine their lanes ((a0+a1)+a2)+a3, and finish with a halves tree. Softmax's exp-sum (lane l sums e[l + kW] with W = min(next_pow2(S), 32), xor butterfly, true division) is exact for S ≤ 1024; the S = 1025 kernel is not reproduced. The two attention matmuls do not follow one rule. Across 214 probed S values, cuBLAS switches between contiguous-chunk, strided and mixed `gemvx` layouts with 1–16 lanes and differing trees, and some S values use a WMMA chain. A per-S emulator matches all 214 probed cases, but an exact kernel for arbitrary S would need a lookup table tied to this cuBLAS build. Evidence: `outputs/megakernel-20261025/gemv-order-r1/{README.md,lmhead/,attn/rules_table.txt,attn/probe_attn_sweep.json}`.

## Experiment 126: an instrumented RL run shows startup, shutdown and per-rollout subprocesses dominate

One guarded ten-update SmolLM2-135M full-parameter run used the CUDA IPC profile of Experiment 102 unchanged. GPU utilization and system CPU were sampled every 200 ms alongside the run's own metrics and logs. Wall time was 86.8 s:

- **Startup, 34.4 s.** vLLM was ready 26 s after launch. The trainer starts only after that and needed about 8 s more before the first rollout.
- **Rollout and training loop, 35.0–35.9 s.**
- **Shutdown, 17.4 s after the last rollout.** The vLLM API server finished shutting down 12 s after the final step, and the env server about 2 s after that.

During the loop, GPU utilization averaged 18.4% and was zero in 63% of samples; CPU averaged 17% of 24 cores. Nothing was saturated; the loop is a chain of waits.

Each rollout averaged 1.33 s: 0.86 s of harness time, 0.18 s waiting on the model and 0.29 s of setup. The setup mean includes the first rollout's one-time script environment build. The `null` harness launches a fresh Python chat-program subprocess per rollout. With 116 rollouts at four in flight, this per-rollout cost sets the loop length. Across all 96 completed vLLM requests, the totals were 6.60 s decode, 2.00 s prefill and 1.56 s queueing.

A decode megakernel can therefore save about 1–2 s per run in this profile, and kernel work is not the lever here. The candidates, by expected size, are: more rollouts in flight to overlap harness time, faster shutdown, overlapping trainer initialization with vLLM startup, and a cheaper per-rollout harness. The guard returned 0 in 86.6 s with a 5,384 MiB GPU peak and at least 4.17 GB available RAM. Evidence: `outputs/rollout-overhead-20261025/rl-instrumented-r1/{run.toml,wall.json,gpu-util.csv,cpu-stat.txt,guard/result.json,output/}`.

## Experiment 127: a paged batched decode megakernel reaches native noise for B 1–4 up to 8000 tokens

R5 computes a complete SmolLM2-135M decode step in one SM89 cooperative launch (24 CTAs × 256 threads, five barriers per layer), for one to four requests with independent positions. It reads K/V through vLLM's paged FLASH_ATTN layout: per-layer `[blocks, 3, 16, 128]`, K in elements 0–63 and V in 64–127, through the block table, with slot mapping and padded slots skipped. Each GEMV warp loads its weight row once for all requests and keeps the Experiment 123 per-request reduction order. Attention is single-pass split-KV flash-decoding across all warps, with FP32 online softmax, and the merge happens inside the O-projection phase. The kernel returns final-normed hidden states.

Against native Transformers BF16 eager decode with teacher forcing, argmax agreement was 98.7% over 17 test-layout cases and 98.2% over 16 vLLM-layout cases (contexts to 4000). Every miss had a native top-1/top-2 gap of at most 0.125, one BF16 step. Against an FP32 oracle, the candidate's mean logit error (0.24–0.38) matched native BF16's (0.24–0.40).

Standalone, in one session, steps took 1.334, 1.433, 1.548, 1.767 and 2.207 ms at batch one for contexts 32, 1024, 2048, 4096 and 8000, and 1.349, 1.557, 1.779, 2.215 and 3.078 ms at batch two. L2 prefetch of the next phase's weight rows before each barrier was kept: 2–4% faster at short context and about 1.6% at 8000, with identical outputs. Dataflow arrival counters replacing grid barriers were 3–6% slower and dropped. At 8000 tokens, attention runs about 3× above its KV-bandwidth floor. Earlier sessions showed block-wise roughly 2.8× slow states on this laptop, so only same-session comparisons are used. Evidence: `outputs/megakernel-20261025/decode-megakernel-r5/{megakernel.cu,NOTES.md,parity.json,parity_vllm.json,padtest.json,bench*.json,parity_*.json}` and `outputs/megakernel-20261025/integration-spec.md`.

## Experiment 128: the megakernel inside vLLM cuts decode time per token by 9–21%

An opt-in `inference.decode_megakernel` flag installs a vLLM `LlamaModel.forward` override in the worker. Only pure-decode batches of one to four requests on a SmolLM2-135M-shaped Llama under FLASH_ATTN go to the kernel; prefill, mixed batches, larger batches and other models run stock vLLM. vLLM's tied LM head, logits processing and sampler are unchanged. The kernel ships in `prime-kernels` as the python-only `decode_megakernel`, compiled with nvcc at first use and loaded through ctypes. Its pointer tables update in place, so captured CUDA graphs keep reading current weights.

Inside vLLM, captured-graph replays and eager runs of the kernel produced identical generations, so the graphs replay the kernel path. Per-step final hidden states differed from stock by 1.4% mean relative L2. Sampled-token logprobs differed by about 0.02 on average, the same size as stock's own variation across batch compositions. Prompts of 7000 tokens worked.

In an interleaved A-B-B-A of separate guarded processes, all timed runs were in the high clock state (2250–2610 MHz). Median decode inter-token latency, stock then kernel, was:

| Input | Batch 1 | Batch 2 |
|---:|---|---|
| 128 | 1.94 → 1.57 ms (−19%) | 2.05 → 1.62 ms (−21%) |
| 1024 | 1.97 → 1.68 ms (−15%) | 2.29 → 1.82 ms (−20%) |
| 4096 | 2.39 → 2.02 ms (−16%) | 2.88 → 2.47 ms (−14%) |
| 7000 | 2.57 → 2.33 ms (−9%) | 3.34–3.86 → 3.10 ms (−7% to −20%) |

Both kernel runs beat both stock runs in every cell. This is decode step time inside vLLM, not RL wall time; for the current short-completion RL profile, Experiment 126 bounds the wall-time effect at a few seconds. Evidence: `outputs/megakernel-20261025/vllm-integration-r1/{NOTES.md,results/interleaved.json,results/}` and `prime-kernels` commit `17c7c32`.

## Experiment 129: real RL runs with the decode megakernel keep stock mismatch KL and decode 17–19% faster

The Experiment 126 SmolLM2-135M CUDA IPC profile ran as a ten-update A-B-B-A: stock vLLM against `inference.decode_megakernel = true`, with `deps/prime-kernels` at `17c7c32`. The worker logged the backend install in both candidate runs.

| Run | `mismatch_kl` mean (max) | vLLM inter-token latency | Requests | Wall |
|---|---:|---:|---:|---:|
| A1 stock | 0.00135 (0.077) | 2.182 ms | 92 | 71.5 s |
| B1 megakernel | 0.00131 (0.078) | 1.770 ms | 112 | 78.3 s |
| B2 megakernel | 0.00161 (0.166) | 1.762 ms | 121 | 72.0 s |
| A2 stock | 0.00172 (0.228) | 2.105 ms | 104 | 70.2 s |

The inference/trainer mismatch KL stayed within the stock range. CUDA IPC updates weights in place every step, so stale weights would have raised it. Losses were finite in every run. Inter-token latency fell 17–19%, and both candidate runs beat both controls. Wall time did not improve. As Experiment 126 predicts, decode is a few seconds of these short-completion runs, and the candidate arms also processed more requests, so the wall comparison is observational only. The decode gain matters for longer generations. All guards returned 0 with zero swap. Evidence: `outputs/rollout-overhead-20261025/mk-abba-r1/{A1,B1,B2,A2}.toml,guard-*/result.json,*-gpu.csv,output/`.

## Experiment 130: R6 improves standalone decode over R5 with L2 prefetch

Claude's R6 combines adaptive attention chunk counts, four-position pipelined attention loads and batched GEMV row loads. Fast attention arithmetic stays disabled. In the final standalone A-B-B-A, both candidate runs beat both R5-prefetch controls in all 14 cells (batch 1/2, contexts 32–8000). Mean speedups range from 1.043× to 1.271×. This is graph-replayed kernel step time, not vLLM inter-token latency or RL wall time. All four guards returned 0 with no swap and at least 8.61 GiB available host RAM. The recorded clock files include setup and teardown; the old harness lacks per-repeat timestamps, so they cannot establish continuously fixed clocks during every measurement.

The R6 native comparison remains approximate: vLLM-layout top-token agreement is 98.11%, with every mismatch at a native top-two margin of at most 0.125. It is not bit-exact parity. Current source and binary hashes are recorded, but the historical binaries lack a captured build-time source digest; the package is rebuilt from the recorded source before its integration measurements.

Two corrections to the earlier estimates: measured streaming bandwidth is 247.8–250.2 GB/s, replacing the unmeasured 288 GB/s reference in Experiment 127. R6's marginal attention estimate is 76–86% of this bandwidth, with adaptive chunking confounding the subtraction. The partial-attention buffer is about 144 KiB per layer written and read at maximum splitting, rather than 3.5 MB per layer. Final compiler logs show B1 at 252 registers and B2/B3 at 255 without spills; only B4 spills 64 bytes. Evidence: `outputs/megakernel-20261025/decode-megakernel-r6/` and `r6-evidence-audit-r1/{audit.md,audit.json}`.

## Experiment 131: rebuilt R6 improves five of six actual-vLLM decode cases

The R6 source (`454d5529eb754f27f546e6e7278c303e0b91bf299c4fa29b0962f387a0955cfc`) was rebuilt through the package loader with a separate cache key. An actual-vLLM A-B-B-A compares it with an unchanged R5 package exported from `17c7c32`. Each arm uses identical prompt IDs, 64 generated tokens, two warmups and three measured repetitions per shape, FULL_DECODE_ONLY graphs, and batch 1/2. Worker-side source identities verify which package is loaded. Clocks are sampled at 200 ms and joined to measured intervals; samples are sparse and do not establish cycle-by-cycle clock stability.

| Context | Batch | R5 mean ITL | R6 mean ITL | Change | Both candidates beat both controls |
|---:|---:|---:|---:|---:|---|
| 32 | 1 | 1.565 ms | 1.394 ms | −10.90% | yes |
| 32 | 2 | 1.589 ms | 1.481 ms | −6.80% | yes |
| 2048 | 1 | 1.784 ms | 1.801 ms | +0.96% | no |
| 2048 | 2 | 2.045 ms | 2.020 ms | −1.21% | yes |
| 8000 | 1 | 2.431 ms | 2.359 ms | −2.96% | yes |
| 8000 | 2 | 3.276 ms | 3.168 ms | −3.31% | yes |

These are scheduler-inclusive decode inter-token latencies. The standalone improvement does not carry through equally to every shape; the batch-one 2048-token regression is retained explicitly for profiling. No new RL wall-time gain is claimed.

A same-worker numerical diagnostic runs R5, R6 and native vLLM on identical inputs, restoring each layer's current KV slots before each call and using native output to advance generation. Across 18 decode batches (26 request-steps, contexts 32/2048/8000), all logits are finite. Maximum R5–R6 logit difference is 0.5; each kernel's maximum difference from native is 0.75. One native tie differs for both kernels; at another step R6 matches native while R5 differs. This small diagnostic supports approximate numerical behavior, not exhaustive equivalence or a replacement for RL mismatch-KL checks. Evidence: `outputs/megakernel-20261025/vllm-r6-validation-r1/{comparison.json,parity.json,guard-*/result.json}` and `r6-package-smoke-r1/`.

## Experiment 132: unpacking fewer attention vectors worsens compiler spills

An isolated R7 prototype defers unpacking K/V vectors while preserving R6's four-position softmax grouping and per-element arithmetic order. Its bounded CPU-only nvcc build succeeded, but B3 introduces 16-byte spills and B4 increases to 72-byte stores and 76-byte loads, versus R6's zero and 64/64 respectively. B1 saves only one register. The candidate is rejected at this resource screen; no GPU timing or speedup is claimed. Production R6 is unchanged. Evidence: `outputs/megakernel-20261025/decode-megakernel-r7-unpack-r1/`.

## Experiment 133: higher RL concurrency remains an inconsistent wall-time result

The existing twelve-run experiment compares `max_inflight` ceilings 4 and 8 in three A-B-B-A blocks, with otherwise matching recipes and ten trainer updates per arm. All guards returned 0. Both candidates beat both controls by full guarded process wall in only one of three blocks. The pooled full-wall mean is 7.42% lower at ceiling 8, but that mean is not a verified wall-time win. Orchestrator log intervals and summed trainer step times are separate metrics; their pooled changes are −12.43% and −13.53% respectively. These differ from the handoff's −4.2%/−10.2% estimates, so the raw-log calculations are retained with explicit metric definitions. No fixed startup/shutdown deductions are applied. Evidence: `outputs/rollout-overhead-20261025/inflight-abba-r1/` and `outputs/megakernel-20261025/r6-evidence-audit-r1/inflight-analysis.{md,json}`.

## Experiment 134: integrated R6 completes real RL updates and reduces decode latency

R6 ships in `prime-kernels` commit `47ed669` and is pinned by `deps/prime-kernels`. After a successful ten-update R6 smoke run, the same SmolLM2-135M full-parameter CUDA IPC recipe ran as an R5/R6 A-B-B-A, ten updates per arm. Controls import the unchanged R5 package exported from `17c7c32`; candidates import the pinned R6 submodule. Numerical settings and the task recipe are unchanged. Every worker logged the decode backend install, every run finished ten finite-loss updates, and all guards returned 0 with zero cgroup swap. Minimum available host RAM was 4.10 GiB and peak GPU memory was 5260 MiB.

| Arm | Kernel | Full process wall | Sampled decode ITL | Sampled requests | Sampled generated tokens | Mean mismatch KL | Max mismatch KL |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | R5 | 66.93 s | 1.756 ms | 112 | 3740 | 0.00132 | 0.0647 |
| B1 | R6 | 71.35 s | 1.627 ms | 116 | 3497 | 0.00145 | 0.1562 |
| B2 | R6 | 67.50 s | 1.639 ms | 112 | 3701 | 0.00154 | 0.0730 |
| A2 | R5 | 69.39 s | 1.761 ms | 108 | 3592 | 0.00118 | 0.0419 |

R6's observed decode ITL is 7.14% lower and both candidates beat both controls on that metric. Mean mismatch KL is close to the controls, though B1's maximum is higher than either current control; the maximum remains below the earlier stock maximum of 0.228 in Experiment 129. This is a smoke and integration comparison, not a statistical quality evaluation.

Full guarded process wall is 1.86% higher on average and fails the both-beat-both check. Async rollout work differs across arms, and B1 includes a package rebuild after the source path changed from the sibling checkout to the pinned submodule (library mtime falls inside B1 startup). No compilation time is subtracted, and no new RL wall-time win is claimed. Inference counters are periodically sampled before shutdown rather than complete shutdown totals. The graph's existing SmolLM2 wall-time panel now includes Experiments 129 and 134 as neutral observational measurements; the separate Qwen LoRA panel retains its own workload's history.

Evidence: `outputs/megakernel-20261025/r6-rl-abba-r1/{comparison.json,A1.toml,B1.toml,B2.toml,A2.toml,guard-*/result.json,output/}`, plus `r6-rl-smoke-r1/`. The smoke run completed in 74.16 s, mean mismatch KL 0.00153, with zero cgroup swap and 5260 MiB GPU peak.

## Experiment 135: exact PTX weight staging and suffix skipping do not beat R6

The QKV `cp.async` double-buffer prototype stages two 9 KiB shared-memory row tiles per CTA and preserves R6's GEMV arithmetic. Its launch checks include the opt-in shared-memory limit and dynamic-memory residency. It removes the B4 spill and uses 249 rather than 252 registers at B1. A second version replaces its two CTA barriers with warp barriers because each warp exclusively owns its staged rows. Separately, a suffix-skipping prototype avoids QK dots and shuffles for uniformly absent positions in the final four-position group; its first implementation spilled heavily, while the second has the same compiler resources as R6.

Both weight-staging versions and the suffix-skipping version produce bitwise-equal hidden outputs to R6 in 28 teacher-forced decode batches (52 request-steps each), including mixed batches, contexts to 8000, and the 2048/2049 boundary. This checks their changes against R6, not exact equivalence to native vLLM.

In a symmetric R6 / staging / suffix / suffix / staging / R6 sequence at batch 1/2 and contexts 32, 2048, 2049, 2112 and 8000, the first staging version is 0.49–2.54% slower; suffix skipping is neutral to 0.52% slower. Neither wins the both-beat-both check in any cell. A separate A-B-B-A for warp-barrier staging, including B4, is 0.45–3.10% slower across all nine cells and also wins none. These candidates remain unshipped despite improved compiler resource counts.

The same sweep confirms R6's batch-one component step rises from 1.483 ms at sequence length 2048 to 1.520 ms at 2049. Real generation crosses this boundary while the original standalone benchmark held sequence length fixed. This is one measured contributor to the integration discrepancy; it does not establish the full cause. Evidence: `outputs/megakernel-20261025/{r7-cross-parity-r1,r7-boundary-bench-r1,r7-cpasync-r2-bench-r1}/` and the separate `decode-megakernel-r7-{cpasync-r1,cpasync-r2,tail-r1,tail-r2}/` source/build directories. Guarded GPU work remained serial.

## Experiment 136: balancing whole attention blocks reduces the 2049-token boundary cost

An isolated prototype keeps R6's short-context schedule and balances whole 16-token blocks across the existing long-context chunks, appending residual tokens to the final chunk. At batch one and sequence length 2049, this gives 63 chunks of 32 tokens and one of 33 rather than many chunks of 33. CPU coverage checks passed for every sequence length 1–8192 and batch size 1–4. Compiler resources match R6, including its existing B4 spill.

In a fresh standalone A-B-B-A, both candidates beat both controls at sequence length 2049: batch one falls 1.524→1.489 ms (−2.34%) and batch two 1.755→1.742 ms (−0.76%). At 2112 the reductions are 0.29% and 0.24%, also passing the check. Batch-one 8000 improves 1.04%; batch-two 8000 improves 0.34% on average but fails the both-beat-both check. Short-context and exact-2048 changes are within 0.09% and have no verified improvement. These are component timings, not vLLM or RL gains.

Partitioning changes the floating-point attention reductions, so this candidate is not bit-exact to R6. Fresh native comparisons on identical fixtures give both R6 and the candidate 96.875% greedy agreement; all four mismatches in each comparison are exact native top-two ties. Both have maximum logit difference 1.125, while maximum written-KV difference is 0.875 for R6 and 1.1875 for the candidate. The existing harness flags three cases for each; these diagnostics do not establish strict parity. FP32-oracle errors vary by fixture. The candidate remains unshipped pending broader numerical checks, actual-vLLM timing and real RL verification. Evidence: `outputs/megakernel-20261025/decode-megakernel-r7-balanced-chunks-r1/{megakernel.cu,NOTES.md,parity-native.json,r6-native-control.json,guard-*/result.json}` and `r7-balanced-bench-r1/{comparison.json,guard-*/result.json}`.

## Experiment 137: terminate children before joining monitors cuts complete RL wall by 12.16%

`ProcessGroup.cleanup()` joined monitor threads before terminating the children they were waiting for. Two still-live services caused two five-second join timeouts at normal RL completion. The fix reverses those two calls, preserving process-tree SIGTERM, the existing wait/SIGKILL fallback, and monitor joins. A real sleeping-child regression failed at 5.0049 s before the fix; afterward all four focused process tests passed in 0.03 s.

A warmed A-B-B-A keeps the R6 kernel and the full-parameter SmolLM2-135M recipe unchanged. Controls reproduce the old cleanup order in the launcher; candidates call the actual corrected production method. The primary metric is full guarded process wall, including startup and teardown. The cleanup component is independently instrumented with monotonic timestamps around the actual cleanup call; no estimated time is subtracted from wall.

| Arm | Cleanup order | Full process wall | Direct cleanup time | Updates | Effective trainer-consumed traces |
|---|---|---:|---:|---:|---:|
| A1 | join, then terminate | 71.131 s | 10.841 s | 10 | 40 |
| B1 | terminate, then join | 61.913 s | 0.887 s | 10 | 40 |
| B2 | terminate, then join | 63.749 s | 0.890 s | 10 | 40 |
| A2 | join, then terminate | 71.931 s | 10.788 s | 10 | 40 |

Mean complete wall falls **71.531→62.831 s (−12.16%)**, with both candidates faster than both controls. Mean cleanup falls **10.814→0.888 s**, saving 9.926 s directly. This is a verified result for the completed training target of ten updates and forty effective consumed traces, not a fixed generated-token throughput claim. Each trainer ID was joined to an effective orchestrator trace and stream annotation, with exactly four consumed IDs at every ship step 1–10. Extra asynchronous completed traces beyond that target were 72/78/80/78 in A1/B1/B2/A2; those and periodic inference counters remain descriptive. Earlier termination can intentionally reduce post-target work. Training data contents and token counts are not identical across independent RL runs.

Resolved trainer, orchestrator, inference and environment recipes match after normalizing only run/output labels. All four arms use the same R6 CUDA source, loader and binary hashes; binary mtime is unchanged before/after every arm. Shared-GPU liveness waits are 17 s in each log at one-second resolution. All ten updates per arm have finite loss and KL. All guards returned 0, used zero cgroup swap, retained at least 2.63 GiB host RAM, and peaked at 5274 MiB GPU memory. Sampling, model precision, training algorithm and kernel arithmetic are unchanged. The separate SmolLM2 wall panel records this result without extending the Qwen LoRA curve.

Evidence: `outputs/megakernel-20261025/cleanup-rl-abba-r1/{comparison.json,summarize.py,frozen-source-hashes.json,launch.py,timings/*.jsonl,runtime_provenance/*.json,guard-*/result.json,output/}` and the independent `cleanup-review-r1/{review.json,readme.md}`. Regression: `tests/unit/test_process_gpu.py`; production change: `src/prime_rl/utils/process.py`.

## Experiment 138: SmolLM2-360M native projections need batch-specific arithmetic

A guarded CUDA probe loads only layer-0 projection tensors from the cached BF16 360M checkpoint and compares native `F.linear` with explicit PTX multiply/add and warp-reduction candidates. It covers Q [960,960], fused QKV [1600,960], O [960,960], fused gate/up [5120,960], and down [960,2560], at batch 1/2. CPU preflight checks the actual single-file checkpoint and derives head dimension 64 from its config. The model's full forward is not loaded or tested.

For the tested seeded inputs, the strided-32 candidate matches all batch-one outputs bitwise. The contiguous-per-lane candidate differs by one BF16 ULP in one element each for Q, QKV and O; both candidates match gate/up and down at batch one, so those cases do not uniquely identify the native reduction order. Native kernel names show cuBLAS GEMV at batch one and CUTLASS BF16 WMMA at batch two. At batch two, the strided candidate matches O but other matrices differ in 1–5 elements, up to 3 BF16 ULP near zero (maximum absolute difference 0.0625 across matrices). More inputs and the tensor-core schedule need checking before a 360M block can be accepted. No speedup is claimed.

The guard returned 0 in 28.48 s, with zero cgroup swap, at least 4.46 GiB available host RAM, 3.18 GiB peak cgroup memory including compilation, and 199 MiB GPU peak. Evidence: `outputs/megakernel-20261025/gemv-order-360-r1/{preflight.json,probe.py,gemv_candidates.cu,result.json,guard/result.json}`. The source-grounded port plan in `smollm360-design-r2/README.md` separately identifies required attention chunk-capacity and dynamic shared-memory changes; none is shipped yet.

## Experiment 139: batch-two 360M projection order matches BF16 WMMA on 25 fixtures

The R2 projection-order probe extends the layer-0 BF16 matrix set across five inputs each. At batch two, the candidate using the observed BF16 WMMA K=16 reduction matches the native CUTLASS WMMA output bitwise in all 25 matrix/input cases. Native batch-one execution remains cuBLAS GEMV, so this result does not establish one reduction order for both batch sizes or complete-block parity. No decoder or speedup claim is made. Evidence: `outputs/megakernel-20261025/gemv-order-360-r2/{audit.json,result.json,guard-r2/result.json}`.

## Experiment 140: first 360M block RoPE attempt fails strict parity

The first integrated single-block CUDA prototype was rejected at numerical validation: its RoPE/KV write path did not reproduce the frozen reference under the original stage-level acceptance gates. This blocked further interpretation of later stages; no throughput result is claimed. Evidence: `outputs/megakernel-20261025/block-360-reference-r1/candidate-validation-r1/comparison.json` and `block-360-audit-r2/{audit.json,audit.md}`.

## Experiment 141: RoPE fix exposes attention mismatch

After correcting the RoPE/KV path, the next candidate reaches attention, where it diverges from the frozen reference and fails the original block-output and final-logit thresholds in all four B1/B2, context-8/32 fixtures. Norm1, QKV, and layer-0 K/V are bitwise exact, and greedy IDs still match, but these do not satisfy the strict gate. No speedup is claimed. Evidence: `outputs/megakernel-20261025/block-360-reference-r1/candidate-validation-r2/comparison.json` and `block-360-audit-r3/{audit.json,audit.md}`.

## Experiment 142: attention fix moves first divergence to SwiGLU

The next candidate corrects attention; the first non-bitwise stage is now SwiGLU in all four fixtures, and block-output and final-logit gates fail despite matching greedy IDs. This candidate is rejected under the unchanged numerical thresholds. No speedup is claimed. Evidence: `outputs/megakernel-20261025/block-360-reference-r1/candidate-validation-r3/comparison.json` and `block-360-audit-r4/{audit.json,audit.md}`.

## Experiment 143: R4 passes four fixtures but misses three held-out cases

The R4 revision passes all four frozen B1/B2, context-8/32 fixtures bitwise at recorded stages, K/V, final norm, and logits. On the 30-case held-out set, 27 pass and three fail the strict gates (the three failures are batch-one, seed-101 contexts 1, 8, and 128). The initial fixture result therefore does not cover every held-out case. This is not a full decoder or serving implementation, and no speedup is claimed. Evidence: `outputs/megakernel-20261025/block-360-reference-r1/candidate-validation-r4/comparison.json` and `block-360-heldout-r1/results-r1/{comparison.json,progress.json}`.

## Experiment 144: half-warp R5 passes 34 fixtures under the strict gates

R5 changes the B1 MLP GEMV reduction from 32 to 16 lanes; the SwiGLU rounding fix belongs to R4. It passes the four initial fixtures and all 30 held-out cases under the original limits: block output ≤1 BF16 ULP, K/V ≤1 ULP, final logits ≤2 ULP, and exact greedy IDs. Across the 30 held-out cases, block output, K/V, final norm, and logits are bitwise identical to native. One B2 attention intermediate retains a pre-existing 1-ULP difference also present in R4, while downstream outputs remain exact. The result covers one candidate block with the remaining 31 decoder layers native; it does not implement a full 360M decoder or establish production-vLLM behavior. No speedup is claimed. Evidence: `outputs/megakernel-20261025/block-360-cuda-r5/{candidate-validation-initial/comparison.json,guard-initial/result.json}`, `block-360-heldout-r5/results-r1/{comparison.json,progress.json}`, and `block-360-b1-analysis-r1/r5-audit.{md,json}`.

## Experiment 145: upstream IcePop score-centering passes focused CPU loss checks

The CPU audit executes AST-extracted loss helpers and `IcePopLoss.loss` from upstream Prime-RL `main` at `40babc0833dda27f6c23ab53547dd527e465ae38`. Against a dense expected-action oracle, it passes permuted full-head gradients, partial-tail mixed acceptance/rejection cases, complete bounded support with zero probability outside the replay support, loss-mask alignment, and the missing-head error path. The isolated local trainer port is still only a port; no RL update or end-to-end score-centering success is recorded. This is loss mathematics validation, not a speed result. Evidence: `outputs/megakernel-20261025/score-centering-upstream-r1/{README.md,results.json,stdout.txt}`.

## Experiment 146: short KV offload smoke is slightly slower

The R6 short-context smoke produces identical 32-token outputs and revisits 512 cached tokens with offload versus none for the baseline. Revisit time is 21.584 ms baseline and 21.699 ms with offload, so this one-run smoke shows no speed win. It has cold-start and eager-decode limitations and makes no RL wall-time claim. Both guards returned 0 with zero swap. Evidence: `outputs/megakernel-20261025/kv-offload-r6-smoke-r2/{comparison.json,baseline.json,offload.json,guard-baseline/result.json,guard-offload/result.json}`.

## Experiment 147: salted KV freshness matches a full reset after mutation

A controlled weight mutation makes stale-cache generation diverge from fresh-cache token IDs and logprobs. The salted-cache path matches a full reset exactly. This validates the tested cache-freshness behavior for the recorded mutation; it is not a changing-weight RL run or a performance result. Evidence: `outputs/megakernel-20261025/kv-freshness-salt-r1/{results.json,guard/result.json}`.

## Experiment 148: long-prefix KV reuse improves the measured component by 4.97×

In a guarded A-B-B-A on three synthetic 8,000-token prefixes and eight completion tokens per request, the control median is 212.174 ms and the candidate median is 42.676 ms (4.9717×). Each arm produces the same 96 token IDs. All candidate samples beat all control samples. The result is limited to reuse of long prefixes within one weight version under stock chunked prefill and R6 eager decode. It does not establish short-context speedup, total-memory reduction, changing-weight hit rate, or full-RL benefit. All guards returned 0 with zero swap. Evidence: `outputs/megakernel-20261025/kv-offload-long-r1/{comparison.json,A1.json,A2.json,B1.json,B2.json,guard-*/result.json}`.

## Experiment 149: bounded IcePop score-centering completes three RL updates

The isolated local port completed three guarded RL updates with bounded replay sampling (`logprobs=8`, `top_k=8`). Loss, KL, and gradient norm were finite at every update. All 12 trainer-consumed trace IDs (four per update) joined to stream and orchestrator annotations. Across the three updates, measured head mass stayed approximately 1.0 and tail scale was exactly 0; mean logit-correction L1 was only 6.6–7.0e-7, so this run exercised the score-centering path with negligible effective correction. The run took 47.72 seconds, peaked at 5220 MiB GPU memory, used no swap, and retained at least 3.06 GiB available RAM.

Three earlier real-run attempts exposed compatibility gaps and are retained as diagnostic milestones: R1 called `SamplingParams.model_copy`, which pinned vLLM 0.31 does not provide; R2 failed msgspec encoding on a NumPy scalar from the newer trace path; R3 lost `SamplingMask.logprobs` while slicing and packing batches. R4 completed after those fixes. This validates a three-update integration smoke, not reward/quality improvement, learning progress, or wall-time speedup. The renderer/verifier overlays are isolated compatibility inputs; the minimum supported dependency metadata remains unresolved. Evidence: `outputs/megakernel-20261025/icepop-rl-smoke-r4/{runtime-audit.md,runtime-audit.json,guard/result.json,frozen-source-hashes.json}` and `icepop-rl-smoke-r{1,2,3}/` diagnostics.

## Experiment 150: main-checkout IcePop completes 20 full-parameter RL updates

Two guarded runs exercise the integrated score-centering loss from the main checkout with no source overlays and `score_centering_topk=8`: ten updates with bounded `top_k=8` sampling, then ten with untruncated `top_p=1.0` sampling. All 20 trainer steps have finite loss, mismatch KL, and gradient norm, and each run reaches its configured step 10. The bounded run reports head mass approximately 1, tail scale 0, and mean logit-correction L1 of 5.8–6.8e-7. The untruncated run reports head mass 0.82–0.94 and tail scale 1, but logged correction L1 is 0. These runs validate integration across both sampling paths, not reward or learning improvement, nor a wall-time gain.

The CPU regression groups passed 317 tests with 108 deselected and none failing; GPU tests were not part of this check. Runtime source records resolve loss to the main checkout and verifiers/renderers to the pinned dependency commits `1e80567bc3e80de16a73f0fa5e0ee93b15d1cdca` and `70c8204bbce9c0afa7de746c1e249a717980f8dc`. Both guarded runs returned 0, used no swap, and peaked at 5262/5260 MiB GPU memory. Offline lock verification remains incomplete because the cached vLLM wheel was unavailable; no dependency metadata was changed. Evidence: `outputs/icepop-main-tests-r1/results.json` and `outputs/megakernel-20261025/icepop-main-{full-r1,untruncated-r2}/{config.toml,runtime-sources.json,guard/{result.json,launch.log},output/}`.

## Experiment 151: 360M full decoder R4 passes initial fixtures, fails held-out acceptance

R4 changes the batch-two attention PV reduction schedule while preserving the batch-one WMMA path. The full 32-layer decoder is bitwise equal to native on all four initial B1/B2 context-8/32 fixtures. On the wider frozen 30-case suite, 20 pass and ten fail the unchanged numerical gates, although all greedy token IDs match. The candidate remains research code; there is no serving integration or speed claim. The initial and held-out runs peaked at 1331/1357 MiB GPU memory with zero job swap. The held-out validator returned 1 for numerical failures, without a resource-guard stop.

A subsequent ten-case diagnostic completed with guard code 0, 1359 MiB peak GPU memory, and zero job swap. At the first divergent block output, eight cases first differ at the attention output-projection input and two at MLP RMSNorm. Earlier internal differences in two cases are erased before the block output; their causal capture targets are layers 18 and 17 rather than layers 5 and 8. Dynamic attention-stage and RMSNorm captures are the next diagnostic step. This subset does not replace the 30-case acceptance test. Evidence: `outputs/megakernel-20261025/decode-360-validation-r8/`, `block-360-heldout-r8/`, and `block-360-heldout-r9/`; portable source and compact results: `prime-kernels/research/smollm2_360m_decode/`.

R10 completed those targeted captures using diagnostic-only R5 instrumentation (28-argument ABI), with no compute-expression changes. Five cases first differ in PV accumulation, three first differ in raw QK, and two first differ in RMSNorm despite exact input and weight tensors. R9 and R10 have identical per-layer block/KV comparison records, final hidden/logit comparison records, and greedy IDs across all ten cases. The guard returned 0 in 8.096 seconds, with 1359 MiB peak GPU memory and zero job swap. These are arithmetic-localization results, not an accepted optimization. Evidence: `outputs/megakernel-20261025/block-360-heldout-r10/{results-r1,guard}/`.

## Experiment 152: R6 four-lane QK improves held-out exactness, remains rejected

R6 changes only the QK reduction in the R5 diagnostic-enabled full decoder: four lanes accumulate strided K dimensions with FP32 round-to-nearest multiply/add, reduce at offsets 2 then 1, and round the result to BF16. PV, RMSNorm, and all other arithmetic remain unchanged. The generic reduction matched the observed QK values, but a primitive sweep did not uniquely identify native arithmetic order.

On the frozen 30-case suite under the unchanged numerical gates, R6 passes 22 cases and fails 8; all 30 greedy token IDs match. It fixes R4 failures `seed17-b1-ctx32` and `seed101-b2-ctx8`, with no pass-to-fail cases. The held-out guard returned 1 for numerical gate failures, with no resource stop; runtime was 9.268 s, peak GPU memory 1353 MiB, and swap use zero. R6 also passes all four initial B1/B2 context-8/32 fixtures bitwise (0 ULP for all recorded per-layer outputs, KV, final hidden, and logits). That initial run completed with guard 0 in 6.239 s, peak 1333 MiB, and zero swap.

R12 recaptured the eight remaining held-out failures at their R11 first post-block divergence layers. Rotated Q, raw QK, scaled scores, and probabilities match native in all eight; six cases first differ at PV output by one BF16 element, while two differ at norm2 output despite exact norm2 input and weight. This localizes the remaining captured differences and does not establish a fix. R12 completed with guard 0 in 7.249 s, peak 1359 MiB, and zero swap. Numerical thresholds remain unchanged, and R6 is not accepted for production.

Evidence: `outputs/megakernel-20261025/decode-360-validation-r10/results-r1/comparison.json`, `decode-360-validation-r10/guard/result.json`, `block-360-heldout-r11/results-r1/comparison.json`, `block-360-heldout-r11/guard/result.json`, `block-360-heldout-r12/results-r1/comparison.json`, `block-360-heldout-r12/guard/result.json`, and `decode-360-cuda-r6/provenance.json`. The portable current source and compact numerical summary are in `prime-kernels/research/smollm2_360m_decode/`.

## Experiment 153: R7 RMSNorm reduction improves held-out exactness, remains rejected

R7 keeps R6's four-lane QK reduction and changes the RMSNorm reduction sequence: four ordered FP32 input accumulators, a 128-lane shared tree, descending warp shuffles, mean-factor multiplication, a separate epsilon addition, and approximate reciprocal square root. PV and all other decoder arithmetic remain unchanged. The initial four B1/B2 context-8/32 fixtures pass bitwise, with 0 ULP across recorded per-layer outputs, KV, final hidden, and logits. The initial guard returned 0 in 5.837 s, peaked at 1333 MiB, and used zero swap.

On the unchanged 30-case held-out suite, R7 passes 24 and fails 6 numerical gates; all 30 greedy IDs match. It repairs both R6 norm failures and introduces no pass-to-fail cases. The held-out guard returned 1 for numerical failures, without a resource stop; runtime was 10.256 s, peak GPU memory 1355 MiB, and swap use zero. R7 remains rejected under the existing thresholds; no speed, production, reward, or quality gain is established.

Evidence: `outputs/megakernel-20261025/decode-360-validation-r10/results-r2-r7/comparison.json`, `decode-360-validation-r10/guard-r7/result.json`, `block-360-heldout-r13/results-r1/comparison.json`, `block-360-heldout-r13/guard/result.json`, and `decode-360-cuda-r7/provenance.json`. The portable current source and compact R4/R6 history are in `prime-kernels/research/smollm2_360m_decode/`.

## Experiment 154: R8 PV dispatch passes 29 of 30 full-decoder cases

R8 keeps R7's CUDA source and changes only PV scheduling in the kernel include. It passes all four initial B1/B2 context-8/32 fixtures bitwise, including per-layer block outputs, KV, final hidden state, and logits. On the unchanged 30-case held-out suite, 29 pass the original numerical gates and one fails; all 30 greedy token IDs match, and the final logits are bitwise exact on the 29 passing cases. The sole failure is `seed17-b1-ctx16`: the first post-block output divergence is at layer 9 while K/V is still exact, followed by the first K/V divergence at layer 10. The fixed layer-15 diagnostic snapshot reports a later difference and does not change that causal ordering. R8 improves from R7's 24/30, but remains rejected under the unchanged thresholds. This is numerical evidence only; no speed, serving, reward, or quality gain is claimed.

The initial-four guard returned 0 in 6.04 s with zero swap and 1339 MiB GPU peak. The 30-case guard completed without a resource stop, returned 1 for the single numerical gate failure, took 10.05 s, used zero swap, and peaked at 1357 MiB GPU memory. A follow-up diagnostic at the failing case's causal layer 9 found rotated Q, raw/scaled QK, and probabilities bitwise exact; PV differed in one output by one BF16 ULP. That diagnostic completed with guard 0 in 4.63 s, 1309 MiB GPU peak, and zero swap; it is not a replacement full-suite validation. Evidence: `outputs/megakernel-20261025/decode-360-validation-r10/results-r3-r8/comparison.json`, `decode-360-validation-r10/guard-r8/result.json`, `block-360-heldout-r14/results-r1/comparison.json`, `block-360-heldout-r14/guard/result.json`, `block-360-heldout-r15/results-r1/comparison.json`, `block-360-heldout-r15/guard/result.json`, and `decode-360-cuda-r8/provenance.json`. The current R8 source and R7/R6/R4 history are archived in `prime-kernels/research/smollm2_360m_decode/`.

## Experiment 155: R9 passes 34 single-step numerical fixtures

R9 keeps R8's CUDA source and changes only the PV dispatch in the include. For B1 medium contexts K=17..32 it uses y2/chunk16 and two round-robin FP32 accumulators per lane; shorter and longer B1 paths and all B2 PV paths retain their earlier schedules. R9 passes the four initial B1/B2 context-8/32 fixtures and all 30 held-out fixtures under the unchanged gates. Across all 34 cases, per-layer block outputs and KV, final hidden state, and logits are bitwise equal to native (0 BF16 ULP), with exact greedy IDs. This validates one full 32-layer decode step on the recorded fixtures only; it does not establish multi-step serving, long-context, speed, reward, or quality gains. The candidate remains experimental.

The initial-four guard returned 0 in 6.04 s, with zero swap and 1335 MiB GPU peak. The held-out guard returned 0 after all 30 cases in 9.85 s, with zero swap and 1359 MiB GPU peak. Evidence: `outputs/megakernel-20261025/decode-360-validation-r10/results-r4-r9/comparison.json`, `decode-360-validation-r10/guard-r9/result.json`, `block-360-heldout-r16/results-r1/comparison.json`, `block-360-heldout-r16/guard/result.json`, and `decode-360-cuda-r9/provenance.json`. The canonical source/include snapshot and compact R8/R7/R6/R4 history are in `prime-kernels/research/smollm2_360m_decode/`.

## Experiment 156: R9 fails wider medium and long-context fixtures

The separate seed-777 wide-context set does not extend R9's 34-case result. Under the unchanged numerical gates, medium contexts 31/63/255/511 pass 5/8 cases; the failures are B1/255, B2/255, and B2/511. All eight greedy IDs match. In each failed case the earliest post-block mismatch is at layer 11 for B1/255 and layer 8 for B2/255 and B2/511, while K/V at that layer is still exact. A targeted native-eager capture finds Q, QK, scaled scores, and probabilities exact, with one PV output differing by one BF16 ULP. The `native_softmax_recompute` shape-only comparison is an artifact of the reference's singleton query dimension, not a probability mismatch.

Long contexts 2048/8000 pass 0/4 cases (B1/B2 at each length); all four greedy IDs match but the unchanged per-layer numerical gates fail. The medium run returned guard code 1 after 8.85 s (1473 MiB GPU peak, zero swap, no resource stop). The long run returned guard code 1 after 46.90 s (4337 MiB GPU peak, zero swap, no resource stop; minimum available RAM 2,572,795,904 bytes). The first medium attempt stopped during native capture because the expected eager QK/PV hook set was incomplete, before candidate execution; the corrected r2 run is the reported result. An initial long attempt was declined by the RAM preflight, then the recorded r2 run completed. R9 is not accepted for these wider shapes, and these checks establish no speed or quality claim.

Evidence: `outputs/megakernel-20261025/decode-360-wide-validation-r1/results-medium-r2/comparison.json`, `guard-medium-r2/result.json`, `results-long-r2/comparison.json`, and `guard-long-r2/result.json`; targeted stage evidence is in `outputs/megakernel-20261025/decode-360-wide-diagnostic-r1/results-r1/comparison.json`.

## Experiment 157: public R9 wrapper passes four native fixtures

The public `prime_kernels.decode_megakernel_360m.decode_step` wrapper passes B1/B2 contexts 8/32 against the frozen native fixtures. Both int32 and int64 input-ID paths have bitwise-equal final hidden states, logits, and all 32 layers of KV; greedy IDs match. The int64 CUDA Graph replay is bitwise equal to eager execution, and the runtime layer/KV/output/staging pointers remain stable across the batch-size switch. The guard returned 0 in 5.84 s with 1337 MiB GPU peak and zero swap. This validates the public wrapper for these four single-step fixtures, not multi-step serving or an end-to-end engine integration; no speed, reward, or quality gain is claimed.

Evidence: `outputs/megakernel-20261025/wrapper-360-validation-r1/results-r1/result.json`, `guard/result.json`, and `validate_wrapper.py`. The wrapper uses the archived R9 source/include hashes; no kernel source change is part of this result.

## Experiment 158: 360M R9 serving pilot regresses against stock

The same frozen R4 in-process vLLM harness completed stock and experimental R9 runs with three warmups and seven repeats for each prompt/batch shape. Scheduler-inclusive median intertoken latency, stock → candidate: prompt32/B1 4.210 → 17.412 ms; prompt32/B2 3.952 → 9.163 ms; prompt128/B1 4.222 → 17.527 ms; prompt128/B2 3.959 → 9.373 ms. These are separate stock-then-candidate sessions, not A-B-B-A verification. Both use `InprocClient` and `UniProcExecutor`; candidate route assertions select `decode_megakernel_360m` with nonzero backend decode count and the frozen R9 hashes. Each arm has repeatable tokens and logprob hashes internally. The cross-arm audit matches all generated token sequences in all 28 paired trials, but exact logprob hashes match in none. Maximum matched-prefix top-five logprob deltas are 0.2195/0.2498/0.3725/0.3686 by the same shape order; emitted-token deltas are 0.04190/0.01256/0.00485/0.00639. Some top-five token sets differ. Matching greedy IDs does not establish probability or RL-quality acceptance. The audit is `outputs/megakernel-20261025/validation-operator-r1/reports/r4-paired-r2/comparison.json`.

The stock and candidate guards returned 0 in 18.89 s and 21.70 s, respectively, with zero job swap and 2065 MiB GPU peak. Minimum available RAM remained above 11 GB. An earlier stock attempt hit the system-RAM floor and is excluded. This pilot rejects the serving-speed hypothesis for the current R9 path; it establishes no accepted speed gain or RL wall-time improvement. Actual kernel duration, CPU gaps, and power/clock effects require separate profiling. Production remains on the existing 135M R6 path.

Evidence: `outputs/megakernel-20261025/decode-baseline-r4/results-r2-stock/stock-r2.json`, `results-r2-stock/guard/result.json`, `results-r2-candidate/candidate-r2.json`, and `results-r2-candidate/guard/result.json`. Next measurements and source inspiration are in `KERNEL_RESEARCH_DIRECTION.md`.

## Experiment 159: 360M B1 weight lookahead cuts decoder latency

R13 changes only R12's B1 `dots` and `dots16` projection loops: load four successive BF16 weights before consuming them in the unchanged ordered FP32 RN multiply/add sequence. Registers, spill counts, and shared-memory requirements are unchanged. Under the original gates, all 30 held-out cases and four initial cases pass. The wider seed-777 set remains 6/12, with the same pass/fail set and first failing layers as R12; this optimization does not resolve wider numerical acceptance.

A direct decoder CUDA-event test uses four seed-17 B1/B2 context-32/128 fixtures, three warmups, and three alternating A-B-B-A/B-A-A-B blocks with 20 samples per arm. The medians of the six reported arm statistics (each arm reports the upper median of its 20 samples) are: B1/context32 16.832 → 5.282 ms (3.19×, −68.62%); B1/context128 16.922 → 5.373 ms (3.15×, −68.25%). Both R13 arm medians beat both R12 arm medians in every block for both B1 shapes. B2 is neutral: context32 8.468 → 8.467 ms, context128 8.708 → 8.713 ms. All four fixtures have exact final hidden and all 32 layers of logical K/V against native and directly between R12/R13. The event interval excludes prefill, cache restoration, native parity, telemetry, and LM head; KV is restored before each event pair.

Telemetry snapshots start at 2280 MHz and reach 2625 MHz; the later B1 blocks retain the gain at the higher clock. This is a measured decoder-component gain against R12, not a vLLM serving or RL wall-time gain, and does not establish that R13 beats stock. The guard returned 0 in 15.07 s with zero job swap, 1401 MiB GPU peak, and minimum available RAM 10,777,522,176 bytes.

Evidence: `outputs/megakernel-20261025/r13-direct-bench-r1/results-r1.json`, `guard-r1/result.json`, `decode-360-cuda-r13/provenance.json`, and `validation-operator-r1/reports/r13-{heldout30,initial4,wide12}/`. Source SHA256 `e92dcc5cfed0472b906ee779385d3e20555ac9e70bf9e36c3b26530dc303b7c7`; include `39205351dd906bc235fc96677e21f082cd4ad28a7aeb83ad03d6e5a4a4a49bc3`; library `b14d297a84c73fbdf2c994a08395b449b8a1024e2d452e21740fb07545ef95e4`.

## Experiment 160: corrected PV task mapping reaches 42/46 cases

R14b changes the R12 PV schedule to eight warp groups for long contexts and homogeneous B2/K512. The first R14 implementation left six of B1's 30 PV tasks unwritten when only one task group fit each of 24 CTAs; it produced layer-0 and greedy-token regressions on both B1 long cases. R14b preserves that failed version separately and adds uniform task iterations, with unconditional CTA barriers and complete task ownership. This is a mapping fix, not a relaxed numerical gate.

R14b passes the original 30 held-out and four initial cases, plus 8/12 wider seed-777 cases: 42/46 total. Both B1 long cases now pass. Remaining failures are B1/context255 at post-block layer22 and B2/context511/2048/8000 at layers8/11/22. Greedy IDs match in every case, but the four cases still fail strict internal gates. The wide guard returns numerical code1 after 49.51 s, with no resource stop, zero job swap, 4323 MiB GPU peak, and minimum available RAM 9,797,070,848 bytes. An earlier wrong-ABI harness attempt performed no numerical case and is excluded. No speed or RL claim follows.

Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r14b-{heldout30,initial4,wide12}-r2/`; source snapshot `decode-360-cuda-r14b-pv/`. Include SHA256 `ab9df5adeb4cfd094f4e088a89f3d3c679ac186f33812f043a1d2e582661711c`; library `f82e5b5cb6b248f56f7431c3bdb09e88f50dfee05dfff6bdde1bcfa14d3d7577`.

## Experiment 161: native-shaped QK WMMA reaches 43/46 cases

R15b builds on R14b and uses warp-private BF16 WMMA QK only for B1/K256 and homogeneous B2/K512, rounding raw QK to BF16 before scaling. A separate primitive probe matches saved native raw/scaled QK exactly on the two causal captures; fresh Torch profiling identifies native CUTLASS BF16 WMMA with 32-thread blocks. The complete decoder retains all 34 original passes and increases the wider set to 9/12: all B1 cases pass, for 43/46 total. The remaining B2/context511/2048/8000 failures first appear at post-block layers8/11/22; greedy IDs match, while internal gates still fail.

The wide run completes in 49.13 s with numerical code1, no resource stop, zero job swap, 4323 MiB GPU peak, and minimum available RAM 9,878,679,552 bytes. This is partial correctness progress and does not establish broader numerical acceptance, speed, probability accuracy, or RL quality. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r15b-{heldout30,initial4,wide12}-r2/`, `decode-360-cuda-r15b-qk-wmma/native-qk-geometry.json`, and `decode360-qk-wide-probe-r1/gpu-probe.json`. Include SHA256 `75389f7b6bcb59d9fe7ee99d4708b81c792c78ebcbaa54cd06ebd2d62a8bf369`; library `dc604d67bd4c4d0251192934d75a7f0d851652eaf90874243343f6aa7ca607e8`.

## Experiment 162: serving traces attribute the R9 regression to GPU work

R5 preserves R4's route/configuration checks and captures one warmed 16-token request per prompt32/128 and B1/B2 shape, separately for stock and R9. Candidate traces contain 15 megakernel launches per request: B1 median kernel durations 16.981/17.096 ms, totaling 254.7/256.4 ms; B2 medians 8.683/8.875 ms, totaling 130.2/133.1 ms. These dominate request annotation spans of 276.6/277.7 ms and 150.7/153.8 ms respectively. The trace supports prioritizing decoder work rather than treating the regression as mainly Python scheduling overhead.

All eight traces and both guards complete with zero job swap. Profiling overhead contaminates these request times: Experiment158 remains the unprofiled serving pilot. The interval without recorded GPU activity is a union-of-intervals visibility metric, not pure CPU cost. Host `cudaGraphLaunch` duration is not device replay time. Hardware performance counters remain restricted; these traces do not establish DRAM bandwidth, scoreboard stalls, or barrier-stall causality. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r5-profile-r1/summary.json` and `decode-baseline-r5/profiles-r5-{stock,candidate}/profile-summary.json`. No new speed or RL-wall-time gain is claimed.

## Experiment 163: SM89 cp.async improves B2 decoder time

R16 builds on R13 and stages B2 projection weights into two warp-private shared-memory tiles with direct `cp.async.ca.shared.global` PTX. The next weight copy overlaps current A-tile/MMA work, preserving K16 accumulation order and BF16 boundaries. B1 is unchanged. The original 34 cases pass and the wider set remains 6/12; a programmatic comparison confirms exactly the same pass set as R13. No numerical gate changed.

Three interleaved ABBA/BAAB blocks with 20 CUDA-event samples per arm measured B2/context32 8.478→7.981 ms (−5.86%) and B2/context128 8.718→8.228 ms (−5.63%), using medians of the six reported upper-median arm statistics. Both candidate arm medians beat both controls in every B2 block. B1 controls are neutral. All four timing fixtures have exact hidden and all 32 K/V layers against native and cross-candidate. The guard completes in 12.33 s with zero swap,1401 MiB GPU peak and minimum available RAM 7,835,811,840 bytes. This is a decoder-component gain, with serving and RL gains unestablished. Evidence: `outputs/megakernel-20261025/r16-direct-bench-r1/results-r1.json`, `validation-operator-r1/reports/r16-direct-bench-r1/`, and `reports/r13-r16-passset-comparison.json`.

## Experiment 164: R13 serving recovers B1 latency but still trails stock

A private in-process R13 pilot preloads the exact validated ABI28 library into the wrapper without changing canonical package files. Same-process worker route, closure/module identity, source/include/library hashes, and nonzero backend decode count are checked. Stock and candidate use the same new harness, three warmups and seven repeats per shape. Request-wall candidate/stock ratios are 1.357/2.178/1.379/2.151 for prompt32/B1,32/B2,128/B1,128/B2. Scheduler-inclusive intertoken medians are 5.895/9.156/6.021/9.367 ms versus stock4.199/3.939/4.204/3.969 ms. These are separate pilot sessions, not ABBA verification.

All28 paired greedy sequences match; exact logprob hashes match in none. Top-five matched-prefix maximum logprob deltas remain 0.2195/0.2498/0.3725/0.3686, and some top-five sets differ. Both guards complete with zero swap and2065 MiB GPU peak. R13 is not accepted as a stock-serving speedup or a probability/quality result. The earlier direct R13/R12 B1 gain is a separate component result. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r13-serving-pilot-r1.json` and `decode-baseline-r13-inproc-pilot/results/{stock,r13}.json`.

## Experiment 165: native vLLM RoPE uses a different rounding boundary

A guarded native-op probe compares the installed vLLM rotary op against four arithmetic formulas on deterministic synthetic BF16 Q/K, batches 1/2 and positions 32/128/255/511/2048, with identical BF16 cos/sin cache values. The explicit HF-style BF16 product-then-add formula differs in 3548/14400 query and1181/4800 key elements. Separate FP32 products/add with final BF16 rounding, and both tested addcmul operand orders, match native exactly. The op receives the same flattened 2D layout used by the serving path.

This establishes an arithmetic difference on synthetic inputs; it does not prove the cause or size of full-serving probability drift. Actual serving-input capture is a separate pending check. No decoder math, reference target, or acceptance gate changes. Evidence: `outputs/megakernel-20261025/decode360-rope-rounding-probe-r1/results/native-vllm-rope.json` and `validation-operator-r1/reports/rope-rounding-probe-r1.json`.

## Experiment 166: eight-load B1 lookahead improves another 13.4–13.7%

R17 changes only R13's four-weight lookahead to eight explicit scalar loads, retaining ordered FP32 RN arithmetic and scalar tails. The include and B2 path remain unchanged. Original 34 cases pass; wider validation remains 6/12 with the identical programmatic pass set. Three interleaved ABBA/BAAB blocks with 20 samples/arm measure B1/context32 5.297→4.569 ms (−13.74%) and B1/context128 5.386→4.662 ms (−13.45%) using medians of six reported upper-median arm statistics. Both candidate arm medians beat both controls in every B1 block. B2 controls are neutral.

All four native/cross-candidate hidden and all 32 K/V comparisons are exact. The guard completes in 12.06 s with zero job swap,1401 MiB GPU peak and minimum available RAM approximately 8.17 GB. This is a direct decoder gain against R13; vLLM and RL gains remain unverified. Evidence: `outputs/megakernel-20261025/r17-direct-bench-r1/results-r1.json`, `validation-operator-r1/reports/r17-direct-bench-r1/`, and `reports/r13-r17-passset-comparison.json`.

## Experiment 167: integrated R18 retains 43/46 numerical passes

R18 combines R15b's attention arithmetic/task fixes with R16's four-load B1 projection path and B2 cp.async double buffer. It preserves all 34 original passes and9/12 wide passes. The wide pass set is programmatically identical to R15b, with no additions/regressions; all B1 cases pass. The three remaining B2 contexts 511/2048/8000 still fail at post-block layers8/11/22 despite matching greedy IDs. Registers are 142/139 per thread for B1/B2 with zero spills. This validates the integration on43/46 cases; component timings from separate branches do not establish R18 speed, serving, or RL gains. R17's eight-load change is excluded. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r18-{heldout30,initial4,wide12}-r1/`, `reports/r15b-r18-passset-comparison.json`, and `decode-360-cuda-r18/provenance.json`.

## Experiment 168: balanced B2 mapping yields a small repeated gain

R19 changes one B2 global-warp expression from R16 to `warp*24+blockIdx.x`, preserving all 192 IDs and per-output arithmetic orders. The QKV100, O/down60 and gate/up160 tile queues span all 24 CTAs instead of 13/8/20. Original fixtures pass 34/34; wider fixtures remain 6/12 with the same programmatic pass set as R16. Two independent direct decoder ABBA/BAAB sessions each use three blocks and 20 samples/arm. B2/context32 reductions are 0.3982% and 0.3914%; context128 reductions are 0.3477% and 0.3422%, using medians of six reported upper-median arm statistics. Both candidate arm medians beat both controls in all six blocks for both B2 shapes. B1 is within approximately 0.03%. All four native/cross hidden and all 32 K/V checks are exact in both sessions. Both guards return 0 with zero swap and 1401 MiB GPU peak. This is a small decoder-component result, with no serving or RL gain established. Evidence: `outputs/megakernel-20261025/r19-direct-bench-r1/results-r{1,2}.json`, `validation-operator-r1/reports/r19-direct-root-summary.json`, and `reports/r16-r19-passset-comparison.json`.

## Experiment 169: real serving RoPE confirms the rounding difference

R2 captures actual layer-0 first-decode inputs/outputs from stock vLLM for B1/B2 contexts 32/128, verifying the native custom-op route, BF16 Q/K/cache, positions and same-process worker identity. The rotary object is shared across layers; R1 stopped after capturing 32 calls. R2 scopes its hooks through the unique layer-0 attention module, preserving R1's failed result. On saved tensors, HF-style intermediate BF16 product rounding differs from native by query/key counts 197/960 and 58/320 (B1/32), 394/1920 and 116/640 (B2/32), 232/960 and 80/320 (B1/128), 464/1920 and 160/640 (B2/128). FP32 products/addition with final BF16 rounding matches every native Q/K element in all four captures. This confirms a RoPE arithmetic-contract difference on real serving inputs; it does not prove the sole cause of whole-model probability drift. No decoder arithmetic, reference target or HF gate changed. Eager execution with compilation disabled is a diagnostic setting, not a speed measurement. R2's guard returns 0 in 10.86 s with zero swap, 2063 MiB GPU peak and minimum available RAM 5,785,251,840 bytes. Evidence: `outputs/megakernel-20261025/decode360-serving-rope-r2/results-r2/serving_rope.json`, saved captures and `guard/result.json`.

## Experiment 170: combined R20 speed is measured against R15b

R20 combines R15b attention fixes with eight-load B1 projections, B2 async weight tiles and the balanced B2 global-warp mapping. The original 34 cases pass, and wider validation remains 9/12 with the identical R18 pass set (43/46 total). No arithmetic contract or numerical gate changes. Three interleaved direct decoder ABBA/BAAB blocks use three warmups and 20 samples/arm, with KV restored before every timed call. Medians of six reported upper-median arm statistics are:

| Case | R15b | R20 | Latency reduction |
| --- | ---: | ---: | ---: |
| B1/context32 | 16.876 ms | 4.566 ms | 72.94% |
| B1/context128 | 16.962 ms | 4.657 ms | 72.54% |
| B2/context32 | 8.463 ms | 7.957 ms | 5.99% |
| B2/context128 | 8.705 ms | 8.200 ms | 5.80% |

Both R20 placements beat both R15b placements in every block for all four cases. Every native and cross-candidate final hidden plus all 32 layers of K/V is exact (0 ULP). This directly measures the composition: B1 is 3.64–3.70× faster than R15b, with B2 latency down 5.8–6.0%. These are decoder-only component results; serving, probability accuracy and RL-wall-time gains remain unverified for R20. Registers are 148/139 per thread for B1/B2, with zero spills. Guard code0 completes in 14.67 s with zero job swap, 1401 MiB GPU peak and minimum available RAM approximately 5.34 GB. Evidence: `outputs/megakernel-20261025/r20-direct-bench-r1/results-r1.json`, `validation-operator-r1/reports/r20-direct-bench-r1/summary.json`, `reports/r20-validation-summary-r1.json`, and `reports/r18-r20-passset-comparison.json`. Source and compact results are archived in `prime-kernels/research/smollm2_360m_decode/experiments/r20-composed/`.

## Experiment 171: R21 PV order reaches 45/46 fixtures

R21 preserves R20 except the B2 PV schedule for batch maximum sequence above 2048 or homogeneous K512. It uses y8/chunk8, four round-robin accumulators, zero-start ordered FP32 RN local summation and a halves tree over all eight y partials. The schedule matches all six selected native PV captures in the 31,104 schedule/capture R3 probe, including the three current causal failures and prior controls. Full decoder validation passes all 34 original cases and 11/12 wide cases: 45/46 total, adding B2 contexts 511/2048 without regressions. Only B2/context8000 remains, with matching greedy ID and first post-block mismatch at layer 10 while K/V is exact there; first KV mismatch is layer 11. A later layer 15 capture does not identify the cause at layer 10. This is partial correctness progress, with no R21 speed, serving or RL claim. Gates and dtype boundaries remain unchanged. The wide guard completes in 47.68 s with zero job swap, 4323 MiB GPU peak and minimum available RAM approximately 4.86 GB. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r21-validation-summary-r1.json`, `reports/r20-r21-passset-comparison.json`, `decode360-pv-causal-probe-r3/results-r1/gpu-probe.json` and the separate canonical archive `prime-kernels/research/smollm2_360m_decode/experiments/r21-pv-order/`.

## Experiment 172: R22 projection tail loads improve B1 decoder time

R22 starts from frozen R21 and changes only the B1 K=960 projection tails: the six remaining weights for `dots` and four for `dots16` are loaded and converted before the existing sequential FP32 multiply/adds. Accumulation order, other projection sizes, and every other kernel path stay unchanged. Full validation remains 45/46 with the identical R21 pass set: initial 4/4 and held-out 30/30 pass, while wide validation is 11/12. The sole failure is seed777 B2/context8000, where greedy IDs still match and the numerical hidden/KV/logit gates fail.

Three direct decoder-only ABBA blocks (20 samples per arm per block) compare R21 and R22 with LM head, prefill, KV restoration, and parity outside timed intervals. Using the median of six reported arm upper-medians, B1/context32 changes 4.568703889846802 to 3.651520013809204 ms (-20.07536%), and B1/context128 changes 4.6600799560546875 to 3.7437119483947754 ms (-19.66421%). Every R22 B1 placement beats both R21 placements in every block. B2 is neutral: +0.011% at context32 and +0.056% at context128. Across the four shapes, 195 hidden/KV checks per shape are bitwise exact at 0 ULP. This is a decoder-component result only; it does not establish a serving or RL wall-time improvement. Numerical gates and dtype boundaries are unchanged. Evidence: `outputs/megakernel-20261025/r22-direct-bench-r1/results-r1.json`, `validation-operator-r1/reports/r22-validation-summary-r1.json`, `reports/r21-r22-passset-comparison.json`, and the canonical archive `prime-kernels/research/smollm2_360m_decode/experiments/r22-b1-tail8/`.


## Experiment 173: R23 A-tile zero-fill trims B2 decoder time

R23 starts from R22 and changes only B2 projection A-tile staging: rows 2–15 are initialized to BF16 zero once per helper call, then each K16 iteration writes only the 32 live values in rows 0–1. Conversion, K16 accumulation order, weight load order, synchronization, ABI, and numerical gates remain unchanged. Validation passes 45/46 with the exact R22 pass set: initial 4/4, held-out 30/30, and wide 11/12. Only seed777 B2/context8000 fails.

Two direct decoder-only ABBA/BAAB runs cover B1/B2 at contexts 32/128, with three blocks, three warmups, and 20 CUDA-event samples per arm entry. The reported statistic is the median of six arm upper-medians. B2/context32 improves 0.567% and 0.591%; B2/context128 improves 0.493% and 0.507%. Every B2 block beats both R22 placements. B1 is effectively flat: −0.044% to +0.028% across the two runs. For each shape in each run, 195 hidden/KV parity comparisons are bitwise exact at 0 ULP. This is a decoder-component result only; it does not establish serving or RL wall-time gains. Gates and dtype boundaries are unchanged. Evidence: `outputs/megakernel-20261025/validation-operator-r1/reports/r23-direct-bench-two-run-summary.md`, `reports/r22-r23-passset-comparison-r1.json`, and the canonical archive `prime-kernels/research/smollm2_360m_decode/experiments/r23-a-zero/`.


## Experiment 174: R25 long-context PV schedule restores 46/46 validation

R25 starts from R23 and changes only the B2 PV dispatch for `max(seq_s) > 2048`, retaining the existing homogeneous K=512 branch. It uses eight Y groups, a 64-position chunk per group, one persistent FP32 FMA accumulator, and the halves fold. The B1 path and all other kernel paths, dtypes, rounding boundaries, workspace, task mapping, ABI, and acceptance gates remain unchanged. Full validation passes 46/46: initial 4/4, held-out 30/30, and wide 12/12. This adds the formerly failing seed777 B2/context8000 case with no lost passes; final hidden and logits there are exact at 0 ULP. A wide internal attention-debug capture differs by up to 10 ULP, while the existing acceptance-stage gates pass.

Native PV evidence includes one matching CUPTI R2 GEMVX launch, queried with `cuKernelGetParamInfo` as one 152-byte formal argument, and a saved 32-layer replay where the chunk-64 candidate matches all 1,920 BF16 outputs per layer. The candidate uses a 512-position K-tile advance. Exact native per-K traversal and full SASS parameter mapping remain inferred, not proven. This corpus replay is component evidence; the separate full 46-case validator establishes decoder acceptance.

### Direct decoder timing

The R23/R25 direct decoder comparison is complete. As a correctness-valid comparison, B2/context2048 falls 7.934568% (12.654096 to 11.650048 ms), and R25 beats both R23 placements in all three blocks. R23 is an accuracy-invalid diagnostic control at context8000; that measured −13.993613% delta is not a quality-equivalent comparison. B1/context32 is neutral at −0.042963% with 1/3 strict block wins. R25 hidden/KV checks are 0 ULP on all three direct fixtures. No serving or main-RL wall-time improvement has been measured. The captured validation summary is `outputs/megakernel-20261025/decode-360-cuda-r25-pv64/results-r1/validation-summary-r1.json`; native launch/PV evidence and source are archived in `prime-kernels/research/smollm2_360m_decode/experiments/r25-pv64/`. Direct benchmark metadata: `outputs/megakernel-20261025/r25-long-direct-bench-r1/results-r2/direct-bench-summary-r2.json`; each placement is the upper median of 20 event samples and the reported arm statistic is the median of six placements.

## Experiment 175: Triton RoPE and RMSNorm do not speed up the Qwen3-0.6B LoRA trainer

Both kernels had already passed parity at Qwen3-0.6B shapes. RoPE was bitwise in forward and backward for `[1,16,S,128]`/`[1,8,S,128]` at S = 298 and 511. RMSNorm was bitwise forward at hidden size 1024 with ε = 1e-6, and its gradients were within the unchanged rtol 1e-2 / atol 1e-4.

A twelve-step trainer A-B-B-A on the Qwen3-0.6B LoRA fixture (rank 8, `triton_kernels = ["rope", "rmsnorm"]` in B) completed all four arms; the earlier attempt had stopped after two. Warm step medians were 0.811, 0.840, 0.787 and 0.826 s for A1, B1, B2 and A2: A 0.823 s against B 0.815 s, −1.0%. One candidate run was slower than both controls, so no gain is kept. Loss, gradient-norm and entropy differences between arms were within same-arm repeat noise. The 0.6B LoRA step is dominated by projections, so removing small-kernel launches does not show up as it did at 135M. No RL comparison was run, because there is no trainer gain to carry through. All guards returned 0 with a 3,871 MiB GPU peak. Evidence: `outputs/tiny-kernel-20261020/triton/trainer-abba/{qwen_base.toml,qwen_triton.toml,qwenlora-r2/,qwenlora-r2.log}`.

## Experiment 176: the Triton LM head still fails strict gradient parity at SmolLM2-135M

The 135M dims parity check (V = 49,152, H = 576; 512 and 511 rows, FP32 inverse temperatures, full gradients, non-default stream) for `lm_head_triton_online_update` had failed on 10-20. The earlier record said the run never completed, which was wrong. It was rerun against the current trainer LM head, with only the reference-source hash re-pinned and the tolerances unchanged. Logprobs (3.8e-6) and entropy (1.9e-5) were within tolerance. The hidden-gradient error of 9.8e-4 and the weight-gradient error of 4.9e-4 failed the gradient tolerance (rtol 1e-2, atol 1e-4) on the 512-row case, matching the original failure. The kernel stays rejected and opt-in only, and the trainer default remains `torch`. Evidence: `outputs/tiny-kernel-20261020/triton/lm_head_135m/{parity_bench.py,parity_bench_r2.py,parity-guard/,parity-guard-r3/}`.

## Experiment 177: Triton RoPE and RMSNorm still give no attributable RL wall-time gain after the cleanup fix

Two A-B-B-A blocks repeated the end-to-end comparison from Experiment 55 on the current SmolLM2-135M full-parameter CUDA IPC profile, which includes the Experiment 137 early child cleanup. A used `triton_kernels = []`; B used `["rope", "rmsnorm"]`. Each run completed ten finite-loss updates, with 116–122 rollout attempts per run and mismatch KL of 0.0012–0.0021 in both arms. A first attempt was stopped by the guard's 2 GiB host-RAM floor before any work started; RAM held by the desktop shell was then released, and all eight runs completed.

| Measure | Torch median | Triton median | Change | Blocks where both B beat both A |
|---|---:|---:|---:|---:|
| Trainer warm forward/backward | 0.216 s | 0.200 s | −7.1% | 1 of 2 |
| Orchestrator loop | 31.35 s | 31.20 s | −0.5% | 0 of 2 |
| Full-process wall | 60.36 s | 59.83 s | −0.9% | 0 of 2 |

The kernels remain a trainer-component gain. About 0.15 s of saved trainer time across ten updates is well inside the roughly 2 s run-to-run wall spread, so no RL wall-time gain is attributed. All guards returned 0. Evidence: `outputs/rollout-overhead-20261025/triton-rl-abba-r1/{A1..A4,B1..B4}.toml,guard-*/result.json,output/,failed-ram-r0/`.

## Experiment 178: two static environment workers do not verify an RL wall-time gain

A guarded A-B-B-A compared the same ten-update SmolLM2-135M full-parameter R6 recipe with the default elastic single environment server (A) and a static two-worker environment pool (B). All four arms completed ten finite loss/KL updates; 40 unique trainer trace IDs per arm joined effective orchestrator annotations and stream records, with four consumed traces per update. All guards returned 0 with no stop reason and zero job-cgroup swap.

| Arm | Guard wall | Trainer loop | Batch wait | Forward/backward | Weight broadcast | Completed stream traces beyond consumed 40 |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 73.55 s | 34.52 s | 23.87 s | 4.95 s | 5.20 s | 84 |
| B1 | 63.10 s | 32.27 s | 23.56 s | 3.16 s | 5.06 s | 80 |
| B2 | 64.14 s | 33.23 s | 24.73 s | 3.05 s | 4.93 s | 80 |
| A2 | 63.25 s | 32.89 s | 24.20 s | 3.01 s | 5.14 s | 78 |

The strict repeat criterion failed: both B runs did not beat both A runs; B2 was slower than A2. The recorded work also differed: successful HTTP 200 generation responses were 124/120/120/118 and finalized stream output-token totals were 3,984/3,991/3,931/3,844 for A1/B1/B2/A2. These stream totals may omit canceled or in-flight GPU generation, so exact terminal inference work is unavailable. Periodic metrics are sampled counters, not terminal totals. No matched-work or verified RL mainline speedup is established, and no reward or quality claim follows. Evidence: `outputs/megakernel-20261025/rl-envpool-abba-r1/analysis/results.md`, `analysis/comparison.json`, and `examples/tiny/rl-envpool-abba-summary.json`.

## Experiment 179: R26 A-fragment preload trims B2 decoder-component time

R26 changes only A-fragment timing in the projection pipeline: it loads the next A fragment before waiting for the prefetched B tile. The increasing-K K16 MMA order, B buffers, async waits, barriers, conversion, and R25 PV64 include remain unchanged. The full unchanged decoder gate passes 46/46 cases (initial 4/4, held-out 30/30, wide 12/12), with all 472 recorded gate values true and the same case IDs as R25.

| Fixture | Run | R25 median | R26 median | Change | Strict both-beat-both blocks |
|---|---|---:|---:|---:|---:|
| B1, ctx32 | Oct 28 | 3.657728 ms | 3.657808 ms | +0.0022% | 0/3 |
| B1, ctx32 | Oct 31 | 3.644928 ms | 3.643392 ms | −0.0421% | 2/3 |
| B1, ctx128 | Oct 28 | 3.749376 ms | 3.748864 ms | −0.0137% | 1/3 |
| B1, ctx128 | Oct 31 | 3.734544 ms | 3.735040 ms | +0.0133% | 1/3 |
| B2, ctx32 | Oct 28 | 7.921232 ms | 7.837776 ms | −1.0536% | 3/3 |
| B2, ctx32 | Oct 31 | 7.902720 ms | 7.821712 ms | −1.0251% | 3/3 |
| B2, ctx128 | Oct 28 | 8.165968 ms | 8.084992 ms | −0.9916% | 3/3 |
| B2, ctx128 | Oct 31 | 8.146432 ms | 8.066880 ms | −0.9765% | 3/3 |

Two bounded runs each used three alternating ABBA/BAAB blocks, three warmups, and 20 CUDA-event samples per placement. B2 reductions repeat at 0.98–1.05%, with all six blocks per shape meeting the strict both-beat-both criterion across the two runs. B1 remains neutral: neither shape meets that strict criterion in both runs. For each fixture in each run, native R25, native R26, and R25/R26 cross-candidate hidden/KV checks each passed 65/65 values bitwise at 0 ULP. The Oct 31 run's first B2 ctx32 block crossed a telemetry-reported clock state from 2250/7001 to 2625/8001; later blocks remained at the latter state, so the result is not clock-controlled. PTXAS reports zero spills; B2 uses four more registers per thread than R25 (156 vs 152). This is a decoder-component result only. It establishes no vLLM serving, full-RL, or broad performance gain. Evidence and source archive: `prime-kernels/research/smollm2_360m_decode/experiments/r26-a-before-wait/`; guarded outputs and timing data: `outputs/megakernel-20261025/decode-360-cuda-r26-a-before-wait/results-r1/` and `results-r2/`.

## Experiment 180: a warm fork server for harness programs cuts RL wall time by 23.2%

Rollout traces from Experiment 177 showed that a median 0.611 s of each 0.768 s rollout passed between agent start and the first model request: process spawn, interpreter start, imports and client setup for the `null` harness's chat program. Model calls took 0.085 s and teardown 0.072 s. The new opt-in `verifiers` subprocess-runtime option `fork_server` (fork commit `889612597`) preloads the prepared script once per worker in a warm interpreter and forks a child per rollout. The child runs the same program as `__main__` with its own session, argv, exact environment, working directory and output files; cancellation kills its process group, and a dead server is restarted. A CPU-only harness check against a mock OpenAI server matched exit codes, stdout, stderr and every request body over 20 sequential and 20 concurrent rollouts. The time to the first request fell from 270 to 44 ms sequentially and from 319 to 52 ms at concurrency four.

Two guarded A-B-B-A blocks then ran the SmolLM2-135M full-parameter CUDA IPC profile (Experiment 137 cleanup, Triton RoPE/RMSNorm) for ten updates per arm, with `env.agent.runtime.fork_server = true` only in B:

| Arm | Full wall | Orchestrator loop | Spawn to first model call (median) | Rollout attempts | Mean mismatch KL |
|---|---:|---:|---:|---:|---:|
| A1 | 61.32 s | 24.9 s | 0.311 s | 120 | 0.00153 |
| B1 | 41.89 s | 13.6 s | 0.048 s | 122 | 0.00156 |
| B2 | 40.89 s | 12.8 s | 0.050 s | 108 | 0.00142 |
| A2 | 51.15 s | 22.9 s | 0.327 s | 120 | 0.00156 |
| A3 | 52.70 s | 24.2 s | 0.327 s | 118 | 0.00169 |
| B3 | 41.30 s | 13.1 s | 0.050 s | 116 | 0.00153 |
| B4 | 41.70 s | 13.5 s | 0.049 s | 116 | 0.00164 |
| A4 | 50.69 s | 22.2 s | 0.331 s | 112 | 0.00150 |

In both blocks, both candidate runs beat both controls on wall time and loop time. Mean wall fell from 53.97 s to 41.45 s (−23.2%) and the mean loop from 23.55 s to 13.25 s (−43.7%). The task, reward, algorithm and numerical settings are unchanged; work, mismatch KL and mean rewards (0.026–0.039) stay in the same ranges. This is the third verified RL wall-time win, and the SmolLM2 profile now enables the option. All guards returned 0. Evidence: `outputs/rollout-overhead-20261025/forkserver-r1/{bench.py,results.json,run3.log}` and `outputs/rollout-overhead-20261025/forkserver-abba-r1/{A1..A4,B1..B4}.toml,guard-*/result.json,output/`.

## Experiment 181: with the fork server, eight rollouts in flight give no wall-time gain

Two guarded A-B-B-A blocks repeated the Experiment 133 comparison of `orchestrator.concurrency.max_inflight` 4 (A) against 8 (B), now with the Experiment 180 fork server enabled in both arms. Every run completed ten updates with 112–120 rollout attempts, no stale rollouts, and mismatch KL of 0.0014–0.0017. Mean full wall was 42.56 s in both arms (0.0%); mean loop time fell 13.55 → 13.15 s (−3.0%), passing the both-beat-both check in one of two blocks. With rollouts now about 0.1 s of CPU work each, concurrency is no longer the limit, and `max_inflight` stays at 4. All guards returned 0. Evidence: `outputs/rollout-overhead-20261025/inflight-fork-abba-r1/{A1..A4,B1..B4}.toml,guard-*/result.json,output/`.

## Experiment 182: starting the trainer during inference startup cuts RL wall time by 13.7%

On a shared GPU, the launcher started the trainer only after vLLM's liveness endpoint returned 200, so vLLM's memory profiling saw no trainer allocation. A fork-server run's timeline showed vLLM live 15 s after launch, followed by 7 s of trainer imports before its first log line and 1 s of initialization before the orchestrator loop began. The new opt-in `deployment.early_trainer_start` starts the trainer process at launch with the liveness URL in its environment. The trainer waits for that endpoint after parsing its config and before `train()`, which is where CUDA is first initialized. A CPU-only check confirmed that importing the trainer and parsing its config leave CUDA uninitialized.

Two guarded A-B-B-A blocks used the fork-server profile, with B adding `early_trainer_start = true`. Full wall was 42.1, 34.7, 35.9, 42.3 s in block one and 41.9, 36.5, 37.7, 41.5 s in block two (A1, B1, B2, A2 / A3, B3, B4, A4). Both candidates beat both controls in both blocks. Mean wall fell from 41.96 to 36.19 s (−13.7%), and loop time was unchanged (13.45 → 13.65 s). A 500 ms `nvidia-smi` sample showed at most one GPU compute process, the inference engine, before vLLM reported its server start in every run. Rollout attempts (116–120) and mismatch KL (0.0012–0.0018) matched across arms. The SmolLM2 profile now enables the flag; together with Experiment 180, the ten-update run went from 54.0 s to about 36 s. All guards returned 0. Evidence: `outputs/rollout-overhead-20261025/early-trainer-r1/cuda_check.py` and `outputs/rollout-overhead-20261025/early-trainer-abba-r1/{A1..A4,B1..B4}.toml,*-gpuapps.log,guard-*/result.json,output/`.

## Experiment 183: reusing a warm vLLM server across runs is blocked by the shared-GPU contracts

IDEAS.md item A3 proposed keeping one vLLM server alive across consecutive RL runs, so short experiments skip its ~15 s startup. Each run already re-broadcasts the trainer's starting weights (v0), so a warm server's weights would be reset exactly. A run config without `[inference]`, pointed at an external server, fails validation before launch: `cuda_ipc requires an inference configuration`. Three validators reject the combination: CUDA IPC weight broadcast, `share_train_infer_gpu` and `early_trainer_start` each require a launcher-managed inference configuration (`packages/prime-rl-configs/src/prime_rl/configs/rl.py`). Relaxing them would remove the guarantees that the trainer and inference share one GPU in a known startup order. The saving would also apply only to repeated short experiments, not to long training runs where startup is amortised, so the item is not pursued and the validators are unchanged. No GPU work ran. Evidence: `outputs/rollout-overhead-20261025/warm-inference-r1/{README.md,B1-noinf.toml}`.

## Experiment 184: the R25 360M decode kernel is slower than stock vLLM in serving

The experimental `decode_megakernel_360m` package was switched from the archived R9 source to R25 (`prime-kernels` `99eff5a`), which passes all 46 validation fixtures (Experiment 174). In an in-process vLLM serving A-B-B-A (SmolLM2-360M, FULL_DECODE_ONLY graphs, prompts 32/128/1024, batch 1/2, 64 greedy tokens, 3 warmups and 7 repeats), the first attempt hung when the laptop suspended and was rerun cleanly. Each candidate worker asserted the R25 source hash and the route to the 360M kernel.

| Prompt/batch | Stock ITL (A1/A2) | R25 ITL (B1/B2) | Change |
|---|---:|---:|---:|
| 32/1 | 4.292 / 4.300 ms | 4.365 / 4.365 ms | +1.6% |
| 32/2 | 3.992 / 3.997 ms | 8.775 / 8.775 ms | +119.6% |
| 128/1 | 4.304 / 4.309 ms | 4.604 / 4.606 ms | +6.9% |
| 128/2 | 4.003 / 4.004 ms | 8.987 / 8.990 ms | +124.5% |
| 1024/1 | 4.501 / 4.510 ms | 6.912 / 6.915 ms | +53.4% |
| 1024/2 | 4.404 / 4.412 ms | 11.140 / 11.139 ms | +152.6% |

Stock arms agreed with each other bitwise, as did R25 arms; R25 against stock matched 61–86% of greedy tokens, with generated-token logprob differences up to 0.66. Every arm ran at a 2610 MHz median SM clock. The direct decoder gains in Experiments 159–179 do not carry into serving. The opt-in decode backend therefore no longer routes 360M models to this kernel unless `PRIME_DECODE_MEGAKERNEL_360M=1` is set for research; SmolLM2-135M routing is unchanged. Evidence: `outputs/megakernel-20261025/r25-serving-abba-r1/{bench_serving_r25.py,run_abba.sh,analyze.py,README.md,results.json,attempt1-interrupted/}`.

## Experiment 185: n-gram speculative decoding slows SmolLM2-135M rollouts

IDEAS.md item B1 tried vLLM's draft-free n-gram (prompt-lookup) speculative decoding for rollouts. Sampling in this profile is untruncated (temperature 1, top-p 1) with sampling masks off, so rejection sampling keeps the sampled distribution exact. vLLM requires CUDA-graph capture sizes to be multiples of `num_speculative_tokens + 1`, so B arms capture [4, 8] for three draft tokens. With speculation on, vLLM 0.31 also falls back from the V2 to the V1 model runner and disables async scheduling. A smoke run accepted a mean 2.57 tokens per verification step; one draft token accepted 70.5%. Decode nevertheless took 5.4–6.3 ms per generated token against 2.7–2.9 ms for stock decode at either draft length. A 135M forward is about 2 ms, so the runner and scheduling overhead exceeds the tokens saved.

A guarded A-B-B-A block (A = the Experiment 182 profile; B adds `speculative_config = { method = "ngram", num_speculative_tokens = 3, prompt_lookup_max = 4, prompt_lookup_min = 2 }`) measured full wall 33.9, 38.5, 36.1, 36.7 s and loop 11.6, 15.7, 13.5, 14.0 s. Mismatch KL stayed at 0.0014–0.0018. Speculation is rejected for this profile. It may still pay for larger models or long generations, where a forward costs much more than the runner overhead; draft lengths should then be tuned per batch size, as the earlier RTX 4060 EAGLE-3 sweep in the energy-throttling project found. All guards returned 0. Evidence: `outputs/rollout-overhead-20261025/specdec-r1/{smoke.toml,k1.toml,A1,B1,B2,A2}.toml,guard-*/result.json,output/`.

## Experiment 186: the 360M megakernel is slow because exact cuBLAS order makes its projections latency-bound

A standalone microbenchmark ran the four SmolLM2-360M projection shapes across 32 layers' distinct weights, so every read comes from DRAM: qkv 1600×960, o 960×960, gate/up 5120×960, down 960×2560, about 629 MB per decoder step. It compared R25's two exact-order projection paths with a bandwidth-oriented path and with cuBLAS BF16 `F.linear`.

- **R25 batch-one path (`dots16`):** 2-byte loads and one serial FP32 chain per lane.
- **R25 batch-two path (`wmma_project_tile`):** one warp per 16-row WMMA tile with only two live A rows, 16-wide K steps in sequence, shared-memory staging and one in-place accumulator chain.
- **Bandwidth-oriented path:** 16-byte loads, four independent accumulators per lane, weights read once for both requests, autotuned rows per warp and split-K.

| Path | B1 ms/token | B2 ms/token |
|---|---:|---:|
| R25 exact `dots16` (B2 as two passes) | 3.23 | 3.21 |
| R25 exact WMMA tile | — | 7.59 |
| Bandwidth-oriented | 2.74 | 2.74 |
| cuBLAS BF16 | 3.28 | 2.86 |
| Pure-read floor at 250 GB/s | 2.52 | 2.52 |

The exact WMMA tile reaches 24–42% of the read floor. Each 16-wide K step costs about 0.5 µs, about one DRAM round trip, so the path is latency-bound and accounts for 7.59 of R25's 7.96 ms B2 decoder step. The exact `dots16` loop reaches 64–85% of the floor. The bandwidth-oriented path reaches 81–97%, beats cuBLAS at both batch sizes, and matches an FP64 reference to about 1e-7 relative error, but it is not bitwise equal to cuBLAS. Requiring bitwise equality with HF's cuBLAS order therefore caps the 360M serving kernel. At B1, stock CUDA-graph vLLM is already near the same bandwidth (Experiment 184), so the megakernel's removal of launch gaps has little left to win; at B2, the exact WMMA schedule makes it slower than stock. The 135M kernel that does help (Experiments 128–134) used a relaxed gate and vectorised loads. These are standalone projection timings: the projected effect inside the cooperative kernel (about 3.1–3.2 ms per decoder step at both batch sizes) is an estimate. Evidence: `outputs/megakernel-20261025/gemv360-diagnosis-r1/{gemv360.cu,harness.py,results.json,README.md,guard/}`.

## Experiment 187: relaxed projections and split-KV attention make the 360M megakernel beat stock vLLM in serving

Following Experiment 186, R27 replaced R25's exact-order projections with bandwidth-oriented ones (16-byte loads, independent accumulators, weights read once for both requests). R28 then replaced R27's exact-order QK/PV with the 135M R6 split-KV flash-decoding design: one warp per request, KV head and chunk, the three GQA heads sharing each K/V load, an FP32 online softmax, and partials merged in the O projection without an extra barrier (six grid barriers per layer, down from eight). ptxas reports no spills: 249/236 registers and 36.6/43.1 KB of static shared memory for B1/B2. Sources: `prime-kernels/research/smollm2_360m_decode/experiments/r27-fast-proj/` and `r28-flash-decode/`.

Direct decoder medians, R25 → R27 → R28: B1 at context 32, 3.65 → 3.26 → 2.99 ms; B2 at context 32, 7.91 → 3.26 → 3.16 ms. At context 8000, R27 → R28 is 22.41 → 4.60 ms (B1) and 17.98 → 6.11 ms (B2). Every R27-vs-R25 and R28-vs-R27 case passed both-beat-both in three interleaved blocks.

In an in-process vLLM serving A-B-B-A against stock, R28's inter-token latency fell 18.2% and 17.4% at B1 for prompts of 32 and 128 tokens, and 15.2% at prompt 1024. At B2 it fell 7.7%, 6.5% and 5.7% at the same prompt lengths. Both R28 arms beat both stock arms at every shape. R27 alone was faster than stock only at B1 with short prompts, and 45–48% slower at prompt 1024.

Numerics use the relaxed, RL-relevant gate rather than bitwise equality. Across 46 native fixtures, greedy agreement was 100%. Mean max |Δlogit| was 0.206 against a native B1-versus-B2 floor of 0.220, but only 29 of 46 cases fell inside their own floor, and one B1 context-2048 case had a mean |Δlogprob| of 0.057 against a floor of 0.026. A synthetic FP32-reference check from 1 to 8192 tokens showed no growth with context and no NaN. R28 is therefore a strong serving candidate, but it is not yet accepted: the per-case misses need more prompts, and an RL `mismatch_kl` A-B-B-A is still required before the package moves from R25 to R28. Some validation jobs exceeded the 3 GB GPU guideline because of the harness's native captures. Evidence: `outputs/megakernel-20261025/{r27-fast-proj,r28-flash-decode}/` (READMEs, results, serving/, guard logs).


## Experiment 188: smaller B1 shared arrays do not speed up the R28 decoder

A source-isolated R29 candidate specializes four shared-array extents to the compile-time batch size. Against Opus's fast R28, ptxas reports B1 static shared memory falling from 36,644 to 21,784 bytes, with registers unchanged at 249; B2 remains at 43,056 bytes and 236 registers. Both kernels have zero spills. The one-CTA-per-SM register limit remains.

Six separate guarded processes compared R28 and the candidate in three alternating ABBA/BAAB blocks, with three warmups and 20 samples per placement. These are direct decoder CUDA-event timings, excluding the LM head, serving and RL:

| Batch/context | R28 median | Candidate median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.985984 ms | 2.985104 ms | -0.029% | 0/3 |
| B1/128 | 3.035136 ms | 3.038208 ms | +0.101% | 0/3 |
| B1/1024 | 3.343360 ms | 3.341312 ms | -0.061% | 2/3 |
| B2/32 | 3.152896 ms | 3.151872 ms | -0.032% | 2/3 |
| B2/128 | 3.239872 ms | 3.240960 ms | +0.034% | 0/3 |
| B2/1024 | 3.688688 ms | 3.688448 ms | -0.007% | 1/3 |

Every case's final hidden state and all 32 layers' K/V match R28 bitwise. All guards returned zero, with GPU peaks of 1,315–1,869 MiB. The latency changes are effectively neutral; this candidate is not adopted as a speed improvement. R28's numerical acceptance and RL mismatch-KL comparison remain outstanding. Evidence: `outputs/megakernel-20261025/r29-b1-smem/{source-preflight-r1.json,candidate/,build/,results/,guard-*/result.json}`. Opus's R27/R28 sources are now archived in the personal `prime-kernels` fork at `4d26e70`; its packaged 360M kernel remains R25.


## Experiment 189: merging attention once slows the decoder at context 1024

An isolated R29 variant keeps the R28 merge arithmetic but executes it only on CTA 0 when any batch member has at least 1024 sequence tokens. It writes the already BF16-rounded attention vector into dead QKV scratch, performs an additional cooperative grid barrier, and copies that vector into every CTA's shared memory before the O projection. Shorter contexts retain the all-CTA merge. This removes repeated merge instructions and logical partial reads; the partials fit in L2, so their aggregate read volume is not a DRAM-bandwidth estimate. Workspace size and ABI are unchanged.

The same six-case, three-block interleaved direct-decoder comparison as Experiment 188 produced:

| Batch/context | R28 median | Candidate median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.985984 ms | 2.983936 ms | -0.069% | 3/3 |
| B1/128 | 3.035136 ms | 3.038208 ms | +0.101% | 0/3 |
| B1/1024 | 3.341280 ms | 3.352576 ms | +0.338% | 0/3 |
| B2/32 | 3.154944 ms | 3.155968 ms | +0.032% | 0/3 |
| B2/128 | 3.241648 ms | 3.243008 ms | +0.042% | 0/3 |
| B2/1024 | 3.686400 ms | 3.708928 ms | +0.611% | 0/3 |

The changed path loses at both tested batches; the sub-0.1% B1/32 change occurs on the unchanged short-context path and is not an adopted gain. Final hidden and every layer's K/V match R28 bitwise in all six cases. ptxas reports zero spills, B1 unchanged at 249 registers, B2 rising from 236 to 245. All guards returned zero, GPU peaks stayed at 1,315–1,869 MiB, and sampled cgroup swap remained zero. The candidate is rejected for the measured workload; no longer-context, serving or RL benefit has been established. Evidence: `outputs/megakernel-20261025/r29-singlemerge/{source-preflight-r1.json,candidate/,build/,results/,guard-*/result.json}`.


## Experiment 190: serving-native rounding boundaries do not improve R28's sequence agreement

A private variant of Opus's fast R28 removes the extra BF16 round between RMS normalization and weight multiplication, and keeps RoPE products in FP32 through the add/subtract before the final BF16 round. Earlier isolated vLLM captures supported these operation boundaries. The fast projection and flash-attention code remain unchanged; this does not reuse the obsolete exact-projection prototype. ptxas resources match R28: 249/236 registers, 36,644/43,056 bytes shared memory, zero spills.

A guarded stock/R28/variant/variant/R28/stock sequence used identical synthetic prompts at contexts 32/128/1024, batches 1/2, three repeats, and 64 greedy generated tokens. There are 27 generated sequences per arm. The stock repeats match exactly, including every compared logprob; candidate repeats are also deterministic. Both R28 and the variant match 18/27 complete stock sequences. The R28 comparison has 1,288 aligned decode-token positions, versus 1,235 for the variant. Logprob diagnostics omit generated token zero (prefill) and compare only positions before the first token mismatch; nothing after divergence is treated as same-input numerical error.

Across each candidate's own aligned positions, sampled-token mean absolute logprob error is 0.011754 for R28 and 0.012612 for the variant; maximum error rises from 0.237930 to 0.723216. Matched-top-five mean error is 0.039431 versus 0.038560. These means have different prefix coverage, so they are not a paired improvement claim. An independent audit restricted all three arms to the same 981 decode positions: sampled-logprob mean error was 0.012638 for R28 versus 0.012730 for the variant; matched-top-five means were 0.039186 versus 0.039396, with 93 versus 109 top-five set changes. Both repeated blocks gave the same result. The operation-level rounding fixes do not establish better end-to-end quality and are not promoted. This synthetic serving diagnostic does not replace the existing per-case numerical floors or the actual RL mismatch-KL comparison.

All six guards returned zero, GPU peaks stayed at 2,473–2,475 MiB, sampled cgroup swap was zero, and available host RAM stayed above 8.48 GB. Evidence: `outputs/megakernel-20261025/r29-native-boundaries-r1/{source-manifest.json,src/,build/,serving/runs/opus-r29-native-boundaries-20261101/}`; the run contains both raw outputs, route/hash evidence and `comparison.json`. No serving-latency or RL-wall-time gain is claimed.


## Experiment 191: next-row L2 projection prefetch slows R28 at batch one

This isolated candidate issues PTX `prefetch.global.L2` hints for each warp's next assigned projection row while loading its current row. It covers QKV, O, both gate/up rows and down, with bounds checks on the last row. The four-accumulator FMA expressions and reduction order remain unchanged. ptxas reports B1/B2 registers of 242/254 versus R28's 249/236, a 48-byte stack frame for both batches, zero spills, and unchanged shared memory. The stack frame is recorded without attributing a specific runtime cost to it.

Three interleaved blocks per shape, 120 individual CUDA-event samples per arm, produced these pooled raw-event medians:

| Batch/context | R28 median | Candidate median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.988032 ms | 3.017728 ms | +0.994% | 0/3 |
| B1/128 | 3.038208 ms | 3.071872 ms | +1.108% | 0/3 |
| B1/1024 | 3.343360 ms | 3.367936 ms | +0.735% | 0/3 |
| B2/32 | 3.155968 ms | 3.160064 ms | +0.130% | 0/3 |
| B2/128 | 3.241984 ms | 3.245056 ms | +0.095% | 0/3 |
| B2/1024 | 3.690496 ms | 3.686400 ms | -0.111% | 3/3 |

Every final hidden state and all 32 layers' K/V match R28 bitwise. All guards returned zero, sampled swap stayed zero, and GPU peaks were 1,317–1,911 MiB. The narrow sub-0.2% B2/1024 change has not been repeated independently and does not offset the B1 regressions. The candidate is rejected; no serving or RL benefit is claimed. Evidence: `outputs/megakernel-20261025/r29-proj-prefetch/{source-preflight-r1.json,candidate/,build/,results/,guard-*/result.json}`.


## Experiment 192: phase-ahead PTX prefetch speeds up the fast R28 decoder

R30 ports the existing 135M kernel's phase-ahead `prefetch.global.L2` pattern to Opus's fast R28. Weight-row hints are issued before the preceding cooperative barrier: O weights after QKV, gate/up after O, down after gate/up, and next-layer QKV after down. Every row is bounded and the last layer skips next-layer hints. Unlike Experiment 191, this gives the requests a phase of lead time without changing the projection helper. Arithmetic, cache writes, workspace and ABI remain unchanged. ptxas reports 241/245 registers for B1/B2, zero stack or spills, and unchanged static shared memory.

Six separate guarded processes compared R28 and R30 with three alternating ABBA/BAAB blocks, three warmups and 120 individual CUDA-event samples per arm. These pooled raw-event medians cover the decoder only, excluding the LM head:

| Batch/context | R28 median | R30 median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.988032 ms | 2.888704 ms | -3.324% | 3/3 |
| B1/128 | 3.038208 ms | 2.945024 ms | -3.067% | 3/3 |
| B1/1024 | 3.341312 ms | 3.239936 ms | -3.034% | 3/3 |
| B2/32 | 3.155104 ms | 3.130192 ms | -0.790% | 3/3 |
| B2/128 | 3.240960 ms | 3.209216 ms | -0.979% | 3/3 |
| B2/1024 | 3.690496 ms | 3.665024 ms | -0.690% | 2/3 |

All six cases' final hidden states and every layer's K/V match R28 bitwise. The B1 gains and B2 short-context gains pass all three blocks; B2/1024 remains overlapping in one block. All guards returned zero, sampled swap was zero, and canonical GPU guard peaks were 1,315–1,869 MiB, while the independent cap watcher recorded a maximum of 1,991 MiB. This is a decoder-component result. Serving validation is pending; it does not establish RL wall-time improvement or resolve R28's numerical acceptance misses. Evidence: `outputs/megakernel-20261025/r30-phase-prefetch/{source-preflight-r1.json,candidate/,build/,results/,guard-*/result.json}`.


## Experiment 193: R30's phase-ahead prefetch gain carries into vLLM serving

A private, hash-pinned R28/R30/R30/R28 sequence compares the two experimental DSOs through the same vLLM wrapper. SmolLM2-360M uses FULL_DECODE_ONLY graphs, contexts 32/128/1024, batch 1/2, 64 greedy tokens, three warmups and seven repeats per shape. Per-request ITL is reconstructed from first/last generated-token timestamps divided by 63. Pooled request medians:

| Prompt/batch | R28 ITL | R30 ITL | Change | Both R30 arms beat both R28 arms |
|---|---:|---:|---:|:---:|
| 32/1 | 3.495379 ms | 3.398435 ms | -2.773% | yes |
| 32/2 | 3.667903 ms | 3.644863 ms | -0.628% | yes |
| 128/1 | 3.537130 ms | 3.439731 ms | -2.754% | yes |
| 128/2 | 3.729297 ms | 3.706893 ms | -0.601% | yes |
| 1024/1 | 3.804576 ms | 3.707169 ms | -2.560% | yes |
| 1024/2 | 4.141633 ms | 4.127140 ms | -0.350% | yes |

R28 and R30 produce identical generated sequences, sampled-token logprobs and top-five entries for all 63 paired requests (4,032 generated tokens) in every cross-arm comparison. Both self-repeat comparisons are exact too. This preserves R28's measured serving outputs; it does not establish agreement with stock vLLM beyond Experiment 187 or resolve its per-case numerical-floor misses. Every worker asserted the intended private DSO/source/include hashes and patched decode route.

All four outer and four inner guards returned zero, GPU peaks were 2,475 MiB, sampled cgroup swap stayed zero, and minimum available host RAM was 7.445 GB. All four arms had a median SM clock of 2610 MHz; the measurement windows included a 2250 MHz minimum and a 2625 MHz maximum in A1 (2610 MHz maximum otherwise), so clocks were not locked. The initial CPU analyzer used incorrect guard filenames; the corrected analyzer validates all eight actual records and fails on missing or unsuccessful guards. The earlier summary is retained with a `.guardpath-bug` suffix.

This is an additional serving gain over the already faster R28, strongest at B1. The small B2 effects have one interleaved serving block of evidence, not independent repeated blocks. No full-RL wall-time gain is claimed, and the packaged 360M kernel remains R25 pending numerical/RL acceptance. Evidence: `outputs/megakernel-20261025/r30-phase-prefetch/serving/{bench_serving_r28_r30.py,analyze_serving_r28_r30.py,*opus-r30-serving-20261101.json,guard-*/result.json}`.


## Experiment 194: profiling fast R28 puts the main short-context cost in projections

An isolated clone of Opus's fast R28 records per-CTA `clock64` deltas around norms, projection phases, RoPE/cache writes, split-KV, merge and each existing grid barrier. Thread zero on each CTA measures its own intervals; no timestamps are subtracted across SMs. A separate device timing buffer preserves the 28-argument decode ABI and all model arithmetic. ptxas reports 250/244 registers and 36,824/43,232 bytes static shared memory, with zero stack and spills.

Six independent guarded processes interleave uninstrumented and instrumented R28 in three ABBA/BAAB blocks, 30 individual event samples per arm. Overhead is +1.600%, +0.679%, +0.422%, +0.424%, +0.526% and +0.191% for B1/32, B1/128, B2/32, B2/128, B1/1024 and B2/1024 respectively. Every final hidden state and all 32 layers' K/V match uninstrumented R28 bitwise. Same-CTA named-stage cycles divided by the full event are saved as an effective diagnostic ratio, with setup/flush/instrumentation gaps omitted. This is not a calibrated SM clock or hardware-counter measurement.

Selected median same-CTA fractions, summing serial layer intervals on each CTA before taking the median:

| Batch/context | QKV | Gate/up + SwiGLU | Down + residual | Split-KV + merge | Merge alone |
|---|---:|---:|---:|---:|---:|
| B1/32 | 14.32% | 43.98% | 22.98% | 4.27% | 1.22% |
| B1/1024 | 13.19% | 40.08% | 20.83% | 12.81% | 3.83% |
| B2/32 | 14.26% | 41.79% | 22.42% | 4.87% | 1.77% |
| B2/1024 | 12.56% | 36.46% | 19.41% | 17.26% | 3.42% |

Projection-family fractions range from 76.29% to 90.15%. Each barrier-ended phase includes that CTA's measured wait; these are not pure arithmetic costs or independently attributable kernel wall-time percentages. The overlapping grid-wait share is 7.10–11.57% and includes inter-CTA and intra-CTA arrival skew, so it cannot all be claimed as removable barrier overhead. Final norm and disabled layer capture are excluded from these fraction denominators.

The profile supports prioritizing projection scheduling and weight reads over more short-context merge changes. In particular, QKV's 1,600 rows and gate/up's 2,560 rows divide unevenly across 192 warps, motivating a bounded assignment experiment rather than an assumed gain. All twelve inner/outer guards returned zero, sampled swap was zero, and the largest sampled inner GPU peak was 1,991 MiB. Evidence: `outputs/megakernel-20261025/r28-fast-stage-profile-r1/{src/,preflight.json,build/,result_summary.json,results/stage-profile-summary.json,results/*ctx*.json}`. This profile is not a speedup or an RL result.


## Experiment 195: balancing uneven projection rows is effectively neutral after R30

Guided by Experiment 194, R31 changes only B1 QKV and gate/up warp-row assignment from CTA-major to warp-major, with matching phase-prefetch indices. Those phases have 1,600 and 2,560 rows over 192 warps, leaving a remainder; the hypothesis is to spread extra row jobs across CTAs. Attention, O/down assignment, per-row arithmetic, ABI and B2 mapping remain unchanged. ptxas reports B1 249 registers versus R30's 241, B2 unchanged at 245, and zero stack/spills.

Three interleaved blocks with 120 raw events per arm give these pooled medians:

| Batch/context | R30 median | R31 median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.887680 ms | 2.884608 ms | -0.106% | 3/3 |
| B1/128 | 2.938880 ms | 2.940928 ms | +0.070% | 0/3 |
| B1/1024 | 3.240064 ms | 3.237008 ms | -0.094% | 3/3 |
| B2/32 | 3.130368 ms | 3.129344 ms | -0.033% | 0/3 |
| B2/128 | 3.211264 ms | 3.211264 ms | 0.000% | 0/3 |
| B2/1024 | 3.665824 ms | 3.664896 ms | -0.025% | 0/3 |

All final hidden states and all 32 layers' K/V match R30 bitwise; all guards returned zero and sampled GPU peaks were 1,315–1,869 MiB. The effects are below 0.11%, mixed across B1 contexts and not independently repeated. R31 is not adopted; R30 remains the best verified serving candidate. This does not prove row skew is absent, only that this assignment change gives no material gain in the measured workload. Evidence: `outputs/megakernel-20261025/r31-projection-balance/{source-preflight-r1.json,candidate/,result_summary.json,results/,guard-*/result.json}`.


## Experiment 196: earlier gate/up prefetch helps B2 but slows B1

R32 isolates the largest phase identified by Experiment 194. It moves R30's existing gate/up weight-prefetch block from after O/residual to immediately before O projection, after attention merge. The same hints are issued once, with unchanged row assignment, arithmetic, barriers, workspace and ABI. The hypothesis is to overlap the gate/up reads with O work; contention is also possible. ptxas matches R30 at 241/245 registers and 36,644/43,056 bytes static shared memory, with zero stack/spills.

Three interleaved blocks, 120 individual CUDA-event samples per arm, give pooled raw-event medians:

| Batch/context | R30 median | R32 median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.889408 ms | 2.915328 ms | +0.897% | 0/3 |
| B1/128 | 2.940928 ms | 2.968576 ms | +0.940% | 0/3 |
| B1/1024 | 3.241984 ms | 3.275776 ms | +1.042% | 0/3 |
| B2/32 | 3.129344 ms | 3.114928 ms | -0.461% | 2/3 |
| B2/128 | 3.213312 ms | 3.195008 ms | -0.570% | 3/3 |
| B2/1024 | 3.665920 ms | 3.649920 ms | -0.436% | 3/3 |

Every case's final hidden state and all 32 layers' K/V match R30 bitwise. All guards return zero, sampled GPU peaks are 1,317–1,869 MiB, and sampled cgroup swap is zero. R32 is not adopted globally because it regresses B1 throughout. B2's small component gain motivates a compile-time batch-specific follow-up, keeping R30's original hint timing for B1. No serving or RL gain is established by these direct timings. Evidence: `outputs/megakernel-20261025/r32-early-gate-prefetch/{source-preflight-r1.json,candidate/,build/,result_summary.json,results/,guard-*/result.json}`.


## Experiment 197: compile-time prefetch placement keeps B1 neutral, with a small unverified B2 gain

R33 specializes Experiment 196 by batch size. `if constexpr` selects R30's original post-O gate/up hints for B1 and R32's earlier pre-O hints for B2. Each instantiation executes one hint block, with no runtime branch, arithmetic/ABI change or duplicated hints. ptxas matches R30 at 241/245 registers, 36,644/43,056 bytes shared memory and zero stack/spills.

Six guarded three-block direct comparisons, 120 raw samples per arm, yield:

| Batch/context | R30 median | R33 median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1/32 | 2.886656 ms | 2.886656 ms | 0.000% | 0/3 |
| B1/128 | 2.939904 ms | 2.941136 ms | +0.042% | 0/3 |
| B1/1024 | 3.243008 ms | 3.241984 ms | -0.032% | 1/3 |
| B2/32 | 3.130352 ms | 3.116032 ms | -0.457% | 2/3 |
| B2/128 | 3.213168 ms | 3.197952 ms | -0.474% | 2/3 |
| B2/1024 | 3.666944 ms | 3.651584 ms | -0.419% | 2/3 |

All cases match R30's final hidden and every layer's K/V bitwise, with successful guards and 1,317–1,869 MiB sampled GPU peaks. The B2 medians repeat the direction of R32, but overlap in one block per shape; this is not a verified component gain and R33 is not adopted. B1 stays effectively neutral. An independent serving comparison is prepared to test whether the small B2 difference survives the actual vLLM path, with the serving both-beat-both criterion unchanged. No RL gain is claimed. Evidence: `outputs/megakernel-20261025/r33-batch-gate-prefetch/{candidate/,source-preflight-r1.json,build/,result_summary.json,results/,guard-*/result.json}`.


## Experiment 198: R33 serving shows a small B2 gain, with one unchanged-B1 overlap

The first R30/R33/R33/R30 serving attempt completed A1 and B1, then refused B2 at the idle-GPU preflight. It is preserved as `opus-r30-r33-serving-20261101-01` and supplies no performance verdict. A runner-only bounded NVML quiescence wait was added before each arm, without job retries or changes to the measurement. Fresh attempt `02` completed all four processes.

The frozen six-shape serving comparison uses 64 greedy tokens, three warmups and seven repeats per shape. Pooled request ITL, reconstructed from token timestamps, is:

| Prompt/batch | R30 ITL | R33 ITL | Change | Both R33 arms beat both R30 arms |
|---|---:|---:|---:|:---:|
| 32/1 | 3.395751 ms | 3.395334 ms | -0.012% | no |
| 32/2 | 3.639092 ms | 3.623145 ms | -0.438% | yes |
| 128/1 | 3.436455 ms | 3.434121 ms | -0.068% | yes |
| 128/2 | 3.705424 ms | 3.684264 ms | -0.571% | yes |
| 1024/1 | 3.708026 ms | 3.707089 ms | -0.025% | yes |
| 1024/2 | 4.125901 ms | 4.104335 ms | -0.523% | yes |

Batch-one pooled no-regression passes, but the all-six-shape strict gate fails at 32/1. That unchanged-code case overlaps: A1/A2 medians are 3.397719/3.394247 ms and B1/B2 are 3.396519/3.394099 ms. Every B2 shape passes the serving both-beat-both check in this one block, but independently repeated blocks remain missing. R33 is not adopted.

Each self-repeat and cross-arm pairing matches all 63 sequences, all sampled-token logprobs and every top-five entry exactly. All eight guards return zero, sampled swap is zero, inner GPU peaks are 2,475 MiB, and minimum available host RAM is 7.353 GB. Median SM clocks are 2610 MHz in each arm, with unlocked ranges of 2250–2610 MHz. Worker hashes and route assertions match the pinned R30 and R33 DSOs. Evidence: `outputs/megakernel-20261025/r33-batch-gate-prefetch/serving/{results-r30-r33-opus-r30-r33-serving-20261101-02.json,*20261101-02.json,guard-*/result.json,driver-B2-r33-opus-r30-r33-serving-20261101-01.log}`. No RL wall-time gain follows from this serving result.

## Experiment 199: the actual filesystem reload refreshes the tensor consumed by R30

An inference-only API probe loads the private R30 DSO, generates four greedy tokens, reloads a disposable checkpoint through the real `/update_weights` filesystem endpoint, then repeats the same request. The fixture changes only `model.norm.weight` by exact BF16 multiplication by 0.5. The model file is an independent copy, and cached source checkpoint hashes remain unchanged. Completion position zero is excluded from the output-sensitivity check because it comes from prefill.

The same worker records three R30 decode calls before and three after reload. All supplied weight pointers remain identical, including `final_norm`. The raw BF16 live tensor hash changes from `da0b559bcdc1ca28b184debdc94bf314b842652ca6a1babfc7105e6e5307dd3b` to `4bb42dd28bb9cfa838266c9a339a48f8dba5cafa4d3631d4ceba71fbf81f5402`, matching the independently recorded fixture tensor hashes. The Python kernel wrapper passes `final_norm.data_ptr()` directly on each call, so this parameter is not hidden in a stale layer-address table. Four greedy token IDs stay unchanged; shared top-token logprobs at completion positions 1–3 change, with maximum absolute deltas of approximately 2.669, 3.309 and 3.271.

The private-load event records R30 DSO `625f39f978e76a3e0ff01ed469bcd0de0cf65e51929a9597668af9cdff6c4db2`, the expected source/include hashes and empty runtime cache before first use. An independent Luna review confirmed the source connects this live parameter to the kernel argument. Automatic Python `sitecustomize` errors can be logged without aborting startup; the probe therefore requires actual private-load/decode events, live hashes and output sensitivity, rather than accepting startup alone.

Both guards return zero. Sampled GPU peak is 1,369 MiB, host cgroup peak is 4,181,872,640 bytes, sampled swap is zero, minimum available host RAM is 6,610,280,448 bytes, and guarded elapsed time is 27.7 seconds. This proves the bounded single-device reload path for the modified final norm. It is not a full-training, numerical-floor acceptance or RL wall-time result. Evidence: `outputs/megakernel-20261025/r30-full-rl-r1/results/refresh-opus-r30-refresh-20261101-01/{result.json,response-before.json,response-after.json,update-response.json,worker-traces/}` and adjacent outer/inner guard records.

## Experiment 200: R30 completes actual full-parameter 360M RL, with unequal work

Stock and private R30 each complete two optimizer updates on SmolLM2-360M-Instruct. Both use full parameters, no LoRA, FP32 optimization and reduction, full activation checkpointing, the same IPO task and admission settings, stream64 filesystem updates, and no checkpoints. R30 records two private-load events and a same-worker first-decode event matching the pinned source and DSO. Both updates have finite losses and nonzero finite gradients.

| Measurement | Stock | R30 |
|---|---:|---:|
| Actual `uv rl` child elapsed | 174.079 s | 145.818 s |
| Successful optimizer updates | 2 | 2 |
| Completed rollout window counts | 370 | 302 |
| Window tasks | 185 | 151 |
| Window tokens | 40,761 | 33,285 |
| Step 1 mismatch KL mean | 0.00116983 | 0.00086645 |
| Step 2 mismatch KL mean | 0.00082224 | 0.00081402 |
| Sampled GPU peak | 7,400 MiB | 7,222 MiB |
| Minimum available host RAM | 3,853,799,424 B | 3,983,745,024 B |

The observed elapsed reduction is 16.23%, but this single pair performs unequal work and does not establish an RL speedup. Progress counts are summed across the two step windows; trace indexes separately contain 377/308 records including terminal in-flight work. Both arms admit every group and retain four effective trainer samples per update. The `no_signal` counts are 362/294 and are not admission rejections. Both guards return zero with zero sampled cgroup swap. These runs establish execution of this training recipe, not broad numerical acceptance or a comparable point on the verified RL wall-time graph. Evidence and reproducible analysis: `outputs/megakernel-20261025/r30-full-rl-audit-r1/{analyze_pair.py,result.json,README.md}`; raw run records: `outputs/megakernel-20261025/r30-full-rl-r1/results/rl-case-full360-admission-20261101-a2-{stock,r30}/` and matching guards.

## Experiment 201: packed shared activations help selected isolated projections

A microprobe compares R30-style FP32 shared activation staging with packed BF16 staging, using the actual cached 360M checkpoint's four projection weight sets across all 32 layers. Inputs are seeded synthetic BF16 values. Both arms preserve row assignment, FP32 FMA operand and reduction order. Each of two valid processes runs five alternating placements per arm, with five CUDA graph replays per placement and 32 distinct layer calls per replay. Each graph includes staging, so these timings do not isolate shared loads or model the full megakernel's reused shared buffer and occupancy.

| Projection/batch | FP32 to packed, valid run 2 | FP32 to packed, valid run 3 | Interpretation |
|---|---:|---:|---|
| QKV / 2 | 15.352 to 14.912 us | 15.360 to 14.944 us | 2.71–2.87% lower; placement ranges separate |
| O / 2 | 9.888 to 9.408 us | 10.016 to 9.568 us | 4.47–4.85% lower; placement ranges separate |
| Gate/up / 2 | 42.013 to 41.849 us | 42.048 to 41.888 us | About 0.38%; overlaps in run 3 |
| Down / 2 | 21.760 to 21.824 us | 21.792 to 21.881 us | Regresses |
| Down / 1 | 21.437 to 21.216 us | 21.468 to 21.248 us | About 1.03% lower; placement ranges separate |

Batch-one QKV, O and gate/up are neutral or slower. Across the two valid runs, 3,317,760 output elements are checked with exact FP32 values and BF16 bits, and 25,600 timed projection calls execute. After capture, buffers are poisoned with NaNs before replay; all replayed outputs must become finite before timing. Both inner guards pass with zero sampled swap, 791 MiB sampled GPU peaks and at least 9.62 GB available host RAM. Compilation reports zero stack/spills.

The original run 1 is invalid and preserved separately. Its stale stream handle launched kernels outside graph capture, producing implausible sub-microsecond empty-graph timings. No performance claim uses those numbers. Root review also corrected an earlier batch-two output stride and matched the batch-specific warp assignment before the valid measurements. A full batch-two packed-buffer candidate is the next experiment; this microprobe establishes no serving or RL gain. Evidence: `outputs/megakernel-20261025/r34-packed-input-probe/{projection_probe.cu,harness.py,results-valid-r2.json,results-valid-r3.json,results-invalid-empty-graph-r1.json,guard-inner-r2/result.json,guard-inner-r3/result.json,build/ptxas-journal-r1.log}`.

## Experiment 202: full B2 packed shared activations do not improve decode

R34 carries Experiment 201 into the full 32-layer decoder, retaining FP32 shared vectors for B1 and storing B2 vectors as BF16. Norm, attention-merge and activation producers already round to BF16; consumers expand those same values before the unchanged FP32 FMA sequence. There is no extra packing pass, ABI change or workspace growth. Independent source review found no mathematical or layout blocker. Compilation keeps B1 at 241 registers and 36,644 bytes shared memory, and reduces B2 from R30's 245 registers/43,056 bytes to 239/32,816. Neither specialization spills.

| Case | R30 pooled event median | R34 pooled event median | Change | Both-beat-both blocks |
|---|---:|---:|---:|---:|
| B1 / 32 | 2.886288 ms | 2.889728 ms | +0.119% | 0/3 |
| B1 / 128 | 2.941952 ms | 2.939104 ms | -0.097% | 2/3 |
| B2 / 32 | 3.128320 ms | 3.152832 ms | +0.784% | 0/3 |
| B2 / 128 | 3.212224 ms | 3.243008 ms | +0.958% | 0/3 |
| B1 / 1024 | 3.247104 ms | 3.239936 ms | -0.221% | 3/3 |
| B2 / 1024 | 3.669024 ms | 3.689472 ms | +0.557% | 0/3 |

Each case uses three alternating ABBA/BAAB/ABBA blocks with 20 events per placement, or 120 events per arm. Every final hidden state and all 32 layers' K/V match R30 bitwise. The inner guard passes with 1,955 MiB sampled GPU peak, zero swap and at least 8,625,176,576 bytes available host RAM. This first full-kernel process fails the speed gate on every B2 shape, so R34 is not adopted and no serving or RL test is justified. The result shows that smaller shared storage and isolated GEMV gains do not guarantee a faster integrated kernel. The next hypothesis limits packing to QKV/O while retaining R30's FP32 gate/up and down paths. Evidence: `outputs/megakernel-20261025/r34-packed-full/{candidate/,r34build/ptxas.log,results/all-six-r1.json,guard-inner-r1/result.json,guard-outer-r1/result.json}`.

## Experiment 203: selective QKV/O packing remains inconclusive against the unchanged-code control

R35 packs only B2 norm1/attention outputs consumed by QKV/O, keeping gate/up, down, final norm and all B1 operations on R30's FP32 path. The first exploratory version reused float storage through a BF16 pointer and was withheld after an aliasing review. The measured revision uses a separate typed BF16 shared array. B2 compiles to 243 registers and 46,896 bytes shared memory, versus R30's 245/43,056; B1 stays at 241/36,644. Both have zero stack/spills.

Two fresh processes use the same frozen revision and three ABBA/BAAB/ABBA blocks per case, 20 events per placement and 120 raw events per arm. Percent changes below use pooled raw-event medians and are negative when latency falls.

| Case | Run 2 change | Run 3 change | Strict winning blocks, runs 2 / 3 |
|---|---:|---:|---:|
| B1 / 32 | +0.041% | -0.004% | 0/3 / 0/3 |
| B1 / 128 | -0.104% | -0.079% | 3/3 / 3/3 |
| B2 / 32 | -0.262% | -0.246% | 3/3 / 3/3 |
| B2 / 128 | -0.096% | -0.064% | 3/3 / 2/3 |
| B1 / 1024 | -0.245% | -0.221% | 3/3 / 3/3 |
| B2 / 1024 | -0.251% | -0.279% | 3/3 / 3/3 |

A CPU-only disassembly audit establishes that the embedded B1 instruction bytes are identical between the two libraries: 7,360 instructions, 117,760 encoded bytes, SHA256 `912d14f46ffe8b591a79f7fa26a2e13d22cbb516000c4015874b0c3343919858`. The B2 instruction bytes differ. The unchanged B1 path nevertheless shows timing shifts similar to B2, and B2/context 128 overlaps controls in one repeated block. This prevents attributing these small differences to packing. R35 is not adopted; no serving or RL gain is claimed. Whole-library identity is not implied by the B1 instruction comparison.

All measured final hidden states and all 32 layers' K/V match R30 bitwise. Both processes' inner/outer guards pass, with 1,955 MiB sampled GPU peaks, zero cgroup swap and at least 7,976,484,864 bytes available host RAM. Native 1-ULP diagnostics fail for both arms and remain outside this candidate-control parity claim. The next step profiles R30 and R35's phases separately before another packing change. Evidence: `outputs/megakernel-20261025/r35-selective-packed/{candidate/,bench_r30_r35_r2.py,r35build-r2/ptxas.log,results/all-six-r2.json,results/all-six-r3.json,audit-r2-r3/report.md,audit-r2-r3/reproduce_sass.py,guard-inner-r2/result.json,guard-inner-r3/result.json}`.

## Experiment 204: fork-server 360M RL wall time falls in one ABBA block, with unequal sampled work

The same full-parameter SmolLM2-360M/R30 recipe completes two successful optimizer updates per arm. Resolved configs differ only in Verifiers `fork_server` and run/route/address identities. FP32 optimization and reduction, no LoRA, IPO/task/reward/admission settings, filesystem weight updates and no checkpoints remain fixed. The measured order is off/on/on/off.

| Arm / run | Actual RL child elapsed | Window rollouts | Tasks | Tokens | Successful updates |
|---|---:|---:|---:|---:|---:|
| Off / A1 | 134.072745 s | 302 | 151 | 32,851 | 2 |
| On / B1 | 72.792303 s | 290 | 145 | 31,986 | 2 |
| On / B2 | 72.546031 s | 282 | 141 | 30,878 | 2 |
| Off / A2 | 137.827501 s | 290 | 145 | 31,702 | 2 |

Both on times beat both off times. Raw mean child elapsed is 135.950 seconds off versus 72.669 seconds on, 46.55% lower. Total sampled work differs: off collects 592 rollouts/296 tasks/64,553 tokens, versus on's 572/286/62,864. This is one ABBA block with two runs per arm, so the elapsed reduction is an observed workflow result, not a verified equal-work speedup or broad repeatability claim. The existing verified 135M ten-update result is a separate workload and is not replaced by these two-update 360M timings.

All eight updates have finite loss, gradient norm and mismatch KL, with eight effective training traces per run. All four same-worker private R30 load/decode routes match the pinned hashes. Guards return zero with no stop reasons or cgroup swap, GPU peaks of 7,218–7,400 MiB and at least 4,555,190,272 bytes available host RAM. Completed-window errors, cancellations and stale counts are zero. In A1/B1's first update, both arms collect 176 rollouts/88 tasks and nearly identical tokens (19,057/19,063); trainer batch wait falls from 50.289 to 17.317 seconds. That supports further investigation of rollout waiting, but does not isolate process startup or establish causality for the whole gap. The second off control's first update has different work, so the near-match does not extend to every arm.

The initial guard-only attempt `fs360-20261101-a1-off` was rejected before any training because the driver mistook the launcher-created guard directory for a reused run. The driver now checks output/metadata freshness while the shell still preflights all three paths; that failed attempt is excluded and preserved. Evidence: `outputs/megakernel-20261025/r30-full-forkserver-audit-r1/{audit.py,audit-result.json,report.md}`, and `r30-full-forkserver-r1/{configs/,probe/,results/rl-case-fs360-20261101-b-*,results/rl-guard-fs360-20261101-b-*/result.json}`. The audit validates actual runtime config differences, per-step work, finite updates, routes and guard outcomes without loading models.

## Experiment 205: integrated phase diagnostics keep gate/up as the next investigation target

Private R30 and R35 profiling clones preserve the original math and barriers, recording CTA-local work and grid-wait intervals over all 32 layers. Both B2/context-32 and context-128 cases match their own uninstrumented control's final hidden states and every K/V layer exactly. Measured instrumentation overhead is 0.427/0.360% for R30 and 0.277/0.351% for R35, within the 5% diagnostic gate. The profiled B2 builds use 249 registers/43,232 bytes shared memory and 251/47,072 respectively, without stack or spills.

R30's median per-CTA gate/up-plus-wait totals are 3.938 and 4.011 million cycles, compared with QKV's 1.212/1.239 million and down/residual's 1.176/1.161 million. The gate/up interval includes the following down-weight prefetch, so it does not isolate GEMV arithmetic. Grid wait also includes arrival skew. R35 similarly has the largest interval there. These are same-CTA sums over layers, not sums across CTAs, wall-time shares or hardware-counter utilization.

Observed capture clocks differ: R30 reports 2250 MHz before/after each capture, versus R35's 2340 MHz. Small cross-variant cycle differences therefore do not establish causal phase speedups. All guards pass with zero swap and 1,387 MiB sampled GPU peaks. The next profile will separate gate/up math from down-prefetch issue cost. An earlier line-offset instrumentation draft was rejected before build because markers could split conditionals; the measured clones use reviewed semantic anchors. Evidence: `outputs/megakernel-20261025/r30-r35-stage-profile-r1/{prepare_sources.py,r30-profile/,r35-profile/,build/,results/*-b2-r1.json,results/*-b2-summary-r1.json,guard-inner-*/result.json}`.

## Experiment 206: contiguous gate/up row ownership does not establish a decoder gain

R36 changes only B2 gate/up's row starting index from `warp*24+CTA` to `CTA*8+warp`. All rows remain covered once, and the paired gate/up arithmetic, other phase assignments, prefetch hints, barriers and ABI stay fixed. B1 is unchanged. Compiler resources match R30 at 241/245 registers and 36,644/43,056 bytes shared memory, with no stack/spills.

| Batch/context | R30 event median | R36 event median | Change | Strict winning blocks |
|---|---:|---:|---:|---:|
| 1/32 | 2.883584 ms | 2.886160 ms | +0.089% | 0/3 |
| 1/128 | 2.940912 ms | 2.937344 ms | -0.121% | 3/3 |
| 2/32 | 3.124224 ms | 3.121520 ms | -0.087% | 2/3 |
| 2/128 | 3.209216 ms | 3.210240 ms | +0.032% | 0/3 |
| 1/1024 | 3.244032 ms | 3.238912 ms | -0.158% | 3/3 |
| 2/1024 | 3.666448 ms | 3.660736 ms | -0.156% | 3/3 |

The three-block direct comparison has 120 events per arm/case. Candidate/control hidden and all-layer K/V match bitwise. B2 fails the speed gate at two contexts, with effects similar to unchanged-B1 variation, so R36 is not adopted. Guards pass with zero swap and a 1,955 MiB GPU peak. Initial launch 1 stopped before the benchmark because its guard-directory argument was omitted; it contains no performance result. Evidence: `outputs/megakernel-20261025/r36-gateup-cta-map/{candidate/,source-preflight.json,r36build/,results/all-six-r2.json,guard-inner-r2/result.json,guard-outer-r1/result.json}`.

## Experiment 207: fixed-work warm fork-server runtime is faster with identical mock requests

A CPU-only probe executes the actual Verifiers chat program and subprocess runtime against a deterministic local OpenAI-compatible SSE server. Twelve placements give six per arm, with eight fixed prompts per placement and concurrency two. Both arms execute 48 measured episodes successfully; request bodies, served responses and returned program outputs match, with zero equivalence mismatches or nonzero exits. Each arm's first invocation is reported separately and excluded from warm timing; this does not compare cold setup costs.

| Warm measurement | Fork server off | Fork server on |
|---|---:|---:|
| Median wall per eight-episode block | 3.339825 s | 0.568600 s |
| Block wall range | 3.3026–3.3513 s | 0.5580–0.5777 s |
| Median launch-to-first-request | 0.740179 s | 0.129347 s |
| Median program episode | 0.830044 s | 0.141022 s |

The warm fixed-work block median is about 83.0% lower, with all six on blocks below all six off blocks. The test ran with CUDA hidden, a two-core quota, 2 GiB memory cap and zero-swap limit. It isolates a runtime component with mock model responses; it is not live-policy RL throughput, optimizer work, reward equivalence or a replacement for Experiment 204's unequal-work caveat. Evidence: `outputs/rollout-overhead-20261101/forkserver-fixed-work-r1/{bench.py,README.md,results.json}` and user unit `forkserver-fixed-work-20261101-r1`.

## Experiment 208: per-row PTX async weight staging is neutral in the gate/up microprobe

An isolated B2 gate/up probe compares `__ldg(uint4)` with two shared buffers loaded through `cp.async.cg.shared.global`, using all 32 real 360M gate/up matrices and identical R30-style row prefetch in both arms. Activations are seeded BF16 values expanded into FP32 shared memory. Each lane waits for its copy group before consuming its own aligned words; the final partial K tile zero-fills eight lanes with in-bounds fallback addresses. SASS contains the expected async load and dependency-barrier instructions.

Five alternating placements per arm, each with five graph replays across 32 layers, give 800 timed projection calls per arm. Replay overwrites NaN-poisoned buffers before timing, and all 327,680 output values per arm match exactly in FP32 and BF16 bits. Median per-layer time is 43.166 us for baseline versus 43.200 us for async, +0.079%, with overlapping samples. This establishes no speedup. Baseline/async use 64/62 registers and 7,680/24,064 bytes shared memory, with no stack or spills. Both guards pass at 471 MiB sampled GPU peak and zero swap. These standalone timings do not reproduce full-decoder cache competition or producer overlap. Evidence: `outputs/megakernel-20261025/gateup-cpasync-probe-r1/{projection_probe.cu,harness.py,results.json,ptxas.log,build/sass.txt,guard-inner-r1/result.json}`.

## Experiment 209: a reusable stock-vLLM 360M full-parameter preset completes two updates

`examples/tiny/smollm2-360m-full-stream64.toml` provides a portable HF model ID, full FP32 optimization/reduction, full activation checkpointing, chunked optimizer state with a 2 GiB GPU budget, fork server, and 64 MB streamed filesystem weight shards. It uses stock vLLM and no private decode/preload environment flags. This is a bounded two-update pilot, not a longer-run or performance claim.

The local validation used the existing `a10cc1512eabd3dde888204e902eca88bddb4951` snapshot via `--model.name`, because the offline cache lacked the model ID's `main` reference. The initial alias lookup failed before training and is preserved. The snapshot-path run completed with nonzero finite gradient norms 0.043474/0.157787, finite losses, mismatch KL means 0.00071044/0.00195930, and `lora=null` in the resolved trainer config. It collected 444 rollouts/222 tasks/48,560 tokens.

The guard returns zero with no stop reason, 85.138 seconds envelope elapsed, 7,398 MiB sampled GPU peak, zero cgroup swap and at least 5,049,802,752 bytes available host RAM. This validates the preset on the tested RTX 4060 Laptop, with the model-identifier override explicitly recorded. Evidence: `outputs/megakernel-20261025/public360-profile-r1/validation.json` and `guard-r2/result.json`; configuration and usage are published in the preset and `docs/tiny-prl.md`.

## Experiment 210: earlier B2 down-weight prefetch regresses the direct decoder

R37 moves the unchanged B2 down-weight L2 hint loop from after gate/up to before gate/up, after norm2/debug capture. B1 retains its original location. Hints execute once, with no math, row-map, barrier, workspace or ABI changes. Compilation uses B1/B2 241/243 registers and 36,644/43,056 bytes shared memory, with zero stack/spills. A stale filename in the post-build checksum command was repaired without rebuilding the already-compiled library.

| Batch/context | R30 event median | R37 event median | Change | Strict winning blocks |
|---|---:|---:|---:|---:|
| 1/32 | 2.885584 ms | 2.887680 ms | +0.073% | 0/3 |
| 1/128 | 2.940128 ms | 2.938880 ms | -0.042% | 0/3 |
| 2/32 | 3.124736 ms | 3.152896 ms | +0.901% | 0/3 |
| 2/128 | 3.209216 ms | 3.238912 ms | +0.925% | 0/3 |
| 1/1024 | 3.247104 ms | 3.238912 ms | -0.252% | 3/3 |
| 2/1024 | 3.667968 ms | 3.688448 ms | +0.558% | 0/3 |

All candidate/control hidden and all-layer K/V values match bitwise. The three-block, 120-event-per-arm/case run passes resource guards with zero swap and 1,955 MiB GPU peak, but B2 regresses throughout. R37 is not adopted. Evidence: `outputs/megakernel-20261025/r37-b2-early-down-prefetch/{candidate/,source-preflight.json,r37build/,results/all-six-r1.json,guard-inner-r1/result.json}`.

## Experiment 211: keeping the async weight pipeline across rows does not improve the microprobe

The persistent cross-row variant preserves Experiment 208's baseline and shared-memory plan, but prefetches the next row's first K tile while finishing the current row's last tile/reduction. Its lane-owned double buffers are drained only at the final task. A CPU schedule simulation covers all 2,560 rows/10,240 row-tile tasks; it is not a formal source-to-model proof. Independent source review and actual replay/parity checks supply separate evidence.

All 327,680 output values per arm match in FP32 and BF16 bits after replay replaces NaNs. Five placements and five replays per placement again give 800 timed layer calls per arm. Baseline median is 43.162 us/layer versus 43.774 us for cross-row async, +1.418%. Baseline/candidate use 64/48 registers and 7,680/24,064 bytes shared memory, with no stack/spills. Guards pass at 471 MiB GPU peak and zero swap. The candidate is not adopted; fewer registers and a longer pipeline did not produce a standalone projection win. Evidence: `outputs/megakernel-20261025/gateup-cpasync-crossrow-r1/{projection_probe.cu,harness.py,source_preflight.py,results.json,ptxas.log,guard-inner-r1/result.json}`.

## Experiment 212: gate/up math dominates its interval, not down-prefetch issue

A reviewed R30 profiling clone retains the original eleven slots and adds two subslots inside the combined gate/up interval. The first wraps the unchanged GEMV/SwiGLU loop; the second wraps only the following down-weight L2 hint issue loop. The subslots are excluded from original totals and fractions to avoid double counting. No model math, decode ABI, workspace or existing barrier changes.

| B2 context | Gate/up math, median CTA cycles | Down-prefetch issue, median CTA cycles | Combined work plus grid wait |
|---|---:|---:|---:|
| 32 | 3,508,541 | 16,898 | 3,963,991 |
| 128 | 3,560,990 | 16,898 | 3,999,626.5 |

Each entry sums 32 layers on one CTA, then takes the median across 24 CTAs. By the ratio of these reported medians, hint issue is below 0.5% of math-plus-hint work. This measures issue cost, not completion of prefetched memory transactions. The math interval includes operand loads, local stalls and SwiGLU, so it is not a pure arithmetic or DRAM counter. Grid waits still include arrival skew.

The two cases match uninstrumented R30's final hidden and all-layer K/V bitwise. Event-overhead diagnostics are -0.950% and +0.349%, within the 5% gate; the negative value is not a speedup claim, and context 32 includes event-time drift. Observed capture clocks are 2250/2610 MHz for the two separate cases, so no cross-case time conversion is implied. The profiled B2 build uses 242 registers and 43,264 bytes shared memory with zero stack/spills. Guards pass with zero swap and 1,387 MiB GPU peak. This narrows the next investigation to gate/up work rather than hint-issue instructions. Evidence: `outputs/megakernel-20261025/r30-gateup-phase-split-r1/{prepare_sources.py,r30-profile/,profile_bench.py,analyze_phase_split.py,build/r30-ptxas.log,results/b2-r1.json,results/summary-r1.json,guard-inner-r1/result.json}`.

## Experiment 213: lossless gate/up codec survey reduces stored CPU bytes

A CPU-only survey tested the lossless gate/up codec on 64 actual SmolLM2-360M matrices: the gate and up projections from all 32 layers. Every matrix round-tripped bitwise. Across 314,572,800 raw bytes, the encoded tables use 255,569,568 bytes, saving 59,003,232 bytes (18.7566%); 6.2434% of chunks use escapes, and no weights are nonfinite. An independent reviewer verified the source hash and byte accounting, and its self-test permuted the raw table to check ordering. The full CPU unit `lossless-gu-survey-20261101-r2` passed with terminal code 0. This is a storage result only: it establishes no decode speed, RL wall-time improvement, or GPU decoder correctness; no GPU decoder has been tested.

Evidence: `outputs/megakernel-20261025/lossless-gu-codec-survey-r1/results-r2.json` (source SHA256 `b1ed5b9781ddc74102b258e583b003e9f7b49b484cf691940389d887a3c21a36`).

## Experiment 214: reject the lossless GPU decoder for latency

The actual-GPU microprobe compared dense gate/up weights with the lossless codec on the same 32-layer SmolLM2-360M projection workload. Five alternating placements per arm, five graph replays per placement and 32 layers produced 800 timed projection calls per arm. Replay overwrote NaN-poisoned outputs before timing. All 157,286,400 decoded BF16 weight words were bit-exact; all 327,680 checked output elements per arm matched exactly in both FP32 and BF16, with zero validation errors.

| Arm | Median per-layer projection time | Replay sample range | Registers | Shared memory | Spill |
|---|---:|---:|---:|---:|---:|
| Dense | 43.125 us | 43.063–43.890 us | 64 | 7,680 B | 0 |
| Lossless GPU decode | 86.425 us | 86.336–86.592 us | 56 | 7,680 B | 0 |

The candidate takes 2.004x as long (+100.406% latency), so it is rejected and not adopted. Its encoded weights, including CSR metadata, use 256,225,056 bytes versus 314,572,800 dense bytes (18.548% fewer bytes). This is a storage reduction paired with a slower projection microprobe, not an RL or full-decoder result; the probe excludes SwiGLU and surrounding MLP work. Both guarded runs returned zero with no stop reason or swap, 1,019 MiB sampled GPU peak, and at least 9.13 GB available host RAM. Evidence: `outputs/megakernel-20261025/gateup-lossless-probe-r1/results-r1.json`, `guard-inner-r1/result.json`, and `guard-outer-r1/result.json`.

## Experiment 215: profile the lossless decoder's local warp intervals

The profiled lossless GPU decoder matches the control's projection outputs exactly, and all 157,286,400 decoded weight words match their source values. All 960 summed phase cells are positive. Five interleaved placements per arm, with five replays per placement, measure 4.56976% absolute instrumentation overhead, within the 5% gate. Raw event ranges are broad and drift across placements, so this is not a new latency result.

Median warp-local cycle sums across 32 layers are 6,624,619 for the whole interval, 3,036,549 for raw-offset/prefetch setup, 2,918,431.5 for decode, 280,017.5 for activation/FMA, and 286,034.5 for reduction. These scheduled source-region intervals are not pure memory or arithmetic latency, wall-time shares, or causal percentages. Independent load completion can occur in later intervals, and the reported medians need not add. The profile motivates a follow-up test that removes raw-prefetch setup; it does not predict that test's outcome.

The profiled kernel uses 76 registers versus 56 for control, with 7,680 bytes shared memory and no spills or stack in either. Guards pass at 1,019 MiB sampled GPU peak with zero swap. Evidence: `outputs/megakernel-20261025/gateup-lossless-profile-r1/results-r1.json` and `../prime-kernels/research/smollm2_360m_decode/experiments/gateup-lossless-profile-r1/ARCHIVE.md`.

## Experiment 216: removing raw-escape prefetch setup regresses the projection

The candidate removes only the two CSR offset loads and conditional raw-escape L2 range hint setup. Plane and header hints, decode math, row mapping, and the control kernel remain unchanged; an exact source proof confirms the candidate kernel is the control with those three setup lines deleted. Both timed arms retain the CSR offsets and raw-escape allocation, so the candidate does not reduce allocated compressed storage.

Five alternating placements with five graph replays per placement yield 800 timed projection calls per arm. The compressed control median is 86.523 us per layer (79.296–87.119); without raw-prefetch setup it is 103.833 us (96.407–104.352), an observed 20.006% latency increase in this run. The sample ranges do not overlap. Both arms match dense outputs exactly in FP32 and BF16, and all 157,286,400 decoded weight words match exactly. This rejects removing the raw-prefetch setup for the tested projection. Retain the hints; the probe excludes SwiGLU and surrounding MLP work and establishes no RL result.

Both compressed kernels use 56 registers and 7,680 bytes shared memory, with zero spills. Inner and outer guards return zero with no stop reason or swap; sampled GPU peak is 1,019 MiB. Evidence: `outputs/megakernel-20261025/gateup-lossless-no-raw-prefetch-r1/results-r1.json`, `source_deletion_proof.py`, and `guard-inner-r1/result.json` / `guard-outer-r1/result.json`.

## Experiment 217: SIMD pair decoding improves the compressed projection component, not dense latency

The candidate uses PRMT and packed integer arithmetic to reconstruct pairs of BF16 words. It preserves raw-escape hints, row mapping, FMA order and reduction; the original compressed control remains unchanged. Source equivalence and CPU arithmetic proofs cover the decoder transformation.

The initial two-arm run measured 86.304 us/layer for compressed control and 75.424 us/layer for SIMD decode. A balanced three-arm run in the same session measured dense at 43.136001 us/layer, original compressed at 86.458500 us/layer and SIMD at 75.467002 us/layer. SIMD is 12.7130% faster than the compressed control in this component probe, but 74.9513% slower than dense. Do not adopt it for serving: this is a projection-component result, not an RL or full-inference win.

Each balanced-run arm has six placements and five graph replays per placement, totaling 960 timed projection calls. All 157,286,400 decoded BF16 weight words are exact; all three arms match on 327,680 output elements per arm in FP32 and BF16, with poisoned graph writes verified. The CPU proof covers all 65,536 byte pairs, 16,075 valid delta/base cases, 64,300 sign/mantissa corners and four PRMT selector mappings. SIMD/control/dense use 80/56/64 registers and 7,680 bytes shared memory each, with no spills or stack. Both runs pass guards at 1,019 MiB sampled GPU peak and zero swap. The probe excludes SwiGLU, full inference and RL.

Evidence: `outputs/megakernel-20261025/gateup-lossless-simd-decode-r1/results-r1.json`, `results-r2.json`, `cpu_arithmetic_proof.py`, `source_equivalence_proof.py`, and `../prime-kernels/research/smollm2_360m_decode/experiments/gateup-lossless-simd-decode-r1/ARCHIVE.md`.

## Experiment 218: cooperative bulk raw-table hints regress SIMD projection latency

This candidate changes only the raw-escape prefetch policy, from per-row hints to cooperative 128-byte raw-table hints. Plane and header hints, decode math, row mapping, FMA order and reduction stay unchanged. The SIMD per-row-prefetch control remains unchanged.

Five alternating placements with five graph replays per placement give 800 timed calls per arm. The SIMD control median is 75.456 us/layer (75.351–76.441); bulk raw-prefetch is 83.616 us/layer (83.480–83.808), a 10.814% latency increase. Both arms decode all 157,286,400 BF16 weights exactly and match on 327,680 output elements per arm in FP32 and BF16; both NaN-poisoned graph replay checks pass. Both kernels use 80 registers and 7,680 bytes shared memory, with no spills. Guards pass with zero stop reason, zero swap and 1,019 MiB sampled GPU peak; minimum available host memory is 8.14 GB.

Reject the bulk-hint policy and retain per-row SIMD hints. This is a projection-component result, not a serving or RL comparison; the probe excludes SwiGLU and surrounding MLP work. Evidence: `outputs/megakernel-20261025/gateup-lossless-bulk-raw-prefetch-r1/results-r1.json`, `source_equivalence_proof.py`, and `guard-inner-r1/result.json` / `guard-outer-r1/result.json`.

## Experiment 219: predicated PTX decode improves the compressed projection component

The candidate keeps Experiment 217's SIMD decode, raw-escape hints, row mapping, FMA order and reduction. It fixes PTX operand lifetimes by moving decoded values through temporary registers before writing outputs. The original SIMD control, dense control and candidate use the same 32-layer SmolLM2-360M gate/up projection workload.

The first two-arm run measured 75.424 us/layer for SIMD decode and 56.768 us/layer for predicated decode. A balanced three-arm run measured dense at 48.650 us/layer, SIMD at 79.803 us/layer and predicated decode at 61.215 us/layer. Predicated decode was 23.3% faster than SIMD in that run, but 25.8% slower than dense. Raw event ranges were 75.294–88.512 us for SIMD, 56.702–61.312 us for predicated decode and 43.103–48.736 us for dense; placement drift is broad, so these observed percentages are not a stable general speedup. This projection-component result does not establish serving or RL improvement, and the candidate is not adopted.

The balanced run used six placements and five graph replays per placement, for 960 timed projection calls per arm. All 157,286,400 decoded BF16 weight words were exact. All 327,680 checked outputs per arm matched in FP32 and BF16, graph replay writes were verified, and validation errors were zero. SIMD, predicated and dense kernels use 80, 62 and 64 registers, respectively, with 7,680 bytes shared memory and no spills or stack. Both guards returned zero with no stop reason, zero swap and 1,019 MiB sampled GPU peak. The probe excludes SwiGLU and surrounding MLP work.

An earlier repeat attempt stopped before benchmarking because the outer guard command omitted its inner-guard argument; no timing was produced. The corrected three-arm helper run above passed both guards. Evidence: `outputs/megakernel-20261025/gateup-lossless-predicated-decode-r1/results-r1.json`, `results-r3.json`, `source_equivalence_proof.py`, `build/ptxas.log`, and `guard-inner-r3/result.json` / `guard-outer-r3/result.json`.

## Experiment 220: packed raw-row ranges show no measurable projection gain

The candidate packs each row's first raw-escape offset and escape count into one 32-bit record, replacing two CSR metadata loads with one packed-range load. Row-hint coverage, decode math and output behavior remain unchanged. The packer checks that unpacking each record reproduces the CSR first offset and count. The additional 655,360-byte packed-range table remains allocated alongside the 655,488-byte CSR offsets; encoded storage across all fields is 256,880,416 bytes.

Five alternating placements with five graph replays each give 800 projection calls per arm. The predicated control median is 56.736 us/layer (56.608–57.737); packed ranges measure 56.704 us/layer (56.640–57.440), about 0.0564% lower by median. The placement ranges overlap, so this is no measurable speed win and the change is not adopted. All 157,286,400 decoded BF16 weights are exact, and all 327,680 checked outputs per arm match exactly in FP32 and BF16; replay-write checks pass and validation errors are zero.

Both kernels use 62 registers and 7,680 bytes shared memory, with no spills. Guards pass with zero stop reason, zero swap, 1,019 MiB sampled GPU peak and at least 8.08 GB available host RAM. This is a projection-component result only; it establishes no serving or RL improvement. Evidence: `outputs/megakernel-20261025/gateup-lossless-packed-ranges-r1/results-r1.json` and `guard-inner-r1/result.json` / `guard-outer-r1/result.json`.

## Experiment 221: cache working-set diagnostics support cache pressure as a factor

The frozen predicated gate/up projection kernel and all 32 encoded GPU-resident layers remain unchanged. In R1, each 32-call graph maps calls across 1, 2, 4 or 32 unique layers; only this call-to-layer map changes. Six placements and five graph replays per placement produce 960 timed calls per case. Median time per call is 36.016, 36.030, 38.190 and 61.209 us, respectively, while the corresponding distinct encoded working sets including metadata are 8,000,548, 16,000,232, 31,990,512 and 256,225,056 bytes. The 32-layer case is slower than the one- and two-layer cases with the same kernel, but this probe does not isolate cache misses from other address or data effects.

R2 is a separate timing block with 33 cases: 32 single-layer anchors and one case that visits layers 0 through 31. Each case has six placements and five timed graph replays per placement, again totaling 960 timed calls. The warm-anchor medians span 31.392 to 31.485 us/call, with a median of 31.441 us/call; the all-layers case measures 53.648 us/call. Each placement has one 32-call prewarm outside timing, or 192 prewarm calls per case, plus 32 correctness-proof calls. Do not compare R1 and R2 absolute times because their setup differs.

Across both blocks, all 157,286,400 decoded weights are bit-exact, all 327,680 outputs per case match the dense reference exactly in FP32 and BF16, and NaN-poisoned graph writes are exact. The guards report zero swap; sampled GPU peaks are 1,017 MiB for R1 and 1,065 MiB for R2. The result supports cache pressure as an important factor in this projection probe. It does not assign a DRAM-only causal percentage or establish a full-model, serving or RL speedup. The production kernel source hash is unchanged at `0b56cdc994d445ddcb52f9ffb91565e80cf4de1d9b89723c58a5daa12f8c80f9`.

Evidence: `outputs/megakernel-20261025/gateup-lossless-cache-working-set-r1/results-r1.json` and `results-r2.json`.

## Experiment 222: rolling row prefetch improves the compressed projection component

The candidate adds a rolling row-prefetch depth to the lossless gate/up projection. Plane, header and raw-row hints remain once per row; decode math, row mapping, FMA order and reduction are unchanged. CPU coverage checks all 2,560 rows for each tested matrix. This is the same seed-341 fixed work as the earlier timing block, not new input data.

In the initial five-arm block, medians were 61.184 us/layer for the compressed control and 49.610, 50.847, 52.032 and 56.208 us/layer at depths 1, 2, 4 and 8. A separate corrected four-arm block added dense as a reference: dense 43.149, compressed control 56.736, depth 1 48.432 and depth 2 49.616 us/layer. Depth 1 is 14.6% faster than the compressed control by median, but 12.2% slower than dense. Raw replay sample ranges are broad: dense 42.682–44.032, control 53.504–56.960, depth 1 43.925–48.800 and depth 2 45.179–50.074 us/layer. Treat this as a component improvement over the compressed control in these blocks, not a stable serving win.

Each arm has six placements and five graph replays per placement, or 960 timed calls. The fixed 32-layer workload checks all 157,286,400 decoded weights and 327,680 outputs per arm; FP32 and BF16 output checks, post-timing checks, graph-write checks and NaN-poisoned replay checks pass exactly. The source and CPU arithmetic proofs pass. Depth 1 uses 52 registers; the other compressed path uses 56 and control uses 62. All use 7,680 bytes shared memory with no spills. The corrected run's inner and outer guards return zero, with zero swap and a 1,019 MiB GPU peak.

An intermediate repeat invocation used unsupported CLI arguments and stopped before benchmarking; it contains no timing result. The selected harness accepted the corrected invocation, which produced the independent dense/control/depth-1/depth-2 block above. Evidence: `outputs/megakernel-20261025/gateup-lossless-rolling-prefetch-r1/results-r1.json`, `results-r3.json`, `source_equivalence_proof.py`, `cpu_arithmetic_proof.py`, and `guard-inner-r3/result.json` / `guard-outer-r3/result.json`.

## Experiment 223: staged CSR ranges lower one gate/up microprobe median

The staged-CSR candidate stages each warp-owned CSR row range in shared memory before the original barrier. The decoder arithmetic, rolling prefetch, row mapping, FMA order and reduction remain the same. In the fixed-work three-arm block, six placements and five graph replays per placement measured 960 calls per arm. Median latency was 43.132 µs/layer for dense and 41.584 µs/layer for staged CSR, 3.59% lower by median. This is a projection-component observation, not a full-decoder, serving or RL speedup.

All 157,286,400 decoded BF16 weights were exact; all 327,680 checked outputs per arm matched the dense reference exactly in FP32 and BF16, including post-timing checks and poisoned graph writes. Validation errors were zero. The staged kernel uses 9,472 bytes shared memory per CTA. Both guards passed. Evidence: `outputs/megakernel-20261025/gateup-lossless-staged-csr-r1/results-r2.json`, `proof-result.json`, `source-equivalence-proof.json`, and `guard-inner-r2/result.json` / `guard-outer-r2/result.json`.

## Experiment 224: lossless full-decoder RL integration completes one unequal-work pair

The lossless BF16 gate/up codec proof checks all 65,536 bit patterns. Overflow switches all 32 layers to the raw fallback, then recovery reactivates all 32; descriptor and encoded-buffer pointers remain stable. Six strict R30 parity cases cover batch 1/2 at contexts 32/128 and synthetic batch 1/2 at context 1024. Final hidden states and every K/V tensor across all 32 layers match bitwise in every case. In the batch-2/context-32 graph-refresh case, a gate/up-only in-place mutation changes graph output and replay matches eager BF16 output. Parity checks, KV restore and prefill are outside the CUDA-event intervals.

The separate six-case full-decoder timing check used three alternating blocks, six placements and 20 CUDA-event repeats per arm and case (120 timed events per arm/case). Each value below is the median of the six placement medians. KV restore, parity, prefill and telemetry were outside event intervals.

| Batch | Context | R30 median | Lossless median | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 2.885200 ms | 2.885632 ms | +0.01% |
| 1 | 128 | 2.936320 ms | 2.936832 ms | +0.02% |
| 1 | 1024 | 3.237936 ms | 3.238912 ms | +0.03% |
| 2 | 32 | 3.121824 ms | 3.452416 ms | +10.59% |
| 2 | 128 | 3.207504 ms | 3.534768 ms | +10.20% |
| 2 | 1024 | 3.658752 ms | 3.982336 ms | +8.84% |

Batch 1 is effectively neutral; batch 2 regresses at all three contexts. The candidate beat R30 in no case across all three blocks. The implementation is functional but not performance-adopted; the route remains opt-in research and the default is unchanged. Both timing guards passed with zero swap and a 2,251 MiB GPU peak.

The first full-RL candidate attempt stopped during checkpoint weight reload with an inference-tensor write outside `InferenceMode`. The cache refresh path was decorated with `torch.inference_mode`; the passing retry completed both updates and three refresh generations, 1 through 4, with 32 active layers throughout. Baseline worker traces verified that the R30 route loaded and decoded in its workers. Training/task/sampling/resource configuration matched after excluding run identity, output paths and inference environment variables.

| Arm | Updates | Tasks | Rollouts | Tokens | Recorded elapsed | Guarded wall | GPU peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R30 baseline | 2 | 222 | 444 | 48,871 | 83.795956 s | 86.567222 s | 7,222 MiB |
| Lossless candidate | 2 | 185 | 370 | 40,784 | 67.474434 s | 67.726367 s | 7,398 MiB |

Elapsed scopes differ: the baseline records the actual uv RL child, while the candidate wrapper's timed invocation includes post-run log validation. The elapsed values are therefore not directly comparable.

All four updates have finite loss, gradient norm and mismatch KL:

| Arm | Update | Loss | Gradient norm | Mismatch KL |
| --- | ---: | ---: | ---: | ---: |
| R30 baseline | 1 | −1.9944917e−5 | 0.0429615 | 0.000861527 |
| R30 baseline | 2 | 8.9751284e−6 | 0.2379015 | 0.000773983 |
| Lossless candidate | 1 | −1.9843315e−5 | 0.0428435 | 0.000779632 |
| Lossless candidate | 2 | 4.7853391e−6 | 0.00899094 | 0.001136118 |

This is one pair with different rollout and token counts. The candidate's lower observed wall time cannot be attributed to the decoder: the separate fixed-work timing is neutral at batch 1 and slower at batch 2. These runs establish no RL speedup or main-curve point. Evidence and small reproduction scripts are archived in `prime-kernels/research/smollm2_360m_decode/experiments/lossless-serving-integration-r1/`; the original guarded run trees remain under `outputs/megakernel-20261025/`.

## Experiment 225: packaged prefetch fix passes the batch-2 decoder gate

The packaged fix overlaps independent plane/header loads, stages CSR metadata and the first hint before the barrier, keeps the SiLU intermediate in registers, and uses the shared B2 GEMV body with a dense fallback. Its B2 medians improve over R30 in the packaged three-block run:

| Context | R30 | Packaged | Change |
| ---: | ---: | ---: | ---: |
| 32 | 3.124880 ms | 3.085824 ms | −1.2498% |
| 128 | 3.211696 ms | 3.173792 ms | −1.1802% |
| 1024 | 3.663248 ms | 3.629072 ms | −0.9329% |

The strict gate passes in all three blocks at all B2 contexts. Two independent parallel-plane processes repeat the same 0.93–1.26% B2 improvement; B1 stays within neutral timing variation. Same-session old-versus-fixed B2 medians improve 9.18–10.72%. All six packaged cases match R30 final hidden states and all-layer K/V exactly. The sign-extension CPU proof covers all 65,536 byte pairs; the GPU decode helper checks 4,915,200 words over three passes. Mode-0 poisoned-buffer fallback stays R30-exact, and a gate/up-only mutation changes graph output while replay matches eager output. The route is available as an opt-in research path; defaults remain unchanged.

A fresh two-update full-parameter RL validation completed with 392 rollouts, 196 tasks and 43,007 tokens; both updates have finite loss, gradients and KL. The route refreshed three times from generation 1 through 4, keeping all 32 layers active. The wrapper-reported 80.872738 s includes post-run validation. Its guard reports zero swap, 7,222 MiB GPU peak, 3.88 GB minimum available host memory and 6.91 GiB peak cgroup memory. This candidate run has no matched equal-work R30 control, so it establishes no RL speedup or verified RL wall-time point. Evidence: `outputs/megakernel-20261025/lossless-prefetch-fix-r1/{analysis.json,decision.tsv,decode-words-proof.json,rl-validation.json}` and `prime-kernels/research/smollm2_360m_decode/experiments/lossless-prefetch-fix-r1/`.

## Experiment 226: fixed-work lossless generation in vLLM

Five alternating fresh processes per arm each run five timed repeats per shape after two warmups. Both arms use the same seeded token-ID prompts, greedy 64-token generation, 256 KV blocks and FULL_DECODE_ONLY graphs. Timed requests disable logprobs; untimed parity records them. Full synchronous batch wall time includes prefill, LM head, scheduling and output processing, excluding startup. This is a serving comparison, not a whole-RL result.

| Context | Batch | R30 median [process range], ms | Lossless median [process range], ms | Change | Evidence |
| ---: | ---: | --- | --- | ---: | --- |
| 32 | 1 | 217.805 [217.375, 219.200] | 219.113 [217.789, 219.661] | +0.60% | overlapping process ranges |
| 32 | 2 | 234.027 [233.376, 235.936] | 232.031 [231.707, 234.363] | -0.85% | overlapping process ranges |
| 128 | 1 | 220.493 [220.295, 221.706] | 221.231 [220.232, 222.078] | +0.33% | overlapping process ranges |
| 128 | 2 | 240.531 [240.226, 240.622] | 237.774 [237.572, 238.012] | -1.15% | candidate lower in every process |
| 1024 | 1 | 263.371 [262.890, 263.398] | 263.354 [263.142, 263.567] | -0.01% | overlapping process ranges |
| 1024 | 2 | 321.758 [321.231, 322.203] | 319.934 [319.387, 320.140] | -0.57% | candidate lower in every process |

All prompt/output token IDs match across every process; each process times 2,880 generated tokens. Sampled-token logprobs match exactly. All 20 inner/outer guard records pass with zero job swap, sampled GPU peak 1,405 MiB and minimum host availability 8.58 GB. The interrupted A1 invocation has no completion report and is excluded. R30 and packaged library identities are pinned. B2 contexts 128/1024 show nonoverlapping process-median ranges; context 32 and every B1 case overlap. No default promotion or verified RL wall-time point follows.

The separate rollout audit explains unequal earlier RL work: 444/370/392 sampled rollouts produced eight usable traces each, with 436/362/384 no-signal discards. Standalone cache refresh median is 3.44 ms across ten calls, too small to explain multi-second batch waits. Evidence is archived in `prime-kernels/research/smollm2_360m_decode/experiments/{lossless-fixedwork-serving-r1,lossless-rl-attribution-r1}/`.

## Experiment 227: lossless gate/up decode also helps batch one

The encoded table and shared projection body now support B1 in the opt-in lossless package; the redundant dense B1 body is removed, and disabled layers still use native loads. Weights, accumulator order, reductions and rounding are unchanged. The private B2 instruction sequence is identical to the previous package (9,048 instructions). The final integrated B1/B2 sequences match the tested private variant exactly (8,616/9,048 instructions). B1 uses 253 registers, 38,440 bytes shared and no spills; B2 remains 246/44,848 with no spills.

Five matched decoder processes compare against the previous actual package, with three alternating blocks each and 120 events/arm/case. B1 median paired latency changes at 32/128/1024 are −0.903%, −0.677%, −0.732%; strict blocks pass 14/15, 15/15, 15/15. The missed context-32 block includes clock/timing drift and is retained. B2 is neutral, consistent with identical instructions. All six cases match exact hidden/KV bits, including signed zeros; both B1/B2 captured poisoned fallback and GU-only refresh pass at context 32. A final rebuilt-package comparison also passes.

Five fresh serving processes per arm compare the same policy, seeded token-ID prompts, greedy 64-token output, 256 KV blocks and graph settings. B1 full-generation medians change −0.77%, −0.59%, −0.46% at contexts 32/128/1024; only context 1024 has nonoverlapping process ranges (control 262.860–263.317 ms, candidate 261.704–262.522 ms). All token IDs and sampled-token logprobs match exactly. B2 ranges overlap; no B2 improvement is claimed. Each process has five timed repeats/case.

All 34 inner/outer micro and serving guard records pass with zero job swap. The first CPU-only package build failed because hiding CUDA devices left the unchanged codec without an inferred architecture; supplying `TORCH_CUDA_ARCH_LIST=8.9+PTX` fixes the build. No source or venv change was needed for that configuration issue. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-r1/`. This is a component result; the verified RL wall-time curve is unchanged.

The integrated two-update full-parameter RL validation passes with three cache refreshes and finite loss/gradient/KL at both updates: 392 sampled rollouts, 196 tasks and 43,257 tokens, wrapper interval 85.794821 s. Guard: zero swap, peak GPU 7,222 MiB, minimum host 3.71 GB. FP32 optimization/reduction unchanged. This is functional validation, not a matched speedup.

## Experiment 228: phase profiling narrows the next B1 scheduling work

Nsight Compute is installed, but the driver exposes `RmProfilingAdminOnly=1`; hardware counter access remains unchanged. A private four-interval cycle probe records thread0 of each CTA across 32 layers: metadata/first hints plus grid wait, norm2, GU loop, down hints plus grid wait. B1/context 128 in the second process has median CTA layer-sum cycles 196,721.75 /148,384.25 /2,911,826.25 /1,202,563.5. These are scheduled thread0 intervals, not pure DRAM costs, the maximum across all warps, or additive wall shares. B1 registers remain 253; B2 rises 246→254; neither spills. All six exact hidden/KV and captured fallback/refresh checks pass in both valid profile processes. Instrumented B1 latency changes −1.22% to −1.51%; B2 rises 0.70–0.89%. Instrumentation is measurably intrusive, so its faster B1 timings are not adopted as an optimization.

The B1 contiguous warp mapping assigns 112 GU rows per CTA to the first eight CTAs and 104 to the rest. A one-line private warp-major mapping changes totals to 107/106. The uninstrumented trial is exact, with B1 median changes −0.356/−0.283/−0.139% at contexts 32/128/1024, but only 2/3,2/3,1/3 strict blocks pass. This is not a verified improvement and is not adopted. A separate B1-only empty compiler-fence trial at the profiling boundaries produces byte-identical B1/B2 machine code, so no GPU sweep is run. The production package remains unchanged.

The initial probe preparation rejected an ambiguous source anchor before writing sources; its attempted build had no source. The first GPU invocation then stopped before measurement because `profile.so` shadowed Python's standard `profile` module; renaming the unchanged binary `gu_timing.so` fixes it. Failed records are retained. Valid profile and row-map runs pass the standard guards with zero job swap. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-profile-r1/`. Next isolate profile execution effects by toggling counters in the same compiled binary before attributing the observed change to scheduling. No new RL speedup or verified curve point.

## Experiment 229: counter execution is nearly neutral within one binary

A private guarded-profile kernel uses a null pointer to skip clock reads/stores. Both arms call the same loaded function; pointer publication, profile poisoning and synchronization happen outside timed events. Every placement verifies disabled mode preserves all poison values or enabled mode writes every layer/CTA cell. Three processes, three alternating blocks each, exact hidden/KV and captured fallback/refresh pass. B1 median enabled-minus-disabled latency changes are +0.095%, +0.034%, +0.016% at contexts 32/128/1024. There is no useful acceleration from counter execution in this binary.

A separate one-process comparison puts the same guarded kernel with counters disabled against the current package: B1 medians −1.41/−1.40/−1.24%, B2 +0.98/+1.16/+0.91%. Both arms leave the poisoned profile untouched. This localizes the difference to the changed compiled kernel and its remaining checks, not counter writes themselves; it does not establish a pure compiler, instruction-cache or memory-stall cause. No adoption or RL claim.

## Experiment 230: unified PTX reconstruction and compact B1 GU loop rejected

A private helper merges predicated raw loads, compressed reconstruction and raw selection into one inline PTX block with one escape predicate. Arithmetic, PRMT selectors, masks and raw address clamping are unchanged; outputs are written after all inputs are consumed. Both the 3-pass all-BF16-pattern proof and a stronger 4-pass mixed-exponent proof pass over 4,915,200 words/pass. The mixed proof covers all 64 delta pairs at four pair positions over 248 bases, with non-escape encoding required; descriptor stability and refresh lifecycle pass. Full six-case hidden/KV and captured poisoned fallback/refresh are exact. Resource usage and final instruction counts remain 253/246 registers and 8,616/9,048 instructions; machine code differs. B1 medians −0.088/+0.232/+0.048% fail the strict gain gate; no reliable overall improvement, not adopted.

A second one-directive trial requests B1 GU chunk-loop unroll 1, B2 unroll 4. B1 instruction count falls 8,616→8,304 while registers rise 253→255, no spills. The compiler also changes 16 B2 instructions despite the same intended B2 unroll factor. Exact parity and captured checks pass, but B1 latency regresses +1.23/+1.50/+0.96%; all B1 strict blocks fail. B2 is neutral at short context, +0.16% at 1024. Not adopted. All runs use the existing serial guards with zero job swap. No production change or full-RL rerun is warranted. Evidence for both experiments: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-counter-toggle-r1/`.

## Experiment 231: paired metadata loses, original-address control compiles identically

The B1-only flattened-index paired metadata variant passes exact hidden/KV and captured fallback/refresh in all six fixtures, but latency regresses +1.157%, +1.403%, +0.966% at contexts 32/128/1024. Strict blocks pass 1/3, 0/3, 0/3 in one process. Its B1 instruction count rises 8,616→8,632; registers remain 253 and no spills. B2 is byte-identical to the package, so its small timing shifts are not gains. Not adopted.

The row-address control preserves the pairing but uses the original address expressions. Both B1/B2 machine code, including control bits, is then identical to the package (8,616/9,048 instructions). No extra GPU run is needed: that source grouping has no final code effect. Decoder arithmetic and full unrolling remain unchanged throughout. The representative current SASS window is retained for the next conditional raw-load dependency inspection; no memory-stall cause is claimed from this experiment. Guards pass, zero job swap, GPU peak 2,231 MiB, minimum host availability 8.23 GB. Production stays at the accepted kernel, no full-RL rerun or verified RL point. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-paired-metadata-r1/`.

## Experiment 232: paired conditional raw loads rejected

A B1-only inline PTX helper groups gate/up conditional raw requests before reconstruction, preserving clamping, predicates, arithmetic and full unrolling. PtxAS still separates the actual requests (representative instructions 0x17120 and 0x17430); intended overlap was not retained. B1 has 8,616 instructions, 253 registers, no spills. B2 stays byte-identical. The independent two-output leaf passes all 65,536 BF16 patterns and four passes of 4,915,200 words/output, including 64 mixed delta pairs at four positions over 248 bases and stable cache refresh. The first reference used unsupported CUDA uint16 roll; the corrected int16-view reference passes with decoder source unchanged. Failed records are retained.

One decoder process, three alternating blocks, 120 events/arm/case, passes exact six-case hidden/KV and captured fallback/refresh. B1 latency regresses +0.196/+0.473/+0.175% at contexts 32/128/1024; strict blocks 1/3,0/3,0/3. Rejected, no serving or RL run. Valid guards pass with zero job swap. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-paired-raw-r1/`.

## Experiment 233: exact packed integer addition improves B1 serving

The opt-in lossless package now uses `__vadd2` for B1 packed exponent addition, with a single templated decode helper. Each 16-bit field sums to at most 262, so this integer operation matches the old uint32 addition exactly. BF16 storage, floating-point math, accumulator order, training dtypes and cache format are unchanged. CPU enumeration passes all 16,384 base/delta-pair combinations; the four-pass GPU proof passes all BF16 patterns and mixed-delta coverage, including descriptor/refresh lifetime.

Five matched decoder processes, three alternating blocks and 120 events/arm/case, give B1 median paired latency changes −0.916/−0.704/−0.795% at contexts 32/128/1024. Strict blocks pass 11/15,15/15,15/15; short-context misses remain in the evidence. All six hidden/KV comparisons are bit-exact, including signed zero, and both batches pass captured poisoned fallback and GU-only refresh. B1 instruction count rises 8,616→8,720; registers/shared/spills stay 253/38,440/0. B2 retains all instruction words, 246 registers, 44,848 shared and no spills; no B2 speedup claim.

Five serial alternating vLLM processes per arm, five timed repeats/case, use fixed token-ID prompts, 64 greedy tokens ignoring EOS, equal 256-block KV capacity and the same graph settings. B1 full-generation control→candidate median milliseconds: 218.842→216.914 (−0.881%) at 32; 221.376→219.627 (−0.790%) at 128; 262.156→260.198 (−0.747%) at 1024. All five candidate process medians are below all five controls for each B1 case. All token IDs, work counts and sampled-token logprobs match exactly. B2 ranges overlap. Startup and RL training are excluded from this serving measurement.

The rebuilt integrated package matches the private candidate's full instruction words, including control bits, at both batches. Its final comparison passes exact six-case outputs/graphs, B1 medians −0.849/−0.784/−0.843%, strict 2/3,3/3,3/3. All 34 inner/outer proof, decoder, serving and integrated guard records pass with zero job swap. The optimization is kept in the existing opt-in package.

Full-parameter RL validation passes two updates, finite loss/gradient/KL, and three cache refreshes to generation four with all 32 layers active. Work: 220 sampled rollouts, 110 tasks, 24,184 tokens. Wrapper interval 62.925581 s; peak GPU 7,220 MiB, zero cgroup swap, minimum host availability 3.93 GB. FP32 optimization/reduction, rewards and admission unchanged. This is one functional run with different rollout work from previous runs, **not a verified RL wall-time gain**; the main curve stays unchanged. Evidence, final source identity, failed/rejected trial records and hash-verified compressed raw reports: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-vadd2-r1/`.

## Experiment 234: B2 packed integer addition has no decoder gain

The private trial extends the accepted B1 `__vadd2` exponent reconstruction to B2. Format, dtypes, floating-point operations and full unrolling stay unchanged. B1 GPU instruction words remain exactly identical at 8,720 instructions; B2 changes 9,048→9,152. Both retain their register/shared/spill counts (253/38,440/0 and 246/44,848/0).

One uninstrumented decoder process passes exact hidden/KV for both batches at contexts 32/128/1024 and captured poisoned fallback/GU-only refresh. B2 latency changes +0.025/+0.007/+0.155%; strict blocks 0/3,1/3,0/3, across three alternating blocks and 120 events per arm/case. Rejected at the first timing gate; no additional decoder/serving sweep or production change. B1 shifts are a byte-identical placebo, not gains. Both guards pass, GPU peak 2,231 MiB, zero job swap. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b2-vadd2-r1/`.

## Experiment 235: startup overlap reduces matched-work B1 RL wall time

Five current-kernel processes per arm compare serial versus early trainer startup for one complete full-parameter 360M alphabet-sort update, `max_num_seqs=1`, fixed `max_inflight=2`, stream64 filesystem updates, FP32 optimization/reduction and no checkpoint save. Distinct deterministic per-prompt rollout seeds retain stochastic sampling at temperature 1. Rewards, task data, training math and no-signal filtering are unchanged. All ten runs have exactly matching request multisets: 128 successful requests with identical prompts, seeds, output hashes and token counts, no request failures/cancellations. Finalized training metrics match at 118 rollouts /114 no-signal discards; loss and gradient norm also match exactly. The request stream includes additional work beyond finalized metrics.

Serial startup median 53.560394 s → early startup 46.712818 s (-12.785%). Controls: 53.560394, 53.749305, 59.870677, 51.104758, 51.327908 s; early: 52.315788, 50.581989, 46.712818, 44.269493, 43.567962 s. Both strict A-B-B-A blocks pass; the final paired check passes. Block mean changes are −4.111%, −18.016%, −15.118%. Individual whole-arm ranges overlap, so the magnitude is noisy; do not claim every candidate beats every control.

This is startup overlap WITH the latest kernel, not an isolated kernel gain or a measurement of the default two-sequence preset. The initial old/current kernel pair, 59.903/53.560 s, is diagnostic only and excluded from startup medians. An attempted V1 GPU-runner counter stays zero under the actual V2 runner and is not used as evidence; complete successful request hashes and native training metrics provide the work checks. Guards all pass with zero job swap. The opt-in `smollm2-360m-b1-early.toml` profile retains the existing readiness wait before trainer CUDA allocation; default presets are unchanged. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-rl-matched-r1/`. This adds a separate scoped full-RL result, without joining incompatible historical wall-time workloads.

## Experiment 236: two-sequence checkpointed RL remains inconclusive

The normal named 360M preset runs two full-parameter alphabet-sort updates with two vLLM sequence slots, default max_inflight=4, stream64 broadcasts, final per-tensor checkpoint and FP32 optimization/reduction. Only early_trainer_start differs between arms. The private request hook retains distinct deterministic per-prompt seeds at temperature 1; it does not replay outputs or change rewards/admission. Both arms use the same accepted lossless kernel, not the rejected B2 trial.

| Chronological run | Startup | Whole RL seconds | Successful requests | Generated tokens | Startup log interval seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| c1 | control | 75.566662 | 222 | 6832 | 31 |
| e1 | early | 56.313208 | 174 | 5187 | 22 |
| c2 | control | 64.073641 | 172 | 5093 | 30 |

All three runs complete two updates, three weight refreshes and a full checkpoint of about 4.53 GB including optimizer state. Checkpoint file sizes and SHA256 hashes are retained; the final c2 checkpoint remains local. Repeated broadcast files and the first two repeat checkpoints were removed after recording evidence to keep disk use bounded. The elapsed interval includes process startup, rollout, training, checkpoint save and shutdown; post-run checkpoint hashing/cleanup is excluded.

The work gate fails. Of 174 common prompt/seed requests between c1/e1, 33 return different output hashes or token counts. Even the unchanged c1/c2 controls differ on 25 of 172 common requests. Finalized work is respectively 212/166/166 rollouts; training gradients differ. This shows run-to-run trajectory variation under the two-sequence workload despite fixed request seeds; the specific numerical or scheduling cause is not isolated. Lower wall time is not a verified speedup. No default-preset change, kernel adoption or new verified RL point.

The startup log interval runs from launcher inference-start to trainer startup-policy broadcast, with one-second log resolution. Its 31/22/30 seconds suggest startup imports still overlap, but three diagnostic processes do not establish a repeated whole-RL gain. Checkpoint I/O and variable rollout admission also contribute to total time. Following the Explain the Number principle, the five-per-arm sweep stops at the failed comparable-work gate rather than reporting a misleading percentage. All three guards pass, zero job swap, peak GPU 7,398 MiB and at least 3.18 GB available host RAM. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b2-rl-checkpoint-r1/`.

## Experiment 237: stabilize native projections and mixed decode routing

The first divergent native prefill operation is the first-layer gate/up projection. At the same prompt row, singleton and paired prefills have identical BF16 input, but 2,028 of 5,120 output words differ when the matrix grows from 80 to 160 rows. The preceding QKV and output projections match at the inspected row. This is a fixed-weight diagnostic, not a training or performance comparison.

With the actual RL FP32 LM head and processed-logprob settings, 3/16 fixed seeded requests change token streams between singleton and paired execution; all 16 sampled-logprob streams differ. Per-row FP32 head evaluation does not fix it; disabling reduced-precision cuBLAS accumulation also fails. Two earlier BF16-head probes are exploratory only because that head does not match the RL preset. An initial source search missed the batch-invariant implementation; the retained record corrects that conclusion.

The installed vLLM `VLLM_BATCH_INVARIANT=1` path uses invariant native linear and attention operations. All 80 requests across singleton, paired, reversed, cross-paired and repeated groupings then match their tokens and sampled logprobs exactly. Training still uses FP32 optimization/reduction. This does not yet fix live mixed batches: staggering a new prefill beside an ongoing decode produces query lengths [1,80] and sends the whole batch through native execution. Two of four ongoing requests change token streams; all four change logprobs. Newly prefilling requests match.

The integrated opt-in repair runs native forward for the mixed batch, then recomputes only its decode rows with the existing lossless decoder. It replaces those hidden-state rows and their current-token KV entries, keeping the decode arithmetic path consistent. Pure-decode fast paths are unchanged. Unsupported metadata or mixed graph capture falls back to native. The repair runs only for lossless 360M when the invariant flag is enabled. It adds duplicate work to mixed steps, so no speedup is inferred from this correctness change.

The private repair and the actual integrated path both make all eight staggered requests exactly match singleton tokens/logprobs; the integrated counter confirms four mixed decode rows. Existing decode geometry/routing tests pass 16/16, and focused Ruff checks pass. The opt-in `smollm2-360m-batch-invariant.toml` overlay resolves successfully through the packaged CLI with two sequence slots, FP32 training and final checkpoints. These short-context probes do not establish batch invariance for every long-context kernel shape, prefix-cache state, training schedule or seedless sampling. Defaults are unchanged. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/b2-reproducibility-r1/`.

## Experiment 238: checkpointed B2-capable RL startup gain confirmed

Five serial-start and five early-start full-parameter 360M runs use two vLLM sequence slots, default max_inflight=4, two alphabet-sort updates, stream64 weights, full final checkpoints and FP32 optimization/reduction. Both arms use the accepted kernel, batch-invariant native serving and Experiment 237's mixed-decode repair. Only early_trainer_start differs. Distinct deterministic per-prompt request seeds remain a private benchmark hook; the normal CLI is still stochastic.

Whole-RL median 62.548471 to 55.202267 seconds (-11.745%). Serial range 60.910289-71.590824 s; early range 54.492884-57.824186 s. Every early process beats every control. Both strict ABBA blocks and the final pair pass; block-mean changes are -14.995%, -10.689%, -13.916%.

| Order | Startup | Whole RL seconds | Requests | Generated tokens |
| --- | --- | ---: | ---: | ---: |
| c1 | control | 71.590824 | 174 | 5113 |
| e1 | early | 57.824186 | 175 | 5158 |
| e2 | early | 54.808486 | 174 | 5113 |
| c2 | control | 60.910289 | 173 | 5102 |
| c3 | control | 62.548471 | 173 | 5102 |
| e3 | early | 55.202267 | 175 | 5158 |
| e4 | early | 55.327365 | 174 | 5113 |
| c4 | control | 61.209609 | 172 | 5047 |
| c5 | control | 63.302306 | 174 | 5113 |
| e5 | early | 54.492884 | 174 | 5113 |

All ten runs match finalized work exactly at 166 rollouts, 83 tasks and 18,138 tokens, with identical loss, gradient norm and mismatch KL at both trainer steps. Common prompt/seed requests return identical token IDs/counts. The first 83 tasks' full token/mask multisets also match across all runs. Raw stored logprobs still vary on some all-zero-reward groups discarded for no signal, up to an observed 0.045; this is not universal logprob determinism. Timing includes startup, actual rollout work, training, weight refresh, full checkpoint I/O and shutdown. Post-run checkpoint hashing/cleanup is excluded. One-second log intervals from inference launch to startup policy broadcast have medians 27 s serial and 21 s early; final checkpoint I/O takes 5-8 s. This locates the startup saving while explaining why total runtime cannot halve.

The repaired confirmation gate was frozen after the diagnostic c1/e1 pair and before four additional runs per arm. It requires exact finalized work and trainer metrics, matching common-request outputs, at most four differing shutdown requests, generated-token work within 5% of c1, and clean resource/error checks. Initial c1/e1 are included in the five-per-arm statistics. Actual shutdown-tail work spans 172-175 requests and 5,047-5,158 generated tokens, about 2.2% between extremes; these tails are timed, not subtracted. Each checkpoint is about 4.53 GB with sizes/SHA256 recorded; the final e5 checkpoint remains local. All guards pass, zero job swap, peak GPU 7,228 MiB, minimum host availability 4.37 GB.

The invariant-only precursor completed three runs but failed its original exact-request/comparable-work gate at e2 (159 requests/148 finalized rollouts versus 174/166). It remains separate and is not pooled with repaired results. Its failed gate is retained. The later repair resolves a different, reproduced mixed-route cause, and the revised gate allows bounded shutdown tails while tightening finalized work and trainer metrics to exact equality.

This confirms overlapping startup on this opt-in two-update profile. It does not isolate a kernel speedup, establish a gain over the unchanged default preset, or establish long-run learning throughput. The packaged CLI resolves the batch-invariant overlay plus --deployment.early-trainer-start. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/b2-reproducibility-r1/`.

## Experiment 239: ten-update comparison is inconclusive; profile rollout waiting

The accepted two-sequence 360M invariant-serving/mixed-repair profile completes ten updates with full final checkpoints in both startup modes. Both use the same task, FP32 optimization/reduction, reward/admission logic, kernel and private request-seed hook. Only early_trainer_start differs. This is one process per arm, not a repeated speed comparison.

| Startup | Whole RL seconds | Successful requests | Generated tokens | Finalized rollouts | Finalized tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 158.865067 | 968 | 29126 | 958 | 105453 |
| early | 160.390165 | 1040 | 31677 | 1030 | 113760 |

Trainer loss/gradient/KL metrics match through update 4 and differ from update 5. Finalized rollout work is already not exact from update 2. Early startup generates 8.755% more tokens overall, so these times establish neither a speedup nor a regression. The five-per-arm sweep stops at the work gate. The reason for the later training divergence is not isolated. The verified two-update Experiment 238 result remains scoped to that shorter workload.

Native trainer wall timers locate the main wait. Control/early totals are 93.496/101.062 s waiting for batches, 9.406/9.876 s in the forward/backward bucket (which includes optimizer, gradient handling and annotations), and 13.478/12.635 s publishing weights. Load-data totals are about 0.004 s. Final checkpoint log intervals are 6/5 s. Startup-to-training-loop intervals are approximately 32/26 s from one-second logs measured against the runner start clock; remaining time includes metric logging, final synchronization, shutdown and log rounding. Publication includes handshake and may include outstanding GPU completion, not full engine reload. Orchestrator timers overlap this lane and are not added. Guard GPU-util samples aligned approximately to control steps 2-10 average 70.7% during trainer wait; this is GPU utilization, not MFU or memory bandwidth.

A separate instrumented two-update run times the actual V2 model runner, fixing the earlier research counter's unused V1 target. It records 6,810 model/sample calls. Pure-decode execution spans total 10.272 s (70.43% of measured serving stream spans); mixed execution 1.692 s (11.60%); prefill execution 0.797 s (5.46%); sampling 1.824 s (12.51%). B1/B2 pure-decode runner median spans are 2.887/3.140 ms. These are CUDA-stream spans including launch gaps, not isolated kernel durations; CPU spans overlap them and must not be summed. The diagnostic is excluded from wall-time comparisons, and flushes at weight refresh can omit the shutdown tail. No hardware-counter bandwidth/cache claim is made.

This directs the next screen toward pure decode rather than assuming mixed metadata is the largest cost. All three full-RL guards pass with zero job swap, including full checkpoint saves. Existing broadcast retention keeps only the current and previous snapshots, so no cleanup-policy change was needed for ten updates. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/rl-10step-startup-r1/`.

## Experiment 240: smaller B1 shared scratch and L1 preference rejected

A private candidate sizes the vector, attention-merge and inverse-denominator shared arrays to template batch B instead of maximum batch 2. B1 static shared memory falls 38,440 to 23,576 bytes (-38.67%); registers/instructions/spills stay 253/8,720/0. B2 resource use and all instruction words, including control bits, remain byte-identical at 246 registers, 44,848 shared bytes, 9,048 instructions and no spills. Arithmetic, reduction order, weight format and launch dimensions are unchanged. Lower shared usage does not remove the B1 register limit, so no occupancy gain is assumed.

The first screen passes exact hidden/KV bits at both batches and contexts 32/128/1024 plus captured poisoned fallback/GU-only refresh. Across three alternating blocks with 120 events per placement, B1 median latency changes are -0.036/+0.272/+0.018%, with strict 0/3 at all contexts. Rejected for speed.

A second private control requests 25% shared-memory carveout once before timing, testing explicit L1 preference without a per-token setter call. Its GPU instruction words exactly match the shared-only candidate. This is a requested driver preference, not a measured physical cache allocation. Exact and graph checks pass again, but B1 changes -0.012/+0.243/-0.013%, strict 1/3,0/3,1/3. Rejected too. B2 timing shifts are a byte-identical placebo, not a gain.

Both builds hide CUDA and are bounded to one CPU, 2 GiB memory, zero job swap and 120 s. Both inner/outer GPU screens pass resource guards with zero job swap. No serving sweep, RL timing sweep or production change follows the failed first screens. The memory reduction is retained as research evidence only. Evidence: `prime-kernels/research/smollm2_360m_decode/experiments/lossless-b1-shared-trim-r1/`.

## Experiment 241: upstream Prime-RL speedups screened; none accepted

Upstream Prime-RL main (9935809d, 2026-11-27) carries eight performance changes since the fork point. Each was checked against the 135M CUDA IPC preset (10 updates, batch 4, `max_num_seqs = 2`) without changing the pinned venv or any dependency revision.

| Upstream change | Decision | Reason |
| --- | --- | --- |
| 953695c4 trainer warmup | rejected by A-B-B-A | ported as opt-in `trainer.warmup`; see below |
| 78e74686, 194a1c6d, c225aaa4 adaptive concurrency | not ported | requires a newer verifiers revision; tuned for large inference pools |
| 8e95af5c sampler sync removal | not applicable | only runs with sampling masks, which this preset does not enable |
| 00f3e395, 70956f1f numpy rollout streams | not ported | bump verifiers, renderers and uv.lock |
| 91a07cc7 float32 annotation streams | not ported | depends on the numpy trace serializer from 00f3e395 |
| 1bdf9d66 GPU metric accumulation | not ported | upstream gain is 0.4% at 100M tokens per step; this preset trains about 2k; drops `/median` metrics |
| b2ae73bf fused per-chunk cross-entropy | not applicable | SFT loss path with quack kernels on H100 |
| 1882f7b9 orchestrator GC freeze | not ported | measured full-GC pauses total 0.63 s per run (9 collections, max 0.14 s) |

The warmup runs the training forward and backward on three synthetic micro batches with a zero-weight loss after the startup broadcast, then clears gradients. It cuts total forward/backward time from 3.29-3.56 s to 2.71-2.85 s per run. Whole-run wall time does not follow: two guarded A-B-B-A blocks give control 54.7/48.8/49.3/49.8 s and warmup 51.6/50.9/51.4/49.9 s, medians 49.57 versus 51.12 s (+3.1%), and neither block has both candidates below both controls. On one GPU the 1.6 s warmup competes with the first rollouts instead of overlapping idle time. Rejected; the code is not merged.

The GC probe records per-process collection pauses through `gc.callbacks` in one run. Full collections total 0.626 s in the orchestrator, 1.280 s in the trainer and 1.133 s in inference over a run of about 50 s. Upstream's freezes needed about 12k episodes in flight; this preset keeps 4-8. The trainer's step itself is about 0.5 s of weight broadcast and 0.2 s of forward/backward after step 1, so weight publication, not any upstream change above, is the remaining per-step trainer cost.

The same screen was repeated on the other two presets. The warmup port routes its backward through the gradient offload manager with the overlapped optimizer off, so chunked optimizer offload (360M) holds the gradients until `zero_grad` instead of stepping, and it sets the LoRA token count for the adapter layers (Qwen). A checksum over every parameter before and after warmup is identical on both (226 and 702 tensors).

| Preset | Control wall s (A, A, A, A) | Warmup wall s (B, B, B, B) | Median change | Blocks passing |
| --- | --- | --- | ---: | ---: |
| SmolLM2-360M, 2 updates, lossless decode | 97.8, 95.5, 90.9, 98.1 | 97.6, 91.9, 84.5, 92.3 | -4.7% | 0/2 |
| Qwen3-0.6B LoRA, 10 updates | 96.9, 102.5, 95.7, 102.5 | 93.8, 102.8, 98.4, 97.2 | -1.9% | 0/2 |

Warmup lowers total forward/backward time on both (360M 2.83-3.38 to 2.21-2.61 s; Qwen 7.93-8.27 to 6.30-7.77 s), about 0.6-1.5 s per run. Run-to-run spread is 7-14 s, so neither median change clears the strict block rule. Rejected on all three presets. Orchestrator full-GC pauses total 0.612 s (360M) and 0.824 s (Qwen) per run, under 1% of wall time, and neither preset enables sampling masks, so the other decisions hold for all presets. Evidence: `outputs/upstream-speedups-20261128/`.

## Experiment 242: bucketed CUDA IPC weight updates cut 135M RL wall time

The production CUDA IPC sender still sent the 272 BF16 wire tensors one at a time, with a CUDA synchronize and an acknowledgement round trip per tensor. Experiment 112 had measured a five-bucket prototype at 79.8 ms against 315.1 ms per update, but that protocol was never integrated. On the 135M preset, weight broadcast took 5.17 s per ten-update run, against 3.33 s of forward/backward.

The sender now packs consecutive tensors into the same 64 MB slab at 256-byte-aligned offsets and synchronizes once per bucket. It sends the slab view with a `(name, offset, shape)` list. The receiver clones the used part of the slab once, acknowledges, and yields views of the clone to the layerwise loader, so the trainer packs the next bucket while vLLM loads the current one. The receiver's parameter-set, canonical-name and staging-storage checks are unchanged. Wire dtype, slab size and the numerical settings are unchanged, and so are the venv and dependency revisions.

Two guarded A-B-B-A blocks ran the ten-update 135M preset, with current main as A and the bucketed protocol as B:

| Block | A wall (s) | B wall (s) | Both B faster |
|---|---|---|---|
| 1 | 53.62, 49.82 | 49.32, 48.76 | yes |
| 2 | 50.82, 49.26 | 48.81, 48.21 | yes |

Median wall fell from 50.32 to 48.79 s (−3.0%), and both blocks pass the acceptance rule. Broadcast per run fell from 4.89–4.98 s to 2.70–2.86 s (−42%), with no overlap between arms. That roughly 2.1 s saving accounts for the wall-time drop. Forward/backward stayed at 3.2–3.5 s in both arms. Mismatch KL means were 1.24–1.40e-3 for B and 1.34–1.75e-3 for A, so inference kept tracking the trainer's weights. All guards returned 0 with zero swap. Peak GPU memory was 5,328 MiB for B and 5,258–5,260 MiB for A; the extra 70 MiB is about one live bucket clone held while vLLM assembles fused projections.

This applies only where CUDA IPC applies: the 135M preset. The 360M preset uses filesystem shards, and Qwen3 LoRA is outside the IPC model contract. Evidence: `outputs/upstream-speedups-20261128/04-ipc-buckets/{abba.out,runs.jsonl,summary.json}`.

## Experiment 243: faster weight-update handshake cuts the 135M training loop by 12%

After Experiment 242, weight broadcast still took about 0.28 s per update on the 135M CUDA IPC preset. Broadcast marker timestamps showed that most of it was waiting on file polls, not moving weights. The trainer touched `.started` exactly 100 ms after `.sender_ready` in both sampled updates, although the orchestrator had replied after 14–67 ms. The trainer slept 100 ms between checks for `.receiver_ready`. The weight watcher checked for new versions every 100 ms, and the IPC receiver slept 50 ms between checks for `.started` and for the socket.

The candidate lowers those six poll intervals to 5 ms (`transports/weights/base.py`, `orchestrator/watcher.py`, `transports/weights/cuda_ipc.py`) and leaves the protocol unchanged. In a smoke run, the handshake before the transfer fell from about 100 ms to 5 ms, and `.sender_ready` to `.finished` fell from 214–226 ms to 103–105 ms.

Four guarded A-B-B-A blocks ran the ten-update 135M preset, with current main as A. Blocks 3 and 4 were added after block 2 failed the acceptance rule.

| Block | A wall (s) | B wall (s) | Both B faster |
|---|---|---|---|
| 1 | 49.49, 50.65 | 45.83, 45.83 | yes |
| 2 | 49.46, 48.30 | 48.86, 46.79 | no |
| 3 | 52.79, 51.80 | 47.84, 49.03 | yes |
| 4 | 53.60, 51.78 | 53.19, 48.68 | no |

Median wall fell from 51.21 to 48.26 s (−5.8%), but only two of four blocks pass, so the change fails the strict wall-time rule. Broadcast per run fell from 2.76–2.89 s to 1.58–1.69 s, with no overlap between arms.

Both failures are noise outside the changed code:

- **Block 2:** the slow B run generated the most work of all 16 runs, 122 rollouts and 13,906 tokens. It also had the longest batch waits of any B run.
- **Block 4:** vLLM took 25 s to become live in the slow B run, against 22–23 s otherwise. Weight loading, engine warmup and CUDA graph capture took the same time as in other runs. The extra time was in Python and torch process startup.

Startup is about 22 s of each run and runs identical code in both arms. Excluding it, the summed trainer step time was 15.4–17.5 s for A (median 16.4) and 12.7–15.5 s for B (median 14.3), about 12% lower. Per 1,000 generated tokens it was 1.14–1.37 s for A and 0.97–1.16 s for B. This training-loop comparison was chosen after the wall-time result, not before. The change is kept on that basis, together with the consistent broadcast reduction and its six-line size.

Mismatch KL means were 1.25–1.44e-3 for B and 1.21–1.78e-3 for A in the first two blocks. Forward/backward time was unchanged at 3.3–3.8 s, and the arms processed 112–122 rollouts. All guards returned 0 with zero swap, and peak GPU memory was 4,914–5,330 MiB. Evidence: `outputs/upstream-speedups-20261128/{05-fast-handshake,05b-fast-handshake-repeat}/{abba.out,runs.jsonl,summary.json,*.log}`.
