# Wordle experiment decisions

The goal is to get SmolLM2-135M to use Wordle feedback during play. The experiment separates legal formatting, clue consistency, and exact solves. Later runs use 80 training secrets, 20 development secrets, and a separate 20-word final benchmark. Development full-game scores use four seeds per word. Pass@1 counts wins across 80 attempts. Pass@4 counts words solved at least once.

The local starting weights used by the Wordle pilots match Hugging Face’s SmolLM2-135M-Instruct checkpoint. References to “base” below mean the starting weights before Wordle-specific tuning. The raw base model is recorded separately. [Checkpoint hashes and raw-model transcripts](base-model-smoke.md)

## Decisions and results

| Decision | Result |
|---|---|
| Use verified Flash 1017 wins for PrefixRL and supervised warmup. Split by secret before training. | Published 100 verified wins and 396 cuts. The first warmup improved playability from 31/240 to 100/240 and reached 1/80 wins on the early final benchmark. Later-cut SFT did not improve correctness from the late prefixes. |
| Restrict decoding to TextArena's 10,879 legal guesses to remove formatting failures from the diagnosis. | The grammar produced 480 legal moves in the matched dictionary ablation. Only 7/400 moves after feedback fit the clues, and no games were won. |
| Train on synthetic clue-rule contrasts, then test one-move GRPO and demonstration replay. | The clue-rule warmup scored 0/80 on paired green/yellow behavior. Mixed one-move GRPO produced clue-reward variation in 23/40 groups and zero exact solves. GRPO, SFT, and replay arms in the cut sweep all scored zero wins. |
| Reward greens and yellows, then candidate reduction and late clue fit. | The letter-reward sweep peaked at 1/480 development wins. Candidate reduction reached 1/80 at its final checkpoint. Late clue fit varied in 196/205 groups in the capped run, while the context-corrected run still ended at 0/80. |
| Expose a shortlist in a diagnostic when at most five candidates remain. | Board plus shortlist reached 10/80 wins and pass@4 of 7/20, compared with 0/80 and 0/20 from the board alone. The shortlist experiment changed what the model saw at inference. |
| Use a fixed linear reward with a gated anneal, then increase the green weight. | The gate never fired. The original linear reward scored 1/80 at step 100. The green-heavy variant scored 0/80 at step 100, with 0/56 correct first guesses after a singleton. |
| Credit a clue-consistent candidate guess at the action that used the clues. | The policy hit on 3/1,233 eligible guesses across the first 100 updates. There were zero groups containing both a hit and a miss from the same history, so the action bonus supplied zero update signal. Step 100 scored 1/80. |
| Resume the same run for 50 more updates. | The continuation recorded zero candidate hits in 634 eligible guesses. Step 150 scored 0/80 and missed all 67 first chances to play the sole remaining answer. |
| Branch repeatedly from the same late training boards with board-only prompts. | Step 150 and a fresh step-100 replication each scored 0/1,024 on the same 64 boards and seeds. Groups of 4, 8, and 16 guesses all yielded zero hit/miss contrast. The original step-100 weights had been removed before the replication. |
| Check whether top-k chokes off the right word. | Top-k 512 blocked the default tokenization of the correct reply on 17/32 singleton boards at step 100 and 16/32 at step 150. Alternative token paths were possible. Disabling top-k still yielded 0/512 correct guesses per model. |
| Train a verifier-supervised ranking loss on a correct guess versus one actual policy miss. | Starting at step 150, 96 updates on 192 pairs raised correct-over-rejected rankings from 37/66 to 58/66. Fixed-board hits went from 0/528 to 4/528 and full-game wins from 0/80 to 3/80. All generation gains came from one development word. The mean correct-token log-probability fell from −0.91 to −2.12. |
| Add correct-answer likelihood to ranking and compare initialization. | Both arms used 192 pairs and 96 updates. From the pretrained base, pair wins reached 58/66, with 1/528 fixed-board hits. From the step-100 replica, pair wins reached 60/66, with 0/528 hits. Both got 0/80 full-game wins. |
| Rank the entire 156-word answer pool and swap feedback with previous guesses fixed. | The median correct rank worsened from 75 to 130.5 after likelihood-plus-ranking from base, and from 77.5 to 133.5 from step 100. Their tuned models preferred the appropriate answer on both sides of only 1/65 and 2/65 swaps, respectively. |
| Train the model to name the first inconsistent clue row for a proposed word. | After 192 updates on 768 examples, correct verdicts on both feedback versions rose from 0/130 to 11/130. Overall valid/invalid accuracy fell from 130/260 to 122/260. The tuned model chose only consistent or row 1 and missed all 12 row-2 contradictions. The eval was skewed toward row 1 and measured judgments with a proposed word supplied. |

The isolated late-game and clue-checking tests establish development behavior under the tested budgets. Board-only solving has yet to show a repeatable gain across distinct words.

## Fixed answer-pool decoding

Use all 156 TextArena answers as a fixed decoding grammar. The policy chooses each guess from this list using the board feedback. The grammar is identical for every game and turn.

Train the original SmolLM2-135M-Instruct initialization for 100 GRPO updates from turn one, using the existing action-bonus reward. Remove the six WordleBench overlaps from the 80 training secrets. Evaluate on the existing 20 held-out TextArena secrets with four seeds each.

| Checkpoint | Legal guesses | Pass@1 | Pass@4 | Repeated guesses | Correct singleton guesses |
|---|---:|---:|---:|---:|---:|
| Starting model | 156 | 1/80 | 1/20 | 155 | 0/26 |
| Step 20 | 156 | 1/80 | 1/20 | 83 | 1/113 |
| Step 40 | 156 | 3/80 | 2/20 | 0 | 2/182 |
| Step 60 | 156 | 1/80 | 1/20 | 0 | 1/187 |
| Step 80 | 156 | 1/80 | 1/20 | 20 | 1/172 |
| Step 100 | 156 | 1/80 | 1/20 | 20 | 0/167 |
| Starting model | 10,879 | 0/80 | 0/20 | 160 | 0/13 |
| Step 100 | 10,879 | 0/80 | 0/20 | 0 | 0/188 |

The 800 training rollouts used for updates included 12 solves. The candidate bonus produced hit–miss contrast on three matched histories among these rollouts. Step 40 had the most held-out solves. Step 100 still avoided repeats with the full dictionary, and its solve count fell to zero under that grammar. All game scores here are from the TextArena development set.

## Annealed letter rewards and reference KL

Start fresh with the same 74 training secrets and 156-word grammar. Use a learning rate of 5e-6 and add exact per-token reverse KL to the frozen starting model on the shared legal-token support, with coefficient 0.01. The 512-token replay ceiling was above the widest observed support of 305.

Count each discovered yellow letter once and use the best green count from a single guess. Interpolate yellow, green, and solve weights from 0.40/0.20/0.40 at step 20 to 0.15/0.45/0.40 at step 45 and 0.05/0.15/0.80 at step 80. Solves earn 1 throughout. This run used the scheduled reward without a separate candidate bonus.

| Checkpoint | Pass@1 | Pass@4 | Repeats | Fixed singleton hits |
|---|---:|---:|---:|---:|
| Starting model | 2/80 | 2/20 | 155 | 0/80 |
| Step 20 | 1/80 | 1/20 | 100 | 0/80 |
| Step 40 | 1/80 | 1/20 | 72 | 0/80 |
| Step 60 | 1/80 | 1/20 | 40 | 0/80 |
| Step 80 | 1/80 | 1/20 | 30 | 0/80 |
| Step 100 | 1/80 | 1/20 | 54 | 0/80 |

Every trained checkpoint won the same game that the fresh starting baseline already solved. Step 100 scored 0/80 with the full dictionary. Training had 6/800 exact solves, three in the final 20 updates. The unweighted yellow and green scores rose from 0.22 and 0.12 in the first 20 updates to 0.54 and 0.26 in the last 20. Mean reference KL was 0.042 nats per token over the final ten updates. The run combines reward, learning-rate, and KL changes, so the results measure their joint effect.

## Learning-rate sweep

Run four fresh 100-update arms with the same annealed reward, 156-word grammar, and reference KL coefficient of 0.01. All schedules average 5e-6. The multi-step schedule halves after updates 20 and 80 while preserving optimizer state.

| Schedule | Training solves | Step-100 pass@1 | Step-100 pass@4 | Step-100 singleton hits | Step-100 repeats |
|---|---:|---:|---:|---:|---:|
| Constant | 4/800 | 1/80 | 1/20 | 0/80 | 38 |
| Linear decay | 12/800 | 1/80 | 1/20 | 0/80 | 17 |
| Phase-wise halving | 16/800 | 1/80 | 1/20 | 0/80 | 9 |
| Cosine decay | 11/800 | 3/80 | 2/20 | 0/80 | 0 |

The frozen starting model scored 1/80 and made 160 repeats. Cosine reached 3/80 at updates 80 and 100. Both checkpoints reproduced the same three wins and guess sequences as the previous fixed-reward run's step 40. All 20 checkpoints scored 0/80 on the same fixed singleton boards. Halving yielded the most solve contrast in training, while cosine had the strongest full-game development result. Each schedule had one training run.

## Proposed reward gates

Use two consecutive, non-overlapping 10-update training windows for each transition. Each window contains 80 rollouts used for training. Restart the windows at phase entry and score raw yellow discovery and best-green fraction on unsolved games.

- Discovery to placement. Require mean yellow discovery of at least 0.35 in both windows.
- Placement to solving. Require mean best-green fraction of at least 0.22 in both windows. Require at least one complete group with a win and a loss in each window, at least three such groups combined, and wins on at least two distinct secrets across them.
- Keep solve weight at 0.40 in discovery and placement. Increase it to 0.80 once the solve gate passes. Keep fixed singleton boards as the development check for clue use.

The older solve-only advancement gates never fired. The green-heavy run increased green reward from 0.045 to 0.093 between its first ten updates and updates 81–90, with a single training solve. Applying the proposed gates retrospectively to the 156-word traces puts discovery at step 40 for all four LR arms and step 50 for the earlier annealed run. The solve gate is met at step 60 for linear, 70 for cosine, and 100 for halving. Constant and the earlier annealed run miss it by step 100. These crossings describe runs with time-based weights. They calibrate the thresholds for a future gated run.

## Gated reward run with LR halving

Keep the sweep's LR drops after updates 20 and 80. Apply fixed yellow, green, and solve weights of 0.40/0.20/0.40 in discovery, 0.15/0.45/0.40 in placement, and 0.05/0.15/0.80 in solve. Gate checks resume from saved trainer and orchestrator state. A scheduler checkpoint serialization fix passed a save, load, resave, and second-resume test before the measured run.

| Phase | Updates | Training solves |
|---|---|---:|
| Discovery | 1–30 | 3/240 |
| Placement | 31–100 | 10/560 |
| Solve | 101–130 | 6/240 |

Discovery passed with yellow scores of 0.362 and 0.564. Placement passed with green scores of 0.276 and 0.221 and three mixed groups on three secrets. The run stopped at 130 after all 30 solve-heavy updates.

The frozen starting model scored 1/80 pass@1 and 1/20 pass@4. Step 100 scored 3/80 and 2/20, compared with 1/80 and 1/20 in the time-based halving arm. Step 120 peaked at 4/80 and 3/20. Step 130 returned to 3/80 and 2/20. All eight checkpoints scored 0/80 on fixed singleton boards. Steps 40 through 130 produced zero repeats in the evaluated full games. This was one training run.

## Never Give Up exploration pilot

The offline audit replayed 1,040 shipped rollouts from the gated run. In zero-solve groups, normalized information gain varied in 319 of 695 same-board comparisons. Discounting the gain by prior visits to the resulting candidate set raised that to 327. The existing reward already varied in all 242 zero-solve groups.

Three 60-update runs started from the same SmolLM2-135M-Instruct weights. All used full games, the fixed 156-word decoder vocabulary, 74 training secrets, 20 disjoint development secrets, and reference KL at 0.01. In complete zero-solve groups, the two exploration arms used 85% existing reward and 15% exploration bonus. The novelty arm discounted each gain by the square root of one plus the number of visits from previous groups. The shared reward schedule switched from discovery to placement after update 30.

| Arm | Recorded episodes | Training solves per 480 shipped | Mixed solve groups | Shipped rollouts through first mixed update | Full-game wins | Words solved in four | Fixed singleton hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 561 | 6 | 6 | 96 | 3/80 | 2/20 | 0/80 |
| Information gain | 517 | 7 | 7 | 304 | 3/80 | 2/20 | 1/80 |
| Novelty-weighted gain | 517 | 7 | 6 | 88 | 3/80 | 2/20 | 0/80 |

Novelty reproduced all three control wins with the same guesses. Information gain and novelty reached one remaining candidate in 285 and 271 training rollouts, compared with 253 for control. Each arm ran once. The novelty discount also reduced the average bonus magnitude. The pilot gives no evidence that novelty improved held-out solving. Scripts, model fingerprints, and raw results are in `outputs/wordle-ngu/`.

## Turn-decayed solve credit

Keep IPO and the control reward. Separate the centered solve advantage from the letter-shaping advantage and multiply the solve part by `0.9 ** (T - t)` on guess `t` of `T`. Replaying the control verified that this changed 91 of 2,406 sampled turns across the six groups with solve contrast. Final-guess credit kept its original value. This pilot isolates turn decay from S-trace's successor importance ratios and entropy selection.

| Arm | Training solves per 480 shipped | First mixed solve update | Full-game wins | Words solved in four | Fixed singleton hits | Repeated guesses in eval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Archived control, step 60 | 6 | 12 | 3/80 | 2/20 | 0/80 | 0 |
| Turn decay, step 60 | 5 | 7 | 1/80 | 1/20 | 0/80 | 18 |

Both arms started from the same 135M-Instruct weights and used the same 74 training secrets and 20 disjoint development secrets. The decay arm's one win reproduced a control win with the same guesses. This single-run comparison gives no reason to prefer turn decay. Logs and evaluation traces are in `outputs/wordle-turn-credit/`.

## Successor eligibility traces with PPO

Use S-trace's successor importance ratios and entropy selection inside each trainer sample. Both arms use the same clipped PPO forward objective. In the trace arm, an unclipped successor sends additional gradient to earlier sampled tokens in the top 20% by entropy, decayed by 0.9 per sampled-token step. The analytic check recovered gradient on a token whose direct update PPO clipped. Disabling decay reproduced PPO gradients exactly. In the archived 480 games, 987 of 1,926 adjacent guess pairs shared a trainer sample and could pass successor credit across the guess boundary.

| Arm | Training solves per 480 shipped | First mixed solve update | Full-game wins | Words solved in four | Fixed singleton hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO, step 60 | 4 | 7 | 1/80 | 1/20 | 0/80 |
| Successor traces, step 60 | 8 | 15 | 2/80 | 1/20 | 0/80 |

Both runs start from the same 135M-Instruct weights and use the same reward schedule, sampling, and reference KL. The trace arm recovered clipped-token credit in 30 of 60 updates. It reused PPO's winning sequence and added a second win on the same word. The trace arm recorded 573 episodes and 38,686 output tokens versus 529 and 36,532 with PPO. This is one run per arm. The extra training solves and held-out win came with no improvement in distinct words solved or singleton accuracy. Outputs and reproducible scripts are in `outputs/wordle-s-trace/`.

## Three-symbol code game

Test binary-reward GRPO on full games with a three-letter code over A–D, four guesses, and exact-position feedback. All 64 codes are always legal. Hold out 16 secrets and train on 48, balanced by letter at each position. The frozen 135M-Instruct model solved 7/192 training preflight games across five mixed groups. The verifier confirmed every code can be identified within four guesses.

| Model | Held-out full-game wins | Distinct held-out secrets solved | Both sides of clue-swap pair correct | Repeated guesses | Guesses from the training secret set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 135M-Instruct | 4/64 | 3/16 | 0/32 | 75 | 136/245 |
| GRPO step 60 | 1/64 | 1/16 | 0/32 | 48 | 240/256 |
| GRPO step 120 | 1/64 | 1/16 | 0/32 | 41 | 240/256 |

Training collected 6,194 scored games and shipped 960 rollouts from 240 groups with both outcomes. Solve rates among all sampled games rose from 75/1,944 in updates 1–30 to 79/1,332 in updates 91–120. Held-out guesses consistent with the visible clues rose from 8/181 at base to 18/192 at step 120. The policy repeated less and concentrated guesses on training secrets. Every checkpoint still missed at least one side of every paired clue test. One run, with no change to the word or board inputs based on the hidden answer. Results and scripts are in `outputs/wordle-code-game/`.

## Uniform secrets in the three-symbol game

Draw independently from all 64 secrets per rollout group with seed 0. The starting weights, game, binary reward, decoding and 120-update training budget match the fixed-split run. At a common budget of 5,070 sampled games, uniform sampling yielded 300 solves versus 249 from the fixed split. Both runs shipped 960 rollouts from 240 mixed groups. The evaluation audit checked both arms' training histories and kept 32 original pairs plus 128 new singleton pairs that differ by one mark.

| Model | Wins across all 64 codes | Wins on the former held-out 16 | Both correct, original pairs | Both correct, one-mark pairs | Former training codes among guesses on the former held-out 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 135M-Instruct | 11/256 | 4/64 | 0/32 | 0/128 | 136/245 |
| Fixed split, step 120 | 15/256 | 1/64 | 0/32 | 0/128 | 240/256 |
| Uniform, step 60 | 13/256 | 2/64 | 0/32 | 1/128 | 237/254 |
| Uniform, step 120 | 14/256 | 3/64 | 0/32 | 0/128 | 184/247 |

At step 60, the model chose AAC and AAD on the two versions of a board with guesses DCB, CAA, and ABD. The last feedback row changed from GXX to GXG. Step 120 missed the pair. Uniform sampling reduced the final policy's preference for the former training codes without producing a sustained gain in paired clue accuracy. Evaluation holds out histories. Uniform training includes every secret. This is one run per training condition. Results and scripts are in `outputs/wordle-code-game-uniform/`.

## Turn-level TD(lambda) with binary reward

Warm-start a CPU logistic critic on the 5,070 archived uniform-secret games. It predicts eventual solve probability from visible position masks, guesses left, candidate counts and repeat history. On 254 separate groups, the board critic scored 0.03292 Brier and 0.14293 log loss versus 0.03301 and 0.14435 for guesses left alone. Train the same actor for 120 updates with binary reward and the previous IPO loss. Compute one TD residual per guess, set terminal value to zero, and use GAE with gamma 1 and lambda 0.8. Update the critic after assigning each group's actor advantages.

| Model | Full-game wins | Distinct codes solved | Clue-compatible post-feedback guesses | Original clue pairs | One-mark pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 135M-Instruct | 11/256 | 8/64 | 35/746 | 0/32 | 0/128 |
| Binary GRPO, uniform, step 120 | 14/256 | 10/64 | 38/745 | 0/32 | 0/128 |
| TD, step 60 | 10/256 | 10/64 | 59/753 | 0/32 | 0/128 |
| TD, step 120 | 12/256 | 7/64 | 52/746 | 0/32 | 0/128 |

Both arms shipped 960 rollouts. TD shipped 203 all-loss groups and used 965 new sampled games versus 5,070 for binary GRPO. Among the first 965 online games, TD solved 44 and GRPO solved 46. The TD arm also used the archive to initialize its critic. Across shipped TD turns, 12.2% of nonterminal residuals and 2.8% of final advantages were positive. TD supplied denser updates and raised clue compatibility, with no gain in the paired test. All 160 pairs were absent from the recorded training histories. This was one run. Logs and evaluations are in `outputs/wordle-code-game-td/`.

## GBNF structured-scratchpad pure RL in the three-symbol game

Test pure GRPO (zero SFT, zero distillation) from frozen SmolLM2-135M-Instruct on the same 48-train / 16-held-out split and 32 held-out clue-swap pairs, replacing direct three-letter output with inline feedback (`1:A=G 2:B=X 3:C=X`) and a grammar-constrained scratchpad tracking allowed letters per position (`P1`, `P2`, `P3`). All non-win rewards are computed strictly from visible board history and the model's own tokens.

- **v1 (`wordle-code-game-gbnf-rl`)**: full 4-turn games, grammar `P1: <set> | P2: <set> | P3: <set> -> L1 L2 L3`, rewards `strict_win` (1.0) + `state_jaccard` (0.45) + `clue_fit` (0.35), 120 GRPO updates (`batch_size=8`, `group_size=4`, `lr=9.09e-6`, `kl=0.01`).
- **v2 (`wordle-code-game-gbnf-rl-v2`)**: same setup plus gated `self_consistency` (`turn_jaccard * self_ok`, weight 0.30) and `repeat_penalty` (-0.40).
- **v3 (`wordle-code-game-gbnf-rl-v3`)**: inline guess per position (`P1: <set> -> <L1> | P2: <set> -> <L2> | P3: <set> -> <L3>`), single-turn rollouts from random 1–3 turn boards on the 48 training codes, 120 updates (`batch_size=16`, `group_size=8`, `lr=1e-5`, `kl=0.01`), adding `state_exact` (0.40) and `exact_solve` (0.60).
- **v4 (`wordle-code-game-gbnf-rl-v4`)**: two-stage continuation from `v3 step-120` (`lr=6e-6`, `kl=0.01`): Stage 1 runs 120 single-turn updates adding `n_prior=0` (turn 1); Stage 2 runs 120 full 4-turn chat updates from `stage1-step-120`.
- **v5 (`wordle-code-game-gbnf-rl-v5`)**: 120 full 4-turn chat updates from `v4 stage2-step-60` (`lr=8e-6`, `kl=0.01`), dropping `state_jaccard` on turns > 1 in favor of exact-state reward (`state_exact=0.60`), `state_exact`-gated `self_consistency` (0.30), explicit `fullset_penalty` (-0.60) for keeping `A B C D` after feedback, `clue_fit` (0.40), `repeat_penalty` (-0.50), and `strict_win` (1.50).
- **v6 (`wordle-code-game-gbnf-rl-v6`)**: 160 updates from `v4 stage2-step-60` (`lr=8e-6`, `kl=0.01`) mixing 50% full 4-turn chat games and 50% single-turn late-board chat turns (2–3 prior turns on the 48 training codes) with the v5 reward.
- **v7 (`wordle-code-game-gbnf-rl-v7`)**: same 50/50 mixed setup and v5 reward, started from `v5 step-120` (`lr=6e-6`, `kl=0.01`, 160 updates).
- **TD(λ) GBNF (`wordle-code-game-gbnf-td`)**: controlled full-game ablation from `v4 stage2-step-60` (120 updates, `lr=8e-6`, `kl=0.01`, same per-turn v5 rewards), replacing episode-level GRPO advantages with turn-level GAE (`gamma=0.95`, `lambda=0.80`) and an online CPU linear critic over visible board features.
- **TD(λ) mixed (`wordle-code-game-gbnf-td-mixed`)**: same turn-level TD(λ) (`gamma=0.95`, `lambda=0.80`) from `v4 stage2-step-60` with 50/50 full 4-turn chat games and single-turn late-board replay (160 updates, `lr=8e-6`, `kl=0.01`).

| Model | Held-out wins (64) | Repeats | State Jaccard | Self-consistency (pairs) | Paired boards exact (64) | Exact `P1/P2/P3` (64) | Paired hits (32) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-scratchpad GRPO, step 120 | 1/64 | 41 | — | — | 0/64 | — | 0/32 |
| GBNF v1, frozen base | 1/64 | 91 | 0.421 | — | 1/64 | 3/64 | 0/32 |
| GBNF v1, step 120 | 4/64 | 28 | 0.408 | — | 1/64 | 1/64 | 0/32 |
| GBNF v2, step 120 | 3/64 | 19 | 0.460 | 67.7% | 2/64 | 1/64 | 0/32 |
| GBNF v3, frozen base | 1/64 | 167 | 0.387 | 84.4% | 0/64 | 0/64 | 0/32 |
| GBNF v3, step 40 | 2/64 | 65 | 0.259 | 95.3% | 4/64 | 4/64 | 0/32 |
| GBNF v3, step 80 | 1/64 | 142 | 0.278 | 96.4% | 7/64 | 5/64 | 1/32 |
| GBNF v3, step 120 | 2/64 | 138 | 0.267 | 99.0% | 28/64 | 17/64 | 5/32 |
| v4 Stage 1, step 120 | 4/64 | 165 | 0.738 | 99.5% | 25/64 | 14/64 | 4/32 |
| v4 Stage 2, step 60 (chat) | 2/64 | 20 | 0.598 | 97.9% | 27/64 | 17/64 | 6/32 |
| v4 Stage 2, step 120 (chat) | 2/64 | 36 | 0.617 | 97.9% | 24/64 | 15/64 | 5/32 |
| v5, step 60 (chat) | 1/64 | 38 | — | 99.0% | 26/64 | 16/64 | 6/32 |
| v5, step 120 (chat) | 5/64 | 16 | — | 97.9% | 18/64 | 14/64 | 3/32 |
| v6, step 80 (50/50 mixed) | 1/64 | 35 | — | 100.0% | 32/64 | 17/64 | 7/32 |
| v6, step 160 (50/50 mixed) | 2/64 | 19 | — | 100.0% | 31/64 | 18/64 | 6/32 |
| v7, step 80 (from v5) | 4/64 | 7 | — | 99.0% | 21/64 | 15/64 | 3/32 |
| v7, step 160 (from v5) | 3/64 | 38 | — | 100.0% | 27/64 | 15/64 | 4/32 |
| TD(λ) GBNF, step 60 | 3/64 | 0 | — | 98.4% | 21/64 | 13/64 | 5/32 |
| TD(λ) GBNF, step 120 | 2/64 | 8 | — | 94.3% | 5/64 | 3/64 | 1/32 |
| TD(λ) mixed, step 80 | 1/64 | 1 | — | 100.0% | 29/64 | 15/64 | 5/32 |
| TD(λ) mixed, step 160 | 7/64 | 37 | — | 100.0% | 30/64 | 16/64 | 6/32 |

Inline GBNF (`P_i: <set> -> <L_i>`) plus single-turn GRPO broke the 0/32 clue-swap ceiling with pure RL alone. In v4 full 4-turn games, adding `n_prior=0` created a reward-hacking local optimum where the model copied turn 1's `A B C D` forward on turns 2–4. In v5, replacing `state_jaccard` with `state_exact` plus `fullset_penalty` collapsed post-feedback `A B C D` usage from 75.5% at step 60 to 1.6% at step 120 and raised held-out full-game performance to 5/64 wins (3/16 distinct secrets), 16 repeats, and 28/186 (15.1%) clue-consistent post-feedback moves, while paired hits dipped from 6/32 to 3/32. In v6, 50/50 mixed training pushed held-out clue-swap performance to 7/32 paired hits, 32/64 (50.0%) exact singleton boards, 18/64 exact `P1/P2/P3` states, and 100.0% self-consistency, though post-feedback `A B C D` usage remained 69.3%. Starting the same 50/50 mix from `v5 step-120` in v7 kept post-feedback `A B C D` at 0.0%, reached 7 repeats and 7.3% live full-game exact state at step 80, and recovered paired boards exact from 18/64 to 27/64 (4/32 paired hits) by step 160. Replacing episode-level GRPO with turn-level TD(λ) (`gamma=0.95`, `lambda=0.80`) on top of inline GBNF converged ~2× faster than v5 on full games: by step 60 it reached 0 repeats across all 64 held-out games, cut post-feedback `A B C D` to 16.8% (vs 75.5% in v5), and held 5/32 paired hits; by step 120 it reached 32/190 (16.8%) clue-consistent post-feedback moves and 0.17% `A B C D` rate, though pure full-game training without late-board replay eroded singleton paired hits (5/32 → 1/32). Combining TD(λ) with 50/50 late-board replay in `td-mixed` achieved the strongest joint checkpoint of the series at step 160: 7/64 held-out wins across 6/16 distinct held-out secrets (37.5%), 30/183 (16.4%) clue-consistent moves, 49.0% training-set guess rate (down from 93.8% in no-scratchpad GRPO), 30/64 exact singleton boards, 6/32 paired hits, and 100.0% self-consistency. Scripts and logs are in `outputs/wordle-code-game-gbnf-rl*/`, `outputs/wordle-code-game-gbnf-td/`, and `outputs/wordle-code-game-gbnf-td-mixed/`.

## Five-letter Wordle GBNF pure-RL pilots

Port the 50/50 mixed inline-feedback + GBNF scratchpad pure-RL setup to the 156-word TextArena Wordle pool (74 train / 20 dev secrets, zero SFT/distillation). All runs use inline feedback (`1:c=G 2:r=X 3:a=Y 4:t=X 5:e=G`), verifiable state/clue/win rewards, `batch_size=8`, `group_size=4`, and `kl=0.01`, evaluated on 80 dev full games (4 seeds per secret) and 80 held-out dev singleton boards.

- **BPE GBNF (`wordle-5letter-gbnf-rl`)**: `G: <5 slots> | Y: <yellows> | <guess>[word]</guess>` with single-token BPE words, 160 updates (`lr=1e-5`).
- **Spaced GBNF v1 (`wordle-5letter-spaced-gbnf-rl`)**: `<guess>[s t e e l]</guess>` spelled letter-by-letter over the same static 156-word pool, 200 updates from frozen base (`lr=1e-5`).
- **Spaced GBNF v2 (`wordle-5letter-spaced-gbnf-rl-v2`)**: 160 updates from `spaced v1 step-100` (`lr=8e-6`), replacing slot-accuracy `green_exact` with `green_f1` (0.60) and gating `self_consistency` (0.40) by `green_f1` so writing `G: _ _ _ _ _` when greens exist scores 0.0 instead of 0.60.
- **Skill curriculum Stage 1 + 2 (`wordle-5letter-curriculum-rl`)**: Stage 1 trains frozen base for 160 single-turn updates (`batch_size=16`, `group_size=8`, `lr=1e-5`) oversampling suffix-green boards (65% positions 4–5) with direct `green_copy` (0.65) + `green_f1` (0.55); Stage 2 continues from `stage1 step-160` for 160 50/50 mixed updates (`lr=8e-6`) weighting `green_copy` (0.85), `yellow_use` (0.35), `clue_fit` (0.60), and `strict_win` (1.50).
- **2-candidate propose-and-check v1 & v2 (`wordle-5letter-propose-check-rl`, `wordle-5letter-propose-check-v2`)**: extend grammar to `G: <5> | Y: <y> | Try: [w o r d] -> ok|fix | <guess>[w o r d]</guess>` from `curriculum stage2 step-160` (160 updates each). v1 included `Try -> ok` in prior prompt turns (causing `-> ok` echoing, `3/80` verdict accuracy); v2 stripped `Try -> ok` from prior prompt history (70% late boards / 30% full games, `verdict_correct=0.60`, `recovery_bonus=0.65`).
- **Propose-and-check v3 + TD(λ) (`wordle-5letter-propose-check-td`)**: 160 updates from `curriculum stage2 step-160` (`lr=8e-6`, `kl=0.01`) fixing the sandbagging reward (`1.0` for keeping a valid `Try`, `0.5` for fixing a bad `Try`, plus `0.25` `try_green_copy`) with 50/50 mixed full games + late boards and turn-level GAE (`gamma=0.95`, `lambda=0.80`) + online CPU linear critic over 12 visible Wordle features.

| Model | Dev Pass@1 (80) | Dev Pass@4 (20) | Repeats | Clue-consistent moves | Live game green F1 | Singleton green F1 | Singleton yellow exact (80) | Singleton hits (80) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE GBNF, frozen base | 1/80 | 1/20 | 340 | 0/395 | — | — | 17/80 | 0/80 |
| BPE GBNF, step 160 | 1/80 | 1/20 | 10 | 7/398 | — | — | 25/80 | 0/80 |
| Spaced GBNF v1, frozen base | 0/80 | 0/20 | 364 | 2/400 | 0.156 | 0.287 | 18/80 | 2/80 |
| Spaced GBNF v1, step 100 | 2/80 | 2/20 | 18 | 12/393 | — | — | 30/80 | 1/80 |
| Spaced GBNF v1, step 200 | 2/80 | 2/20 | 33 | 8/393 | — | — | 36/80 | 1/80 |
| Spaced GBNF v2, step 80 | 1/80 | 1/20 | 30 | 5/399 | 0.395 | 0.188 | 35/80 | 3/80 |
| Spaced GBNF v2, step 160 | 3/80 | 3/20 | 16 | 6/393 | 0.263 | 0.423 | 35/80 | 2/80 |
| Curriculum Stage 1, step 160 | 2/80 | 2/20 | 165 | 7/392 | 0.283 | 0.517 | 21/80 | 1/80 |
| Curriculum Stage 2, step 80 | 0/80 | 0/20 | 75 | 5/400 | 0.495 | 0.517 | 21/80 | 2/80 |
| Curriculum Stage 2, step 160 | 1/80 | 1/20 | 119 | 4/395 | 0.573 | 0.512 | 21/80 | 1/80 |
| Propose-check v1, step 80 | 3/80 | 2/20 | 78 | 6/387 | 0.463 | 0.519 | 22/80 | 1/80 |
| Propose-check v1, step 160 | 2/80 | 1/20 | 45 | 11/391 | 0.473 | 0.517 | 19/80 | 1/80 |
| Propose-check v2, step 80 | 2/80 | 2/20 | 22 | 3/391 | 0.800 | 0.507 | 20/80 | 1/80 |
| Propose-check v2, step 160 | 5/80 | 3/20 | 27 | 7/388 | 0.803 | 0.507 | 21/80 | 1/80 |
| Propose-check TD(λ), step 80 | 1/80 | 1/20 | 9 | 10/398 | 0.784 | 0.517 | 20/80 | 0/80 |
| Propose-check TD(λ), step 160 | 0/80 | 0/20 | 18 | 8/400 | 0.770 | 0.517 | 20/80 | 1/80 |

BPE GBNF cut repeats from 340 to 5–10 and raised game green-slot accuracy to 73.4%, but opaque single-token BPE words prevented copying `G:` slots into `<guess>` (0/80 singleton hits). Spaced-letter GBNF raised green-to-guess copying to 99.4% and doubled singleton yellow exactness to 36/80, while exposing a `G: _ _ _ _ _` local optimum under slot-accuracy `green_exact`. Replacing `green_exact` with `green_f1` in v2 lifted singleton green F1 from 0.188 to 0.423, reached 3/80 Pass@1 (3/20 distinct dev words), and reached 3/80 held-out singleton hits (above the 0–1/80 ceiling of prior 5-letter Wordle RL runs). The 2-stage skill curriculum pushed live full-game green F1 to 0.573 and singleton green F1 to 0.517, while confirming that suffix greens (positions 4–5) are an architectural left-to-right decoding bottleneck rather than a curriculum-data gap (suffix-green matches stayed at 8–10/78). Adding 2-candidate propose-and-check without `-> ok` prompt priming in v2 reached 5/80 Dev Pass@1 (3/20 Pass@4) and 80.3% live full-game green F1, raising verdict accuracy from 3/80 to 78/80 and fix recoveries from 2/77 to 22/78, though paying 1.0 for recovering a bad `Try` vs 0.7 for keeping a valid `Try` induced sandbagging (`Try: [w o m a n] -> fix`). Fixing the sandbagging reward with turn-level TD(λ) in `propose-check-td` eliminated `[w o m a n]` sandbagging, cut repeats to 9 at step 80, and held 0.517 singleton green F1 and 78/80 verdict accuracy, but still plateaued at 11/78 suffix-green matches and 0–1/80 Pass@1 because both `Try` and `<guess>` remain left-to-right over the same trie. Scripts and logs are in `outputs/wordle-5letter-gbnf-rl/`, `outputs/wordle-5letter-spaced-gbnf-rl/`, `outputs/wordle-5letter-spaced-gbnf-rl-v2/`, `outputs/wordle-5letter-curriculum-rl/`, `outputs/wordle-5letter-propose-check-rl/`, `outputs/wordle-5letter-propose-check-v2/`, and `outputs/wordle-5letter-propose-check-td/`.

## Next decision

Test **bidirectional spaced GBNF (`L:[s t e e l]` | `R:[l e e t s]`)** on 5-letter Wordle (both forward and reversed static 156-word tries in one grammar, zero secret leakage) so the policy can spell forward for prefix greens (`G: s t _ _ _`) and backward for suffix greens (`G: _ _ _ n t`), directly bypassing the left-to-right trie bottleneck before touching the reserved 20-word final benchmark.

[Existing checked-in experiment history](README.md) · [Verified PrefixRL dataset](https://huggingface.co/datasets/Pradheep1647/wordle-prefixrl-dsv4.1flash)
