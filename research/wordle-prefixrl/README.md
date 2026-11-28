# Wordle PrefixRL experiment

The original small-model run learned the guess format and still recorded zero wins. We are testing whether a short supervised warmup can give GRPO enough useful student rollouts.

| Decision | Result |
|---|---|
| Use Flash 1017 as the teacher | Prime Inference scored 17/20 engine wins and 16/20 strict wins on the first benchmark. The four-attempt run reached strict pass@4 of 20/20, with 49/80 strict wins overall. |
| Compare cheaper teachers | On the same 20 words, GPT-OSS 20B won 1, Nemotron 3.5 Lightning won 0, and Ripple 65B Preview won 0. Nemotron hit the output cap in 18 games. |
| Split by secret word | Raw V3-Wordle overlapped with all 20 benchmark answers. Filtering left 133 eligible answers. The 80 benchmark games stay separate. |
| Publish replayable wins | [The public dataset](https://huggingface.co/datasets/Pradheep1647/wordle-prefixrl-dsv4.1flash) has 100 verified wins and 396 cuts. Each cut follows a guess and real feedback. The winning guess stays out of the prefix. |
| Probe frozen SmolLM2-135M | On 20 puzzles, four samples per puzzle and cut produced 1/440 wins with free decoding and 0/440 with syntax constraints. Green/yellow progress varied in 12/110 free groups and 39/110 constrained groups. |
| Isolate word validity | The full-dictionary probe used 10,879 legal words. It produced 0/240 wins and no first guess consistent with the clues after cuts 1 or 2. At cut 1, 46/80 first guesses repeated the teacher opener. |
| Shape reward without crediting the prefix | Offline scores used a five-letter penalty, a format bonus, new green/yellow progress above the prefix, and +1 for a strict win. Format differences were much more common than solving differences. |
| Warmup 1: supervise the next guess | Trained 135M locally for 30 steps on 104 verified rows. Loss covered only the target guess. On 20 development words, playable guesses improved from 31/240 to 100/240. Clue-consistent guesses after a prefix went from 1/160 to 0/160. |
| Warmup 2: focus on unique-answer cuts | Compare the base model and warmup 1 as starting checkpoints. Both use the same later prefixes where exactly one answer in the default pool fits the feedback. Supervise the verified winning guess. Compare later cuts and transfer to early cuts on the same development split. |

Warmups use standard Tiny-PRL SFT rows and a target-only loss mask. The game engine validates the examples. The final benchmark starts from turn one on the original 20 held-out words.

## Later-cut warmup comparison

Both arms trained for 30 updates on the same 76 targets from 46 words. Each had a fresh optimizer. The late prefixes uniquely identified the answer within TextArena's default 156-word answer pool.

| Starting checkpoint | Playable at cuts 1–2 | Clue-consistent at cuts 1–2 | Playable at cuts 3–4 | Correct at cuts 3–4 |
|---|---:|---:|---:|---:|
| Base 135M | 31 → 69 / 160 | 1 → 0 / 160 | 4 → 12 / 36 | 0 → 0 / 36 |
| Warmup 1, step 30 | 80 → 87 / 160 | 0 → 3 / 160 | 17 → 12 / 36 | 0 → 0 / 36 |

The first-move probes used matched prompts, tokens, and seeds. The late probe covers eight development words. Neither arm guessed any development answer on its first move. The stacked warmup produced three clue-consistent early guesses, but neither arm showed a gain on late-cut correctness.

## Final no-prefix benchmark

The same 20 held-out words and four seeds were used per checkpoint. Games allowed six model turns, 32 output tokens per turn, and 480 input tokens. Pass@1 is the fraction of the 80 attempts won. Pass@4 counts words won at least once.

| Checkpoint | Strict pass@1 | Strict pass@4 | Playable first guesses |
|---|---:|---:|---:|
| Base 135M | 0/80 | 0/20 | 0/80 |
| First SFT | 1/80 | 1/20 | 20/80 |
| Base + late-cut SFT | 0/80 | 0/20 | 0/80 |
| Step 30 + late-cut SFT | 0/80 | 0/20 | 40/80 |

The only win was first SFT on `TWIST`, in three guesses. Engine and strict scores agree. The stacked warmup gave the most playable openings, but all 80 games ended on invalid moves. The first SFT is the only checkpoint with a measured win under this budget.

## Output budget check

First SFT played 80 fresh games per cap on the same 20 development words. Both runs used an identical 448-token input cap and matched seeds. Increasing the output cap from 32 to 64 produced no wins in either arm, and neither arm hit its cap.

| Output tokens per turn | Playable openings | Legal moves | Clue-consistent legal moves after feedback | Strict pass@1 / pass@4 |
|---:|---:|---:|---:|---:|
| 32 | 20/80 | 184 | 1/121 | 0/80 / 0/20 |
| 64 | 20/80 | 181 | 1/121 | 0/80 / 0/20 |

The higher cap did not improve clue use in this probe. The next experiment should target how the model applies feedback.

## Dictionary ablation

First SFT played the same development games with a fixed grammar of 10,879 TextArena words. The grammar used neither the clues nor the secret answer. At both output caps, the model made 80/80 playable openings and all 480 guesses were legal. It used all six turns in every game and won none. Across legal moves after feedback, 7/400 fit all clues at either cap, versus 1/121 with free decoding.

## Clue-rule SFT

First SFT received 60 more updates on 80 synthetic board pairs. The opener stayed fixed within each pair and one mark changed from gray to green or yellow. TextArena verified the feedback and the target move. Training masked the entire history.

| Matched development probe | Before | After |
|---|---:|---:|
| Keep the green in position | 2/40 | 2/40 |
| Move the yellow to a different position | 8/40 | 7/40 |
| Omit the tested gray letter | 58/80 | 62/80 |
| Satisfy both sides of a green/gray pair | 0/40 | 0/40 |
| Satisfy both sides of a yellow/gray pair | 0/40 | 0/40 |
| Fit every clue on ordinary cuts 1–2 | 3/160 | 1/160 |

Both checkpoints used the same fixed TextArena dictionary, prompt tokens, and seeds. The warmup did not improve paired behavior or transfer to ordinary boards. The held-out full-game benchmark was not rerun.

## Mixed clue continuation

The clue-rule checkpoint received 90 more updates on 104 early-cut rows and 160 synthetic rows. There were 250 unique rows. The prompt history was masked, and the comparison reused the same development prompts, dictionary, and seeds.

| Matched development probe | Before | After |
|---|---:|---:|
| Keep the green in place | 2/40 | 0/40 |
| Move the yellow to a different position | 7/40 | 8/40 |
| Omit the tested gray letter | 62/80 | 65/80 |
| Satisfy both sides of an isolated pair | 0/80 | 0/80 |
| Fit every clue on ordinary cuts 1–2 | 1/160 | 3/160 |

Ordinary clue consistency returned to the First SFT baseline of 3/160. Neither checkpoint guessed the correct word in the ordinary first-move probe. The experiment changed both the training mixture and the number of updates, so it does not isolate their effects.

## One-move clue GRPO

Both pilots started from First SFT step 30. Each GRPO group sampled four fresh guesses from the same board. Rewards were +1 for an exact solve, up to +0.40 for matching the visible clues, +0.05 for a playable guess, and −0.20 for an invalid guess. The trace audit verified that teacher tokens stayed out of the loss.

The first pilot sampled only early boards because task selection was sequential. The corrected pilot shuffled the sources. It completed 20 updates on 160 rollouts (56 early, 104 synthetic). Legal guesses differed in clue reward in 23/40 training groups. No group contained an exact solve.

| Matched development probe | First SFT | Early-only GRPO | Mixed GRPO |
|---|---:|---:|---:|
| Keep the green in position | 2/40 | 2/40 | 2/40 |
| Move the yellow to a different position | 8/40 | 7/40 | 6/40 |
| Omit the tested gray letter | 58/80 | 55/80 | 54/80 |
| Fit every clue on ordinary cuts 1–2 | 3/160 | 2/160 | 2/160 |
| Correct ordinary first guess | 0/160 | 0/160 | 0/160 |

The mixed pilot produced partial-reward contrast during training, with no measured improvement on the matched development probe. The final full-game benchmark was not rerun.

## Base-model PrefixRL across turn cuts

This run started from the original 135M weights. It replayed Flash prefixes at cuts 0–5, then let the policy play the remaining game. The 325 starting states came from 80 training words. Both held-out splits were excluded. The rollout cap was 64 output tokens per turn in a 512-token context.

The run finished 24 updates on 192 rollouts. Trainable counts by cut were 4, 44, 40, 40, 40, and 24. The trace audit confirmed that teacher tokens were masked. Only one group differed on green/yellow progress. No trained rollout solved its game.

On the matched development probe, the base and trained model each won 0/284 rollouts. Both made 58 legal moves and one clue-consistent move after feedback. Cut 0 clipped all 80 attempts in both arms. Cut 5 had no examples in the development split.

## Matched cut sweep: First SFT vs. raw-base PrefixRL

Both checkpoints played 80 rollouts at each cut on the same 20 development words. The evaluator replayed Flash's pre-win history. Short histories were extended with fixed legal, non-winning guesses and engine feedback. Cuts 0–2 needed no extensions. Both checkpoints used free decoding with 64 output tokens per turn.

| Cut | Playable first guesses: First SFT | Playable first guesses: base PrefixRL |
|---:|---:|---:|
| 0 | 20/80 | 0/80 |
| 1 | 41/80 | 15/80 |
| 2 | 42/80 | 13/80 |
| 3 | 40/80 | 11/80 |
| 4 | 58/80 | 27/80 |
| 5 | 20/80 | 6/80 |

Neither checkpoint won at any cut. First SFT made 535 legal moves and base PrefixRL made 111. After clues were available, 0/515 and 1/111 legal moves fit all the clues, respectively. The sweep compares the two saved checkpoints. It does not isolate the effect of the training algorithm.

## Demonstration replay during GRPO

All three arms started from First SFT step 30 and trained for 24 updates at a learning rate of `1e-5`. Both online arms logged 217 rollouts and used 192 in optimizer batches. The SFT-only and replay arms consumed the same 48 Flash next-turn examples in the same order, with 506 supervised tokens. Of those examples, 18 target the winning guess. Both development and final benchmark words were excluded from training.

The replay arm added two examples per update with a cross-entropy weight of 0.1. The replay rows contain token IDs and a loss mask. Only the target assistant turn carries supervised loss. The online student rollouts use the same GRPO objective in both arms.

GRPO and GRPO plus replay logged 6,467 and 6,171 generated training tokens, respectively. They recorded 21 and 18 groups with green/yellow progress contrast. Replay logged one strict win at cut 0, outside the batches used for updates.

The development sweep used the same 20 words and four seeds per cut for every checkpoint. Cuts 3–5 used fixed legal guesses when a teacher history was too short. The final 20 benchmark games were excluded from evaluation in this pilot.

| Checkpoint | Strict pass@1 / pass@4 at each cut | Playable first guesses across cuts | Clue-consistent moves after feedback |
|---|---:|---:|---:|
| First SFT step 30 | 0/80 / 0/20 | 218/480 | 0/508 |
| GRPO only | 0/80 / 0/20 | 256/480 | 1/657 |
| Continued SFT only | 0/80 / 0/20 | 210/480 | 1/508 |
| GRPO plus demonstration replay | 0/80 / 0/20 | 219/480 | 0/551 |

At this budget and replay weight, adding demonstrations produced no development solves. Plain GRPO increased playable openings, with one clue-consistent move across the sweep.

## Dictionary-constrained letter reward

The next pilot started from the original SmolLM2-135M base. The vLLM grammar restricted replies to 10,879 legal TextArena guesses. Training and evaluation both set `top_k = 512`. The trainer replayed the actual token masks from sampling.

A strict solve earned +1. The letter bonus was the improvement over the best prefix score, using 0.03 per yellow and 0.05 per green. We kept the weights fixed for the 24-update pilot. One of 474 completed training rollouts solved its game, at cut 0, and was used in an update. Letter reward varied in 50 of 118 complete groups.

The training reward plot averages all rollouts by dispatch step in four-update blocks. The average rose from 0.0154 in steps 1–4 to 0.0318 in steps 21–24. In the final block, greens contributed 0.0167, yellows 0.0047, and the single solve 0.0104. The chart and reconstructed series are in `outputs/wordle-reward-curriculum-135m/`.

The base and step-24 checkpoint each played 480 matched development games across cuts 0–5. Both scored strict pass@1 of 0/80 and pass@4 of 0/20 at every cut. Repeat guesses dropped from 352/1,411 to 105/1,617. The mean best green count rose from 0.615 to 0.773, and the mean best yellow count rose from 1.258 to 1.440. The trained model had more accepted attempts per game. Clue consistency was 9/979 before and 10/1,432 after. The final benchmark was reserved.

### 100-update checkpoint sweep

A fresh run started from the same base and kept both letter weights fixed. It saved trainer checkpoints at steps 20, 40, 60, 80, and 100. All five were evaluated with the same 20 development words, six cuts, four seeds, and decoder settings as the pilot. The final benchmark remained reserved.

Of 1,537 completed training rollouts, 800 were used for updates. Letter reward varied in 200 of 384 complete groups. One group contained a strict win, dispatched at step 63 from cut 1. The highest ten-step mean training reward was 0.0409 at steps 71–80. It fell to 0.0191 in steps 91–100. Local artifacts are in `outputs/wordle-reward-curriculum-135m-100/`.

| Checkpoint | Strict development wins | Repeated guesses | Clue-consistent moves after feedback |
|---|---:|---:|---:|
| Base | 0/480 | 352/1,411 | 9/979 |
| Step 20 | 1/480 | 247/1,535 | 15/1,208 |
| Step 40 | 0/480 | 145/1,615 | 9/1,390 |
| Step 60 | 0/480 | 137/1,615 | 9/1,398 |
| Step 80 | 0/480 | 110/1,617 | 9/1,427 |
| Step 100 | 0/480 | 89/1,620 | 14/1,451 |

The step-20 win was on cut 0, for strict pass@1 of 1/80 and pass@4 of 1/20 on that cut. All other checkpoint and cut combinations scored zero. Repeat rates fell at each checkpoint, and the clue-consistency rate at step 100 was close to the base rate.

## Candidate-reduction reward on full games

This run started from the SmolLM2-135M base and played every game from the opening board. The model sampled from the same 10,879-word TextArena grammar. The verifier filtered the default 156 possible secrets against the feedback from all accepted moves. It assigned `0.25 × log(156 / remaining) / log(156)` plus 1 for a strict solve.

The training, development, and final benchmark splits used 80, 20, and 20 distinct secrets. The five-checkpoint development sweep used four seeds per secret and six attempts per game. A game that ended early kept its last candidate count for the turn-2 and turn-4 metrics.

The run completed 100 updates using 800 of 1,538 completed rollouts. Candidate reward varied in 200 of 384 complete groups. Both strict training solves were used for updates, with rollouts dispatched at steps 73 and 90. Mean candidate reward rose from 0.167 over steps 1–10 to 0.245 at steps 81–90, then ended at 0.243. The PNG shows total reward, candidate reward, and solve reward separately.

| Step | Strict pass@1 | Strict pass@4 | Median remaining after turn 2 | Median remaining after turn 4 | Unsolved with one candidate at the end |
|---|---:|---:|---:|---:|---:|
| 20 | 0/80 | 0/20 | 4 | 1 | 58/80 |
| 40 | 0/80 | 0/20 | 4 | 1 | 68/80 |
| 60 | 0/80 | 0/20 | 2 | 1 | 73/80 |
| 80 | 0/80 | 0/20 | 2 | 1 | 73/80 |
| 100 | 1/80 | 1/20 | 2 | 1 | 74/80 |

Step 100 reached a single candidate before a later guess in 64 games it still lost. The base was excluded from this evaluation. The final benchmark remained reserved. Local artifacts are in `outputs/wordle-candidate-grpo-135m-100/`.

## Late clue reward on full games

The next run started from the same 135M base and kept the same full-game TextArena setup. It added up to 0.10 for the best weighted clue fit by an accepted guess made when at most five candidates remained before that move. We counted reproduced green and yellow marks at weight 2 and gray marks at weight 1. The 0.25 candidate bonus and +1 solve reward stayed fixed.

The candidate-only comparison uses its saved development traces. Both runs use 100 updates, the same 80 training secrets, and matching development words and seeds. For each game, the finishing metric scores the first guess made after the verifier has exactly one answer left. The model sees the board feedback during play.

The late-clue run used 800 of 821 completed rollouts, versus 800 of 1,538 in the earlier run. Late-clue reward varied in 196 of 205 complete groups. There were zero strict training solves. The same input-token cap stopped 635/821 rollouts in the late-clue run and 285/1,538 in the candidate-only run. Mean total training reward increased from 0.189 to 0.295 between the first and last ten-update blocks, with contributions from both shaping terms.

| Step | Late-clue strict pass@1 | Late-clue strict pass@4 | Correct first guess after singleton, late clue | Correct first guess after singleton, candidate only |
|---|---:|---:|---:|---:|
| 20 | 0/80 | 0/20 | 0/51 | 0/52 |
| 40 | 0/80 | 0/20 | 0/64 | 0/59 |
| 60 | 0/80 | 0/20 | 0/57 | 0/62 |
| 80 | 0/80 | 0/20 | 0/62 | 0/61 |
| 100 | 0/80 | 0/20 | 0/68 | 1/65 |

At step 100, both runs had a median of two candidates after turn 2 and one after turn 4. The late-clue checkpoint had zero repeat guesses across 480 generated guesses. The finishing rate did not improve. The final benchmark remained reserved. Local artifacts are in `outputs/wordle-late-clue-grpo-135m-100/`.

### Input cap pilot

We tested the frozen late-clue step-100 checkpoint through the training renderer on 80 full development games. The rollout input cap was 768 tokens, the model context was 1,024, and each guess could generate up to 32 tokens. One game hit the input cap and 74 recorded six accepted guesses. There were zero strict wins and zero output-length stops. The 1.25% input stop rate was below the 5% threshold for testing 896. Local artifacts are in `outputs/wordle-context-cap-pilot/`.

The 896-token follow-up used the same checkpoint, renderer, and 20 development words. Across 80 fresh sampled games, five hit the input cap after four accepted guesses and 65 recorded six. There were zero strict wins and zero output-length stops. The two runs did not use paired sampling seeds, so the stop-rate difference does not estimate the effect of the cap on the same trajectories.

### Late-clue rerun with per-request context

The late-clue formulation restarted from the 135M base with a 1,024-token training and inference context. The Wordle rollout omitted the cumulative input-token cap. The reward, six-attempt game, and 32-token generation cap were reused. The five checkpoints use the same 20 development words and four seeds as the capped run. The prior checkpoint files and exports were deleted after preserving evaluation traces and metrics.

Each run logged 821 training rollouts and used 800 in updates. Truncated rollouts fell from 635 to zero, while games with six accepted guesses rose from 76 to 555. The longest actual training prompt was 431 tokens. Neither run had a strict training solve. The rerun's mean reward rose from 0.177 in the first ten updates to 0.316 in the last ten.

| Step | Strict pass@1 | Strict pass@4 | Correct next guess after singleton |
|---|---:|---:|---:|
| 20 | 0/80 | 0/20 | 0/43 |
| 40 | 0/80 | 0/20 | 0/58 |
| 60 | 0/80 | 0/20 | 0/62 |
| 80 | 0/80 | 0/20 | 0/66 |
| 100 | 0/80 | 0/20 | 0/65 |

At step 100, all 80 development games used all six legal guesses. The longest actual prompt across the 400 development games was 406 tokens. The final benchmark stayed reserved. Local artifacts are in `outputs/wordle-late-clue-context-135m-100/`.

### Visible shortlist ablation

The frozen step-100 checkpoint played 80 full development games per arm on the same 20 words and four seeds. The shortlist arm appended a list of possible answers to the current feedback when at most five remained and asked the model to choose one. Both arms sampled from the full dictionary. All 80 openers matched, and 77 pairs matched through the turn before the first shortlist.

| Observation | Strict pass@1 | Strict pass@4 | Correct first guess after singleton |
|---|---:|---:|---:|
| Board only | 0/80 | 0/20 | 0/65 |
| Board plus shortlist | 10/80 | 7/20 | 2/68 |

The policy selected a displayed word on 25 of 291 turns with a shortlist. Of the ten wins, two came on the first singleton turn, five came on a later singleton turn, and three came with two candidates left. Local artifacts are in `outputs/wordle-shortlist-135m/`.

## Linear letter reward with gated annealing

This run started from the 135M base with board feedback and full games from turn one. It assigned 0.15 to yellow count divided by five, 0.25 to green count divided by five, and 0.60 to a strict solve. The letter reward used the best weighted guess once per game. The context was 1,024 tokens, with no cumulative input cap and 32 generated tokens per turn.

Training resumed from the saved optimizer and model at each 20-update boundary. The annealing gate required at least five mixed win/loss groups in each of two recent 50-group windows before the first weight change. It did not fire. The run completed 100 updates using 800 of 879 completed rollouts. There was one training solve at dispatch step 67 and zero truncated rollouts. Mean training reward was 0.052 in the first ten updates and 0.080 in the last ten. Local artifacts are in `outputs/wordle-linear-grpo-135m-100/`.

| Step | Strict pass@1 | Strict pass@4 | Correct next guess after singleton |
|---|---:|---:|---:|
| 20 | 0/80 | 0/20 | 0/47 |
| 40 | 0/80 | 0/20 | 0/67 |
| 60 | 1/80 | 1/20 | 0/72 |
| 80 | 1/80 | 1/20 | 0/70 |
| 100 | 1/80 | 1/20 | 0/70 |

Steps 60, 80, and 100 won the same word and seed with the same guess sequence. Five candidates remained before the winning guess. The earlier late-clue run scored zero on the same development games. The final benchmark stayed reserved.

### More weight on greens

A separate 100-update run restarted from the 135M base. Its initial weights were 0.05 yellow, 0.35 green, and 0.60 solve. It reused the previous linear run's game setup, 20-update checkpoints, annealing gate, and development words and seeds.

We compared next guesses across pairs of games with the same seed and previous guesses. The analysis requires the preceding guesses to be accepted and separates pairs with different feedback from pairs with identical feedback. This measures how often the model changes its guess when the visible clues differ.

The run used 800 of 901 completed rollouts, with one training solve at dispatch step 84 and zero truncated rollouts. Letter reward varied in 206 of 223 complete groups. The annealing gate stayed at the starting weights throughout. The step-100 checkpoint and metrics finalized before the launcher stalled during shutdown. We stopped the idle launcher and evaluated the saved checkpoints directly.

| Step | Strict pass@1 | Strict pass@4 | Correct next guess after singleton |
|---|---:|---:|---:|
| 20 | 1/80 | 1/20 | 0/62 |
| 40 | 0/80 | 0/20 | 0/59 |
| 60 | 1/80 | 1/20 | 0/64 |
| 80 | 0/80 | 0/20 | 0/59 |
| 100 | 0/80 | 0/20 | 0/56 |

At step 100, the next guess varied in 208/2,117 different-feedback pairs, versus 206/3,038 for the prior weights. On identical-feedback pairs, it also varied in 4/60 pairs, versus 0/130 before. The mix of comparable pairs differed across arms. The step-100 repeat rate rose from 1/479 to 52/465. Local artifacts are in `outputs/wordle-linear-green-grpo-135m-100/`.

### Candidate credit on the guess action

We started again from SmolLM2-135M and ran 100 GRPO updates on full games with board feedback and the fixed legal-guess grammar. The reward weights were 0.05 yellow, 0.15 green, 0.20 candidate selection, and 0.60 exact solve. Letter counts were divided by five and scored on the best guess. The first accepted guess among the 2–5 remaining answers earned the candidate bonus. The model saw the board and its own guesses.

GRPO centered the candidate bonus within rollouts that reached the same visible guess history in the same group of four. The centered value went to the sampled tokens of that guess. The letter and solve rewards kept their episode-level credit.

Training used 800 of 869 completed rollouts and had one solve at dispatch step 21. Three of 1,233 eligible guesses earned candidate bonuses. None shared a history with a zero-bonus guess in its group, so the centered bonus generated zero gradient. Replaying the earlier green-weighted run gave 0 hits across 1,297 eligible guesses. Mean raw reward rose from 0.0292 in the first ten dispatch steps to 0.0423 in the last ten, driven by green reward. Training recorded zero truncations.

| Step | Strict pass@1 | Strict pass@4 | Correct next guess after singleton |
|---|---:|---:|---:|
| 20 | 0/80 | 0/20 | 0/47 |
| 40 | 1/80 | 1/20 | 0/55 |
| 60 | 1/80 | 1/20 | 1/54 |
| 80 | 1/80 | 1/20 | 1/52 |
| 100 | 1/80 | 1/20 | 0/60 |

At step 100, repeated guesses fell to 0/479 from 52/465 in the prior run. The model picked an eligible candidate on 2/124 guesses, up from 0/117. Its next guess varied in 391/2,715 different-feedback pairs, versus 208/2,117 before. Checkpoints 60 and 80 solved the same word and seed. The final benchmark stayed reserved. Local artifacts are in `outputs/wordle-action-grpo-135m-100/`.

#### Fifty more updates

We resumed the model, optimizer, and curriculum from step 100. The reward weights, full games, rollout settings, and constant learning rate stayed fixed. Steps 101–150 used 400 of 428 completed rollouts. Training recorded one solve at dispatch step 121, zero truncations, and zero candidate hits in 634 eligible guesses. Mean raw reward was 0.0480 in steps 141–150, up from 0.0423 in steps 91–100.

| Step | Strict pass@1 | Strict pass@4 | Correct next guess after singleton |
|---|---:|---:|---:|
| 100 | 1/80 | 1/20 | 0/60 |
| 120 | 1/80 | 1/20 | 0/60 |
| 140 | 0/80 | 0/20 | 0/61 |
| 150 | 0/80 | 0/20 | 0/67 |

Step 120 repeated the step-100 win with the same game, seed, and guesses. By step 150, the model reached a one-answer state more often and still missed every immediate opportunity to solve it. The evaluation used the same 20 development games and four seeds. The training audit, comparison, and extended reward plot are in `outputs/wordle-action-grpo-135m-100/`.

#### Branching from the same late-game board

We sampled one next move at a time with the frozen step-150 policy. The 64 distinct board histories came from the last 50 training updates and excluded development and final benchmark secrets. We verified each prompt against its recorded history and reused the dictionary grammar and sampling settings. Each board received 16 independent samples. The first 4 and 8 samples served as smaller group sizes. The verifier counted an accepted guess as a hit if it was among the remaining answers.

| Answers remaining | Boards | Hits at 16 samples | Mixed hit/miss boards at 4, 8, and 16 samples |
|---|---:|---:|---:|
| 1 | 32 | 0/512 | 0/32 at each size |
| 2–5 | 32 | 0/512 | 0/32 at each size |

TextArena accepted 969 of 1,024 attempts. The median board had 16 distinct generated words. No group had a hit, so this pilot yielded no candidate or solve reward contrast for an optimizer update. Raw results are in `outputs/wordle-action-grpo-135m-100/branch-pilot.jsonl`.

#### Step-100 replication

We reran the original 100-update configuration from the SmolLM2-135M base in a new directory. Training took 5m 21s, used 800 of 868 completed rollouts, and recorded one solve and zero candidate hits in 1,196 eligible guesses. The original step-100 weights had been removed, so the replica used fresh rollouts.

We tested the replica on the same 64 board histories and seeds as the original step-150 branching pilot. At 16 guesses per board, each checkpoint produced 0/512 hits with one answer left and 0/512 with 2–5 answers left. Both had zero mixed groups at 4, 8, and 16 samples. The replica's artifacts are in `outputs/wordle-action-grpo-135m-100-replica/`.

#### Does top-k block singleton answers?

We used the 32 singleton training histories from the branching pilot. With frozen BF16 weights, we scored the tokenizer's default tokenization of the correct reply, including EOS, under the word grammar. This estimates one path's probability. The same reply can have alternative tokenizations. We then sampled 16 guesses per board with top-k disabled, using the same prompts, seeds, temperature, grammar, and output cap.

| Checkpoint | Default paths cut off at top-k 512 | Median default path probability without top-k | Correct guesses with top-k | Correct guesses without top-k |
|---|---:|---:|---:|---:|
| Step 100 replica | 17/32 | 0.0255% | 0/512 | 0/512 |
| Original step 150 | 16/32 | 0.0225% | 0/512 | 0/512 |

Removing top-k changed 193 of 1,024 sampled words and produced zero mixed hit/miss groups. The ablation used frozen checkpoints. Raw scores and samples are in `outputs/wordle-singleton-support/`.

#### Verifier-supervised ranking

We tuned the original step-150 checkpoint for 96 updates on 192 pairs from 80 training secrets. A pair shared the same singleton board. The verifier supplied the only clue-consistent answer, and the rejected guess was a legal word the policy had played that contradicted the board. The pairwise loss compared mean response-token log-probabilities.

On 66 fixed development boards, correct-over-rejected ranking rose from 37/66 to 58/66. The correct answer's mean token log-probability fell from −0.91 to −2.12. Under board-only sampling, the correct next guess rose from 0/528 to 4/528 across eight seeds per board, with hits on two boards for the same development word. The full-game evaluation rose from 0/80 to 3/80 wins, all on the same development word. Pass@4 rose from 0/20 to 1/20. First-guess accuracy after reaching a singleton rose from 0/67 to 2/74 in full games. The final benchmark stayed reserved.

Artifacts and the tuned export are in `outputs/wordle-verifier-ranking-pilot/`. We retained both GRPO endpoints and removed the replica's unused step-20, 40, 60, and 80 checkpoints.

#### Correct-answer likelihood plus ranking

We trained from the pretrained base and the step-100 GRPO replica using the same 192 pairs, minibatch order, tokenizer, and 96-update budget. The loss added the correct guess's mean token negative log-likelihood to 0.25 times the previous pairwise ranking loss.

| Initialization | Correct above rejected | Correct guess on fixed singleton boards | Full-game pass@1 | Full-game pass@4 |
|---|---:|---:|---:|---:|
| Pretrained base | 58/66 | 1/528 | 0/80 | 0/20 |
| Step-100 GRPO replica | 60/66 | 0/528 | 0/80 | 0/20 |

Mean correct-answer token log-probability improved from −0.928 to −0.880 from base and from −0.907 to −0.884 from step 100. The models still missed all first guesses after reaching a singleton in live games (0/62 and 0/71). The prior ranking-only pilot recorded 4/528 fixed singleton hits and 3/80 full-game wins, all on one word. It started from step 150, so that historical comparison changes both the initialization and the objective. Results and exports are in `outputs/wordle-verifier-nll-ranking/`.

#### Full answer-pool rank and clue swaps

We scored all 156 possible answers on each of the 66 fixed development singleton boards with frozen weights. We used mean log-probability over the default reply tokens including EOS. On 65 boards we also changed the secret, replayed the same prior guesses, and kept the board only if the new feedback isolated a different singleton. A preference flip requires both versions to prefer their own answer over the other's answer.

| Model | Correct rank 1 | Correct rank 1–5 | Median correct rank | Preference flips |
|---|---:|---:|---:|---:|
| Pretrained base | 0/66 | 0/66 | 75 | 1/65 |
| Base plus likelihood and ranking | 0/66 | 0/66 | 130.5 | 1/65 |
| Step-100 GRPO replica | 1/66 | 2/66 | 77.5 | 0/65 |
| Step 100 plus likelihood and ranking | 0/66 | 0/66 | 133.5 | 2/65 |
| Step 150 plus ranking only | 3/66 | 4/66 | 106 | 0/65 |

For the two likelihood-plus-ranking models, the original answer's score fell on 31/65 and 30/65 boards when the feedback ruled it out. Both models' typical rank worsened after tuning despite the improvement in correct-versus-recorded-miss comparisons. Artifacts are in `outputs/wordle-answer-rank-diagnostic/`.

#### Direct clue checking

We tuned the pretrained SmolLM2-135M base on 768 verifier-labeled examples for 192 updates. A fixed proposed word was shown with two versions of the same guesses. The model had to return 0 for a consistent word or the number of the first contradictory row. The development set contained 260 examples built from 65 feedback swaps and used separate secrets.

| Check | Pretrained base | After clue-checking training |
|---|---:|---:|
| Exact digit when decoding among labels | 118/260 | 120/260 |
| Valid or invalid verdict | 130/260 | 122/260 |
| Correct verdict on both versions for the same word | 0/130 | 11/130 |
| Correct row on invalid examples | 118/130 | 50/130 |

The tuned model only returned 0 or 1. It got 0/12 examples with a first contradiction on row 2. The development swaps were skewed toward first-row contradictions (118/130 invalid examples). Always returning 0 would score 130/260 on the exact-digit test. This pilot tested clue judgments with a proposed word in the prompt. Board-only generation was outside the evaluation.

We removed the two likelihood-plus-ranking exports and retained their results, the base model, both GRPO endpoints, and the ranking-only export. The clue-checking export and metrics are in `outputs/wordle-clue-checking-pilot/`.

#### Single-row feedback computation

The frozen base and clue checker received a legal guess and a proposed secret. Each output position was greedily decoded from G, Y, and X. The 480 development pairs used disjoint guesses and secrets from training. Each pair changed one guess letter and one verifier mark at the same position. The set was balanced across mark transitions, positions, and repeated-letter presence.

| Model | Exact rows | Exact rows with repeats | Both rows exact | Both changed marks correct |
|---|---:|---:|---:|---:|
| Pretrained base | 1/960 | 0/480 | 0/480 | 14/480 |
| Clue checker | 0/960 | 0/480 | 0/480 | 12/480 |
| Single-row SFT | 151/960 | 96/480 | 10/480 | 28/480 |
| Always gray | 110/960 | | 0/480 | 0/480 |

The SFT run started from the pretrained base and used 360 updates on 5,760 rows. Its outputs contained 4,646 gray, 154 green, and zero yellow marks. It correctly marked 3,315/3,328 gray positions and 131/674 green positions, with 0/798 yellow positions correct. The model improved over the baselines but did not reliably learn the feedback rule. Artifacts are in `outputs/wordle-single-row-feedback/`.

#### Single-position feedback and letter spacing

We trained the base model to predict one feedback mark for a numbered guess position. Each arm used the same 3,840 examples, balanced across marks and positions, and 240 updates. The spaced-letter arm changed only how the guess and secret were written in the prompt. Development guesses and secrets were disjoint from training.

| Model and input | Correct on balanced development rows | Yellow precision | Yellow recall | Both correct, letter membership | Both correct, duplicate allocation |
|---|---:|---:|---:|---:|---:|
| Frozen base, compact | 391/1,200 | 50/137 | 50/400 | 2/100 | 4/100 |
| Frozen base, spaced | 399/1,200 | 4/12 | 4/400 | 0/100 | 0/100 |
| Single-mark SFT, compact | 411/1,200 | 50/142 | 50/400 | 0/100 | 0/100 |
| Single-mark SFT, spaced | 482/1,200 | 364/1,016 | 364/400 | 0/100 | 0/100 |

Both matched probes held the queried letter and position fixed. The membership probe changed whether the secret contained the letter elsewhere. The duplicate probe held the secret fixed and changed one other guess letter, which consumed or freed an occurrence. The compact model never predicted gray on the balanced test. The spaced model predicted yellow on 1,016/1,200 examples. Neither model reliably changed from gray to yellow when the clues required it. Artifacts are in `outputs/wordle-single-mark-feedback/`.

#### Dolly English instruction warmup

We tuned the official SmolLM2-135M-Instruct weights on 889 short Dolly examples for two epochs and 224 updates. The filter kept classification, closed QA, and information-extraction examples with short answers. Data came from Databricks Dolly revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`. We held out 160 examples, deduplicated prompts and reference passages before splitting, and applied loss only to the assistant response.

| Metric | Starting Instruct | Epoch 2 |
|---|---:|---:|
| Held-out Dolly exact match | 7/160 | 24/160 |
| English answer-text choices | 16/45 | 21/45 |
| Strict free-form English short answers | 0/12 | 5/12 |
| Letter operations | 40/108 | 41/108 |
| Wordle feedback | 28/90 | 30/90 |

Epoch 1 scored 21/160 on held-out Dolly. We selected epoch 2 by exact match before running the matched transfer probes. The gain concentrated in English and answer formatting. Letter membership and counting were unchanged, and Wordle feedback remained at the three-choice chance rate. Native vLLM loaded the selected checkpoint and returned a valid chat response. Both exports and the matched results are in `outputs/wordle-english-dolly/`.

##### Identity retention after the Dolly warmup

A multi-turn chat mislabeled the tuned model as a food blogger and repeated the label. We audited all 889 training rows and found no occurrence of “blogger” or the quoted phrase. We then gave the frozen Instruct and epoch-2 checkpoints the same prompts on native vLLM. Each condition used one greedy completion and eight seeded samples at temperature 1.

Neither checkpoint said “blogger” on any of the 27 fresh or post-greeting trials per model. Both reproduced the food-blogger claim greedily when the prompt included the preceding incorrect assistant replies. Under sampling with that history, the original said “blogger” in 2/8 turns and the tuned checkpoint in 4/8. The comparison shows that both models can carry a false persona forward from conversation history. The small sample does not establish a training-induced increase. The Dolly selection metric did not cover identity or other multi-turn behavior. Prompts and raw outputs are in `outputs/wordle-english-dolly/identity-audit/`.

##### Full-game Wordle check after the Dolly warmup

We compared Dolly epoch 2 and its frozen Instruct starting checkpoint on the same 20 development secrets and four seeds. Both played from turn one on native vLLM with the fixed legal-guess grammar and board feedback. Both scored 0/80 pass@1 and 0/20 pass@4.

Dolly made exactly one accepted guess in every game, then repeated that opener twice and terminated on the repeated guess. The starting model accepted 148 guesses across 80 games, with 8/68 accepted post-feedback guesses fitting the clues. It also eventually terminated on repeats in all 80 games. The first next guess after a singleton was correct in 0/14 opportunities for the starting checkpoint and 0/6 for Dolly. The warmup's English gains did not transfer to full-game Wordle on this development set. Traces and scores are in `outputs/wordle-english-dolly-full-game/`.

##### Larger frozen Instruct control

We evaluated the official SmolLM2-1.7B-Instruct checkpoint at revision `31b70e2e869a7173562077fd711b654946d38674` on native vLLM. It used the same 243 forced-choice questions, 12 free-form English prompts, and 80 Wordle games as the 135M comparison. The tokenizers agreed on all 243 forced-choice prompts and 20 game openers.

| Metric | 135M Instruct | 135M Dolly epoch 2 | 1.7B Instruct |
|---|---:|---:|---:|
| English choices | 16/45 | 21/45 | 40/45 |
| Strict free-form English | 0/12 | 5/12 | 8/12 |
| Letter operations | 40/108 | 41/108 | 40/108 |
| Wordle mark choices | 28/90 | 30/90 | 26/90 |
| Full-game pass@1 | 0/80 | 0/80 | 0/80 |
| Correct first guess after a singleton | 0/14 | 0/6 | 0/28 |

The larger checkpoint made 267 accepted guesses and exhausted all six guesses in 22 games. It still made only eight clue-consistent accepted guesses after feedback. Better English performance coexisted with weak letter and Wordle results. This frozen-control comparison changes checkpoint size and pretraining history together. Results are in `outputs/wordle-stronger-control/`.

##### Find the positions of a letter

We ran one SFT epoch from the original 135M Instruct checkpoint. The 4,800 synthetic training examples balanced zero, one, and two matches and trained only on the position-list response. The two evaluation suites used unseen synthetic strings and legal Wordle words. The final benchmark words were excluded. Each matched pair held the query letter fixed and changed a single input letter.

| Held-out check | Starting Instruct | Position SFT |
|---|---:|---:|
| Exact list on synthetic strings | 0/600 | 576/600 |
| Exact list on legal words | 0/400 | 380/400 |
| Both sides correct on legal words, zero to one match | 0/100 | 94/100 |
| Both sides correct on legal words, one to two matches | 0/100 | 88/100 |

The checkpoint completed 300 updates. It recovered a letter's position set on unseen legal words, including many repeated-letter cases. This pilot did not test generation of Wordle color marks or gameplay. The model and results are in `outputs/wordle-letter-positions/`.

##### Transfer from letter positions to Wordle

We evaluated the 300-update position model with its weights frozen. It received the same five-mark prompts, answer-text choices, and full-game development words and seeds as the original Instruct checkpoint.

| Check | Original Instruct | Position SFT |
|---|---:|---:|
| Exact five-mark feedback | 1/960 | 1/960 |
| Both five-mark rows correct after one letter changes | 0/480 | 0/480 |
| Plain-English letter choices | 40/108 | 41/108 |
| Wordle single-mark choices | 28/90 | 29/90 |
| Full-game pass@1 | 0/80 | 0/80 |
| Correct next guess after singleton | 0/14 | 0/15 |

Accepted guesses increased from 148 to 172, and game terminations on repeated words fell from 80 to 61. Clue-consistent accepted guesses after feedback went from 8/68 to 6/92. Position-list generation had reached 380/400 on held-out legal words. It did not transfer to direct color prediction or gameplay in this test. Results are in `outputs/wordle-letter-positions-transfer/`.

##### Wordle feedback with verifier-supplied positions

We used the same held-out examples with and without the exact guess and secret positions for the queried letter. Both prompts showed the spaced words, query letter, and query position. The decoder selected from G, Y, and X. A deterministic position-set calculation matched all TextArena labels. The original Instruct and position-SFT weights stayed frozen.

| Check | Original Instruct, words | Original Instruct, lists | Position SFT, words | Position SFT, lists |
|---|---:|---:|---:|---:|
| Balanced single-mark accuracy | 390/1,200 | 388/1,200 | 400/1,200 | 402/1,200 |
| No repeated letters | 207/687 | 207/687 | 252/687 | 253/687 |
| At least one word has repeats | 183/513 | 181/513 | 148/513 | 149/513 |
| Both sides of membership pair correct | 0/100 | 0/100 | 1/100 | 1/100 |
| Both sides of duplicate-allocation pair correct | 0/100 | 0/100 | 0/100 | 0/100 |

With the lists supplied, the position-SFT model chose yellow on 1,198/1,200 balanced rows. The verifier lists removed the need to locate letters, and the tested model still failed to apply the color rule. Artifacts are in `outputs/wordle-position-oracle/`.

##### Learning colors from position lists without duplicates

We trained the position-finding checkpoint for 248 supervised updates on 1,980 examples. Each group kept the queried letter and guess position fixed across green, yellow, and gray. The secret list held the requested position, a different position, or no positions. We held out four query letters, one yellow-position combination per index, and two prompt templates.

| Check | Position checkpoint | Color SFT |
|---|---:|---:|
| Held-out synthetic marks | 141/360 | 360/360 |
| All three marks correct in each synthetic group | 0/120 | 120/120 |
| Marks under held-out wording | 40/120 | 95/120 |
| Wordle marks with exact lists and no repeats | 252/687 | 687/687 |
| Both sides of Wordle membership pairs | 1/100 | 100/100 |

After color training, exact position-list generation fell from 576/600 to 369/600 on synthetic strings and from 380/400 to 264/400 on legal words, using the prior evaluation. The color test supplies the position lists. Duplicate allocation and board-only gameplay were outside this training phase. Results are in `outputs/wordle-color-from-positions/`.

##### Duplicate allocation with position replay

We continued the no-duplicate color checkpoint for 480 supervised updates on a 3,840-example mixture. It included 1,920 duplicate-allocation examples, 1,290 position-finding examples, and 630 basic color examples. Gray duplicate examples always had the letter somewhere in the secret, so the model had to learn allocation rather than absence. We held out 126 duplicate position patterns and verified labels against TextArena.

| Check | Starting color SFT | Mixed SFT |
|---|---:|---:|
| Exact position lists on legal words | 260/400 | 395/400 |
| Basic colors with supplied positions | 687/687 | 687/687 |
| Marks when the queried letter repeats in either word | 139/168 | 158/168 |
| Both sides of a duplicate-allocation pair correct | 0/100 | 67/100 |

Both checkpoints used the same evaluation prompts. The repeated-letter tests supplied exact position lists. The model's ability to generate positions and then use its own lists was outside this evaluation. Artifacts are in `outputs/wordle-duplicate-allocation-mixed/`.

##### Composing position finding and Wordle feedback

We froze the mixed checkpoint. For each queried letter, it produced two position lists from the guess and proposed secret, then used those lists in a separate color prompt. It found 4,494/4,551 exact lists. We compared words alone, verifier lists, model lists, and the deterministic color rule applied to model lists.

| Held-out check | Words only | Verifier lists | Model lists | Rule on model lists |
|---|---:|---:|---:|---:|
| Correct single mark | 381/1,200 | 1,190/1,200 | 1,188/1,200 | 1,183/1,200 |
| Exact five-mark row | 1/960 | 909/960 | 906/960 | 911/960 |
| Both five-mark rows correct after one letter changes | 0/480 | 447/480 | 443/480 | 441/480 |
| Both sides of a duplicate-allocation pair correct | 0/100 | 69/100 | 66/100 | 97/100 |

The two-step model pipeline nearly matched its own verifier-list control. The largest remaining gap was duplicate allocation. Applying the deterministic rule to the same generated lists improved the paired duplicate test from 66/100 to 97/100. These were feedback computations for a given guess and proposed secret. The test did not measure secret inference or full games. Results are in `outputs/wordle-composed-feedback/`.

##### Inferring the secret with full-pool search

We tested the same frozen mixed checkpoint in 80 full development games. In the board-only arm it generated guesses directly. In the search arm a controller started from all 156 public TextArena answers. The model generated positions and predicted feedback for each guess and candidate secret. The controller chose the unplayed candidate with the fewest differences from the observed feedback. The actual secret was used by the game engine and for measurement.

| Method | Pass@1 | Pass@4 | Mean guesses in search games |
|---|---:|---:|---:|
| Board-only generation | 1/80 | 1/20 | |
| Search with model positions and model colors | 80/80 | 20/20 | 2.95 |
| Search with model positions and exact color rule | 80/80 | 20/20 | 2.90 |
| Search with exact TextArena feedback | 80/80 | 20/20 | 2.90 |

The three search arms used identical fixed openers per seed and the same tie breaking. The board-only arm generated its own opener and used the standard legal-guess grammar. The learned feedback predictor was sufficient for full-pool search on these development games. The board-only model still rarely solved a game. The final benchmark stayed reserved. Traces and summaries are in `outputs/wordle-learned-search/`.

##### Unassisted branching after skill training

The frozen mixed SFT checkpoint sampled 16 next guesses on each of the original 64 late training-board histories. Prompts, seeds, sampling settings, and the static legal-guess grammar matched the step-150 branching pilot. The model saw only visible Wordle feedback. It received no answer list, generated position lists, or search controller.

| Answers left | Step 150 candidate hits | Mixed SFT candidate hits | Mixed SFT accepted guesses fitting all clues |
|---|---:|---:|---:|
| One | 0/512 | 0/512 | 2/512 |
| Two to five | 0/512 | 0/512 | 0/512 |

The two clue-consistent guesses were legal words outside the environment's answer pool. The earlier step-150 checkpoint likewise produced two accepted clue-consistent guesses outside the pool, one in each group. The mixed checkpoint yielded no hit/miss contrast for the candidate or exact-solve reward at group sizes 4, 8, or 16. It made 781 accepted guesses, versus 969 for step 150. The raw traces and verifier audit are in `outputs/wordle-mixed-board-branching/`.
