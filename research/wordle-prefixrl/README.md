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
