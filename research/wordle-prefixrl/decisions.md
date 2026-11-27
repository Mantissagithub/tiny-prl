# Wordle experiment decisions

The goal is to get SmolLM2-135M to use Wordle feedback during play. The experiment separates legal formatting, clue consistency, and exact solves. Later runs use 80 training secrets, 20 development secrets, and a separate 20-word final benchmark. Development full-game scores use four seeds per word. Pass@1 counts wins across 80 attempts. Pass@4 counts words solved at least once.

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

## Next decision

Measure **single-row feedback computation** first. Give the model a legal guess and a proposed secret, and ask it to produce the five exact TextArena color marks. This tests whether the model can apply the letter and position rules before it has to combine clues, choose a word, or play a full game.

1. Evaluate the pretrained base and the existing clue checker on held-out guess–secret pairs. Balance the evaluated mark positions and include repeated-letter cases separately. Add matched examples where a letter change switches a known color. Report exact five-mark accuracy and accuracy on both sides of the matched change.
2. If the baseline is weak, run one supervised pilot with balanced single-row labels from the TextArena verifier. Compare against the frozen baseline on the same pairs and repeat cases.
3. Move to multi-row consistency only after the single-row pilot improves both metrics. Balance where the first contradiction occurs across the available rows. Recheck board-only next-guess accuracy across distinct held-out words before spending another budget on GRPO.

[Existing checked-in experiment history](README.md) · [Verified PrefixRL dataset](https://huggingface.co/datasets/Pradheep1647/wordle-prefixrl-dsv4.1flash)
