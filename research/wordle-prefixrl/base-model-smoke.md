# SmolLM2-135M base model smoke test

On November 27, 2026, native vLLM served `HuggingFaceTB/SmolLM2-135M` directly from Hugging Face at `127.0.0.1:8000`. The live model endpoint and cached weight hash confirmed the raw base checkpoint. Each line entered in `vllm complete` was a separate text-completion request.

## First completion session

```sh
/home/pradheep/.venv/bin/vllm complete \
  --url http://127.0.0.1:8000/v1 \
  --model-name HuggingFaceTB/SmolLM2-135M \
  --max-tokens 64
```

```text
> hi
 castle entrance to the palace, the master diverges from the plan and instructs the crew to free old wounded prisoners from the courtyard, but the captain and nurse hail a fight at the portal entrance. Ten heirs from an Arabian tribe mount a horse and defeat the wild men.

Hisbeheadress point-
> who are you
?"
And Louis asked innocently: "Greetings, Charles. Are you with us?" Louis nodded gratefully, but looked down, and when he gazed carefully on her he turned away, quite astonished.
After a minute Hélène looked up and stooped, and in her
> what the fuck
 makes your side happy somewhere down below? Or hostile? Let me wear this Armadillo Reproduction like a damned baddie...

  • Ireland: The Irish are a fascinating people not a very hospitable one. The media, with their first fruits, is what has failed them and frightened them. Better
```

## Second completion session

```sh
/home/pradheep/.venv/bin/vllm complete \
  --url http://127.0.0.1:8000/v1 \
  --model-name HuggingFaceTB/SmolLM2-135M
```

```text
> hi
 finite realizer of Ann is Jake Tenter and Andrei Linde. In
> hello
, setImgBlock["buttonStatesSet": 40]
}
> what the fuck
, really?
1galibre3 said...

I wasn't
```

Both commands emitted `argument 'url' is deprecated`. The model endpoint and completion requests worked.

## Controlled follow-up

On the same running server, a direct request to `/v1/completions` set `temperature=0` and `max_tokens=20`. The first generated tokens were:

| Prompt | Output begins with |
|---|---|
| `hi` | `, and the` followed by a reference to the Sacred Book of the Dead |
| `who are you` | `?` followed by repetitions of “I am a man.” |
| `The capital of France is` | ` the capital of the country.` |
| `Question: What is the capital of France?\nAnswer:` | ` Paris.` |
| `The opposite of hot is` | ` cold.` |

Brief conversational fragments gave the base model little context for selecting a continuation. The structured examples show that its output can be useful and sensitive to framing, though the few probes do not measure general language quality. The prompts are independent and the server is using the expected raw model.

On the separate Instruct server at port 18149, fresh single-turn chat requests with `temperature=0` produced a self-introduction as SmolLM on “Who are you?” and “The capital of France is Paris.” on “What is the capital of France?”. Both servers were left running.

## Checkpoint provenance

The earlier local export at `outputs/wordle-prefixrl-135m-inspect/model` has SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`, which matches the official Instruct weights. The raw base weights served here have SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`. Experiments initialized from that local export started from the published Instruct checkpoint. In those notes, “base” meant the starting checkpoint before Wordle-specific updates.

[Base checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

## Matched language and decode checks

We evaluated both official checkpoints on native vLLM and the Tiny-PRL decode setup. Native Instruct loaded the Hugging Face repository directly. The original Tiny-PRL Instruct service loaded a byte-identical local export. Both Instruct tokenizers produced the same token IDs for all comparison prompts. For the raw base comparison, Tiny-PRL used the exact Hugging Face snapshot that native vLLM cached. Its startup log confirmed the 135M decode backend was installed.

Each server received 45 short English comprehension questions, 108 plain-English letter questions, and 90 Wordle mark questions, with greedy decoding. We ran separate forced-choice tests using option letters and using the answer text. Raw base used question-and-answer completion prompts. Instruct used chat prompts. Accuracy under the answer-text protocol follows.

| Checkpoint | Server | English comprehension | Letter indexing, membership, and counting | Wordle feedback |
|---|---|---:|---:|---:|
| Instruct | Native vLLM | 16/45 | 40/108 | 28/90 |
| Instruct | Tiny-PRL decode | 18/45 | 40/108 | 28/90 |
| Raw base | Native vLLM | 16/45 | 39/108 | 31/90 |
| Raw base | Tiny-PRL decode | 12/45 | 39/108 | 31/90 |

The raw base servers agreed on all 198 letter and Wordle answers in the answer-text run. The Instruct servers agreed on all 108 letter answers and 86/90 Wordle answers. All four arms scored near the chance reference on these structured tests. A separate free-form check used 12 English prompts with strict short-answer formatting. Each server frequently added prose or repeated the question, including when it gave a correct answer in a sentence. The setup check established model provenance and behavioral agreement on these prompts, with no test of numerical kernel equivalence.

Raw prompts, predictions, and comparisons are in `outputs/wordle-language-ladder/`.
