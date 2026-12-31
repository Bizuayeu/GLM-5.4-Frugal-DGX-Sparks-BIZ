# Validation: how the answers were checked, and what they were

[日本語](validation.ja.md)

The engine's answers here come from one set of three GB10s, between 26 and 31 December 2026, on the development branches of that week. The reference ran on a fourth. The answers are greedy and one conversation at a time unless a line says otherwise.

## The yardstick

The published MXFP8 release does not fit three GB10s, so there is no "original" to run beside this one. Instead, a [numpy program](https://github.com/Bizuayeu/TensorFold/tree/glm54-reference) runs the BF16 release layer by layer, straight from the model's definition, and keeps its 20 best tokens for every row. The engine is then asked for its probabilities on the same text.

- **KL** compares the two, row by row, over those 20 tokens and one bucket for all the rest. The true KL is a little higher.
- **Zero is not the target.** This model amplifies rounding. The same program in float64 and in float32 already differs from itself by a KL of 0.0097 on the Japanese text, with the same best token on 96% of the rows.
- **±** is a standard error over blocks of 64 rows, since neighbouring rows are not independent.
- Where a comparison has a pass line, the line was written down before the run. One was missed: with a 4-bit cache, the numpy program differed from its BF16 run by a KL of 0.0282, and the line was 0.025. That line had not allowed for the 0.0097 that rounding alone gives. We went on, and measured the cache again on the machines, below.

## The weights

The published pack with this recipe's settings, the 4.5-bit cache included:

| Text | Rows | KL | Same best token | NLL here | NLL of the reference |
|---|---|---|---|---|---|
| Zig code | 4,095 | 0.0185 | 96.2% | 0.6245 | 0.6283 |
| English, WikiText-2 | 4,095 | 0.1069 | 93.9% | 0.3274 | 0.2475 |
| Japanese prose | 4,095 | 0.0422 | 90.5% | 1.4338 | 1.4357 |
| A made-up table, then questions about it | 3,873 | 0.0092 | 79.2% | 1.3543 | 1.3463 |
| **All** | 16,158 | **0.0447** | | | |

The English text is the weak spot. The model seems to know it by heart (NLL 0.25), and part of that is lost. The expert allocation was chosen on these same four texts, so other texts may lose a little more. An earlier run, with a BF16 cache and `o_proj` still in MXFP8, gave 0.0464.

**`o_proj` at 6.0 bits** changes nothing we can see. Against the answers with a BF16 `o_proj`, over 48,000 rows, it gives a KL of 0.0091, and the MXFP8 one 0.0096. With the 4.5-bit cache on top, the two give 0.0099 and 0.0101.

## The cache

The 4.5-bit cache is part of this recipe's design, so what counts is the distance from the original model. The four short texts above, against the reference, on the same build with nothing but the cache changed. That was a test build of 30 December. The engine this recipe locks computes the cache the same way. It differs in what a NaN or an infinity does, in running a prompt's experts in one pass instead of four, and in how rows and weights travel. The last two changed no letter of the answers they were tried on ([speed](speed.md#what-helped)).

| Text | 4.5 bits (used) | BF16 | Difference |
|---|---|---|---|
| Zig code | 0.0185 | 0.0182 | +0.0003 ± 0.0005 |
| English, WikiText-2 | 0.1069 | 0.1229 | −0.0160 ± 0.0068 |
| Japanese prose | 0.0422 | 0.0389 | +0.0033 ± 0.0010 |
| The table and its questions | 0.0092 | 0.0088 | +0.0004 ± 0.0002 |
| **All** | **0.0447** | **0.0477** | −0.0030 ± 0.0018 |

Over all rows the two are about as close. That average leans on the English text. The other three are a little further from the original with the 4.5-bit cache, and for Japanese the step is more than three standard errors. So do not read the lower average as a gain. Steps of this size also come from elsewhere: a new `o_proj` and a newer build moved the BF16 figure from 0.0464 to 0.0477 (+0.0013 ± 0.0017).

The two caches can also be compared with each other. The 4.5-bit one stores 360 bytes a row instead of 1,152, and how those bytes are used decides how far it lies from the BF16 one. Three long texts (code, English, Japanese; 16,000 rows each):

| Added, one at a time | KL | Change |
|---|---|---|
| Latents in FP4, keys in E4M3 | 0.0166 | |
| Latents in TFQ v6 at 4.5 bits | 0.0144 | −0.0022 ± 0.0003 |
| The newest 64 rows read in BF16 | 0.0109 | −0.0035 ± 0.0002 |
| **RoPE and index keys in int8 (used)** | **0.0097** | −0.0012 ± 0.0002 |

- The difference does not grow with the position inside those 16,000 rows. Longer texts were not measured this way.
- **Dividing the cache over the three machines changes no answer.** Every row of a 14,000-token text has the same probabilities, bit for bit, divided or not. That was measured with BF16 rows and with FP4 rows; the 4.5-bit form exists only divided.

## Speculation

Drafting may only change the speed. With DFlash2 at 4 bits, eight short chats of up to 384 tokens are the same text as without drafts. So are the 96 tokens after prompts of 32,000 and 128,000, and two whole answers to the combining questions below, one after 957 tokens and one after a million.

## Going on with a conversation

Keeping a conversation may only change the wait. Ten messages that went on from the kept cache gave the same text as the same request read from the start: eight on a test build with the same change, two on the engine before this one. The longest had 85,333 tokens, and three of the ten used drafts. At a million tokens this has not been compared: two follow-up questions were answered from the kept cache, but not also from the start.

## A million tokens

**Finding facts.** Twelve notes of the kind "object X is in room N" are hidden at even distances in source code and documentation. The question asks for 14 objects, two of which are nowhere in the text; the right answer for those is "none".

| Prompt | Right | First token after | Prompt speed | Decode |
|---|---|---|---|---|
| 30,000 | 14 of 14 | 2 min 28 s | 203 tok/s | 9.0 tok/s |
| 250,000 | 14 of 14 | 24 min | 174 | 8.7 |
| 500,000 | 14 of 14 | 55 min | 151 | 8.6 |
| **1,000,000** | **14 of 14** | 2 h 23 min | 116 | 8.0 |

The notes stand out from the text around them, so this is an easy test. The keys were still in E4M3 for it.

**Combining facts.** Each question needs three notes from different thirds of the text: who took the object, where that person works, and the number on that building's door. A prompt holds 16 questions. In three of them one note is missing, and "none" is right.

| Prompt | BF16 cache | 4.5-bit cache | 6.0-bit cache |
|---|---|---|---|
| About 1,000 (two prompts) | 16, 16 | 16, 16 | 16, 16 |
| 100,000 (two) | 15, 15 | 16, 15 | 16, 15 |
| 300,000 (two) | 4, 13 | 11, 14 | 2, not run |
| 1,000,000 (one) | does not fit | 12¹, 11² | 10 |

¹ With the int8 keys this recipe uses. The other 4.5-bit and 6.0-bit runs had E4M3 keys.<br>
² On the engine and settings of this recipe, with drafts. Three things differ from the run with 12: the build, `o_proj` (TFQ v6 at 6.0 bits here, MXFP8 there), and the way of asking (as a chat, which adds eight tokens). With 16 questions, a difference of one is within the spread to expect. Against the run with 12, one wrong answer turned right and two right ones wrong: a name left out of the list, and a wrong number for the right person and building. The engine before this one and this version's gave the same answer, letter for letter.

- **Answers get worse between 100,000 and 300,000 tokens**, with a BF16 cache too. Finer rows do not bring them back. Nothing here says that the 4.5-bit cache is the cause.
- **A low score need not mean that the facts were not found.** On the first 300,000-token prompt, the 6.0-bit run collected the people, the buildings and the numbers in its reasoning, then answered "none" to 15 of 16. The BF16 run answered "none" to nine.
- **Asked one question at a time** from the same kept million tokens, it got 9 of 16 as scored, and a tenth was right but for a word in front. Three questions it had answered in the list went wrong, two it had missed went right. So the way of asking alone moves the score by a question or two.
- **11 against 12 does not rank the two builds.** At seven right in ten, chance alone moves 16 questions by about 1.8 (one standard deviation). Given the same input, without drafts and with `o_proj` in MXFP8, the build of that run and the engine before this one gave the same answer, letter for letter, at 957 tokens and at 100,000. At a million this has not been compared, nor have `o_proj` and the way of asking been tried one at a time.
- **Three of the four misses in the run with 12** are questions with a missing note, answered from another note with a similar name.
- One greedy run each. Do not rank the caches by this table.

**With drafts.** The same million-token prompt gave the same text, letter for letter, at 20.8 tok/s instead of 8.0. The answer is a list in a fixed form, and 91% of the drafts landed. Ordinary chat lands about 80%, so expect less.

## Run them yourself

[`results/`](../results/) holds the answers behind the two tables above, word for word. [`validate/long_prompt.py`](../validate/long_prompt.py) grades them, and makes the same questions again:

```bash
pip install tokenizers
python validate/long_prompt.py build chains 100000 1 --tokenizer ~/models/GLM-5.4-TFQ6-3.2bpw-A8/tokenizer.json --text state/build/tensorfold -o /tmp/chains.json
python validate/long_prompt.py ask http://127.0.0.1:8080 /tmp/chains.json -o /tmp/answer.json
```

A seed fixes the notes, the questions and the answers. The text around them comes from the folder you name, ours from TensorFold's sources of 27 December, so your prompt is not ours token for token. Start with 30,000 tokens; a million take about an hour and a half.

## What was not checked

- Coding and reasoning benchmarks, and the quality of long summaries.
- The loss of zai-org's MXFP8 release on the same texts.
- Images and video.
- Speculation in ordinary conversation at the far end of a long context.
