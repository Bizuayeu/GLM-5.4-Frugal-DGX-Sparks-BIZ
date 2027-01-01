# Speed: what a token costs, and what made it cheaper

[日本語](speed.ja.md)

All figures are from three GB10s joined in a ring, one conversation at a time, greedy unless a line says otherwise.

## What to expect

| | Prompt | Decode, no drafts | Decode with DFlash 2 |
|---|---|---|---|
| Short prompts | | 10.2 tok/s | 17 to 18 tok/s in chat¹ |
| After 32,000 tokens | 207 tok/s | 9.0 | depends on the text |
| After 128,000 tokens² | 192 | 8.7 | depends on the text |
| After 85,000 tokens | 259 and 265 on 0.1.4's engine, 261 on 0.1.6's, **262** on this one | | depends on the text |
| After 1,000,000 tokens | 116 to 119; 193 on 0.1.4's engine, **204** on 0.1.6's³ | 8.0 | 20.8 and 22.6 on answers in list form |

¹ Eight chats of 384 tokens each, all tokens over all seconds, the wait for the first token included, thinking at `max`: 17.9 in two launches with this recipe's settings, from 15.8 (everyday advice) to 24.3 (worked arithmetic). One machine lowered its clock during the last two chats of the second launch. An undivided BF16 cache gave 20.3, but it leaves no room for a long context. Two later launches gave 17.0 ([below](#at-high-and-with-sparkdash)) and 17.7. All this was on 0.1.3's engine. 0.1.4's wrote four such chats at the same speed, within half a per cent, 0.1.6's wrote them 1 to 3% faster than that, and this version's engine wrote four chats 3 to 6% faster than 0.1.6's, one launch each.

² One machine lowered its clock during this run. The rows for 32,000 and 128,000 tokens were measured with room for 135,168 tokens and E4M3 keys; with room for a million, 32,000 tokens gave 204 and 8.85 tok/s. The prompt speeds that name no engine are from before three of the changes [below](#what-helped); the engine this recipe locks reads faster.

³ One run on each engine: 1,000,008 tokens in 4,910 s on 0.1.6's (a commit before its release, when [new text](memory.md#what-was-cut-and-what-it-cost) still took 3 to 4% longer), 5,187 s on 0.1.4's, 7,030 s on 0.1.3's and 8,422 s on an earlier build. They were not equally hot. On 0.1.6's one machine ran at 2,000 MHz instead of 2,200 from the sixth minute on, and a second after half an hour. Clocks went down in the other runs too, at other times.

- **Reading is the long part.** 4,246 tokens take 16 seconds, 85,000 about five and a half minutes, a million 1 h 22 min. The next message in the same conversation reads only what is new, [below](#the-next-message).
- **Longer prompts read more slowly.** Part of the time grows with the square of the length: about 25 of the 86 minutes that a million tokens took on 0.1.4's engine, and 56 of 117 on 0.1.3's. That is worked out from the times at 85,199 and 1,000,008 tokens.
- **Drafts help most where the text is predictable.** By kind of chat, a round kept from 5.4 tokens (worked arithmetic) down to 2.5 (everyday advice), with DFlash 2 at 4 bits.

### At `high`, and with SparkDash

`high` is what a request gets when it names no effort. These two launches, on 31 December, were asked from another machine through SSH tunnels, which costs about 1%.

| The eight chats¹ | `max` | `high` |
|---|---|---|
| `max` first | 17.0 | 16.4 |
| Again, `high` first, after heat had lowered one machine's clock | 14.5 | 15.0 |

So the effort made no clear difference to the speed. At `max` the texts were those of the two launches at 17.9; why this one was slower we cannot say. That night the same engine gave 17.7, asked on rank 0 itself.

[SparkDash](https://github.com/MiaAI-Lab/sparkDash) 2.95.0, on 0.1.3 as released: one conversation, 400 tokens at temperature 1, the median of three.

| | |
|---|---|
| Prose | 17.1 tok/s (16.6 to 18.1) |
| JSON | 23.6 tok/s (22.1 to 24.7) |
| First token of a 4,126-token prompt | 15.5 s, or 266 prompt tokens a second |
| First token of a 16,416-token prompt | 62.4 s, or 263 a second. One machine's clock went down during these |

## The next message

The engine keeps the last conversation in place (`PROMPT_CACHE_GIB=0.5`). From the request to the end of a short reply, one launch:

| Conversation | Read from the start | Going on |
|---|---|---|
| 8,473 tokens | 52.2 s | 12.7 s |
| 85,333 tokens | 487.5 s | 18.3 s |

At a million tokens, on 0.1.6's engine, the first word of the next reply came after 10.7 s, and after 10.4 s for the message after that. Reading from the start had taken 1 h 22 min.

An agent that sends its whole history every time gains most. One coding task (mini-swe-agent, `high`, the default temperature of 1) took 35 requests and 24 minutes, and its longest prompt was 33,163 tokens. Of all the prompt tokens it sent, 91% were still in place. It wrote at 10.6 tok/s, slower than the short chats; for the last 15 minutes one machine ran at a lower clock.

The table is from a test build that still read a prompt's experts in four passes, and that long read was a slow one: another of the same length took 431 s. On 0.1.4's engine, 85,199 tokens took 321 and 329 s, and the first word of the next message's reply came after 6.1 s. On 0.1.6's they took 326 s, on this one 325 s.

- **It goes on from a multiple of 2,048 tokens,** so up to 2,047 old tokens are read again with the new ones. A conversation shorter than that is read whole.
- **One conversation is kept.** After another one, a short conversation came back from a small copy, once. Expect a long one to be read from the start.
- **What came before must be the same.** A client that edits or drops earlier messages makes the engine read again from there. Only chat requests are kept, not `/v1/completions`.

## What a token is made of

One pass for one token, short context, no drafts. These parts were timed with an undivided BF16 cache, where a token takes about 86 ms; with this recipe's cache it takes about 98.

| Part | ms |
|---|---|
| Routed experts | 28.6 |
| Attention: projections before it | 14.4 to 15.0 |
| Attention itself | 7.1 to 7.5 |
| Attention: projections after it, mostly `o_proj` | 17.9 |
| Sums between the machines | 7.3 |
| Routers, head, index, dense layers and the rest | about 10 |

The time is spent reading weights, about 9 GB a token on each machine, so whatever makes the weights smaller or the reading steadier helps. With the same BF16 cache, a pass that checks several drafted tokens costs 110 ms for two, 128 for three, 145 for four, 180 for five and 232 for eight.

## What helped

Each row is that one change, in and out, on this model. The two RDMA rows are exceptions: the builds for the cache rows also differ in how the weights are loaded, those for the small sums in how prompts are read.

| Change | Effect | Launches each way | Where it is |
|---|---|---|---|
| Send a prompt's cache rows over RDMA, in pieces | prompts +36% at a million tokens (7,030 to 5,187 s), +3% at 85,199 (335 to 325 s), the same text | 1; 2 at 85,199 | this recipe's engine, with `TF_ROCE=1` |
| Fetch the cache rows for the next layers while these compute | prompts +6% at a million tokens (5,187 to 4,910 s), the same text; +6 and +7% at 85,199 when made to fetch what a million needs, otherwise none we can see there; 0.34 GiB more on each machine | 1; 2 at 85,199 | this recipe's engine, `TF_GLM_KV_AHEAD=1` |
| Read the experts' files on several threads, past the page cache | a start in 108 s, not 368 | 2 | `main` ([#12799](https://github.com/ashhart/TensorFold/pull/12799)) |
| Run a prompt chunk's experts in one pass, not four | prompts +26% at 85,199 tokens (412.6 to 326.6 s, with the engine's timers on), the same text | 1 | `main` ([#12673](https://github.com/ashhart/TensorFold/pull/12673)) |
| Quantize an expert's input once a prompt chunk, not once a launch | prompts +14 to 16% | 2 | TensorFold `main` ([#12232](https://github.com/ashhart/TensorFold/pull/12232)) |
| Check 2 to 8 drafted tokens with the kernels for one | chats with drafts +14% | 2 | `main` ([#12230](https://github.com/ashhart/TensorFold/pull/12230)) |
| Run an expert's gate and up matrices side by side | decode without drafts +10% | 2 | `main` ([#12229](https://github.com/ashhart/TensorFold/pull/12229)) |
| DFlash 2 at 4 bits instead of the model's MTP layer | chats +19% (17.1 against 14.4 tok/s) | 2 and 1 | this recipe's engine |
| Read the next weights ahead into the GPU's cache, at two places in a layer | chats with drafts +2.6% (17.4 to 17.9 tok/s), the same text | 2 | this recipe's engine, on by default |
| At a temperature, draw the drafts at the same one | chats at temperature 1 +3%, the same text | 2 and 1 | `TF_GLM_DRAFT_NOISE=1` |
| Two attention matrices divided over the machines | 4 ms a token less | 1 | `main` ([#11809](https://github.com/ashhart/TensorFold/pull/11809)), `TF_GLM_DSA_COLUMNS=1` |
| Small sums over RDMA | the divided cache adds 18 ms a token, not 34 | 1 | `TF_ROCE=1` |
| `o_proj` in TFQ v6 at 6.0 bits | decode without drafts +3%, none with | 2 | `main` ([#12376](https://github.com/ashhart/TensorFold/pull/12376)) |

## What did not

- **Gathering four layers' cache rows in one exchange.** Exchanges a token fell from 106 to about 20, and the speed stayed where it was. The time went into the exchanges themselves, not their number; `TF_ROCE=1` was the answer.
- **Several people at once on three machines.** With an undivided cache, four chats at the same time gave 20.0 to 20.1 tok/s in all, what one gives alone: the engine takes a looped model's streams in turn. Computing them together (`TF_GLM_SHARED=1`) gave 28.6 to 28.9. The divided cache can do neither, and an undivided one leaves no room for a long context. Three machines are for one person. For more, use four.
- **Draft lengths by times measured at the start** (`TF_GLM_PRICED_WINDOWS=1`). Chats ran 2% slower: it drafts further, and 68% of the drafts landed instead of 80%.
- **Wider copying of earlier text as drafts** (`TF_GLM_COPIES=1`). Two launches each way, the same text. Six tasks that hand back a given text with small changes ran at 28.4 and 28.7 tok/s with it, 28.6 and 28.6 without. Eight chats ran at 17.5 and 17.7 with it, 17.6 and 17.9 without.
- **Finer cache rows.** 6.0 bits a value instead of 4.5 answered no better at a million tokens ([validation](validation.md#a-million-tokens)).

## Heat

A long prompt is an hour and a half of full load without a break. In an earlier million-token run the hottest sensor reached 94.5 °C, and two of the three machines ran at a lower clock (2,000 instead of 2,200 MHz) nearly all the way. We cap the GPU clock at 2,200 MHz before long runs. GB10s have switched themselves off under loads like this; the [host tools of our GLM-5.3-Flash recipe](https://github.com/Bizuayeu/GLM-5.3-Flash-DGX-Sparks-BIZ/tree/main/host) set the cap and keep a record.
