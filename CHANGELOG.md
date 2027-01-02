# Changelog

## 0.1.9

- `cluster.sh`'s `check` goes on to the other machines after one that differs from rank 0. It ended there, so a second machine that differed, or had too little memory free, showed only in the next run. What it said of the first one was right, and so was its exit status. `start` makes the same check and did look at all three.
- Nothing else changes: the engine and the settings are those of 0.1.8, so there is nothing to build again. Only the machine you run `cluster.sh` from needs the new file.

## 0.1.8

- The README says that this recipe is experimental, and why: a million tokens on three machines need a cache that TensorFold does not take, so the engine stays our own branch. Only the README changes. The engine, the scripts and the settings are those of 0.1.7, so there is nothing to build again.

## 0.1.7

- **The GPU no longer reads the token table's file itself.** That table turns each token of the text into numbers, and the recipe leaves it in its file (`TF_GLM_EMBED_FILE=1`). On a GB10, a GPU that reads a file's pages straight from the system's memory can rarely get another page's bytes. [NVIDIA has known since December](https://forums.developer.nvidia.com/t/gb10-dgx-spark-gpu-reads-of-an-ext4-file-mapping-through-ats-sometimes-return-another-pages-bytes-when-the-access-has-to-fault/391122), and we have seen no fix yet. We met it in a development engine, never in a release of this recipe, where it changed replies of GLM-5.3-Flash.
- **Up to 0.1.6 we know of no wrong read, but cannot rule one out.** It takes pages that the system holds in pieces of 64 KiB or more. Up to 0.1.6 the engine told the system to read single pages of 4 KiB (`MADV_RANDOM`), and on our machines the table was out of memory at every start, so its pages came in singly. Our test texts were the same to the letter on every version we compared. Now the CPU copies the rows each pass needs and sends them to the GPU.
- The engine is newer, so it needs a new build. It reads the whole table once, as the last step of a start, and the table then stays in memory as long as the system has room. Here, this version's engine wrote four chats 3 to 6% faster than 0.1.6's, one launch each.
- The README and the cache page say what TensorFold has decided: it [does not take the 4.5-bit cache](https://github.com/ashhart/TensorFold/pull/12453#issuecomment-8282376242). Nothing changes in this recipe, which runs its own branch. #12724 and #12799 are in `main`.
- The speed, memory and validation pages say 0.1.6's engine where a figure was taken on that one and not again.

## 0.1.6

- The engine is seven commits newer, so it needs a new build. It fetches the cache rows a prompt's next layers need while the current ones compute (`TF_GLM_KV_AHEAD=1`). A million tokens were read in 1 h 22 min instead of 1 h 26 min, one run each and not equally hot, with the same answers to the letter. That run was made a commit earlier, before the next change. At 85,199 tokens there is no gain we can see: 326 s, against 321 and 329.
- That takes 0.34 GiB more on each machine. The least free memory in the million-token run was 3.53 GiB, and `serve.sh` stops the engine below 3. `TF_GLM_KV_AHEAD=0` gives the memory back.
- Text read for the first time no longer takes 3 to 4% longer (measured at 24,576 tokens) with the token table left in its file (`TF_GLM_EMBED_FILE=1`, as the recipe has always set it). The GPU had waited for each page of new rows.
- The engine itself now refuses more than one conversation while the cache is divided, as `serve.sh` has since 0.1.5.
- `cluster.sh` asks for 116 GiB before a start with the full context, not 115.
- The pages name the engine a figure was measured on by its version.

## 0.1.5

- `serve.sh` refuses a `PARALLEL` other than 1 while the cache is divided. The engine does not, and it mixes conversations: opened for 28 of them and asked two questions at the same time, it gave one the other's answer and reported no error. The recipe has always set 1, so this happens only if you changed it.
- `serve.sh` also refuses `--parallel` among the arguments you add, which went past the setting.
- The cache and speed pages say that the divided cache is for one conversation at a time, whatever the setting.

## 0.1.4

- The engine is three commits newer. A prompt's cache rows go between the machines over RDMA in pieces, and the experts' files are read on several threads. A million tokens are read in 1 h 26 min instead of 1 h 57 min, the next message's first word comes after 11 seconds instead of 17, and a start takes about two minutes instead of six. The answers we compared, one of them after a million tokens, are the same to the letter.
- `cluster.sh start` and `status` find a server that listens beyond loopback. With `HOST` and `API_KEY_FILE` set, as SETUP suggests, `start` waited half an hour and then failed although the server was up.
- `cluster.sh status` no longer counts one rank as two now and then.
- `serve.sh` refuses an API key file that is missing, or that other users can read, before the load instead of after it.
- SETUP explains the two settings, and `validate/long_prompt.py ask` takes the key with `--key-file`.
- Dividing the cache over three machines is now in TensorFold's `main`, and so is running a prompt's experts in one pass.

## 0.1.3

- A request that names no `reasoning_effort` now gets `high`: a new setting, `REASONING_EFFORT` in `config/tp3.env`. Until now it got `max`, the model's own default. The eight chats on the speed page named none, so they ran at `max`; the page says so now. A third launch gave 17.0 tok/s at `max` and 16.4 at `high`, so the README says 17 to 18 where it said about 18.
- The speed page has SparkDash's figures for this version, started as it is on the three machines: 17.1 tok/s for prose and 23.6 for JSON.
- The speed page has one coding task worked through by an agent: 35 requests, 91% of the prompt tokens still in place from the request before.
- A request that names no `max_tokens` may now get 32,768 tokens, thoughts included: `MAX_TOKENS` in the same file. The engine's own default, 4,096, applied until now.
- The README no longer says "one run each" of the two builds that answered the million-token questions. The earlier one ran them twice.

## 0.1.2

- A prompt of a million tokens was read to the end with this recipe's engine and settings: 1 h 57 min, with 3.84 GiB free at the least. The next message's first word came after 17 seconds. The speed, memory and validation pages have the figures, among them 11 of 16 on the combining questions, where an earlier build got 12.

## 0.1.1

- The engine is one commit newer, and its build no longer warns of a division by zero. The code it compiles to for the GPU is the same, function for function, so the numbers in `docs/` stand as they were measured.
- SETUP says how long the build takes and how to tell that it is done.
- The validation page says which build the KL was measured on.

## 0.1.0

The first version: the recipe, the pages in `docs/`, and the plan the weights were made with.
