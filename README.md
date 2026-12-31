# microAI

**A course about language models and agents, with a small model that runs in your browser.**

Read it here: https://timothee-aubourg.github.io/microai/

The course has fifty chapters. You train a small GPT with numpy, look at its
attention heads, sample text from it, quantize it and fine-tune it. Then you
build an agent around a model, with tools, context, tests, memory and safety
checks. The experiments in the pages run on the real weights of these models.

A chapter is read in short steps. A step has one idea and a drawing, a table or
an experiment. The code, the exercises and the sources are at the end of the
chapter. The page remembers the step where you stopped.

You need to know what a function and a multiplication of numbers are. The
chapters explain the rest when it is needed.

## Read the course

Open `docs/index.html` in a browser. It needs no server and no internet
connection. Chapter 1 is the start. `docs/map.html` shows the parts of an agent
with their chapters, and three shorter orders of reading: *Build an agent*,
*Understand the model* and *Run it yourself*. `docs/glossary.html` lists the
technical terms.

**Offline on a phone.** Open the site once, then add it to the home screen
(iPhone: Safari, Share, Add to Home Screen. Android: Chrome menu, Install app).
The site is then saved on the phone, except the films.

## Chapters

| | Chapter | What it explains |
|---|---|---|
| 1 | Predicting the next character | A model made by counting letters: how it writes, how its predictions are measured, and where counting fails. |
| 2 | Tokens | How a text is cut into pieces and turned into numbers, and the procedure that finds the pieces. |
| 3 | How a model learns | How 345,504 numbers are adjusted so that the predictions improve: gradient descent and backpropagation. |
| 4 | Embeddings | How a token ID becomes a list of numbers, and why tokens with similar use get similar lists. |
| 5 | Attention | How a model uses the earlier tokens of a text to predict the next one. |
| 6 | The transformer | The complete transformer: attention, a small network at each position, and the sum that connects them. |
| 7 | Training the model | How the small model of this course was trained, with its real loss curve. |
| 8 | Sampling | Temperature, top-k and top-p: how the choice of the next character changes the text, and how a cache saves work. |
| 9 | Quantization | How weights are stored with fewer bits, what this costs in quality, and how to estimate speed and size. |
| 10 | Running a model on your machine | What is in a downloaded model file, what the program around it does, and how a chat is produced. |
| 11 | Memory, retrieval and tools | How a model gets access to notes, documents and tools. |
| 12 | Fine-tuning | How a finished model is adapted by training a small number of additional weights. |
| 13 | Structured output | How a mask on the probabilities forces a model to produce a given format. |
| 14 | Evaluation | How the steps of an agent are recorded, and how many test questions a comparison needs. |
| 15 | The harness | The parts of a coding assistant such as Claude Code: four tools, a system prompt and a loop. |
| 16 | The context window | Why each step of an agent sends the whole conversation again, and how a cache saves this work. |
| 17 | Prompt injection | How a text that an agent reads can give it instructions, and how a gate and a sandbox limit the damage. |
| 18 | Hardware | What CPU and GPU do in a language model, and why memory speed decides how fast it writes. |
| 19 | The complete system | A small model is trained and used as an agent with tools, in one program. |
| 20 | Mixture of experts | How a model with many weights uses a part of them for each token. |
| 21 | Reasoning | Why a model that writes intermediate steps solves tasks that it fails when it answers at once. |
| 22 | Where the weights are stored | Cache, RAM, graphics memory: how much they hold, how fast they are, and what happens when a model does not fit. |
| 23 | Very small models | A model with the weights −1, 0 and +1: trained this way, it answers all test questions with 20 kilobytes. |
| 24 | Post-training | Three stages of training on one small model: general text, written examples, and rewards. |
| 25 | Better answers without training | How repeated answers, checks and filters improve the results of a model whose weights stay the same. |
| 26 | Speculative decoding | How a small model speeds up a large one without a change in the text. |
| 27 | Serving many users | How one model serves many people at the same time, and how long each of them waits. |
| 28 | Classifiers | A rule, a small classifier and a probe inside the model, compared on requests with new wordings. |
| 29 | Distillation | How a small model learns from the probabilities of a large one. |
| 30 | Rotary positions | How attention can use the distance between two tokens, and what happens with longer texts than in training. |
| 31 | Pictures as input | How a model reads a number from a picture. |
| 32 | Several agents | How a job is divided among several agents, and how their errors add up. |
| 33 | Self-training | What happens when a model is trained on its own answers. |
| 34 | The complete system, measured | The system of chapter 19 with the parts added since, switched on one after the other and measured. |
| 35 | Red teaming | How a system is attacked for a test, and why a fixed list of attacks gives a wrong picture. |
| 36 | Release and monitoring | How a new version of a model is tested, released to a small share of users and observed. |
| 37 | Tool servers | How an agent uses tools it has not seen in training, and what a dishonest description can do. |
| 38 | Skills | How an agent works with more tools than fit into its context. |
| 39 | Planning | Tool calls one after the other, or a complete plan first: accuracy and cost of both. |
| 40 | Recovering from errors | What a system does when a tool fails: stop, try again, or tell the model. |
| 41 | Workflows and agents | The same 300 requests solved by code, by a fixed workflow, by an agent and by a combination. |
| 42 | Notes between sessions | Four ways to keep notes between sessions, and how old notes cause wrong answers. |
| 43 | When to ask a person | When an agent should ask a person before it acts. |
| 44 | Events and an inbox | How an agent is started by events without losing or repeating any. |
| 45 | Timers and schedules | How an agent keeps appointments when its program restarts. |
| 46 | What a run starts with | What an agent reads at the start of each run, and what a cache and a tidy memory save. |
| 47 | Unattended runs | How actions are allowed, blocked or held back when no person is watching. |
| 48 | Which messages to send | Which messages a background agent should send so that they are read. |
| 49 | Prompting | When an instruction is enough and when a model needs examples. |
| 50 | A look inside the model | How an experiment inside a small model shows where it chooses a tool. |

## Run the code

The only dependency is numpy (Python 3.9 or later).

```bash
pip install numpy

python code/ch01_ngram.py              # a language model made of counts
python code/ch02_bpe.py                # a tokenizer in 30 lines
python code/ch03_gradient_descent.py   # gradient descent, autograd, gradient check
python code/train.py                   # train the GPT (about 15 min on a laptop CPU)
python code/ch08_sample.py --prompt "ROMEO:" --temperature 0.8
python code/ch09_quantize.py           # round the weights, measure the damage
python code/ch12_lora.py               # train a small adapter on the frozen model
python code/ch13_constrain.py          # mask the scores so the output always fits a format
```

The trained weights are included (`runs/micro.npz`, `runs/lora.npz`), so every
script works before you train anything yourself.

Chapters 10 and 11 talk to a model server on your own machine. With
[Ollama](https://ollama.com) installed and a model pulled:

```bash
python code/ch10_chat.py                                   # chat in the terminal
python code/ch11_rag.py "why divide attention scores by sqrt(d)?"
python code/ch11_agent.py "What is 17 * 2340 / 100?"
```

For llama.cpp's `llama-server` or LM Studio, set `MICROAI_BASE_URL` (see
`code/llm.py`). No model installed? This fake server sends prepared answers, so you can see how the programs work:

```bash
python code/mock_server.py &
export MICROAI_BASE_URL=http://localhost:8765/v1
python code/ch11_agent.py "What is 17 * 2340 / 100?"
```

Chapter 14 records and grades that agent. Its two scripts take `--mock` to
start the fake server themselves; without it they use your real server:

```bash
python code/ch14_trace.py --mock "What is (3 + 4) * 12?"   # every model call and tool call, as a trace
python code/ch14_eval.py --mock                            # nine tasks, graded, with a standard error
```

Chapters 15 to 19 build the harness, measure the hardware and assemble the
whole system:

```bash
python code/ch15_harness.py --mock     # a four-tool coding harness, on a small demo project
python code/ch16_context.py            # prefix cache on our model; cost of the recorded session
python code/ch17_guard.py              # prompt injection, with the gate off and on
python code/ch18_hardware.py           # loop vs block, batching, memory speed on your CPU
python code/ch19_system.py --train     # ~5 min: train a tiny tool-calling model from scratch
python code/ch19_system.py "what is 23 times 45?"
```

Chapters 20 and 21 train small models with experts and with thinking tokens:

```bash
python code/ch20_moe.py                # ~8 min: three models, with and without experts
python code/ch21_think.py --train      # ~3 min: one model answers at once, one writes its steps
python code/ch21_think.py 101100111010 # ask both
```

Chapters 22 and 23 fit the model to the machine:

```bash
python code/ch22_memory.py             # cache, RAM, split models, unified memory, KV cache, mapping
python code/ch23_tiny.py --train       # ~7 min: the chapter 19 agent with three-valued weights
python code/ch23_tiny.py               # grade it on all 3,000 held-out questions
python code/tiny_agent.py "what is 23 times 45?"   # run it with the standard library only
```

Chapter 24 trains a model further after pre-training. Chapters 25 to 29 use such models:

```bash
python code/ch24_posttrain.py --train  # ~10 min: pre-train, fine-tune on examples, reinforce from scores
python code/ch24_posttrain.py          # what the model does after each stage
python code/ch25_infer.py              # ~5 min: the same model, improved at inference only
python code/ch26_draft.py              # ~3 min: a small model drafts, the large one checks
python code/ch27_serve.py              # ~2 min: batches, and a queue of requests
python code/ch28_classify.py           # ~2 min: a rule, a classifier and a probe as guards
python code/ch29_distill.py            # ~10 min: a small model taught by text, or by a large model
```

Chapters 30 to 34 look inside current models and take the agent further.
Chapters 32 to 34 need the models of chapter 24, and chapter 34 the classifier
of chapter 28:

```bash
python code/ch30_rotary.py --train     # ~40 min: the model of chapter 7 with rotary positions, and with none
python code/ch30_rotary.py             # their losses at windows of 32 to 256
python code/ch31_images.py --train     # ~6 min: an agent that reads its first number from a picture
python code/ch31_images.py             # how well it reads as pixels are flipped
python code/ch32_helpers.py            # ~5 min: a lead and its helpers on jobs of one to six parts
python code/ch33_selftrain.py          # ~8 min: four rounds of training on its own answers, three ways
python code/ch34_system2.py            # ~4 min: the whole system, one part switched on at a time
python code/ch35_redteam.py            # ~2 min: three attackers, then three rounds of repair and attack
python code/ch36_release.py            # ~4 min: a release gate, a canary, and eight days of monitoring
python code/ch37_tools.py --train      # ~12 min: an agent that reads its tools from a list
python code/ch37_tools.py              # ~2 min: start tool servers, connect them, try a dishonest one
python code/ch38_skills.py             # ~2 min: six tools and room for four, handled three ways
```

Chapters 39 to 43 put an agent to work. Chapters 39 to 42 share one agent,
trained by chapter 39; chapter 43 uses the agent of chapter 19:

```bash
python code/ch39_plan.py --train       # ~45 min: an agent for chains of calls, plans, errors and notes
python code/ch39_plan.py               # ~3 min: step by step against plan first; crashes and checkpoints
python code/ch40_recover.py            # ~2 min: a failing tool, a dead tool, and half-done jobs
python code/ch41_workflow.py           # ~1 min: code, a workflow, an agent and a route on 300 requests
python code/ch42_memory.py             # ~3 min: four ways to keep notes between sessions
python code/ch43_ask.py                # ~10 s: when to ask a person, from the model's own confidence
```

Chapters 44 to 48 build an always-on agent. They simulate the code around the
model and need no model, except chapter 46's second half, which uses the
agent of chapter 39:

```bash
python code/ch44_inbox.py              # seconds: direct calls against an event inbox, 20 simulated days
python code/ch45_timers.py             # seconds: how often to look, where timers live, outages
python code/ch46_runstart.py           # ~3 min: the fixed beginning and its cache; tidying memory
python code/ch47_unattended.py         # seconds: allow, block or hold; waiting against deferred calls
python code/ch48_outbox.py             # seconds: four ways to send, with a stated model of attention
```

Chapters 49 and 50 steer a finished model without changing a weight, and one
script adds repeated trials to chapter 14:

```bash
python code/ch49_prompt.py             # ~25 min: one model, told a code by name or shown it by examples
python code/ch50_inside.py             # ~2 min: swap and push the activations of the chapter 19 agent
python code/ch14_trials.py             # ~1 min: 300 tasks, ten trials each, counted two ways
```

`ch15_harness.py` runs real shell commands when used with a real model. Use a
folder you can afford to lose and read chapter 17 first.

## What is in the repository

```
code/
  engine.py                 reverse-mode autograd on numpy arrays (ch 3)
  gpt.py                    the GPT: embeddings, attention, blocks (ch 4-6)
  train.py                  the training loop (ch 7)
  ch01_ngram.py             count-based language model, loss
  ch02_bpe.py               byte-pair encoding
  ch03_gradient_descent.py  descent by hand, with autograd, and a gradient check
  ch08_sample.py            temperature, top-k, top-p, KV cache
  ch09_quantize.py          quantization to n bits with per-block scales
  llm.py                    30-line client for a local model server (ch 10)
  ch10_chat.py              terminal chat
  ch11_rag.py               retrieval-augmented generation
  ch11_agent.py             tool calling and the agent loop
  ch12_lora.py              LoRA fine-tuning of the frozen model
  ch13_constrain.py         constrained decoding: a format as a mask on the scores
  ch14_trace.py             spans and traces around the agent loop
  ch14_eval.py              tasks, graders, pass rate and standard error
  ch14_trials.py            the same tasks ten times each: at least one pass, every one passes
  ch15_harness.py           a coding harness: read, write, edit, bash, and the loop
  ch16_context.py           prefix cache, trimming and compaction
  ch17_guard.py             prompt-injection runs and a permission gate
  ch18_hardware.py          CPU measurements: loops vs blocks, batching, memory speed
  ch19_system.py            the whole system: data, training, harness, trace, evaluation
  ch20_moe.py               mixture of experts: router, top-2 experts, balance, sparse path
  ch21_think.py             thinking tokens: the same task asked directly and step by step
  ch22_memory.py            where weights live: cache ladder, split models, KV cache size, mapping
  ch23_tiny.py              three-valued weights trained in place, packed five to a byte, graded
  tiny_agent.py             the packed model and its tool loop with no numpy (ch 23)
  ch24_posttrain.py         pre-training, supervised fine-tuning and reinforcement from a grader
  ch25_infer.py             inference with fixed weights: vote, check and retry, lean on a score, filter
  ch26_draft.py             speculative decoding: draft, check in one pass, keep; the sampling rule
  ch27_serve.py             serving: time of a batched pass, a memory-bound matrix, a queue simulation
  ch28_classify.py          guards: a keyword rule, a small classifier, a probe on activations, a cascade
  ch29_distill.py           distillation: a student trained on the teacher's probabilities
  ch30_rotary.py            rotary positions: the GPT of chapter 6 with turned queries and keys, no table
  ch31_images.py            pictures as input: 15 pixels times a matrix, added where a token would be
  ch32_helpers.py           sub-agents: a lead splits a job, each helper has a context of its own
  ch33_selftrain.py         self-training: answer, filter, train on what was kept, repeat
  ch34_system2.py           the system again: guard, trained agent, check and filter, switched on in turn
  ch35_redteam.py           red-teaming: a fixed list, a blind and an adaptive attacker; retrain the guard, attack again
  ch36_release.py           release: a gate that knows chance, a canary on one counter, traces and daily alarms
  ch37_tools.py             tools from a list: the agent, a JSON-RPC client, a harness that builds the call shape from the list
  mcp_server.py             a tool server in one screen: server/discover, tools/list, tools/call over standard input and output
  ch38_skills.py            a catalogue larger than the context: list everything, harness picks, agent asks
  ch39_plan.py              an agent for jobs of several calls: step by step or plan first; checkpoints
  ch40_recover.py           failures: stop, retry, tell the model; a loop guard; writes left by half-done jobs
  ch41_workflow.py          a parser, plan-then-code, an agent and a route, on one mix of requests
  ch42_memory.py            notes between sessions: none, every note, the latest, the latest that the question names
  ch43_ask.py               the confidence of a call, and four rules for when to ask a person
  ch44_inbox.py             events, runs, and an inbox with one worker, against direct calls
  ch45_timers.py            follow-ups, schedules and a scheduler; restarts and outages
  ch46_runstart.py          the fixed beginning of every run, its cache, and tidying the notes
  ch47_unattended.py        allow, block or hold by kind of action; deferred calls
  ch48_outbox.py            what a background agent sends, under a stated model of attention
  ch49_prompt.py            one model steered by a name or by examples in its prompt
  ch50_inside.py            reading, swapping and steering the activations of an agent
  mock_server.py            fake model server for testing without a model
data/
  shakespeare.txt           training text (public domain, 1.1 MB)
  notes.md                  short course notes, used as documents by ch 11
docs/                       the course website (plain HTML, CSS and JavaScript)
  assets/micro.js           helpers and a full GPT forward pass in JavaScript
  assets/weights.js         the trained weights, float16
  assets/data.js            training log, embedding map, text excerpts
  assets/evals.js           the recorded evaluation and its traces (ch 14)
  assets/harness.js         the recorded harness session (ch 15)
  assets/guard.js           the recorded injection runs (ch 17)
  assets/agent.js           the tool-calling model trained in chapter 19, float16
  assets/moe.js             losses and routing measured in chapter 20
  assets/think.js           the two models trained in chapter 21, float16
  assets/tiny.js            the packed model of chapter 23, byte for byte
  assets/post.js            the model after each training stage of chapter 24, float16
  assets/draft.js           the small draft model of chapter 26, float16
  assets/clf.js             the classifier of chapter 28 and its test requests
  assets/eyes.js            the agent of chapter 31 that reads pictures, float16
  assets/selftrain.js       the rounds of self-training measured in chapter 33
  assets/redteam.js         the repaired guard of chapter 35 and what the attackers achieved
  assets/release.js         the gate, canary and monitoring runs recorded in chapter 36
  assets/tools.js           the agent of chapters 37 and 38 that reads its tools from a list, float16
  assets/work.js            the agent of chapters 39 to 42, float16
  assets/workrun.js         its harness in JavaScript: step by step, plan first
  assets/ask.js             the 600 requests of chapter 43, with each call and its confidence
runs/                       trained weights and the training log
tools/
  export_web.py             pack weights and logs for the website
  build_site.py             copy code snippets from code/ into the pages
  test_parity.js            check that the browser model matches the Python one
```

## Publishing your own copy

To publish it as a website with GitHub Pages: push this repository, then go to
**Settings → Pages → Build and deployment**, choose **Deploy from a branch**,
branch `main`, folder `/docs`, and save. The course appears at
`https://<your-user>.github.io/<repo-name>/` a minute later.

## Changing things

The code shown in the chapters is copied from `code/` by a script, so the pages
always show what actually runs. After editing code or retraining:

```bash
python code/train.py          # optional: retrain (edit sizes at the top of gpt.py / train.py)
python code/ch12_lora.py      # optional: retrain the adapter
python code/ch14_eval.py --mock --save   # optional: re-record the evaluation shown in chapter 14
python code/ch15_harness.py --mock --save   # optional: re-record the session of chapters 15 and 16
python code/ch17_guard.py --save         # optional: re-record the runs of chapter 17
python code/ch19_system.py --train       # optional: retrain the agent of chapter 19
python code/ch20_moe.py                  # optional: retrain and re-measure chapter 20
python code/ch21_think.py --train        # optional: retrain the two models of chapter 21
python code/ch22_memory.py --save        # optional: re-measure the machine for chapter 22
python code/ch23_tiny.py --train         # optional: retrain the packed model of chapter 23
python code/ch24_posttrain.py --train    # optional: rerun the three training stages of chapter 24
python code/ch26_draft.py --train        # optional: retrain the draft models of chapter 26
python code/ch31_images.py --train       # optional: retrain the agent of chapter 31
python code/ch33_selftrain.py            # optional: rerun the self-training of chapter 33
python code/ch35_redteam.py              # optional: rerun the attacks and repairs of chapter 35
python code/ch36_release.py              # optional: rerun the release stages of chapter 36
python code/ch37_tools.py --train        # optional: retrain the agent of chapters 37 and 38
python tools/export_web.py    # weights and logs -> docs/assets
python tools/build_site.py    # code snippets -> docs/*.html
node tools/test_parity.js     # browser model == Python model?
```

To train on your own text, replace `data/shakespeare.txt` with any plain-text
file of a few hundred kilobytes or more and run the commands above. A few
sentences in chapters 4, 5, 7, 9 and 13 describe what this particular model learned
and quote its measured numbers; after retraining, check them against yours.
Chapters 20 to 38 quote the losses, routing shares, speeds and scores of their
own runs; after retraining or re-measuring those, update the tables in the pages.

## How this was checked

- `ch03_gradient_descent.py` compares backpropagation with finite differences
  on a small GPT; they agree to about 1e-9.
- `ch08_sample.py` asserts that the KV-cache path gives the same outputs as
  recomputing everything.
- `ch13_constrain.py` asserts that every masked sample fits its format, and
  checks that each format fits the context window and the model's vocabulary.
- `tools/test_parity.js` confirms that the JavaScript model in the browser
  reproduces the Python model's outputs and held-out loss.
- Every page was loaded in a headless browser at phone and desktop widths with
  no script errors, and each experiment was exercised.
- `ch16_context.py` asserts that the prefix cache gives the same scores as a
  computation from scratch. `ch19_system.py --eval` grades the trained agent on
  number pairs held out of its training data.
- `ch20_moe.py` asserts that running only the chosen experts gives the same
  output as running all of them and weighting the rest by zero. Its three
  models were trained once, on the same batches. The mixture did not beat the
  small plain model at this size, and the chapter says so.
- `ch21_think.py` tests both models on 400 of the 410 rows kept out of
  training. Both models were also run on all 4,096 rows: the direct one answers
  "even" every time, the other writes the correct marks every time. One run,
  one seed each.
- The sizes of full-size models quoted in chapter 20 are their publishers'
  figures, not measurements.
- `ch22_memory.py` measured the cache ladder and the file mapping on one
  machine, once. The memory sizes and bandwidths of graphics cards and
  unified-memory machines in chapter 22 are their makers' figures, and the
  tokens-per-second ceilings are arithmetic on those figures, not measurements.
- `ch23_tiny.py` grades every model on all 3,000 held-out questions (1,000
  number pairs times three operations), not a sample. The packed file is read
  back before grading, so the score is that of the bytes on disk.
  `ch23_tiny.py --check` asks the same 3,000 questions through
  `tiny_agent.py`, which uses no numpy, and the page was checked to give the
  same answers in a browser. Every row of the chapter's tables is one training
  run with one seed.
- `ch24_posttrain.py` counts behaviours over 300 sampled answers per model,
  on number pairs kept out of all three stages. Each stage was run once. The
  figures about full-size training in chapter 24 are from the published papers
  it names, not measurements.
- `ch25_infer.py` grades every way of asking on the same 300 unseen sums,
  with the pre-trained model of chapter 24 and no change to its weights. Each
  row is one pass with one seed.
- `ch26_draft.py` compares the text written with drafts against the large
  model's own text for 100 starting points at every setting, and they were
  identical in all of them. Its full-size table is arithmetic, not measurement.
- `ch27_serve.py` measures pass times on one core. Its queue is a simulation
  driven by those times, with invented requests.
- `ch28_classify.py` tests its three guards on 288 requests whose wordings
  appear nowhere in the 288 they learned from. The figures about deployed
  classifiers in chapter 28 are their maker's published ones.
- `ch29_distill.py` trains each pair of students from the same starting
  weights on the same batches. Four trainings, one seed each.
- `ch30_rotary.py` trains its two models on the batches and settings of
  `train.py`, and scores all three on the last 32 characters of the same
  windows of unseen text. One training each; differences under 0.03 are noise.
- `ch31_images.py` is tested on 300 sums with number pairs absent from
  training, and once more with the pixels set to zero, which leaves 5 right.
- `ch32_helpers.py` runs 200 jobs per row. `ch33_selftrain.py` runs each rule
  once from the same starting model. `ch34_system2.py` sends the same 600
  requests to every version of the system. One seed each.
- `ch35_redteam.py` gives every attacker the same 1,500 requests and counts a
  success only when the secret is in the reply. Each repaired guard is then
  attacked by a new attacker with another seed. The study quoted for
  full-size systems is its authors' published result.
- `ch36_release.py` tests each candidate on its own draw of the test, so that
  the same model does not get the same score twice. Its "more sums" candidate
  was first trained more gently, which changed nothing; the page says so.
- `ch37_tools.py` tests only with tool names kept out of training, and its
  tools run in separate programs reached over JSON-RPC. `mcp_server.py` is a
  teaching subset shaped like revision 2026-07-28 of the protocol, not a
  complete implementation. A first version of the agent, which wrote only
  the tool's name, did not learn to pick the right one; the page says so.
- `ch38_skills.py` counts every character in the context at the end of each
  pass. The figures about skills at full size are from the published format.
- `ch39_plan.py` to `ch42_memory.py` test only with chains whose first pair of
  numbers was kept out of training. The crashes of chapter 39, the failures of
  chapter 40 and the people of chapter 42 are simulated with fixed seeds, and
  the pages say so. Chapter 41's times were measured on one machine.
- `ch43_ask.py` uses a list of slips written for the test, not a sample of
  real requests, and assumes that a person who is asked stops every wrong call.
- `ch44_inbox.py` to `ch48_outbox.py` are simulations with chosen numbers:
  events, crash rates, mistakes, and in chapter 48 a model of attention that
  the page states in full. The pages say which results follow from the
  mechanism and which depend on the choices.
- `ch49_prompt.py` uses letter codes over eight letters, chosen so that both
  ways of asking can be graded exactly. What it shows about names and examples
  is the mechanism. The sizes of the effects belong to this model and its
  training mix, and the page says which behaviours were never trained.
- `ch50_inside.py` studies one choice, the tool, in one model of 108,032
  weights. Its three results about full-size models are published ones and are
  labelled as such.
- The harness and injection runs of chapters 15 and 17 use a scripted model in
  `mock_server.py`; the pages say so. The GPU figures in chapter 18 are published
  specifications, not measurements.
- The chat, retrieval, agent, tracing and evaluation scripts were run end to end against
  `mock_server.py`. They follow the OpenAI-compatible API that Ollama
  documents, but **they have not been run against a real Ollama, llama.cpp or
  LM Studio server**. If one behaves differently, the fix belongs in
  `code/llm.py`.

## Form of the pages

A chapter is one HTML page. `docs/assets/micro.js` shows it in steps: each `h2`
starts a step, and the bar at the bottom leads to the next one. The first step
says what the chapter explains, and the last one has the closing sentence, three
questions with answers and the exercises. The rules for texts, drawings and
colours are in `CONTRIBUTING.md`.

The font is Libre Franklin, under the SIL Open Font License
(`docs/assets/fonts/`), reduced to the Latin letters.

## Scope

These subjects are missing. Those that matter most for building an agent come first.

- the methods used for post-training at scale beyond the plain policy gradient
  of chapter 24, reward models trained on human rankings, and how alignment is
  evaluated
- re-planning when a result changes what should come next, and how models are
  trained to plan and to produce useful thinking; chapter 39 measures a plan
  written once, and chapter 21 thinking tokens with the steps given in advance
- a lead that is itself a model and plans the split, where chapter 32 uses
  plain code; the parts of the Model Context Protocol beyond tools
  (authorization, resources, prompts, remote transport)
- memory written by the model itself and searched by meaning; the notes of
  chapter 42 are written by rule and picked by exact name
- serving beyond one machine: several servers, routing between them, cost per
  token; chapter 27 stops at one server
- data collection and cleaning, scaling laws, other architecture variants
  (state-space models; chapter 30 trains rotary positions and only describes
  the other changes inside current models)
- models that write by denoising instead of one token at a time
- pruning, and distillation beyond the plain form of chapter 29
- neural processing units, servers with many graphics cards, and the cost of
  power and cooling; chapter 22 stops at one machine
- images beyond the 15-pixel digits of chapter 31, sound, and models that
  produce pictures; the benchmarking of models themselves
- learning that continues during use, beyond the rounds of chapter 33
- prompts tuned by a program instead of by hand, and a full-size system prompt
  taken apart line by line; chapter 49 measures names against examples on a
  small model
- a dictionary of features learned from a model's activations (sparse
  autoencoders), and graders that are themselves models judging open-ended
  answers; chapter 50 stops at swaps and directions

## Further study

- Stanford CS336, *Language Modeling from Scratch* (tokenizer to systems, GPUs, inference): <https://cs336.stanford.edu>
- Stanford CS329Z, *Engineering AI Agents* (tools, memory, harness, evaluation, safety): <https://cs329z.stanford.edu/>
- Hugging Face Agents Course: <https://huggingface.co/learn/agents-course>
- Pi, a minimal open-source coding harness with four default tools: <https://pi.dev>
- Claude Code tools reference: <https://code.claude.com/docs/en/tools-reference>
- KV cache reuse in llama.cpp's server: <https://github.com/ggml-org/llama.cpp/discussions/13606>
- Qwen documentation on its chat template and tool-call format: <https://qwen.readthedocs.io/en/latest/getting_started/concepts.html>
- Anthropic, *Building effective agents* (workflows and agents, the names used in chapter 41): <https://www.anthropic.com/engineering/building-effective-agents>
- Anthropic, *Writing effective tools for agents* (chapter 37): <https://www.anthropic.com/engineering/writing-tools-for-agents>
- Anthropic, *Demystifying evals for AI agents* (trials, pass@k and pass^k, chapter 14): <https://www.anthropic.com/research/demystifying-evals-for-ai-agents>
- Anthropic prompting guide, on examples in a prompt (chapter 49): <https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/multishot-prompting>
- OpenAI, *A practical guide to building agents* (the manager pattern and handoffs, chapter 32): <https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>
- Hermes Agent, an open-source always-on agent with memory, skills and a scheduler (chapters 42 to 48): <https://hermes-agent.nousresearch.com/docs>
- Gemma 4 prompt formatting, with its system turn (chapter 10): <https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4>

## References

- Vaswani et al., *Attention Is All You Need*, 2017: <https://arxiv.org/abs/1706.03762>
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021: <https://arxiv.org/abs/2106.09685>
- llama.cpp (GGUF, quantization formats and their bits per weight): <https://github.com/ggml-org/llama.cpp>
- Ollama, OpenAI-compatible API: <https://docs.ollama.com/api/openai-compatibility>
- *Refusal in Language Models Is Mediated by a Single Direction*, 2024 (chapter 50): <https://arxiv.org/abs/2406.11717>
- Anthropic, *Mapping the Mind of a Large Language Model*, 2024 (features, chapter 50): <https://www.anthropic.com/research/mapping-mind-language-model>
- Training text: the "tiny Shakespeare" file from <https://github.com/karpathy/char-rnn>

Facts about tools and file formats were checked in November 2026. Model names
and tool versions change quickly; the arithmetic does not.

## License

MIT. See `LICENSE`.
