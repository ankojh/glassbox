# Glassbox

**See inside a real language model, and change anything while it thinks.**

Glassbox runs a real transformer on your own computer. The forward pass is written from scratch in PyTorch, with a hook at every operation, so you can follow one prediction step by step, look at the numbers behind it, change them, and see what happens to the next token.

No GPU. No API keys. One command to run it.

- [Quick start](#quick-start)
- [Your first exercise](#your-first-exercise)
- [Where everything is](#where-everything-is)
- [Where the numbers come from](#where-the-numbers-come-from)
- [What is kept and what is not](#what-is-kept-and-what-is-not)
- [Which models work](#which-models-work)
- [Development](#development)
- [Technical reference](docs/technical-reference.md)

## Quick start

```bash
git clone https://github.com/ankojh/glassbox.git
cd glassbox
./run.sh
```

Leave that terminal open and go to **http://localhost:8800**. Press `Ctrl+C` in the terminal to stop.

The first run creates `.venv/`, installs a CPU build of PyTorch, downloads `SmolLM2-135M-Instruct` (about 270 MB) and builds the interface. Later runs skip what is already done, and rebuild the interface only when its source has changed. If port 8800 is taken, use `LAB_PORT=9000 ./run.sh` and open that port instead.

**You need:**

- Linux or macOS. It is tested on Linux. macOS should work but has not been tested.
- [uv](https://docs.astral.sh/uv/) (recommended, it finds or fetches Python 3.12 for you), or Python 3.12 or newer with the `venv` module.
- Node.js 20.19+ or 22.12+, with `npm`, to build the interface.
- About 1.6 GB of disk and 2 GB of free memory. Each open browser tab has its own copy of the model and needs more.

Something went wrong? See [Troubleshooting](docs/technical-reference.md#troubleshooting).

## Your first exercise

This takes about five minutes. You will watch the model pick a token, switch a part of it off, and teach it something new. The numbers here are from the default model and text. Yours may differ slightly.

1. Open Glassbox. It starts in **Flow** with the text “Write one short sentence about the ocean.” The list shows what could come next. “The” has the highest chance, about 83%.
2. Press the blue button, or the right arrow key, to go through the 12 stops of the short walk. Open **Look closer** on any stop to jump into the detailed steps, or pick **Every step** for all 44.
3. On the last stop, press **Add the token**. “The” joins the reply, and the model now guesses the token after it: “ocean”.
4. Open **Tinker → Surgery** and press **Switch off word order**. The model is no longer told where each token stands. The chance of “ocean” falls from about 80% to about 2%, shown before and now.
5. Press **Switch word order back on**. The change is gone.
6. Open **Tinker → Training** and press **Teach it this sentence**. After about ten seconds you see the model’s answer to one question before and after. **Undo** puts its numbers back.

That is the pattern everywhere: one sentence, one picture and one button, with the detailed tools in closed sections below. From here, go back to Flow for the steps you skipped, or press **Guided tour** for 17 short lessons.

## Where everything is

There are 17 places to go. **Search** (`Ctrl K`, or `⌘ K` on a Mac) finds any of them, and the tools inside them, by name or by an everyday question.

Most pages open the same way: one sentence, one picture and one button. The rest is in closed sections with plain titles. Press one to open it.

| Menu | Page | What it is for |
| :--- | :--- | :--- |
| Top bar | **Flow** | Follow one prediction from your text to the next token. Three views of it: **Short walk** (12 stops in 3D), **Every step** (with a chapter 3D overview and a ride through the layers) and the 3D **Map** (opening into each layer’s 3D slice). [More](docs/technical-reference.md#flow-step-by-step-path) |
| Top bar | **Debug** | Run the model one small calculation at a time and look inside. Jump ahead, go back, stop where you choose, open any table of numbers and edit it in a side copy |
| Explore | **Overview** | A map of the whole model. Below it, its design and size, the model picker, your private workspace and files, and **Compare two models** |
| Explore | **Tokens** | How text is cut into tokens and numbered, the vocabulary and the chat template |
| Explore | **Embeddings** | The vector each token starts as, its neighbours, and vector arithmetic |
| Explore | **Attention** | Which tokens each token looks at, head by head. Switch heads off, or force and block a look |
| Explore | **MLP** | The neurons in each layer: the most active ones, what they promote, and how to clamp or scale them |
| Explore | **Residual** | The guess forming layer by layer (logit lens), who pushed for it, and steering vectors |
| Explore | **KV cache** | The saved keys and values. Remove, corrupt or copy them, and compare a stale cache with a fresh one |
| Explore | **Sampling** | How the next token is picked: sampler settings, [speculative decoding](docs/technical-reference.md#speculative-decoding), [constrained decoding](docs/technical-reference.md#constrained-decoding-and-local-mock-tool-exchange), many futures and beam search |
| Tinker | **Weights** | See and edit the learned numbers: prune, quantize, add noise, and more |
| Tinker | **Surgery** | Change the design of the running model: positions, norms, causal mask, activation, layer order. Also long context and sliding windows |
| Tinker | **Model builder** | Make, save and reload a tiny model of your own. Also encoders and cross-attention, state-space models and mixture of experts |
| Tinker | **Training** | Teach the model one sentence, see its answer before and after, and undo it. [Its 13 tools](#inside-training-and-experiments) |
| Tinker | **Experiments** | See which of your tokens mattered most for the guess, hide one, and see the new guess. [Its 14 tools](#inside-training-and-experiments) |
| Top bar | **Learn** | Start from the beginning, or look up a term, a concept, a worked example or a tool |
| Top bar | **Guided tour** | 17 hands-on lessons that lead you across the pages. [More](docs/technical-reference.md#guided-tour-and-lessons) |

The reference lists [what each page shows and lets you change](docs/technical-reference.md#what-each-page-shows-and-changes).

### Inside Training and Experiments

The tools sit in closed sections below the picture. Those under **Look inside a paused run** need a run that waits in **Debug**. One button there sets it up, after saying what it will do.

| Training | |
| :--- | :--- |
| Start here | Teach it something else · Did it forget anything? |
| Prepare text | Prepare your own text · Learn where to cut the text (train a tokenizer) · Make practice pieces from the text (batches) |
| One update, up close | How wrong was the guess? (loss) · Which numbers caused the mistake? (backward pass) · How far does each number move? (optimizer) |
| Longer training | Train a tiny model for longer · Change only a small part of the model (LoRA) · Learn which of two answers is better (DPO) · Let a small model copy a bigger one (distillation) · How good is it on text it has not seen? (evaluation) |

| Experiments | |
| :--- | :--- |
| Start here | What did your changes to the model do? (with and without your edits) · Where inside does the answer come from? (activation patching) · Which tokens mattered, measured two ways (input attribution) |
| Tools of their own | Which patterns does it react to? ([sparse features and probes](docs/technical-reference.md#sparse-features-and-linear-probes)) · Let it look things up in documents ([retrieval, RAG](docs/technical-reference.md#local-document-retrieval-and-promptcontext-experiments)) · How does a picture become tokens? ([image to tokens](docs/technical-reference.md#tiny-local-vision-language-adapter)) · What does it cost to run? ([memory, precision and speed](docs/technical-reference.md#runtime-measurement-cost-charts-and-precision)) · Save your experiments and compare them |
| Look inside a paused run | Swap or remove one part and measure · Follow several answers at once (branch search) · Who looks back at whom (attention graph) · All the numbers of a run as a block (activation volume) · The numbers of each layer as paths in 3D · Where the model keeps its numbers (cache and parameters) |

### How long is the walk in Flow?

The **Short walk** has 12 stops in 3D (`#flow/short`). Under **Every step**, there are 45 possible steps in 8 chapters, and you see the ones that fit your model and text. The default model with the default chat text shows 44. The same model with plain text shows 43, because there is no chat format to explain. Small or different models show fewer. See [the counts](docs/technical-reference.md#flow-step-by-step-path).

## Where the numbers come from

Most of what you see is the real model at work, but not all of it. The four kinds have different uses:

- **Live model data** comes from the loaded model, your text and your edits. Use it to say what this model did.
- **Examples** use made-up or bundled data to explain an idea. The sums are real, but they say nothing about your model. The AdamW example in Learn, the shape pictures in Image to tokens and the synthetic data in Sparse features are like this. Learn labels each worked example “from the loaded model”, “preview” or “fixed example”.
- **Previews** show what a choice would do before you make it, such as the next token waiting to be added in Flow, or a weight edit you have not applied. Flow labels an estimate made in your browser “Approximate preview” until the server’s numbers arrive.
- **Projections** draw vectors with hundreds of numbers in two or three directions. They help you explore, but some distances are lost. Read exact values from the tables beside them.

Some cost and timeline charts are simulated or estimated, and say so.

## What is kept and what is not

Your text, edits and training belong to the browser tab you made them in. Other tabs do not see them.

| | What happens to it |
| :--- | :--- |
| Text, edits, sampler settings, cache, trained weights | Temporary. They survive a page reload, but are gone after about an hour without use, when the server restarts, or when you load another model. |
| Saved runs, files, corpora, checkpoints, models you built | Written to disk, and still there after a server restart. They belong to **this tab**: reloading it brings them back, but a new tab starts with none of them. Uploaded files are deleted after 24 hours unless you press **Keep**. |
| Layout, theme, lesson progress and your place in Flow | Kept by your browser. |

Before you close a tab, export or download anything you want to use elsewhere. [More on storage](docs/technical-reference.md#running).

Two buttons undo things, and they are not the same:

- **Restore my workspace (Esc)** ends a guided lesson and puts back the text, edits, settings, cache and weights you had when you started it. It cannot do that if you loaded another model during the lesson.
- **Reset all weight changes** puts every weight back to the value the model was loaded with. That erases all training and all weight edits together, because Glassbox cannot tell them apart. Your text, other edits and settings stay. To put back one tensor, use **Reset this tensor** in Weights.

## Which models work

You can load local checkpoints in the Llama, Qwen2, Mistral and GPT-2 families, within [documented limits](docs/technical-reference.md#model-families-and-tool-limits), or build a tiny one in Model builder. Put a checkpoint folder in `models/` and pick it in Overview. Glassbox checks it before loading and never changes the original files.

A model that loads may still not fit every tool:

- **Llama, Qwen2 and Mistral style** models work with the most tools.
- **GPT-2 style and mixture-of-experts** models work in Flow and the Explore pages, but not in the training tools that need a full backward trace, such as Train a tiny model for longer and LoRA. Teaching it one sentence works.
- **Encoder, encoder-decoder and state-space** models have their own workbenches in Overview and Model builder. Most Explore pages cannot read them and say so.

The [reference table](docs/technical-reference.md#model-families-and-tool-limits) has the details.

## Development

The server (`backend/`, Python and PyTorch) does all the model’s calculations. The interface (`frontend/`, React and Three.js) draws them. Run every command below from the repository root.

**Set up once.** This does the normal setup and adds the test packages:

```bash
./setup.sh --dev
```

**Work on the interface with live reload.** You need two terminals, and both keep running.

```bash
# Terminal 1: the server on port 8800, told to accept the development page
LAB_ALLOWED_ORIGINS=http://localhost:5173 ./run.sh
```

```bash
# Terminal 2: the development page
npm --prefix frontend run dev -- --host localhost
```

Open **http://localhost:5173**. Without `LAB_ALLOWED_ORIGINS`, the server refuses the page’s requests. The page always talks to port 8800.

**Check your work.** These finish on their own and need no running server:

```bash
npm --prefix frontend run typecheck
node --test --test-concurrency=1 frontend/tests/*.test.mjs
node scripts/check_glossary.mjs
.venv/bin/python -m pytest backend/tests
```

The type check may update `frontend/tsconfig.tsbuildinfo`, which is a tracked cache file. Undo that with `git restore frontend/tsconfig.tsbuildinfo` if you do not want to commit it.

Browser checks, builds without touching `frontend/dist`, and a known test failure on some CPUs are in the [reference](docs/technical-reference.md#development).

## Technical reference

**[docs/technical-reference.md](docs/technical-reference.md)** covers environment variables (`LAB_*`), storage rules, the model registry and GPT-2 adapter, API routes, limits and troubleshooting.
