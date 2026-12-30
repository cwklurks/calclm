# CalcLM

**A tiny language model that runs on a TI-84 Plus CE and writes calculator programs.**

<a href="https://cwklurks.github.io/calclm/blog/"><img src="docs/images/calclm.gif" width="760" alt="A real green TI-84 Plus CE, sped up. CalcLM finishes a cylinder volume program in 1 minute 35 seconds, and with radius 2 and height 3 it shows 37.69911184, which is right. A second try shows 12.56637061, which is wrong."></a>

You pick a formula from a menu and the calculator types the first lines. The model writes the
rest, about two tokens every three seconds, with no computer attached and no internet. Then you
run the program and find out whether it got the math right. Often it didn't.

**[Try it in your browser](https://cwklurks.github.io/calclm/blog/#try)**. Pick a formula and a
second, simpler model called Formula Ten writes you a program on the page. There's also
[the blog post](https://cwklurks.github.io/calclm/blog/) and
[the paper](https://cwklurks.github.io/calclm/paper/calclm-paper.html).

updates on x: [@connnorAI](https://x.com/connnorAI) ([launch thread](https://x.com/connnorAI/status/2138013453939802524)).

## How it works

Most of the model is 3.74 million numbers called weights, and each one is −1, 0 or +1. The
calculator never has to multiply by a weight. It adds the input, skips it or subtracts it.

<img src="docs/images/weights.png" width="560" alt="Five weights, +1, 0, −1, +1 and +1, packed into one byte with the value 221.">

Five weights have 243 possible combinations, so they fit in one byte, and the whole model is just
under 1 MB. The calculator works out the sum for all 243 combinations once per group of inputs,
then looks up the answers instead of adding weight by weight. The loop that does this is eZ80
assembly, running at 48 MHz.

While the model writes, a small tracker follows the program so far and blocks tokens that can't
come next, like an `End` with nothing to close. That helps with the grammar. It does nothing for
the math.

## How often is it right?

<img src="docs/images/results.png" width="760" alt="Right programs out of 100 for each menu formula: cylinder volume 85, circle area 81, hypotenuse 26, Fahrenheit to Celsius 22, Ohm's law 21, quadratic root 12, sphere volume 11, heat energy 10, average speed 9, Celsius to Fahrenheit 3.">

A PC version of the model wrote 100 programs for each of the ten formulas on the menu, and an
emulator ran them. A program counts as right only if it shows the correct answer for three
different sets of inputs. **280 of 1,000 did.**

That's its best case. Those ten formulas are on the menu because an earlier version could already
write them. On 20 formulas set aside for testing, 16 models trained the same way on an earlier
version of the data got 78 right out of 32,000. The model mostly repeats formulas it saw in
training, and it almost never works out a new one.

The calculator itself has written eight programs that were compared with the PC's, four of them
from today's model. All eight match byte for byte.

**Formula Ten, the model you can try, is a different one.** It's the same size, but it trained only
on 4,320 programs a script wrote for the ten menu formulas. It got 997 of 1,000 right in the
emulator, mostly from memory: 912 were exact copies of programs it trained on. It hasn't been run
on a real calculator yet.

If you just need the volume of a cylinder, typing πR²H on the home screen is much faster.

[Results in detail](docs/RESULTS.md) has the speeds, the experiments that helped and the ones that
didn't.

## What is in this repository

This is the code, the paper and Formula Ten's weights, which are in
[`docs/blog/live-model.js`](docs/blog/live-model.js). The model in the video isn't here (see below).

| Folder | What's inside |
|---|---|
| [`ce/`](ce) | The calculator program: C and eZ80 assembly, plus the build tools |
| [`model/`](model) | Training, export, and the whole-number PC version the calculator has to match |
| [`tracker/`](tracker) | The grammar tracker that blocks tokens that can't come next |
| [`eval/`](eval) | Runs programs on an emulated calculator and records what happened |
| [`lab/`](lab) | The tests: which formulas, what counts as right, and the statistics |
| [`corpus/`](corpus) | How the training programs were collected and cleaned (code only) |
| [`demo/`](demo) | A browser page that runs the calculator's own C code |
| [`docs/`](docs) | The [paper](docs/paper/calclm-paper.html), the blog post and the detailed results |

Good places to start reading: [`model/intref.py`](model/intref.py) is the model in plain integer
Python, [`ce/calclm/core/clm_fwd.c`](ce/calclm/core/clm_fwd.c) takes one token through it in C on
the calculator, and [`ce/kernel/gen_tmv.py`](ce/kernel/gen_tmv.py) generates the table lookup loop.

## What you can run

You need [uv](https://docs.astral.sh/uv/). It fetches Python 3.14 if you don't have it.

```sh
git clone https://github.com/cwklurks/calclm.git
cd calclm
uv sync
uv run python -m pytest -p no:cacheprovider -m "not slow"
```

Expect about 1,400 tests to pass and about 2,400 to skip. That's normal. The skipped ones need
something that isn't published, usually the model or a calculator ROM, and each one says what.

You can also build the calculator program with the
[CE C toolchain](https://github.com/CE-Programming/toolchain). The
[engine notes](ce/calclm/README.md) have the steps. It builds without a model, but it can't write
anything without one.

<details>
<summary>What won't run, and other details</summary>

- Judging programs needs the CEmu emulator, a Python harness around it that isn't published
  (`eval/emu.py` looks for it in the folder named by `CALCLM_CEMU_ROOT`) and a TI-84 Plus CE ROM
  of your own.
- Training needs the training programs, and the browser demo and the device checks
  need the exported model from the video. None of those are published. The training code itself runs on toy
  models in `model/tests`.
- Rebuilding the training data from the original sites is described in
  [the corpus report](corpus/CORPUS.md), but hasn't been checked from a fresh clone.
- On Linux, `uv sync` installs PyTorch with its CUDA libraries, about 3 GB to download and
  5 GB on disk. Every test runs on the CPU.
- On an Apple silicon Mac, 12 tests fail or stop with an error. Five compare training runs
  with exact hashes recorded on Linux, and seven compile C code that Apple's clang rejects or lays
  out differently from GCC.
- pip isn't supported, because the repository isn't a package. Without uv, install the
  dependencies listed in `pyproject.toml` into a Python 3.14 environment and run pytest from the
  top folder.
- The 20 set-aside formulas are public now, in `lab/tasks_v2.py`, so later work on them can't
  count as a blind test.

</details>

## What is not published, and why

**There's nothing to install on a calculator yet, and the model in the video stays private.** That
model repeats some of what it was trained on. In a review of an earlier version, 44 of 300
programs had credit lines naming real people, many of them minors when they wrote their programs.
The training data has been cleaned since, but the model still copies, so its weights aren't here.
[The numbers behind that](docs/RESULTS.md#copying-and-why-the-weights-are-private) are in the
detailed results.

These aren't here either:

- **Programs the model in the video wrote**, apart from the few examples in the blog post.
- **The training programs.** They came from ticalc.org, TI-Planet and public GitHub repositories,
  and they belong to the people who wrote them. Cemetech was skipped because it opts out of AI
  training, but copies of Cemetech files on ticalc.org weren't filtered out.
- **The calculator's ROM**, which can't be redistributed.
- **The research notes and run records.** The paper reports their results.

If you wrote one of the training programs and want it left out of future training, or something
here is yours and you want it taken down,
[open an issue](https://github.com/cwklurks/calclm/issues). Please leave out personal details and
program text. This won't change the existing model, which stays private.

Running CalcLM also takes a jailbreak called arTIfiCE, because the calculator won't start this
kind of code by itself.

This repository is exported from a private one. [What the export leaves out](docs/PUBLIC-EXPORT.md)
lists every kind of file that was removed or edited.

## Credits

Other people have put language models on calculators too:

- [eZ80-ai](https://github.com/tornadus/ez80ai) got a small chat model going on this same
  calculator in April 2026.
- [ti84-ce-local-llm](https://github.com/Problm1/ti84-ce-local-llm) did it again in November.
- [ti84-llm-math](https://github.com/RileyGreiff/ti84-llm-math) adds and subtracts on an emulated
  TI-84 Plus.

The model is a [llama2.c](https://github.com/karpathy/llama2.c)-style decoder with weights in the
style of [BitNet b1.58](https://arxiv.org/abs/2402.17764). [T-MAC](https://arxiv.org/abs/2407.00088)
and [bitnet.cpp](https://arxiv.org/abs/2502.11880) also read sums from tables, on ordinary
computers. CalcLM is built with the
[CE C toolchain](https://github.com/CE-Programming/toolchain), tested in
[CEmu](https://github.com/CE-Programming/CEmu), started with
[arTIfiCE](https://github.com/yvantt/arTIfiCE), and reads calculator files with
[tivars](https://github.com/TI-Toolkit/tivars_lib_py).

## Licence

The code is under the [MIT licence](LICENSE), copyright (c) 2026 cwklurks. One file is different:
`ce/tools/shim.c` is GPL-3.0-or-later, because it adapts code from CEmu
([licence text](https://www.gnu.org/licenses/gpl-3.0.txt)).

The paper, the blog post and the other prose are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
([legal code](LICENSES/CC-BY-4.0.txt)). You can share and adapt them if you credit cwklurks. The
blog's Funnel fonts have [their own licence](docs/blog/fonts/OFL.txt).

CalcLM is by cwklurks.
