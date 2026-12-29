# Results in detail

The measurements behind the [README](../README.md), moved here to keep that page short. The
[paper](https://cwklurks.github.io/calclm/paper/calclm-paper.html) is the full account, and its
glossary defines the run and milestone names used below (E7, W, L4c-s11, M4).

CalcLM runs on unmodified hardware (TI-84 Plus CE, Python edition, rev M, OS 5.8), with native code
started through arTIfiCE and the CE C libraries. The calculator does all of the work itself, with
no computer attached.

## What was measured

- **Release check.** The v2.6 menu supplies a title and input requests. The model completes
  the program. An earlier model's successes determined which ten formulas made the menu.
  The host reference generated 100 programs per formula. Running them in CEmu on TI-OS gave
  [280 passes in 1,000 attempts](https://cwklurks.github.io/calclm/paper/calclm-paper.html#menu-results).
  Each pass required correct answers on three input sets.
- **Hardware check.** Eight programs written on the calculator have been compared with the PC
  reference, and all eight match byte for byte. Four are v2.6's: two compared on 21 November
  and two on 21 December. The other four came from earlier models. The v2.3-rc2 build, which
  has the same model shape as v2.6, ran at 0.67 tokens per second on the calculator. The v2.6
  figure of 0.669 comes from CEmu.
- **Unseen formulas.** In [E10](https://cwklurks.github.io/calclm/paper/calclm-paper.html#s5-12),
  before training data cleanup, the 60,000-step recipe passed 78 of 32,000 attempts
  (0.24%) on 20 held-out formulas across 16 training runs. This experiment predates v2.6.

It generalises to almost nothing beyond the formulas it saw often in training; the contribution
is the engine and the measurement.

## What it found

The numbers come from the paper, as of 21 November 2026. The current release is v2.6, with
the topic menu, released on 21 November: the hardware-checked v2.6-rc2 bundle, unchanged. A
release here is the build installed on the author's calculator; it is not distributed.

The older program and speed figures below are v2.3-rc2's, an unreleased candidate whose model is
the best of 16 training runs of the E10 wide model. Selecting that run after scoring all 16
flatters the recipe a little.

**Without a prompt** (what the calculator does on its own: a program on a random topic), of 300
programs about 1 in 3 run cleanly, finishing without an error or a hang and showing something.
About 1 in 5 have the shape of a math tool (they ask for numbers); without a prompt, nothing
checks whether they compute the right thing.

**With a prompt** (measured in the emulator). The model is given the opening of a program, a
title and the lines that ask for inputs, and writes the rest.
- On 40 practice formulas (circle area, Fahrenheit to Celsius and so on), about 7% of attempts
  are right (139 of 2,000).
- On 20 held-out formulas, 0.6% are right (6 of 1,000, all on one formula). The project never
  used these formulas to make training data, prompts or rewards, but the human-written programs
  it trained on could include some of them.
- Most passes come from a handful of formulas: 7 formulas give 90% of them.
- The project's milestone is 10%, averaged over training runs. The recipe's average is 4.7%,
  so the milestone has not been reached.

**Speed.** 0.67 tokens per second on a real calculator. Programs average about 16 minutes,
and nearly half run to the 1,024-token cap, about 25 minutes.

**What the experiments found:**
- **Correctness had to be measured directly.** An early score rose fifteen-fold. Then a blind
  audit found that none of 150 passing programs used the right formula. The task suite was
  built after that, and has been tightened twice since.
- **Some things helped:** real human-written math programs as training data, a wider model,
  and training four times longer.
- **Some things did not:** training eight times longer, distillation from a larger model, and
  drilling the model on practice tasks.
- **Verified extra programs did not teach new formulas.** These were programs written by
  another AI and checked in the emulator. They did not help on unseen formulas, and in larger
  doses they hurt.
- **A bigger model helps but does not fit.** A model with 8 layers instead of 6 scored 6.6%
  against 5.0% for its control. It does not fit the calculator's memory, file and speed limits,
  and attempts to shrink its memory needs have not closed the gap. On cleaned training data,
  the bigger model in its device format beat today's shape by 0.92 points, a marginal pass:
  the 95% interval runs from 0.02 to 1.81 points.
- **E22 met its accuracy margin without demonstrating less copying.**
  Dropping some sources, scrubbing credit and address patterns and removing duplicates left
  the score within its margin. The project adopted the cleaned data for its cleanliness.
- **On the calculator's topic menu, picking the right training run matters as much as model
  size.** An exploratory sweep of 64 trained models (68,000 programs) found the bigger model's
  runs 3.3 points ahead of today's shape on average (24.7% against 21.4%). But on fresh
  programs the selected larger model scored 28.6% against 28.4% for the device-ready model
  and 28.2% for v2.5-rc1. The larger model's lead over the device-ready model was uncertain
  (paired 95% interval from -3.2 to +3.6 percentage points). The project deferred the port.
  The v2.6 build uses the selected six-layer model. Its
  hardware check passed that day, byte-identical on the two programs compared, and two more
  programs matched on 21 December.

## Copying, and why the weights are private

v2.6's weights are not published. The model reproduces training text: a review of an earlier
model's programs found credit lines that name real people, often minors when they wrote the
programs, in 44 of 300 programs. In one experiment (E22 in the paper), the cleaned recipe copied
training text in 87 of 16,000 programs (0.54%). In a separate exploratory check of v2.6, a weak
local rater flagged a possible name or handle in 49 of 300 unprompted programs. The cleaning
process used the same rater during tuning, which limits what the comparison can show. Many
training sources also carry no licence or a GPL licence (see “Licensing and terms” in
[the corpus report](../corpus/CORPUS.md)). An exploratory alternative restricted human programs
to selected licence tiers and added synthetic data. It retained the original vocabulary and scrubber lexicon. It got
7 of 1,000 menu programs right, compared with 284 for the v2.6 model on the same prompts and
seeds. The project did not release that alternative.

## Exams

Nothing installable is published, so there is no CalcLM to put on a calculator. Formula Ten, the
second model, runs only in the blog post. Running CalcLM on a calculator needs a jailbreak
(arTIfiCE) to start native code. A stored program for a known formula avoids the
generation delay and can be checked in advance.
