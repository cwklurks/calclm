# lab: deciding what counts as right

The formulas the model is tested on, the rules for a right answer, and the statistics.

| File | What it does |
|---|---|
| `tasks.py` | The 40 practice formulas and the first version of the rules |
| `tasks_v2.py` | Stricter rules, and the 20 formulas set aside for testing |
| `tasks_v3.py` | Two more rules, used as a second opinion |
| `score.py`, `stats.py` | Pass rates, confidence intervals and significance tests |
| `sample.py`, `e14.py` | Writing programs in bulk on a PC, with or without a prompt |
| `budget.py` | What a model of a given shape would cost on the calculator, before training it |
| `mathtier.py`, `game.py`, `function.py` | Earlier measures of whether a program works, from before the rules checked its answer |

A program is right only if it shows the correct answer for three different sets of inputs. The
code that ran each experiment isn't published. The
[paper](https://cwklurks.github.io/calclm/paper/calclm-paper.html) reports the results.
