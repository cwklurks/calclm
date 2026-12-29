# ce: the calculator program

Everything that runs on the TI-84 Plus CE, or measures code that does.

- [`calclm/`](calclm) is CalcLM itself. `core/` holds the model in C, with the slow parts in eZ80
  assembly under `core/ez80/`. `src/` is the part you see: the menu and the screen.
  [Its README](calclm/README.md) has the engine notes and how to build it.
- [`kernel/`](kernel) generates the lookup loop, the code that reads five weights at a time from a
  table. [BENCH.md](BENCH.md) explains how it was timed.
- `tools/` has the Python scripts that build, bundle, run and time all of this in the CEmu emulator.
- `tests/` checks the C and assembly against the Python version in [`model/`](../model). Most of
  them skip without the exported model or a calculator ROM, and neither is published.
