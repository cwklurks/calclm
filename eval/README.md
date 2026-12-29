# eval: running the programs

A program can look right and still give the wrong answer, so every program gets run. This folder
sends TI-BASIC programs to an emulated TI-84 Plus CE, types in the numbers they ask for and records
what appears on the screen. Deciding whether the answer is right happens in [`lab/`](../lab).

Start with [EVAL.md](EVAL.md) for the method, `driver.py` for the code that presses the keys, and
`run_programs.py` for the command line.

Running it needs the CEmu emulator, a Python harness that isn't published and a calculator ROM of
your own.
