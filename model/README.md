# model: training, and the version the calculator must match

There are two versions of the model here. The training version uses PyTorch and decimals. The other
uses only whole numbers, and it defines what the calculator has to write, byte for byte.

| File | What it does |
|---|---|
| `model.py`, `quant.py` | The transformer, trained with its weights rounded to −1, 0 or +1 |
| `train.py`, `data.py` | The training loop and its data |
| `export.py` | Turns a trained model into the integer files that the PC and the calculator read |
| `intref.py`, `intops.py` | The whole-number version. [INTREF.md](INTREF.md) describes it step by step |
| `pack.py` | Five weights to a byte, and the table lookup, in about 50 lines |
| `intmask.py`, `safety.py`, `linker.py` | What the model isn't allowed to write next, and making every `Goto` land on a real label |
| `topics.py` | The menu of ten formulas |

`distill.py` and the `kv4` files are from experiments that didn't make it onto the calculator. The
main model's weights aren't published, so the tests use toy models.
