# corpus: where the training programs came from

The code that collected and cleaned the TI-BASIC programs CalcLM learned from. The programs
themselves aren't here, because they belong to the people who wrote them.

- `fetch_*.py` download from ticalc.org (and a 2014 archive of it), TI-Planet and public GitHub
  repositories. `polite.py` handles robots.txt and waiting between requests.
- `extract.py` pulls the programs out of the downloaded files, `clean.py` scrubs names and credit
  lines and removes duplicates, and `build.py` writes the training data.
- `tokenize.py` and `vocab.json` are the 781 tokens the model can read and write.
- [CORPUS.md](CORPUS.md) is the full report: sources, counts, filters and a survey of licences.

If one of your programs is in there and you'd like it left out of future training,
[open an issue](https://github.com/cwklurks/calclm/issues).
