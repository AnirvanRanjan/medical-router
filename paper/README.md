# Workshop paper

`main.tex` (ICLR 2027 style, anonymous for review), `refs.bib`, figures in `figs/` made by
`make_figures.py` from the same code as `scripts/04_analyse.py`.

```bash
python3 paper/make_figures.py                 # from the repository root; needs data/ and data/scores/
cd paper && latexmk -pdf main.tex             # -> main.pdf
```

Or upload the `paper/` folder to Overleaf. For the camera-ready, uncomment `\iclrfinalcopy` and add the
author block; if the workshop gives its own style file, swap it in for `iclr2027_conference.sty`.
