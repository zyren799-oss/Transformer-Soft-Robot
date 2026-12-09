# RoboSoft 2027 Overleaf package

This directory is a self-contained RoboSoft/RAS conference paper project. It
uses the official US-Letter configuration
`\\documentclass[letterpaper,10pt,conference]{ieeeconf}`; the matching
`ieeeconf.cls` is included in the package. The compiled anonymous-review paper
is six pages. It reports the compact 2.306M-parameter Transformer trained on
the unfiltered 100,000-shape simulation set and deployment-time inversion of
the pre-attention state `H0 [11,192]`.

## Compile on Overleaf

1. Upload the contents of this directory as a new Overleaf project.
2. Set `main.tex` as the main document.
3. Use pdfLaTeX. The bibliography is in `references.bib`.

Do not replace `ieeeconf.cls` with `IEEEtran.cls`: the conference and journal
classes have visibly different title, heading, author-footnote, and margin
layouts.

## Local compile

```bash
tectonic main.tex
```

## Photograph placeholders

Two framed placeholders are intentionally retained in `main.tex`:

- the robot photograph in the Introduction;
- the complete experimental setup photograph.

Search for `Replace this box` and replace the corresponding
`\photoplaceholder{...}{...}` line with an `\includegraphics` command. The
current source uses `Anonymous Authors`; restore the author block only for the
camera-ready version.

## Reproducing figures

The Report 1 experiment figures are in `figures/report1/` as PDF, SVG, and PNG.
They can be regenerated with:

```bash
python tools/generate_report1_figures.py
```

The overview diagram is regenerated separately with:

```bash
python - <<'PY'
import importlib.util
from pathlib import Path
p = Path('tools/generate_figures.py').resolve()
s = importlib.util.spec_from_file_location('paper_figures', p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
m.configure_style()
m.method_overview()
PY
```

The numerical sources used by the paper are:

- `reports/report1_forward_benchmark.json`
- `reports/report1_mujoco_state_estimation.json`
- `reports/report1_real_state_estimation.json`

The included PDF figures are already generated, so Overleaf does not require
the local data, checkpoint, Python environment, or figure-generation script.
