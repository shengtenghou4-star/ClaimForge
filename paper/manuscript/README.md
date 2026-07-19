# ClaimForge Manuscript

**Title:** *When Fraud Models Look Better Than They Are: Feature Timing, Benchmark Artifacts, and Budget-Constrained Investigation Triage*

The manuscript is stored as a modular IEEE-style LaTeX source:

- `main.tex` - front matter and section assembly;
- `sections/` - complete main-paper sections;
- `supplement.tex` - full supplementary report;
- `tables/` - verified supplementary tables;
- `../references.bib` - bibliography.

Publication figures are generated from the successful experiment artifacts. The final submission package also contains rendered figures and preflighted PDFs. The authoritative numerical sources are `paper/RESULTS_LEDGER.md`, `paper/VERIFIED_STATISTICS.md`, and the CI artifacts produced by the paper workflows.

## Compile

After placing the generated PNG figures in `paper/manuscript/figures/`:

```bash
cd paper/manuscript
pdflatex -interaction=nonstopmode main.tex
bibtex main          # `bibtex8 main` is an equivalent fallback
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode supplement.tex
pdflatex -interaction=nonstopmode supplement.tex
```

The completed reference render is 10 double-column pages, with a 16-page supplement. Both PDFs were rendered to page images, visually inspected, and passed PDF preflight.

## Evidence boundaries

The paper does not claim state-of-the-art fraud detection, real-carrier validation, realized savings, fairness certification, or definitive proof that `Fault` is post-referral leakage. The Vehicle Claims cleanup is a disclosed post-hoc diagnostic rather than a new confirmation estimate.
