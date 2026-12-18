# Two-Chain Parity-Block E-Detectors for Delayed-Feedback Conformal Monitoring

**Author:** MEKLAT  
**Preprint / DOI:** [10.5281/zenodo.25366758](https://doi.org/10.5281/zenodo.25366758)

LaTeX source (`main.tex`, `references.bib`), figures (`figures/`), and Python reproduction scripts (`code/`) for the technical note on PARITY-E.

## Requirements

- Python 3.9+ with `numpy`, `scipy`, and `matplotlib`
- LaTeX (`pdflatex` + `bibtex`, with `lmodern`, `natbib`, `booktabs`, `tabularx`, `microtype`, `hyperref`)

## Run Order & Random Seeds

Run from the repository root:

1. **Table 2 — Strict null calibration (2,000 reps, 95% Wilson CIs)** — seed `2026`
   ```bash
   python3 code/run_null_2000.py
