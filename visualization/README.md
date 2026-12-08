# Visualization & Academic Diagrams

Self-contained scripts for regenerating all statistical charts (300 DPI) and Mermaid architecture/flow diagrams used in the thesis and benchmark analysis.

## Contents
- `generate_charts.py`: Generates statistical charts (4-phase progression, cross-backbone comparison, Stratified Paired Bootstrap 95% CI Forest Plot, 12-task F1 heatmap, LoRA rank & 3-seed stability, and Contextual Calibration diverging bars) directly from `results/statistical_significance_audit.json`.
- `render_mermaid.py`: Renders all `.mmd` diagrams in `mermaid/` to high-resolution PNGs (`-s 3 -b white`) via `@mermaid-js/mermaid-cli`.
- `mermaid/`: Clean Mermaid diagram sources (also directly importable into Draw.io via *Arrange → Insert → Advanced → Mermaid*).

## Usage
```bash
# 1. Generate statistical matplotlib charts (outputs to visualization/output/)
python visualization/generate_charts.py

# 2. Render Mermaid diagrams (requires Node.js / npx)
python visualization/render_mermaid.py
```
