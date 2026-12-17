# Output-Space Descent Shaping — Project Website

Standalone, zero-build static academic website for **Output-Space Descent Shaping (Muon -> YHO -> Fast YHO)**.

## Files
- `index.html` — Main interactive article in three chapters, The Illusion, The Principle and The Predictions. The light edition is the default. Use `?cover=dark` to open the dark edition. Use `?step=1960&rules=exact_yho,fast_yho&loss=split#loss-breakdown` to inspect the instantaneous loss terms at arrival. The plots display 21-step trailing means, with dots at the current raw values. The target distance is the maximum over both samples.
- `styles.css` — Responsive editorial styling harmonized with the S-valley warm-walls palette
- `svalley3d.js` replays the 2,561 states of each rule in `assets/trajectories.js` with synchronized 3D, overhead, loss and displacement readouts. The data are row-major little-endian float32 sample coordinates indexed by rule, step, output axis and sample. The original experiment runs in float64. Use `python assets/valley.py` with NumPy to regenerate the five CSV files in the current directory.
- `companion.js` and `companion.css` supply sharing and presentation. The three channel links include campaign-level UTM tags only. No analytics service is installed. Incoming query parameters are not copied into experiment links.
- `assets/cover.svg` and `assets/cover-light.svg` are self-contained website covers. Each combines vector lettering, logo, paths and markers with a transparent valley surface rendered at 3× resolution. Keep the PNG editions for social previews.
- `assets/preview.png` is a 1200 by 630 illustration at step 1,960. The valley bends from side to side as the floor descends from the top of the image toward the bottom. It shows smoothed paths for the first sample, with transverse offsets enlarged. Where the paths overlap, only the additional progress is shown. A diamond, triangle and circle mark the three runs, each at its original position. The default social preview uses `assets/preview-light.png`. Use the explorer or CSV files for quantitative comparisons.
- Fonts and KaTeX 0.16.11 are local. Licenses are in `assets/` and `assets/katex/`.
- `app.js` — Live Interactive Lab I (Two-Sample Canyon & Rotating Singular Basis) and Lab II (Exact 2x2 Sylvester Solver & Control Plane)
- `assets/s-valley-paper-warm-walls.gif` — Original repository animated GIF (accessible via the "Original GIF" toggle)

## Local Preview
Run any static file server from this directory:

```bash
python3 -m http.server 8765
```

Then open `http://localhost:8765` in your browser.

## Deployment

GitHub Pages publishes the repository root from the `main` branch at [osds-research.github.io](https://osds-research.github.io/).
