# Output-Space Descent Shaping — Project Website

Standalone, zero-build static academic website for **Output-Space Descent Shaping (Muon -> YHO -> Fast YHO)**.

## Files
- `index.html` — Main Distill-style interactive paper page
- `styles.css` — Responsive editorial styling harmonized with the S-valley warm-walls palette
- `svalley3d.js` — Interactive 360-degree rotatable 3D S-shaped valley explorer + synchronized 2D overhead & log-loss panels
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
