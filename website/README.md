# Project page

The static page served at https://valeoai.github.io/tail2drive/. No build step: preview it with

```
cd website && python3 -m http.server 8000   # then open http://localhost:8000
```

| Path | What |
| --- | --- |
| `index.html`, `assets/css`, `assets/js` | the page |
| `assets/data/site.json` | scenario titles, descriptions, categories and per-policy outcomes (seed-1 release scores) |
| `v/teaser.mp4`, `teaser-960.mp4`, `teaser.jpg` | 4 × 3 mosaic of 12 hazards, and its phone version |
| `g/<id>.mp4`, `.jpg` | gallery card clip and poster |
| `g/<id>-large.mp4`, `-hazard.mp4` | chase and roadside views shown when a card is opened |

[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) deploys this folder on every push to `main` that touches it.
