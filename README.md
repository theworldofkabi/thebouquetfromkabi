# BouquetFromKaBi.deV

Full-screen ASCII golden-peach butterfly bouquet animation crafted procedurally with Python, NumPy, Pygame, and FFmpeg.

## Web Showcase
- Live page: `index.html` playing `bouquet.mp4` (`1080x1920`, `30 fps`, loop, sound toggle, fullscreen).
- Target URL: `https://thebouquetfromkabi.vercel.app`

## Run Locally
```bash
python bouquet_fullscreen.py
```
This renders the 450-frame `1080x1920 @ 30 fps` full-screen animation to `output/bouquet_fullscreen_1080x1920.mp4` and opens a looping desktop preview window (`Space` to pause/resume, `Esc` to close).

Optional flags:
- `--preview-only` — open the existing rendered MP4 without re-rendering
- `--no-preview` — render the MP4 without opening the preview window
- `--workers N` — override parallel render worker count
