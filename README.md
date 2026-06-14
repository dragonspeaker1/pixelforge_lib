# pixelforge_lib

Procedural pixel-art tile & sprite generation (PIL + numpy). The **single source of
truth** for the `tile` module previously duplicated across `~/ai-images`,
`~/Projects/pixelry`, and `~/Projects/lodestar`'s art-build scripts.

It exposes a top-level `tile` module, so consumers keep using `import tile as T`.

## Install (editable, into each project's venv)
```
pip install -e /Users/jcarruthers/Projects/pixelforge_lib
```
Then in any project: `import tile as T`. No `PYTHONPATH` hacks needed.

## Consumers
- **lodestar** — `scripts/build_*.py` generate terrain/water/sprite assets.
- **pixelry** — the pixel-art tool / UI.
- **ai-images** — `pixel_ui.py`, `theme-park-girls/`.

## Note
These are dev-time content-generation tools. Games built with Lodestar ship the
**rendered PNGs** (committed in the engine repo), not this library — so depending on
pixelforge_lib adds no runtime/distribution requirement to a shipped game.
