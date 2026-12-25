"""Use installed fonts without bundling commercial font assets."""

import os
from pathlib import Path

from fontTools.ttLib import TTCollection
from matplotlib import font_manager as fm

from paths import BUILD

cache = BUILD / "fonts"
cache.mkdir(exist_ok=True)
source = Path("/System/Library/Fonts/HelveticaNeue.ttc")
choice = os.environ.get("UINTA_FONT", "auto")
if choice not in ("auto", "dejavu"):
    raise ValueError("UINTA_FONT must be auto or dejavu")
if choice == "auto" and source.is_file():
    face = "Helvetica Neue"
    collection = TTCollection(source)
    font_paths = []
    for label in ("Regular", "Bold"):
        font = next(
            f
            for f in collection.fonts
            if f["name"].getDebugName(1) == face and f["name"].getDebugName(2) == label
        )
        path = cache / f"HelveticaNeue-{label}.ttf"
        font.save(path)
        fm.fontManager.addfont(str(path))
        font_paths.append(str(path))
    fm.fontManager.ttflist = [
        f for f in fm.fontManager.ttflist if f.name != face or f.fname in font_paths
    ]
    fm.fontManager._findfont_cached.cache_clear()
else:
    face = "DejaVu Sans"
    font_paths = [f.fname for f in fm.fontManager.ttflist if f.name == face]
