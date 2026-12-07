"""The colours Kinetix's pixel renderer produces, and the class of each.

Measured on lossless frames of all 74 hand-designed levels (kinetix-env 3.0.2,
uint8 by truncation): exactly these 21 colours occur at 256 px and 1024 px.
Dynamic shapes use the role colour, fixed shapes a darker variant.
"""

from __future__ import annotations

import numpy as np

from cil.metrics.physics import BACKGROUND, DECORATION, GOAL, HAZARD, NEUTRAL, TARGET, Palette

_ENTRIES = [
    ((255, 255, 255), BACKGROUND),
    ((160, 160, 160), NEUTRAL),      # dynamic shape without a role
    ((80, 80, 80), NEUTRAL),         # fixed shape without a role
    ((0, 204, 0), TARGET),           # green: must touch the goal
    ((0, 102, 0), TARGET),           # fixed green
    ((0, 102, 204), GOAL),           # blue
    ((0, 51, 102), GOAL),            # fixed blue
    ((255, 102, 102), HAZARD),       # red
    ((127, 51, 51), HAZARD),         # fixed red
    ((0, 0, 0), DECORATION),         # outlines and circle direction marks
    ((93, 93, 93), DECORATION),      # thruster texture
    ((255, 255, 0), DECORATION),     # joint and thruster binding colours and their shades
    ((254, 254, 0), DECORATION),
    ((195, 195, 0), DECORATION),
    ((131, 131, 0), DECORATION),
    ((255, 0, 255), DECORATION),
    ((254, 0, 254), DECORATION),
    ((195, 0, 195), DECORATION),
    ((131, 0, 131), DECORATION),
    ((0, 255, 255), DECORATION),
    ((255, 153, 51), DECORATION),
]

KINETIX = Palette(
    colours=np.array([c for c, _ in _ENTRIES], np.uint8),
    classes=np.array([k for _, k in _ENTRIES], np.uint8),
)

_LUT: np.ndarray | None = None


def kinetix_lut() -> np.ndarray:
    """Cached nearest-colour table for the Kinetix palette."""
    global _LUT
    if _LUT is None:
        _LUT = KINETIX.lut()
    return _LUT
