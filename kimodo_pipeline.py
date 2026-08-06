#!/usr/bin/env python3
"""Compatibility entry point for the radar-motion workflow.

New code should invoke ``kimodo_radar`` or ``python -m kimodo.radar_motion``.
The ``screen`` alias and activity constants remain available for older radar
scripts that imported them from this file.
"""

from __future__ import annotations

from kimodo.radar_motion.catalog import ACTIVITY_CATALOG
from kimodo.radar_motion.cli import main
from kimodo.radar_motion.validation import DEFAULT_FPS, legacy_screen

FPS_DEFAULT = DEFAULT_FPS
ACTIVITIES = {
    key: {
        "prompt": spec.prompts[0],
        "prompts": spec.prompts,
        "validation_profile": spec.validation_profile,
    }
    for key, spec in ACTIVITY_CATALOG.items()
}
screen = legacy_screen


if __name__ == "__main__":
    main()
