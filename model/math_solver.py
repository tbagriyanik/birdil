"""Backward-compatible re-export of the math engine.

The deterministic solvers previously lived entirely in this module. They have
been split into domain modules under ``model/math/`` (arithmetic, equations,
percentages, fractions, geometry, physics, units, text_analysis, parser).
This module re-exports the public API so existing imports such as
``from model.math_solver import solve_math_text`` keep working unchanged.
"""

from model.math import expand_math_continuation, solve_math_text

__all__ = ["expand_math_continuation", "solve_math_text"]
