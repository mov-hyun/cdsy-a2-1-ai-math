"""Regression checks for convergence diagnostics and short optimizer paths."""

import unittest
from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.optimizer import (
    Momentum, VanillaGD, optimize, plot_convergence_paths, quadratic_gradient, settling_step,
)


class OptimizerRegressionTests(unittest.TestCase):
    """Exercise the edge cases of the assignment's convergence experiments."""

    def test_nonfinite_losses_break_the_settled_tail(self):
        """A settled tail starts after the last nonfinite or too-large loss."""
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                self.assertIsNone(settling_step([0.0, invalid], 0.1))
                self.assertEqual(settling_step([0.0, invalid, 0.1, 0.0], 0.1), 2)

    def test_render_short_paths(self):
        """Render plots even when fewer than five updates have been requested."""
        for steps in (0, 1, 2, 4, 5):
            with self.subTest(steps=steps):
                paths = {
                    name: optimize(method, quadratic_gradient, [5, 5], steps)
                    for name, method in [("Vanilla GD", VanillaGD()), ("Momentum", Momentum())]
                }
                figure = Figure()
                plot_convergence_paths(figure.subplots(), paths)
                png = BytesIO()
                FigureCanvasAgg(figure).print_png(png)
                self.assertTrue(png.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))
