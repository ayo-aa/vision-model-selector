import unittest

from vision_model_selector.initialization import (
    build_variance_trace,
    he_weight_variance,
    variance_for_preset,
)


class InitializationTests(unittest.TestCase):
    def test_he_initialization_has_stable_idealized_variance(self) -> None:
        trace = build_variance_trace(
            fan_in=100,
            depth=10,
            weight_variance=he_weight_variance(100),
        )

        self.assertAlmostEqual(trace.multiplier, 1.0)
        self.assertEqual(trace.regime, "approximately stable")
        for value in trace.activation_variances + trace.gradient_variances:
            self.assertAlmostEqual(value, 1.0)

    def test_one_over_fan_in_shrinks_and_four_over_fan_in_grows(self) -> None:
        shrinking = build_variance_trace(
            fan_in=100,
            depth=3,
            weight_variance=variance_for_preset(100, "shrinking"),
        )
        growing = build_variance_trace(
            fan_in=100,
            depth=3,
            weight_variance=variance_for_preset(100, "growing"),
        )

        self.assertAlmostEqual(shrinking.activation_variances[-1], 0.125)
        self.assertEqual(shrinking.regime, "shrinking")
        self.assertAlmostEqual(growing.activation_variances[-1], 8.0)
        self.assertEqual(growing.regime, "growing")


if __name__ == "__main__":
    unittest.main()

