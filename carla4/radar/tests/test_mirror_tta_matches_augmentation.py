"""Pin the test-time mirror view to the training augmentation.

Both evaluators average the model over a mirrored copy of the point cloud.
That view is only meaningful if it is the same transform the trainer applies:
``PreparedGhostDataset`` negates the azimuth and recomputes the physical
features. Flipping the wrong column yields a physically impossible feature
vector, and it silently cut validation AUPRC by ~0.30 before this test existed.
"""

import unittest

import numpy as np

from radar.ghost_detection.features import mirror_features, physical_features


class MirrorFeaturesMatchesAzimuthNegation(unittest.TestCase):
    def test_mirror_equals_recomputed_negative_azimuth(self):
        rng = np.random.default_rng(7)
        count = 256
        ranges = rng.uniform(2.0, 80.0, count).astype(np.float32)
        azimuth = rng.uniform(-1.2, 1.2, count).astype(np.float32)
        velocity = rng.uniform(-20.0, 20.0, count).astype(np.float32)
        amplitude = rng.uniform(0.0, 500.0, count).astype(np.float32)
        age = rng.uniform(0.0, 0.4, count).astype(np.float32)
        relative_amplitude = rng.normal(0.0, 0.5, count).astype(np.float32)
        doppler_residual = rng.normal(0.0, 0.5, count).astype(np.float32)
        density = rng.uniform(0.0, 4.0, count).astype(np.float32)

        original = physical_features(
            ranges,
            azimuth,
            velocity,
            amplitude,
            age,
            relative_amplitude,
            doppler_residual,
            density,
        )
        negated = physical_features(
            ranges,
            -azimuth,
            velocity,
            amplitude,
            age,
            relative_amplitude,
            doppler_residual,
            density,
        )

        np.testing.assert_allclose(
            mirror_features(original), negated, atol=1e-5, rtol=0.0
        )

    def test_mirror_flips_only_y_and_sin_azimuth(self):
        features = np.arange(11, dtype=np.float64).reshape(1, 1, 11)
        mirrored = mirror_features(features)
        changed = np.flatnonzero(mirrored.reshape(-1) != features.reshape(-1))
        self.assertEqual(sorted(changed.tolist()), [1, 3])


if __name__ == "__main__":
    unittest.main()
