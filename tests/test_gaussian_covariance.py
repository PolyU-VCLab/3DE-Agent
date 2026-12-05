import unittest

import numpy as np

from rsi.gaussian_covariance import covariance_to_scale_rotation


def matrix_from_quaternion(q):
    w, x, y, z = q.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)


class GaussianCovarianceTest(unittest.TestCase):
    def test_random_world_covariances_and_similarity(self):
        rng = np.random.default_rng(14)
        a = rng.normal(size=(300, 3, 3))
        cov = a @ a.transpose(0, 2, 1) + 1e-5*np.eye(3)
        transform, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(transform) < 0:
            transform[:, 0] *= -1
        scales, q = covariance_to_scale_rotation(cov, rotation=transform, scale=2.3)
        r = matrix_from_quaternion(q)
        reconstructed = (r*scales[:, None, :]**2) @ r.transpose(0, 2, 1)
        expected = 2.3**2 * (transform[None] @ cov @ transform.T[None])
        np.testing.assert_allclose(reconstructed, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-12)

    def test_degenerate_and_empty(self):
        cov = np.array([np.diag([1e-16, 1., 2.]), np.eye(3)])
        scales, q = covariance_to_scale_rotation(cov)
        r = matrix_from_quaternion(q)
        np.testing.assert_allclose((r*scales[:, None, :]**2) @ r.transpose(0, 2, 1), cov, atol=1e-12)
        scales, q = covariance_to_scale_rotation(np.empty((0, 3, 3)))
        self.assertEqual(scales.shape, (0, 3))
        self.assertEqual(q.shape, (0, 4))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            covariance_to_scale_rotation(np.array([np.diag([-1., 1., 1.])]))
        with self.assertRaises(ValueError):
            covariance_to_scale_rotation(np.ones((1, 3, 3)), rotation=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            covariance_to_scale_rotation(np.ones((1, 3, 3)), scale=0)


if __name__ == '__main__':
    unittest.main()
