import unittest
import numpy as np
from rsi.native_render import depth_from_accumulated_inverse


class NativeDepthNormalizationTest(unittest.TestCase):
    def test_translucent_single_surface_depth_is_opacity_independent(self):
        opacity=np.array([1., .5, .1],dtype=np.float32)
        inverse=opacity/4.
        np.testing.assert_allclose(depth_from_accumulated_inverse(inverse,opacity),4.)

    def test_multiple_depths_produce_weighted_harmonic_mean(self):
        opacity=np.array([.75],dtype=np.float32)
        inverse=np.array([.5/2.+.25/4.],dtype=np.float32)
        np.testing.assert_allclose(depth_from_accumulated_inverse(inverse,opacity),2.4)

    def test_empty_and_nonfinite_pixels_are_unknown(self):
        opacity=np.array([0.,1.,np.nan,1.],dtype=np.float32)
        inverse=np.array([0.,0.,.1,np.inf],dtype=np.float32)
        self.assertTrue(np.isnan(depth_from_accumulated_inverse(inverse,opacity)).all())

    def test_mismatched_rasters_are_rejected(self):
        with self.assertRaises(ValueError):
            depth_from_accumulated_inverse(np.ones((2,2)),np.ones((2,3)))


if __name__=='__main__': unittest.main()
