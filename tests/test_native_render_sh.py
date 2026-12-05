from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi.native_render import gaussian_sh_degree


class NativeRenderSHTests(unittest.TestCase):
    def test_infers_actual_sh_layout_without_reading_payload(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'point_cloud.ply'
            for degree in range(5):
                count=3*((degree+1)**2-1)
                lines=['ply','format binary_little_endian 1.0','element vertex 1','property float x']
                lines += [f'property float f_rest_{i}' for i in range(count)]
                lines += ['element face 0','property list uchar int vertex_indices','end_header']
                path.write_bytes(('\n'.join(lines)+'\n').encode()+b'\xff')
                self.assertEqual(gaussian_sh_degree(path),degree)

    def test_rejects_incomplete_and_invalid_layout(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'point_cloud.ply'
            path.write_bytes(b'ply\nelement vertex 1\nproperty float f_rest_2\nend_header\n')
            with self.assertRaisesRegex(ValueError,'layout'):gaussian_sh_degree(path)
            path.write_bytes(b'ply\nelement vertex 1\n')
            with self.assertRaisesRegex(ValueError,'Incomplete'):gaussian_sh_degree(path)


if __name__=='__main__':unittest.main()
