import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from rsi.native_models import opsd_view_batches, repair_views


class OpsdBatchTests(unittest.TestCase):
    def test_batches_cover_every_nonreference_once_and_keep_anchor(self):
        for count in (1, 2, 9, 10, 11, 19, 20, 100):
            for reference in (0, count // 2, count - 1):
                batches = opsd_view_batches(count, reference)
                valid = [i for _, group in batches for i in group]
                self.assertEqual(valid, [i for i in range(count) if i != reference])
                self.assertTrue(all(len(slots) == 10 and slots[0] == reference
                                    and slots[1:1 + len(group)] == group
                                    for slots, group in batches))

    def test_single_view_keeps_full_reference_and_expands_indicator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new('RGB', (576, 576), 'red').save(root/'view.png')
            Image.new('RGB', (576, 576), 'blue').save(root/'reference.png')
            mask = np.full((576, 576), 255, dtype=np.uint8)
            mask[288, 288] = 0
            Image.fromarray(mask).save(root/'indicator.png')
            (root/'cameras.json').write_text(json.dumps([{'img_name':'view.png'}]))
            result = repair_views({'images':[str(root/'view.png')],
                                   'indicators':[str(root/'indicator.png')],
                                   'reference':str(root/'reference.png'),
                                   'cameras':str(root/'cameras.json')}, {}, root/'out')
            self.assertEqual(result['batch_count'], 0)
            self.assertEqual(Image.open(result['images'][0]).getpixel((0, 0)), (0, 0, 255))
            expanded = np.asarray(Image.open(Path(result['indicators_expanded'])/'view.png'))
            self.assertEqual(expanded[288, 268], 0)
            self.assertEqual(expanded[288, 267], 255)

    def test_rejects_missing_indicator_and_unknown_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, 'one corresponding indicator'):
                repair_views({'images':['view.png'], 'indicators':[]}, {}, root)
            with self.assertRaisesRegex(ValueError, 'reference_view'):
                repair_views({'images':['view.png'], 'indicators':['mask.png'],
                              'reference_view':'missing'}, {}, root)


if __name__ == '__main__':
    unittest.main()
