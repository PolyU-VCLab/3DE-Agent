import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from rsi.worker import json_result, main


class ToolReturnTests(unittest.TestCase):
    def test_nested_paths_and_json_values(self):
        value = {'model':Path('/tmp/result.ply'), 'nested':[{'mask':Path('mask.png')}],
                 'values':[None, True, 3, 2.5, 'text']}
        self.assertEqual(json_result(value), {'model':'/tmp/result.ply',
            'nested':[{'mask':'mask.png'}], 'values':[None, True, 3, 2.5, 'text']})

    def test_unsupported_value_reports_nested_field_and_type(self):
        with self.assertRaisesRegex(TypeError, r'\$\["items"\]\[0\]\["bad"\].*set'):
            json_result({'items':[{'bad':{1, 2}}]})

    def test_bad_key_and_nonfinite_number_are_reported(self):
        with self.assertRaisesRegex(TypeError, r'\$\["items"\].*int key'):
            json_result({'items':{1:'value'}})
        with self.assertRaisesRegex(TypeError, r'\$\["score"\].*non-finite'):
            json_result({'score':float('nan')})

    def test_worker_serializes_returned_context_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'tool.py'
            source.write_text('def run(arguments, ctx):\n    return {"model": ctx.path("model.ply")}\n')
            request = root/'request.json'
            result = root/'result.json'
            request.write_text(json.dumps({'source':str(source),'endpoint':'unused','token':'unused',
                'output':str(root/'out'),'resources':{},'stack':[], 'arguments':{},'result':str(result)}))
            with patch.object(sys, 'argv', ['worker',str(request)]):
                main()
            self.assertEqual(json.loads(result.read_text()), {'model':str(root/'out/model.ply')})


if __name__ == '__main__':
    unittest.main()
