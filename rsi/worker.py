"""Execute one immutable tool snapshot; JSON IPC stays local to its invocation."""
import importlib.util
import json
import math
import sys
from pathlib import Path, PurePath
from .sdk import Context


def json_result(value, location='$'):
    """Convert paths and report unsupported tool return values at their field."""
    if isinstance(value, PurePath):
        return str(value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TypeError(f'Tool return {location} is a non-finite float; return a finite JSON number or null')
        return value
    if isinstance(value, (list, tuple)):
        return [json_result(item, f'{location}[{index}]') for index, item in enumerate(value)]
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f'Tool return {location} has a {type(key).__name__} key; JSON object keys must be strings')
            converted[key] = json_result(item, f'{location}[{json.dumps(key, ensure_ascii=False)}]')
        return converted
    raise TypeError(f'Tool return {location} has unsupported type {type(value).__name__}; '
                    'return JSON values, or save large data to a file and return its path')


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    source = Path(request['source'])
    spec = importlib.util.spec_from_file_location('candidate_tool', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = Context(request['endpoint'], request['token'], request['output'], request['resources'], request['stack'])
    result = module.run(request['arguments'], ctx)
    if not isinstance(result, dict):
        raise TypeError('Tool must return a JSON object')
    Path(request['result']).write_text(json.dumps(json_result(result), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
