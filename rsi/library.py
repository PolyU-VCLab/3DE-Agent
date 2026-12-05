"""Function snapshots inside one isolated toolset."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator
from .common import ROOT, read, write, ident, digest


def generic_source(source, forbidden=()):
    tree = ast.parse(source)
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'run' for n in tree.body):
        raise ValueError('Implementation must define run(arguments, ctx)')
    # This catches explicit case constants, NOT every possible overfit. The fixed
    # semantic review and independent replay are also required for promotion.
    literals = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    for literal in literals:
        if (any(token and token in literal for token in forbidden)
                or re.search(r'(?:/data/|/dfs/|DSCF\d+|frame_\d+|_DSC\d+)', literal)):
            raise ValueError('Reusable source contains a case-specific ID/path/camera name')
    return tree


class Library:
    def __init__(self, root=None, forbidden=()):
        self.root = Path(root or ROOT / 'library')
        self.root.mkdir(parents=True, exist_ok=True)
        self.forbidden = tuple(forbidden)
        if not (self.root / 'current.json').exists():
            write(self.root / 'current.json', {})

    def current(self):
        return read(self.root / 'current.json')

    def contract(self, name, version=None):
        version = version or self.current().get(name)
        if not version:
            raise ValueError('Function is not active in this toolset')
        directory, meta = self.version(version)
        if meta['name'] != name:
            raise ValueError('Function name and version disagree')
        snapshot = directory / 'contract.json'
        return read(snapshot if snapshot.exists() else self.root / 'contracts' / (name + '.json'))

    def version(self, version):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,120}', version):
            raise ValueError('Invalid version ID')
        directory = self.root / 'versions' / version
        meta = read(directory / 'manifest.json')
        if digest(directory / 'implementation.py') != meta['source_sha256']:
            raise ValueError('Immutable version source was modified')
        live_contract = self.root / 'contracts' / (meta['name'] + '.json')
        snapshot = directory / 'contract.json'
        contract = snapshot if snapshot.exists() else live_contract
        if digest(contract) != meta['contract_sha256']:
            raise ValueError('Immutable function goal/contract was modified')
        if self.current().get(meta['name']) == version and digest(live_contract) != meta['contract_sha256']:
            raise ValueError('Active function goal/contract was modified')
        return directory, meta

    def snapshot_active_contracts(self):
        """Persist legacy active contracts alongside their immutable versions."""
        for name, version in self.current().items():
            directory, _ = self.version(version)
            snapshot = directory / 'contract.json'
            if not snapshot.exists():
                write(snapshot, self.contract(name))

    def schemas(self, selected):
        return [{'type': 'function', 'function': {
            'name': name, 'description': self.version(version)[1]['description'],
            'parameters': self.version(version)[1]['schema'], 'strict': False,
        }} for name, version in selected.items()]

    def register(self, name, goal, schema, source, description, *, seed=False,
                 hypothesis='Initial thin primitive', evidence=()):
        if not re.fullmatch(r'[a-z][a-z0-9_]{1,60}', name):
            raise ValueError('Invalid function name')
        path = self.root / 'contracts' / (name + '.json')
        if path.exists():
            raise ValueError('Function already exists in this toolset snapshot')
        generic_source(source, self.forbidden)
        Draft202012Validator.check_schema(schema)
        if schema.get('type') != 'object':
            raise ValueError('Tool arguments must be a JSON object')
        write(path, {'name': name, 'goal': goal, 'schema': schema})
        version = ident(name)
        directory = self.root / 'versions' / version
        directory.mkdir(parents=True)
        (directory / 'implementation.py').write_text(source)
        write(directory / 'contract.json', read(path))
        write(directory / 'manifest.json', dict(
            name=name, version=version, parent=None, description=description,
            hypothesis=hypothesis, evidence=list(evidence), schema=schema,
            contract_sha256=digest(path), source_sha256=digest(directory / 'implementation.py')))
        if seed:
            current = self.current()
            current[name] = version
            write(self.root / 'current.json', current)
        return version

    def record_case(self, case):
        write(self.root / 'cases' / (case['call_id'] + '.json'), case)

    def cases(self, name):
        directory = self.root / 'cases'
        return [read(p) for p in sorted(directory.glob('*.json'))
                if read(p)['name'] == name]
