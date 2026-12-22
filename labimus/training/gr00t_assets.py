"""Verified local loading views; canonical checkpoints and weights stay unchanged.

GR00T's native model and processor both read model_name from checkpoint JSON.
These views relocate only those asset references. They are loader inputs, not
new trained or accepted checkpoints, and retain verified links to their source.
"""
from __future__ import annotations

import copy
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile

REPOSITORY = 'nvidia/Cosmos-Reason2-2B'
MANIFEST = 'labimus_asset_manifest.json'
BACKBONE_VIEW = Path('_assets') / REPOSITORY
EXPECTED_ASSETS = json.loads((Path(__file__).parents[1] /
    'configs/assets/gr00t_cosmos_reason2_2b.json').read_text())


def _read(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _relative(name):
    if (not isinstance(name, str) or not name or Path(name).is_absolute()
            or '..' in Path(name).parts or str(Path(name)) != name):
        raise ValueError('Invalid loader payload path')
    return name


def verify_backbone(backbone):
    """Compare complete native assets to the pinned official repository revision."""
    root = Path(backbone).expanduser().resolve()
    expected = copy.deepcopy(EXPECTED_ASSETS)
    required = {row['path'] for row in expected['files']}
    # Include only fixed loader inputs and inert repository documentation. In
    # particular, Transformers discovers unlisted processor/template files too.
    for path in root.iterdir():
        documentation = path.is_file() and (path.suffix in ('.md', '.png')
            or path.name in ('.gitattributes', 'gitattributes', 'LICENSE'))
        cache_metadata = path.is_dir() and path.name in ('.cache', '.git')
        if path.name not in required and not documentation and not cache_metadata:
            raise ValueError(f'Unexpected backbone loader input: {path.name}')
    for row in expected['files']:
        path = root / _relative(row['path'])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != row['bytes'] or _hash(path) != row['sha256']:
            raise ValueError(f'Backbone differs from fixed official assets: {row["path"]}')
    return expected


def _source_files(source):
    model = _read(source/'config.json')
    if model.get('model_type') != 'Gr00tN1d7':
        raise ValueError('Expected a GR00T N1.7 checkpoint')
    processor = '' if (source/'processor_config.json').is_file() else 'processor/'
    names = ['config.json', *[processor+n for n in
        ['processor_config.json', 'statistics.json', 'embodiment_id.json']]]
    index = source/'model.safetensors.index.json'
    if index.exists() and (source/'model.safetensors').exists():
        raise ValueError('Ambiguous checkpoint: both monolithic and sharded weights')
    if (source/'adapter_config.json').exists():
        raise ValueError('Unexpected PEFT adapter checkpoint')
    if index.is_file():
        mapping = _read(index).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('Missing checkpoint weight map')
        shards = set()
        for name in mapping.values():
            _relative(name)
            if Path(name).name != name or not name.endswith('.safetensors'):
                raise ValueError('Weight shard must be a local safetensors filename')
            shards.add(name)
        names += ['model.safetensors.index.json', *sorted(shards)]
    else:
        names.append('model.safetensors')
    for name in names:
        if not (source/name).is_file():
            raise FileNotFoundError(source/name)
    proc = _read(source/(processor+'processor_config.json'))
    if proc.get('processor_class') != 'Gr00tN1d7Processor' or not isinstance(proc.get('processor_kwargs'), dict):
        raise ValueError('Expected the native GR00T N1.7 processor')
    return names


def _relocated(path, backbone):
    value = _read(path)
    target = value['processor_kwargs'] if path.name == 'processor_config.json' else value
    original = target.get('model_name', REPOSITORY)
    if original != REPOSITORY and (not isinstance(original, str) or not Path(original).is_absolute()):
        raise ValueError('Unexpected GR00T backbone identity')
    target['model_name'] = str(backbone)
    return value


def prepare_checkpoint(source, backbone, output):
    """Create a non-overwriting loader directory; never rewrite source files."""
    source = Path(source).expanduser().resolve()
    backbone = Path(backbone).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in [source, backbone]):
        raise ValueError('Loading view must be separate from source checkpoint and backbone')
    names = _source_files(source)
    identity = verify_backbone(backbone)
    # The unchanged native get_backbone_cls selects Qwen by the literal
    # 'nvidia/Cosmos-Reason2' substring. A normal HF snapshot path lacks it.
    # This persistent, isolated directory supplies that spelling and contains
    # exactly the fixed assets. Do not resolve it back to the source directory.
    loading_backbone = output/BACKBONE_VIEW
    modified = {name: _relocated(source/name, loading_backbone) for name in names
                if name == 'config.json' or name.endswith('processor_config.json')}
    records = {name: dict(source=str((source/name).resolve()), sha256=_hash(source/name),
                         bytes=(source/name).stat().st_size) for name in names}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # An incomplete attempt has no valid manifest and cannot load.
    loading_backbone.mkdir(parents=True)
    for row in identity['files']:
        name = _relative(row['path'])
        (loading_backbone/name).symlink_to((backbone/name).resolve())
    for name, row in records.items():
        target = output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in modified:
            target.write_text(json.dumps(modified[name], indent=2)+'\n')
        else:
            target.symlink_to(row['source'])
        row['loading_sha256'] = _hash(target)
    record = dict(schema_version=2, source_checkpoint=str(source), backbone_path=str(backbone),
                  backbone_loading_path=str(loading_backbone),
                  backbone_identity=identity, files=records, scope='local_loading_view_only')
    (output/MANIFEST).write_text(json.dumps(record, indent=2)+'\n')
    return verify_checkpoint(output)


def verify_checkpoint(root):
    """Verify source, derived metadata, exact payloads and official backbone."""
    root = Path(root).expanduser().resolve()
    manifest = root/MANIFEST
    if manifest.is_symlink():
        raise ValueError('Loading manifest must be an ordinary file')
    record = _read(manifest)
    if record.get('schema_version') != 2 or record.get('scope') != 'local_loading_view_only':
        raise ValueError('Unsupported loading manifest')
    source = Path(record['source_checkpoint'])
    backbone = Path(record['backbone_path'])
    loading_backbone = root/BACKBONE_VIEW
    if str(loading_backbone) != record.get('backbone_loading_path'):
        raise ValueError('Loading backbone path differs from the view location')
    if not source.is_absolute() or not backbone.is_absolute():
        raise ValueError('Source and backbone paths must be absolute')
    names = set(_source_files(source))
    if set(record['files']) != names:
        raise ValueError('Loading manifest payload set differs from source')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    backbone_names = {str(BACKBONE_VIEW/row['path']) for row in EXPECTED_ASSETS['files']}
    if actual != names | {MANIFEST} | backbone_names:
        raise ValueError('Unexpected or missing loading payload')
    if verify_backbone(backbone) != record['backbone_identity']:
        raise ValueError('Backbone identity differs from loading manifest')
    if verify_backbone(loading_backbone) != record['backbone_identity']:
        raise ValueError('Loading backbone identity differs from loading manifest')
    for row in EXPECTED_ASSETS['files']:
        target = loading_backbone/row['path']
        if not target.is_symlink() or target.resolve() != (backbone/row['path']).resolve():
            raise ValueError('Loading backbone payload no longer references the verified source')
    for name, row in record['files'].items():
        _relative(name)
        original, target = source/name, root/name
        if (str(original.resolve()) != row['source'] or original.stat().st_size != row['bytes']
                or _hash(original) != row['sha256']):
            raise ValueError(f'Source checkpoint changed: {name}')
        if name == 'config.json' or name.endswith('processor_config.json'):
            if target.is_symlink() or _read(target) != _relocated(original, loading_backbone):
                raise ValueError(f'Loading config changed beyond asset relocation: {name}')
        elif not target.is_symlink() or target.resolve() != original.resolve():
            raise ValueError(f'Loading payload no longer references the verified source: {name}')
        if _hash(target) != row['loading_sha256']:
            raise ValueError(f'Loading payload content changed: {name}')
    return record


def local_backbone(checkpoint):
    """Legacy checkpoints keep native defaults; prepared inputs must verify."""
    manifest = Path(checkpoint)/MANIFEST
    if not manifest.exists() and not manifest.is_symlink():
        if (Path(checkpoint)/'_assets').exists():
            raise ValueError('Incomplete loading view: missing asset manifest')
        return None
    return verify_checkpoint(checkpoint)['backbone_loading_path']


@contextlib.contextmanager
def checkpoint_for_inference(checkpoint, backbone=None):
    """Relocate explicitly or verify a saved local asset path before native load."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if (checkpoint/'_assets').exists() and not (checkpoint/MANIFEST).exists():
        raise ValueError('Incomplete loading view: missing asset manifest')
    if backbone is not None:
        with tempfile.TemporaryDirectory(prefix='labimus-gr00t-assets-') as directory:
            loading = Path(directory)/'checkpoint'
            record = prepare_checkpoint(checkpoint, backbone, loading)
            yield loading, record
        return
    if (checkpoint/MANIFEST).exists() or (checkpoint/MANIFEST).is_symlink():
        yield checkpoint, verify_checkpoint(checkpoint)
        return
    model_name = _read(checkpoint/'config.json').get('model_name', REPOSITORY)
    record = None
    if isinstance(model_name, str) and Path(model_name).is_absolute():
        if 'nvidia/Cosmos-Reason2' not in model_name:
            raise ValueError('Saved local path is unsupported by native GR00T; supply --backbone-path')
        names = _source_files(checkpoint)
        name = next(n for n in names if n.endswith('processor_config.json'))
        if _read(checkpoint/name)['processor_kwargs'].get('model_name') != model_name:
            raise ValueError('Model and processor backbone paths differ')
        record = dict(source_checkpoint=str(checkpoint), backbone_path=model_name,
                      backbone_identity=verify_backbone(model_name))
    yield checkpoint, record
