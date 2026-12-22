"""Compile curated SOPs into immutable collection/evaluation task bundles.

No simulator is imported. Scene instantiation reuses the current layout assembler,
through a single-entry scene catalog, rather than the obsolete USD recipes.
"""
from __future__ import annotations
from dataclasses import asdict
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import tomllib

from benchmark.sop_pipeline.task_config_builder import _dict_to_toml
from benchmark.sop_pipeline.validation import validate_protocol


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def _clean(value):
    if isinstance(value, dict): return {k:_clean(v) for k,v in value.items() if v is not None}
    if isinstance(value, (list, tuple)): return [_clean(v) for v in value]
    return value


def export_recipe(evaluation_task: str, collection_task: str, *, scene_id: str,
                  robot: str = 'tianyi2', mode: str = 'workflow') -> dict:
    """Snapshot this checkout's reviewed config; do not claim remote equivalence."""
    from benchmark.collection.config_loader import load_task_config
    from benchmark.evaluation.eval_tasks import get_eval_task_spec
    from benchmark.evaluation.sop.protocol_loader import protocol_path
    task = load_task_config(collection_task)
    spec = get_eval_task_spec(evaluation_task)
    evaluation = _clean(asdict(spec))
    if evaluation_task == '106-pipette_liquid_transfer_task' and mode == 'workflow':
        evaluation['episode_length_s'] = 60.0
    return dict(schema_version=1, evaluation_task=evaluation_task,
                collection_path=str(task.source_path.resolve()),
                protocol_path=str(protocol_path(spec.sop_success.protocol_name).resolve()),
                scene_id=scene_id, robot=robot, mode=mode, evaluation=evaluation,
                metric_origin='exported_checkout_not_remote_certified', frozen=True)


def _recipe(recipe):
    if isinstance(recipe, (str, Path)):
        path = Path(recipe).resolve()
        result = json.loads(path.read_text(encoding='utf-8'))
        for key in ('collection_path', 'protocol_path', 'initial_robot_state_path'):
            if key in result: result[key] = str((path.parent / result[key]).resolve())
        return result
    return copy.deepcopy(recipe)


def _absolute_collection(config, source):
    result = copy.deepcopy(config)
    # Same resolution as collection.config_loader: relative to the source TOML.
    def walk(value):
        if not isinstance(value, dict): return
        for k,v in value.items():
            if k in {'scene_catalog', 'scene_overrides', 'asset_path', 'occupancy_yaml'} and isinstance(v,str):
                value[k] = str((source.parent/v).resolve())
            else: walk(v)
    walk(result)
    return result


def compile_bundle(recipe, out: Path, *, protocol: dict | None = None,
                   sop_text: str | None = None, generator=None) -> Path:
    """Validate before publishing. Existing bundles are never overwritten."""
    from benchmark.collection.config_loader import load_task_config
    r = _recipe(recipe)
    out = Path(out).absolute()
    if out.exists(): raise FileExistsError(out)
    if r.get('schema_version') != 1: raise ValueError('recipe schema_version must be 1')
    if r.get('mode') not in ('atomic','workflow'): raise ValueError('recipe mode must be atomic or workflow')
    if r.get('robot') not in ('tianyi2', 'tianyi2_revo3'): raise ValueError('bundle evaluator supports Tianyi2 H2/H3')
    if r['mode'] == 'atomic' and r['evaluation_task'] in {
        '101-electronic_balance_tare_task', '106-pipette_liquid_transfer_task',
        '108-pass_flask_with_both_hands',
    }:
        raise ValueError('atomic mode requires a reviewed standalone task, not a complete workflow')
    if 'initial_robot_state_path' in r:
        raise ValueError('set initial state in the collection TOML shared by collection and evaluation; joint-only overrides are unsupported')
    source = Path(r['collection_path']).resolve()
    source_protocol = Path(r['protocol_path']).resolve()
    canonical = tomllib.loads(source_protocol.read_text(encoding='utf-8'))
    collection = _absolute_collection(tomllib.loads(source.read_text(encoding='utf-8')), source)
    origin_catalog = Path(collection['task']['scene_catalog'])
    catalog = json.loads(origin_catalog.read_text(encoding='utf-8'))
    scene_id = r['scene_id']
    if scene_id not in catalog: raise ValueError(f'unknown scene {scene_id!r}')
    entry = catalog[scene_id]
    reference = entry[0] if isinstance(entry,list) else entry
    if not isinstance(reference,str): raise ValueError('scene reference must be a path')
    reference = (origin_catalog.parent/reference).resolve()
    if not reference.is_file(): raise ValueError(f'scene USD missing: {reference}')
    layout = reference.with_suffix('.json')
    if not layout.is_file(): raise ValueError(f'scene layout missing: {layout}')
    layout_data = json.loads(layout.read_text(encoding='utf-8'))
    if not isinstance(layout_data,dict) or 'container' not in layout_data: raise ValueError('scene layout needs container table')
    generation = 'canonical'
    if sop_text is not None:
        if not sop_text.strip(): raise ValueError('SOP text is empty')
        if generator is None: raise ValueError('text SOP requires a generator; use canonical mode without text')
        if protocol is not None: raise ValueError('choose protocol input OR text SOP')
        protocol = generator(sop_text, copy.deepcopy(canonical))
        generation = getattr(generator, 'identity', 'provided_generator')
    cfg = copy.deepcopy(canonical if protocol is None else protocol)
    evaluation = copy.deepcopy(r['evaluation'])
    bindings = evaluation.get('sop_success', {}).get('bindings', {})
    errors = validate_protocol(cfg, bindings)
    if errors: raise ValueError('Invalid protocol:\n'+'\n'.join(errors))
    if r.get('frozen', True) and cfg != canonical:
        raise ValueError('generated protocol differs from frozen evaluation contract; review a new recipe explicitly')
    duration = evaluation.get('episode_length_s')
    if type(duration) not in (int,float) or not math.isfinite(duration) or duration <= 0: raise ValueError('invalid episode_length_s')
    if r['evaluation_task'] == '106-pipette_liquid_transfer_task' and r['mode'] == 'workflow':
        evaluation['episode_length_s'] = 60.0
    if evaluation.get('particles_task_id'):
        raise ValueError('particle evaluation bundles require a dedicated runtime adapter; not supported by this compiler')
    names = {s['name'] for s in cfg['protocol']['steps']}
    if evaluation['sop_success'].get('success_step', cfg['protocol']['steps'][-1]['name']) not in names:
        raise ValueError('success_step is not in protocol')
    # Check entities against the selected layout; joint existence is runtime-validated.
    entities = {'robot'}
    def collect(value):
        if isinstance(value,dict):
            if 'prim_path' in value:
                entities.add(value['prim_path'].split('/')[-1])
            for item in value.values(): collect(item)
        elif isinstance(value,list):
            for item in value: collect(item)
    collect(layout_data)
    for step in cfg['protocol']['steps']:
        for key,value in bindings[step['name']].items():
            if key in ('asset_name','object_asset_name','robot_asset_name') and value not in entities:
                raise ValueError(f"step {step['name']}: binding entity {value!r} missing from scene")
    # Snapshot all resources needed to instantiate this layout; large USD assets remain referenced.
    resources = {str(reference):sha256(reference), str(layout):sha256(layout)}
    # These are the implementations whose semantics this bundle reuses, not a new scorer.
    evaluation_root = Path(__file__).resolve().parents[1]/'evaluation'
    for module in ('sop/protocol_parser.py','sop/check_methods.py','sop/step_tracker.py',
                   'sop/sp_math.py','sop/success.py','sop/precision.py','aggregate.py','motor_reading.py'):
        path = (evaluation_root/module).resolve()
        resources[str(path)] = sha256(path)
    provenance = {str(source):sha256(source), str(source_protocol):sha256(source_protocol), str(origin_catalog):sha256(origin_catalog)}
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.sop-', dir=out.parent))
    try:
        write_json(temp/'scene_catalog.json', {scene_id:str(reference)})
        collection['task']['scene_catalog'] = str(temp/'scene_catalog.json')
        (temp/'collection.toml').write_text(_dict_to_toml(collection),encoding='utf-8')
        load_task_config(temp/'collection.toml')
        # Relative catalog keeps the bundle relocatable, while asset references are explicit.
        collection['task']['scene_catalog'] = 'scene_catalog.json'
        (temp/'collection.toml').write_text(_dict_to_toml(collection),encoding='utf-8')
        (temp/'protocol.toml').write_text(_dict_to_toml(cfg),encoding='utf-8')
        write_json(temp/'evaluation.json',evaluation)
        write_json(temp/'recipe.json',r)
        if sop_text is not None: (temp/'sop.txt').write_text(sop_text,encoding='utf-8')
        if getattr(generator, 'record', None):
            write_json(temp/'generation.json', generator.record)
        from benchmark.configs.tianyi2_hands import hand_spec
        hand = hand_spec('h3' if r['robot']=='tianyi2_revo3' else 'h2')
        robot_config = collection['robots'][r['robot']]
        if not robot_config.get('enabled', False): raise ValueError('selected robot is disabled')
        initial_config = robot_config['initial_state']
        values = [v for group in ('left_arm','left_hand','right_arm','right_hand') for v in initial_config[group]]
        initial = dict(zip(hand['joint_names'], values, strict=True))
        write_json(temp/'initial_robot_state.json', initial)
        files = {p.name:sha256(p) for p in temp.iterdir() if p.is_file()}
        manifest = dict(schema_version=1, scene_id=scene_id, robot=r['robot'], mode=r['mode'],
            evaluation=evaluation, files=files, resources=resources,
            source=dict(evaluation_task=r['evaluation_task'], generation=generation,
                        metric_origin=r.get('metric_origin','custom_recipe'), hashes=provenance),
            validation=dict(static='passed', scene='layout_checked', runtime_bindings='not_run', replay='not_run'))
        write_json(temp/'manifest.json',manifest)
        if out.exists(): raise FileExistsError(out)
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp); raise
    return out


def load_bundle(path: Path, *, verify_resources: bool = True) -> dict:
    root = Path(path).resolve()
    m = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if m.get('schema_version') != 1: raise ValueError('unsupported bundle version')
    required = {'collection.toml', 'protocol.toml', 'evaluation.json', 'scene_catalog.json', 'recipe.json'}
    if not required <= set(m.get('files',{})): raise ValueError('incomplete bundle file manifest')
    for relative, expected in m['files'].items():
        p = root/relative
        if not p.resolve().is_relative_to(root): raise ValueError('bundle file escapes root')
        if not p.is_file() or sha256(p) != expected: raise ValueError(f'bundle hash mismatch: {relative}')
    if verify_resources:
        for path, expected in m.get('resources',{}).items():
            if not Path(path).is_file() or sha256(path) != expected: raise ValueError(f'scene resource hash mismatch: {path}')
    evaluation = json.loads((root/'evaluation.json').read_text())
    if m['evaluation'] != evaluation: raise ValueError('evaluation differs from manifest')
    cfg = tomllib.loads((root/'protocol.toml').read_text())
    errors = validate_protocol(cfg,evaluation['sop_success']['bindings'])
    if errors: raise ValueError('\n'.join(errors))
    return m
