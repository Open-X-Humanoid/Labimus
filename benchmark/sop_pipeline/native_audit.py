"""Opt-in, isolated 108 zero/replay bridge adaptation; never patch scorers."""
import argparse
import copy
import json
from pathlib import Path
import shutil
from benchmark.sop_pipeline.deployed import sha, write


def adapt_108_snapshot(sources, out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    entries = {}
    for task, name in [('108', 'eval_108.py'), ('108-A', 'eval_108a.py')]:
        source = sources[task]
        candidates = [Path(a) for a in source['job']['argv'] if Path(a).name == name]
        if len(candidates) != 1:
            raise ValueError(f'expected one native {name} entry')
        entries[task] = candidates[0].resolve()
        if str(entries[task]) not in source['current_files']:
            raise ValueError('entry must have an exported source hash')
        for path, digest in source['current_files'].items():
            if sha(path) != digest:
                raise ValueError(f'source hash mismatch: {path}')
    original = entries['108'].parent
    if entries['108-A'].parent != original or out.is_relative_to(original):
        raise ValueError('requires shared original directory and separate output')
    needle = '        policy = _make_policy(args_cli, env, episode_context)\n'
    addition = """        if args_cli.policy in ('zero_action', 'replay_hdf5'):
            from sop_native_policy_bridge import bridge_native_policy
            policy = bridge_native_policy(policy, hand=args_cli.hand, task_id=task_name)
"""
    texts = {task: p.read_text() for task, p in entries.items()}
    if any(t.count(needle) != 1 or 'sop_native_policy_bridge' in t for t in texts.values()):
        raise ValueError('unsupported or already adapted native entry')
    if (original/'sop_native_policy_bridge.py').exists() or (original/'sop_native_policy_bridge.py').is_symlink():
        raise ValueError('source already contains an audit bridge')
    auditor = original/'runtime_audit108.py'
    auditor_hash = sha(auditor)
    shutil.copytree(original, out, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    helper = out/'sop_native_policy_bridge.py'
    shutil.copyfile(Path(__file__).with_name('native_policy_bridge.py'), helper)
    updated = copy.deepcopy(sources)
    changes = []
    for task, entry in entries.items():
        target = out/entry.name
        # A symlink must never turn this edit into a write to the frozen source.
        if target.is_symlink():
            target.unlink()
        target.write_text(texts[task].replace(needle, needle+addition))
        updated[task] = json.loads(json.dumps(updated[task]).replace(str(original), str(out)))
        updated[task]['current_files'][str(target)] = sha(target)
        updated[task]['current_files'][str(helper)] = sha(helper)
        changes.append(dict(task_id=task, source=str(entry), before=sha(entry),
                            target=str(target), after=sha(target)))
    for task in entries:
        for entry in entries.values():
            target = out/entry.name
            if str(target) in updated[task]['current_files']:
                updated[task]['current_files'][str(target)] = sha(target)
    if sha(out/'runtime_audit108.py') != auditor_hash:
        raise ValueError('release auditor changed during adaptation')
    write(out/'sop_adaptation.json', dict(changes=changes, helper_sha256=sha(helper),
          original_auditor_sha256=auditor_hash, purpose='audit native zero/replay; preserve actions and scoring'))
    return updated


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sources', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    sources = adapt_108_snapshot(json.loads(a.sources.read_text()), a.out)
    write(a.out/'task_sources.adapted.json', sources)
