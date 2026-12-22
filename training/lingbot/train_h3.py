"""torchrun entrypoint: fresh base expansion followed by strict optional DCP resume."""
from pathlib import Path
import os
import ast
import subprocess
import sys
import tempfile
from h3_checkpoint import PINNED_COMMIT, adapted_base_loader

ROOT = Path(os.environ.get('LABIMUS_CKPT_ROOT', '.'))
SOURCE_ROOT = Path(os.environ.get('LINGBOT_VLA_ROOT', str(ROOT / 'lingbot-vla2')))
SOURCE = SOURCE_ROOT / 'tasks/vla/train_lingbotvla.py'
BASE = Path(os.environ.get('LINGBOT_BASE_MODEL', str(ROOT / 'lingbot-vla2-base')))
JOINTS = {'arm.position':14, 'end.position':14, 'effector.position':2,
          'waist.position':4, 'head.position':2, 'base.position':3, 'hand.position':42}


def validate_args(args):
    t, m, d = args.train, args.model, args.data
    if Path(m.model_path).resolve() != BASE.resolve():
        raise RuntimeError('H3 requires fixed 55D base initialization; use DCP load_checkpoint_path to resume85D')
    if not m.post_training or getattr(m, 'incremental_training', False) or getattr(m, 'vlm_repo_id', None):
        raise RuntimeError('H3 requires strict full post_training initialization')
    if (t.action_dim, t.max_action_dim, t.max_state_dim) != (85,85,85):
        raise RuntimeError('H3 requires action/state dimensions85')
    joints = d.joints
    if isinstance(joints, list):
        parts = [ast.literal_eval(part) if isinstance(part, str) else part for part in joints]
        if any(not isinstance(part, dict) or len(part) != 1 for part in parts):
            raise RuntimeError('Invalid H3 joint specification')
        pairs = [(k,v) for part in parts for k,v in part.items()]
        if len({k for k,v in pairs}) != len(pairs):
            raise RuntimeError('Duplicate H3 joint specification')
        joints = dict(pairs)
    if list(joints.items()) != list(JOINTS.items()):
        raise RuntimeError('H3 requires exact ordered hand42 unified semantics')
    if getattr(t, 'allow_partial_checkpoint', False):
        raise RuntimeError('Partial DCP restore forbidden')
    checkpoint = getattr(t, 'load_checkpoint_path', None)
    if t.enable_resume and not checkpoint:
        raise RuntimeError('STRICT_RESUME: explicit checkpoint required, automatic fallback forbidden')
    if checkpoint and not Path(checkpoint).is_dir():
        raise RuntimeError('STRICT_RESUME: checkpoint directory missing')


def no_checkpoint(args, last_err=None):
    if args.train.load_checkpoint_path or args.train.enable_resume:
        raise RuntimeError('STRICT_RESUME: checkpoint restore failed or absent') from last_err


def patched_source(text):
    replacements = {
        '    args = parse_args(Arguments)': '    args = parse_args(Arguments)\n    _h3_validate(args)',
        'logger.info_rank0("Starting training from scratch. No valid checkpoint could be loaded.")': '_h3_no_checkpoint(args, last_err)',
        'logger.info_rank0("Starting training from scratch.")': '_h3_no_checkpoint(args)',
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise RuntimeError('Pinned trainer parser/resume implementation changed; review required')
        text = text.replace(old, new)
    return text


def verify_source():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.gitconfig') as safe:
        safe.write(f'[safe]\n\tdirectory = {SOURCE_ROOT}\n')
        safe.flush()
        env = dict(os.environ, GIT_CONFIG_GLOBAL=safe.name)
        git = ['git', '-C', str(SOURCE_ROOT)]
        commit = subprocess.check_output(git + ['rev-parse', 'HEAD'], env=env, text=True).strip()
        if commit != PINNED_COMMIT or subprocess.check_output(git + ['diff', 'HEAD', '--'], env=env):
            raise RuntimeError('Official source differs from required clean pinned commit')


def main():
    verify_source()
    code = compile(patched_source(SOURCE.read_text()), str(SOURCE), 'exec')
    sys.path.insert(0, str(SOURCE_ROOT))
    sys.path.insert(0, str(SOURCE.parent))
    sys.argv[0] = str(SOURCE)
    scope = dict(__name__='__main__', __file__=str(SOURCE), __package__=None,
                 _h3_validate=validate_args, _h3_no_checkpoint=no_checkpoint)
    with adapted_base_loader(BASE):
        exec(code, scope)

if __name__ == '__main__':
    main()
