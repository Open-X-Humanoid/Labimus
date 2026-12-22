"""Verify installed Python sources against distribution provenance and RECORD.

Run with the same interpreter, working directory and environment as the backend.
This checks local installation integrity; RECORD itself is not a signed attestation.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys


PUBLIC_LEROBOT_VERSION = '0.4.3'
PUBLIC_LEROBOT_REVISION = f'pypi:lerobot=={PUBLIC_LEROBOT_VERSION}'
# SHA256 of the sorted package Python source entries from the public wheel.
PUBLIC_LEROBOT_SOURCES_SHA256 = '025477c8ff26f5cc8578b069491947f3fb8aae0faa859212c497ba3ba200f6a7'


def verify_installed(package: str, revision: str, *, allow_public_lerobot: bool = False) -> dict:
    if not package.isidentifier() or not revision:
        raise ValueError('A top-level package name and revision are required')
    distribution = importlib.metadata.distribution(package)
    provenance = json.loads(distribution.read_text('direct_url.json') or '{}')
    public_lerobot = (
        allow_public_lerobot and package == 'lerobot' and not provenance.get('vcs_info')
        and distribution.version == PUBLIC_LEROBOT_VERSION
    )
    if not public_lerobot and provenance.get('vcs_info', {}).get('commit_id') != revision:
        raise ValueError('Installed source revision mismatch')
    expected = Path(distribution.locate_file(package)).resolve()
    spec = importlib.util.find_spec(package)
    if (spec is None or spec.origin is None or
            Path(spec.origin).resolve() != expected / '__init__.py' or
            spec.submodule_search_locations is None or
            {Path(p).resolve() for p in spec.submodule_search_locations} != {expected}):
        raise ValueError('Installed package is shadowed or has an unsupported import layout')
    record = distribution.read_text('RECORD')
    if record is None:
        raise ValueError('Installed distribution has no RECORD')
    sources = {}
    for row in csv.reader(record.splitlines()):
        if len(row) != 3:
            raise ValueError('Malformed installation RECORD')
        relative = PurePosixPath(row[0])
        if not relative.parts or relative.parts[0] != package or relative.suffix != '.py':
            continue
        if relative.is_absolute() or '..' in relative.parts or row[0] in sources:
            raise ValueError('Unsafe or duplicate source RECORD entry')
        sources[row[0]] = row[1]
    if not sources:
        raise ValueError('No package Python sources in RECORD')
    if public_lerobot:
        source_record = json.dumps(sources, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(source_record).hexdigest() != PUBLIC_LEROBOT_SOURCES_SHA256:
            raise ValueError('Installed Python sources differ from the public LeRobot wheel')
        revision = PUBLIC_LEROBOT_REVISION
    verified = set()
    for relative, recorded in sources.items():
        path = Path(distribution.locate_file(relative))
        resolved = path.resolve()
        if not resolved.is_relative_to(expected) or not path.is_file():
            raise ValueError('Recorded source is missing or escapes the package')
        algorithm, separator, expected_hash = recorded.partition('=')
        if not separator or not expected_hash or algorithm not in ('sha256', 'sha384', 'sha512'):
            raise ValueError('Source RECORD entry lacks a supported strong hash')
        digest = hashlib.new(algorithm)
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        actual_hash = base64.urlsafe_b64encode(digest.digest()).decode('ascii').rstrip('=')
        if actual_hash != expected_hash:
            raise ValueError('Installed Python source hash mismatch')
        verified.add(path.relative_to(expected).as_posix())
    actual = {p.relative_to(expected).as_posix() for p in expected.rglob('*.py')}
    if actual != verified:
        raise ValueError('Package contains unrecorded Python sources')
    return {'package': package, 'revision': revision, 'source_files_verified': len(verified)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--allow-public-lerobot', action='store_true')
    args = parser.parse_args()
    try:
        result = verify_installed(args.package, args.revision, allow_public_lerobot=args.allow_public_lerobot)
    except ValueError as exc:
        # All ValueError messages originate here or in parsers; avoid echoing malformed metadata.
        message = str(exc) if type(exc) is ValueError else 'Invalid installation metadata'
        print('Installed source verification failed: ' + message, file=sys.stderr)
        return 1
    except (OSError, importlib.metadata.PackageNotFoundError, ImportError, AttributeError, TypeError):
        print('Installed source verification failed: inaccessible or invalid installation metadata', file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
