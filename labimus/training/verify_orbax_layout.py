"""Read OCDBT index nodes and validate every referenced local byte range.

Runs under the OpenPI interpreter, which already supplies TensorStore. No model,
JAX, pickle or array decoding is involved. Payloads are hashed by the parent gate.
Reference API: https://google.github.io/tensorstore/python/api/tensorstore.ocdbt.dump.html
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from labimus.training.checkpoint_acceptance import regular_path


def verify_store(root):
    import tensorstore as ts

    root=Path(root)
    regular_path(root,'manifest.ocdbt')
    base=ts.KvStore.open({'driver':'file','path':str(root)+'/'}).result()
    manifest=ts.ocdbt.dump(base).result()
    versions=manifest.get('versions',[])
    if not versions or versions[-1].get('root',{}).get('statistics',{}).get('num_keys',0)<1:
        raise ValueError('Empty OCDBT checkpoint')
    seen=set();files=set()

    def reference(location):
        if not isinstance(location,str):raise ValueError('Invalid OCDBT reference')
        if location in seen:return
        # Native file-id is a base-path prefix plus a relative data-file name.
        parts=location.split(':')
        if len(parts)!=5 or parts[0] not in ('value','btreenode','versionnode'):
            raise ValueError('Unsupported OCDBT location')
        kind,prefix,name,offset,length=parts
        if prefix:regular_path(root,prefix,directory=True)
        path=regular_path(root,prefix+name)
        offset,length=int(offset),int(length)
        if offset<0 or length<=0 or path.stat().st_size<offset+length:
            raise ValueError(f'Truncated OCDBT reference: {prefix+name}')
        seen.add(location);files.add(prefix+name)
        if kind!='value':walk(ts.ocdbt.dump(base,location).result())

    def walk(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in ('location','indirect_value'):reference(item)
                elif isinstance(item,(dict,list)):walk(item)
        elif isinstance(value,list):
            for item in value:walk(item)

    walk(manifest)
    if not seen:raise ValueError('OCDBT index contains no references')
    return dict(referenced_files=len(files),referenced_ranges=len(seen))


def main():
    checkpoint=Path(sys.argv[1])
    try:
        result={part:verify_store(regular_path(checkpoint,part,directory=True)) for part in ('params','train_state')}
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__=='__main__':raise SystemExit(main())
