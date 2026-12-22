"""Auditable path-only relocation of a read-only deployed source snapshot."""
import copy
import json
from pathlib import Path
import shutil
from benchmark.sop_pipeline.deployed import sha,write


def localize_sources(sources,raw,out,*,remote_root,python,arena):
    raw=Path(raw).resolve();out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    remote=Path(remote_root)
    for source in sources.values():
        for name,expected in source['current_files'].items():
            original=raw/Path(name).relative_to(remote)
            if not original.is_file() or sha(original)!=expected:
                raise ValueError(f'exported source hash mismatch: {name}')
    mapping={str(remote):str(out)}
    for source in sources.values():
        job=source.get('job',{})
        argv=job.get('argv',[])
        if argv:mapping[argv[0]]=str(python)
        for path in job.get('env',{}).get('PYTHONPATH','').split(':'):
            if 'IsaacLab-Arena' in path:
                prefix,tail=path.split('IsaacLab-Arena',1)
                mapping[path]=str(arena)+tail
    mapping=dict(sorted(mapping.items(),key=lambda item:len(item[0]),reverse=True))
    def relocate(text):
        for old,new in mapping.items():text=text.replace(old,new)
        return text
    def nested(value):
        if isinstance(value,str):return relocate(value)
        if isinstance(value,list):return [nested(v) for v in value]
        if isinstance(value,dict):return {k:nested(v) for k,v in value.items()}
        return value
    shutil.copytree(raw,out)
    changes={}
    for path in out.rglob('*'):
        if not path.is_file() or path.suffix not in ('.py','.json','.toml','.yaml'):continue
        text=path.read_text();updated=relocate(text)
        if text!=updated:
            before=sha(path);path.write_text(updated)
            changes[str(path.relative_to(out))]={'before':before,'after':sha(path)}
    result=copy.deepcopy(sources)
    for key,source in result.items():
        source['job']=nested(source['job'])
        source['job']['argv'][0]=str(python)
        source['job'].setdefault('env',{})['ISAACLAB_ARENA_ROOT']=str(arena)
        source['current_files']={relocate(name):sha(relocate(name)) for name in source['current_files']}
        source.pop('entry_source',None)
        source['relocation']={'source_root':str(remote),'local_root':str(out),'audit':str(out/'relocation.json')}
    write(out/'relocation.json',{'mapping':mapping,'changed_files':changes,
                               'operation':'literal path substitutions only; no scoring logic edits'})
    write(out/'task_sources.local.json',result)
    return result


def overlay_missing(source,target):
    """Reference existing local assets without replacing downloaded scene files."""
    source=Path(source);target=Path(target)
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source,target_is_directory=source.is_dir());return
    if source.is_dir() and target.is_dir() and not target.is_symlink():
        for child in source.iterdir():overlay_missing(child,target/child.name)
