"""Export existing frozen splits without changing source files or action labels."""
import argparse, hashlib, io, json, os, time, tarfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from contract import TASKS, H3, check_dimensions

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.replace(tmp,path)

def letterbox(image):
    if image.mode != 'RGB': raise ValueError(('not RGB encoded',image.mode))
    if image.size != (1280,720): raise ValueError(('unexpected head size',image.size))
    image=image.resize((384,216),Image.Resampling.BILINEAR)
    return ImageOps.expand(image,border=(0,4,0,4),fill=(0,0,0))

def prepare(root, task, source=None, target=None, *, allow_subset=False):
    name,expected_frames=TASKS[task]
    source = source or root / 'datasets' / name
    target = target or root / 'datasets' / (name + '_fastwam_v1_20261025')
    if source.resolve() == target.resolve():
        raise ValueError('Source and target must be distinct')
    target.mkdir(parents=True,exist_ok=True)
    done=target/'DATA_ACCEPTANCE.json'
    if done.exists():
        old=json.loads(done.read_text())
        assert old['source_dataset']==str(source) and old['task']==task
        for p,h in old['source_hashes'].items(): assert sha(source/p)==h,('source changed',p)
        for p,h in old['export_hashes'].items(): assert sha(target/p)==h,('export changed',p)
        print(task,'REVERIFIED',flush=True);return
    manifest=json.loads((source/'manifest.json').read_text()) if (source/'manifest.json').exists() else None
    if task!='109' and manifest is None: raise ValueError('missing source manifest')
    report={'task':task,'source_dataset':str(source),'color':'legacy_bgr' if task=='109' else 'rgb',
      'hand':'h3' if task in H3 else 'h2','source_hashes':{},'export_hashes':{},'splits':{},
      'transformation':'PIL bilinear RGB-value-preserving 1280x720 ->384x216; black 4px top/bottom',
      'action_semantics':'unchanged native absolute next_state_proxy',
      'source_not_modified':True,'native_training_verified':False,'gpu_verified':False,
      'video_boundary_policy':'repeat segment final image; mask post-boundary video; preserve original action supervision',
      'video_latent_boundary_mask_verified':False}
    if manifest: report['source_hashes']['manifest.json']=sha(source/'manifest.json')
    reference_names=None;train_arrays={};train_stats=None
    for split in ['train','val']:
        sr=source/'lerobot'/split
        if not (sr/'meta/info.json').exists(): continue
        info=json.loads((sr/'meta/info.json').read_text());dim=info['features']['action']['shape'][0]
        check_dimensions(task,dim)
        assert info['fps']==30 and info['features']['observation.state']['shape']==[dim]
        names=info['features']['action']['names']
        assert names==info['features']['observation.state']['names']
        if reference_names is None:reference_names=names;report['joint_names']=names
        assert names==reference_names
        if split == 'train' and not allow_subset:
            assert info['total_episodes'] == 100 and info['total_frames'] == expected_frames
        dr=target/split;dr.mkdir(exist_ok=True)
        task_frame=pq.read_table(sr/'meta/tasks.parquet').to_pandas()
        prompts={int(row['task_index']):str(index) for index,row in task_frame.iterrows()}
        episodes=defaultdict(dict)
        image_records=[]; image_archives={}
        manifest_eps=[e for e in manifest['episodes'] if e.get('split')==split] if manifest else []
        concatenated=task in ('101long','106long')
        if concatenated: assert len(manifest_eps)==info['total_episodes']
        for meta in [sr/'meta/info.json',sr/'meta/tasks.parquet']:
            report['source_hashes'][str(meta.relative_to(source))]=sha(meta)
        for file in sorted((sr/'data').rglob('*.parquet')):
            before=file.stat(); source_hash=sha(file)
            for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    ei,fi=int(row['episode_index']),int(row['frame_index'])
                    assert fi not in episodes[ei],('duplicate',ei,fi)
                    state=np.asarray(row['observation.state'],dtype=np.float32)
                    action=np.asarray(row['action'],dtype=np.float32)
                    assert state.shape==action.shape==(dim,) and np.isfinite(state).all() and np.isfinite(action).all()
                    img=row['observation.images.head'];raw=img.get('bytes')
                    if raw is None:raw=(sr/img['path']).read_bytes()
                    with Image.open(io.BytesIO(raw)) as im: converted=letterbox(im)
                    encoded=io.BytesIO();converted.save(encoded,format='PNG',compress_level=1)
                    converted.close()
                    blob=encoded.getvalue();ih=hashlib.sha256(blob).hexdigest()
                    if ei not in image_archives:image_archives[ei]=tarfile.open(dr/f'images_{ei:06d}.tar','w')
                    ti=tarfile.TarInfo(f'{fi:06d}.png');ti.size=len(blob);ti.mtime=0
                    image_archives[ei].addfile(ti,io.BytesIO(blob))
                    image_records.append([ei,fi,hashlib.sha256(raw).hexdigest(),ih])
                    episodes[ei][fi]=(state,action,int(row['task_index']),float(row['timestamp']))
            after=file.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),('source mutated',file)
            report['source_hashes'][str(file.relative_to(source))]=source_hash
            print(task,split,file.name,'frames',sum(map(len,episodes.values())),flush=True)
        for ei,archive in image_archives.items():
            archive.close();file=dr/f'images_{ei:06d}.tar'
            report['export_hashes'][str(file.relative_to(target))]=sha(file)
        assert sorted(episodes)==list(range(info['total_episodes']))
        indices=[];states=[];actions=[]
        for ei,rows in sorted(episodes.items()):
            assert sorted(rows)==list(range(len(rows)))
            ordered=[rows[i] for i in range(len(rows))]
            st=np.stack([x[0] for x in ordered]);ac=np.stack([x[1] for x in ordered])
            assert np.array_equal(ac[:-1],st[1:]),('next-state mismatch',task,split,ei)
            tids={x[2] for x in ordered};assert len(tids)==1
            boundaries=manifest_eps[ei]['boundary_next_state_action_indices'] if concatenated else []
            if concatenated:
                recorded=manifest_eps[ei].get('export_frames',manifest_eps[ei].get('frames_exported'))
                assert recorded==len(rows),('manifest order mismatch',ei)
                assert all(0<=b<len(rows)-1 for b in boundaries)
            npz=dr/f'episode_{ei:06d}.npz';np.savez(npz,state=st,action=ac)
            report['export_hashes'][str(npz.relative_to(target))]=sha(npz)
            indices.append({'episode_index':ei,'length':len(rows),'arrays':npz.name,'images':f'images_{ei:06d}.tar',
                'prompt':prompts[next(iter(tids))],'boundary_next_state_action_indices':boundaries})
            states.append(st);actions.append(ac)
        total=sum(x['length'] for x in indices);assert total==info['total_frames']
        dump(dr/'index.json',indices);dump(dr/'image_hashes.json',image_records)
        for p in [dr/'index.json',dr/'image_hashes.json']:report['export_hashes'][str(p.relative_to(target))]=sha(p)
        report['splits'][split]={'episodes':len(indices),'frames':total}
        if split=='train':
            train_stats={}
            for key,arrays in [('state',states),('action',actions)]:
                x=np.concatenate(arrays).astype(np.float64)
                train_stats[key]={k:getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']}
            dump(target/'train_stats.json',train_stats)
    assert train_stats is not None
    report['export_hashes']['train_stats.json']=sha(target/'train_stats.json')
    report['prepared_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    dump(done,report);print(task,'DATA_PREPARED',report['splits'],flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Frozen dataset with manifest.json and lerobot/train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--allow-subset", action="store_true", help="Validate smaller inputs for a smoke run")
    args = parser.parse_args()
    prepare(args.source.parent, args.task, args.source, args.output, allow_subset=args.allow_subset)
