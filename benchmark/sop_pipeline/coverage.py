"""Evidence inventory. A compiled bundle or smoke pass is not pipeline completion."""
import argparse
import json
from pathlib import Path
from benchmark.sop_pipeline.deployed import TASK_IDS,sha,write


def coverage_report(bundles,runs,*,sop_contracts=None,collection_plans=None):
    bundles=Path(bundles);runs=Path(runs)
    rows={task:dict(bundle='compiled' if (bundles/task/'manifest.json').is_file() else 'missing',
                    runtime='not_run',smoke='not_run',replay='not_run',collection='not_adapted',sop_text='not_verified',
                    evidence=[]) for task in TASK_IDS}
    for path in sorted(runs.glob('*/validation.json')):
        request=path.with_name('request.json')
        if not request.is_file():continue
        req=json.loads(request.read_text());result=json.loads(path.read_text())
        task=req.get('task_id')
        if task not in rows:continue
        mode=result.get('mode');status=result.get('status')
        row=rows[task]
        manifest=bundles/task/'manifest.json'
        current_bundle_hash=sha(manifest) if manifest.is_file() else None
        valid=(current_bundle_hash is not None and req.get('bundle_hash')==current_bundle_hash
               and result.get('bundle_hash')==current_bundle_hash and req.get('mode')==mode
               and result.get('task_id',task)==task)
        native_hash=result.get('native_result_sha256')
        native_result=path.with_name('result.json')
        if status in ('runtime_completed','accepted','rejected') and native_hash is None:
            valid=False
        elif native_hash is not None:
            valid=valid and native_result.is_file() and sha(native_result)==native_hash
        row['evidence'].append({'request':str(request),'result':str(path),'mode':mode,'status':status,
            'bundle_hash':result.get('bundle_hash'),'valid':valid})
        if not valid:
            if row['runtime'] not in ('passed','failed'):
                row['runtime']='invalid_evidence'
            continue
        if mode=='smoke':
            row['smoke']='passed' if status=='runtime_completed' or row['smoke']=='passed' else 'failed'
            if status=='runtime_completed':row['runtime']='passed'
            elif row['runtime']!='passed':row['runtime']='failed'
        elif mode=='replay':
            if status in ('accepted','rejected'):row['runtime']='passed'
            elif row['runtime']!='passed':row['runtime']='failed'
            if status=='accepted':row['replay']='accepted'
            elif row['replay']!='accepted':row['replay']=status
    if sop_contracts is not None:
        sop_contracts=Path(sop_contracts)
        for task,row in rows.items():
            path=sop_contracts/task/'contract.json'
            bundle=bundles/task/'manifest.json'
            if not path.is_file():continue
            contract=json.loads(path.read_text())
            valid=(contract.get('task_id')==task and str(contract.get('status','')).startswith('verified_')
                   and bundle.is_file() and contract.get('bundle_manifest_sha256')==sha(bundle))
            row['sop_text']=contract.get('status') if valid else 'invalid_evidence'
            row['evidence'].append({'sop_contract':str(path),'status':row['sop_text']})
    if collection_plans is not None:
        collection_plans=Path(collection_plans)
        for task,row in rows.items():
            plan_path=collection_plans/task/'plan.json'
            report_path=collection_plans/f'{task}-validation.json'
            if not plan_path.is_file() or not report_path.is_file():continue
            plan=json.loads(plan_path.read_text());report=json.loads(report_path.read_text())
            bundle=bundles/task/'manifest.json';sop=Path(sop_contracts)/task/'contract.json' if sop_contracts else None
            valid=(plan.get('task_id')==task and report.get('task_id')==task
                   and report.get('status')=='validated' and report.get('plan_sha256')==sha(plan_path)
                   and bundle.is_file() and plan.get('bundle_manifest_sha256')==sha(bundle)
                   and sop is not None and sop.is_file() and plan.get('sop_contract_sha256')==sha(sop))
            row['collection']='validated' if valid else 'invalid_evidence'
            row['evidence'].append({'collection_plan':str(plan_path),'collection_report':str(report_path),
                                    'status':row['collection']})
    implementation_complete=all(row['bundle']=='compiled' and row['runtime']=='passed'
        and row['collection']=='validated' and str(row['sop_text']).startswith('verified_') for row in rows.values())
    full_pipeline_complete=implementation_complete and all(row['replay']=='accepted' for row in rows.values())
    return dict(full_pipeline_complete=full_pipeline_complete,implementation_complete=implementation_complete,
        atomic_count=9,workflow_count=3,tasks=rows,
        note='Implementation completion requires compiled bundle, verified SOP, validated collection plan and completed native runtime for all 12 tasks. Full completion additionally requires accepted native replay for every task.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundles',type=Path);p.add_argument('runs',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sop-contracts',type=Path);p.add_argument('--collection-plans',type=Path)
    a=p.parse_args();r=coverage_report(a.bundles,a.runs,sop_contracts=a.sop_contracts,collection_plans=a.collection_plans);write(a.out,r)
    print(json.dumps(r,indent=2,ensure_ascii=False))
