"""Nine real-service cases. No mock or checkpoint fallback permitted."""
import argparse
import json
from pathlib import Path
import tomllib
from benchmark.sop_pipeline.experiment import run_experiment
from benchmark.sop_pipeline.deployed import write
from benchmark.sop_pipeline.operations import WORKFLOW_OPERATION_SEQUENCES, OPERATION_CATALOG

CASES = {
 '101': [
  '天平准备：右手开门，将称量舟放入天平中心，关门，按去皮，再次开门。',
  '用右手打开天平门，把称量舟放到天平中央，关闭门，执行去皮，然后重新打开门。',
  '右手开天平门→放称量舟到中央→关门→去皮→再开门。'],
 '106': [
  '右手抓移液枪并对准bottle瓶口，伸入液面下吸液后移至瓶口上方，移到漏斗上方排液，最后放回支架。',
  '使用右手拿起移液枪，对准试剂瓶，吸取液体，向漏斗排液，再将枪放回支架。',
  '右手取移液枪→从试剂瓶吸液→向漏斗排液→放枪到支架。'],
 '108': [
  '左手抓圆底烧瓶，在空中交接给右手，右手将烧瓶放到加热装置。',
  '左臂拿起圆底烧瓶，平稳地递到右手，随后由右臂将其放置在加热装置上。',
  '左手取圆底烧瓶→空中交给右手→右手放到加热装置。']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();config=tomllib.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for task,texts in CASES.items():
        for i,text in enumerate(texts,1):
            result=run_experiment(config,text,a.out/f'{task}-{i}')
            checks = {'compiled': result['status']=='compiled', 'task': result.get('task_id')==task}
            parsed_path = a.out/f'{task}-{i}'/'model'/'parsed.json'
            if parsed_path.exists():
                parsed=json.loads(parsed_path.read_text()); operations=parsed['operations']
                checks['sequence'] = tuple(op['canonical_action'] for op in operations)==WORKFLOW_OPERATION_SEQUENCES[task]
                checks['bindings'] = all(all(op[key]==OPERATION_CATALOG[op['canonical_action']][key]
                                           for key in ('hand','object','target')) for op in operations)
                checks['source_spans'] = all(op['source_text'] in text for op in operations)
                checks['unique_instances'] = len({op['step_id'] for op in operations})==len(operations)
            records.append({'expected_task':task,'case':i,'passed':all(checks.values()),'checks':checks,'result':result})
    write(a.out/'verification.json',{'real_service':True,'cases':records,'passed':sum(r['passed'] for r in records)})
    print(json.dumps({'passed':sum(r['passed'] for r in records),'total':9}))
    return 0 if all(r['passed'] for r in records) else 1


if __name__=='__main__':raise SystemExit(main())
