"""Pinned official LingBot V2 service, H2 only; no remote path overrides."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
from labimus.training.checkpoint_acceptance import digest,canonical_joints

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def freeze(checkpoint,source,robot,norm):
    checkpoint=Path(checkpoint).resolve();source=Path(source).resolve()
    if checkpoint.parent.name!='global_step_10000':raise ValueError('Expected final 10000 checkpoint')
    cli=checkpoint.parents[2]/'lingbotvla_cli.yaml'
    idx=json.loads((checkpoint/'model.safetensors.index.json').read_text())
    shards=set(idx['weight_map'].values())
    if shards!={p.name for p in checkpoint.glob('*.safetensors')}:raise ValueError('Shard file set mismatch')
    files=[p for p in checkpoint.iterdir() if p.is_file()]+[cli,Path(robot).resolve(),Path(norm).resolve()]
    import yaml
    tc=yaml.safe_load(cli.read_text())
    processor=Path(tc['model']['tokenizer_path'])
    files += [p.resolve() for p in processor.iterdir() if p.is_file() and not p.name.endswith('.safetensors')]
    files += [Path(__file__).resolve()]
    files+=list((source/'deploy').glob('*.py'))+list((source/'lingbotvla').rglob('*.py'))
    hashes={str(p):sha(p) for p in sorted(set(files))}
    body={'schema_version':1,'model_family':'lingbot','source_revision':'be969b8fd117fb70550c5d4bf4bc328211b5b1b6',
        'training_steps':10000,'tuning_mode':'full','joint_names':canonical_joints(),
        'action_semantics':'absolute_joint_position','joint_unit':'rad','camera_names':['head'],'control_frequency_hz':30,
        'prediction_horizon':50,'parameter_precision':'fp32','compute_precision':'fp32','artifacts_sha256':digest(hashes),
        'normalization_sha256':sha(norm),'plan_sha256':sha(cli)}
    return {'checkpoint':str(checkpoint),'source':str(source),'robot':str(Path(robot).resolve()),'norm':str(Path(norm).resolve()),
        'files':hashes,'labimus_checkpoint':{**body,'checkpoint_id':digest(body)},
        'inference_options':{'hand':'h2','image_color':'rgb','prediction_horizon':50,'execution_horizon':8,'precision':'fp32','compile':False,'denoising_steps':10}}

class CheckedPolicy:
    def __init__(self,model,reset_fn):self.model=model;self.reset_fn=reset_fn;self.ready=False
    def infer(self,obs):
        if not isinstance(obs,dict):raise ValueError('Expected dict')
        if obs.get('reset') is True:
            if set(obs)!={'reset','seed'} or type(obs['seed']) is not int or not 0<=obs['seed']<2**32:raise ValueError('Invalid reset')
            self.reset_fn(obs['seed']);self.ready=True
            return {'reset':True,'seed':obs['seed']}
        if not self.ready:raise ValueError('Episode reset required')
        if set(obs)!={'observation.state','observation.images.head','task'}:raise ValueError('Unexpected request keys')
        state=np.asarray(obs['observation.state']);image=np.asarray(obs['observation.images.head'])
        if state.shape!=(26,) or not np.isfinite(state).all():raise ValueError('Invalid H2 state')
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3 or min(image.shape)<1:raise ValueError('Expected HWC RGB uint8')
        if not isinstance(obs['task'],str) or not obs['task'].strip():raise ValueError('Missing task')
        result=self.model.infer(obs)
        a=np.asarray(result['action'],dtype=np.float32)
        if a.shape!=(50,26) or not np.isfinite(a).all():raise ValueError('Invalid model output')
        return {'action':a}

def pin_processor_path(cli):
    import yaml
    expected=Path(yaml.safe_load(Path(cli).read_text())['model']['tokenizer_path']).resolve()
    override=os.environ.get('QWEN3VL_PATH')
    if override is not None and Path(override).resolve()!=expected:
        raise ValueError('QWEN3VL_PATH differs from frozen training processor')
    os.environ['QWEN3VL_PATH']=str(expected)
    return str(expected)

def reset_native_episode(model,seed,set_seed):
    set_seed(seed)
    model.global_step=0;model.last_action_chunk=None;model.last_normalized_action_chunk=None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--receipt',required=True);ap.add_argument('--freeze',action='store_true')
    for n in ['checkpoint','source','robot','norm']:ap.add_argument('--'+n)
    ap.add_argument('--port',type=int,default=18200);a=ap.parse_args()
    if a.freeze:
        r=freeze(a.checkpoint,a.source,a.robot,a.norm);Path(a.receipt).write_text(json.dumps(r,indent=2));print(r['labimus_checkpoint']['checkpoint_id']);return
    r=json.loads(Path(a.receipt).read_text())
    current=freeze(r['checkpoint'],r['source'],r['robot'],r['norm'])
    if current != r:raise ValueError('Artifact identity or file set changed')
    pin_processor_path(Path(r['checkpoint']).parents[2]/'lingbotvla_cli.yaml')
    sys.path.insert(0,r['source'])
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server,set_seed_everywhere
    from deploy.websocket_policy_server import WebsocketPolicyServer
    from lingbotvla.data.vla_data.utils import FeatureTransform
    model=LingbotVLAv2Server(r['checkpoint'],robot_norm_path=r['norm'],use_length=50,chunk_ret=True,use_bf16=False,use_fp32=True,use_compile=False)
    if model.config.chunk_size!=50 or model.config.num_steps!=10:raise ValueError('Native inference configuration mismatch')
    ft=FeatureTransform(r['robot'],model.data_config,model.config,model.processor,chunk_size=model.config.chunk_size,norm_stats_path=r['norm'])
    model.vla.feature_transform=ft;model.action_key=ft.org_features['actions']
    # Keep normalization and mapping in memory for the service lifetime.
    def reset(seed):reset_native_episode(model,seed,set_seed_everywhere)
    checked=CheckedPolicy(model,reset)
    class ExclusiveServer(WebsocketPolicyServer):
        busy=False
        async def _handler(self,ws):
            if self.busy:await ws.close(code=1013,reason='One simulation consumer only');return
            self.busy=True;checked.ready=False
            try:await super()._handler(ws)
            finally:self.busy=False;checked.ready=False
    print('LINGBOT_MODEL_LOADED',flush=True)
    ExclusiveServer(checked,host='127.0.0.1',port=a.port,metadata={k:r[k] for k in ['labimus_checkpoint','inference_options']}).serve_forever()
if __name__=='__main__':main()
