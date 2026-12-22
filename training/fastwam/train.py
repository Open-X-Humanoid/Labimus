"""Independent training entry. Native GPU qualification has not yet been run."""
import argparse,json,os
from pathlib import Path
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate
from accelerate.utils import set_seed
from arena_trainer import ArenaTrainer
from dataset import ArenaDataset
from contract import check_dimensions
from prepare import sha
from fastwam.utils.logging_config import setup_logging

# The independent entry does not run the official Hydra logging setup.
setup_logging(is_main_process=int(os.environ.get('RANK', '0')) == 0)

p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
p.add_argument('--qualification',action='store_true');p.add_argument('--steps',type=int)
p.add_argument('--check-data',action='store_true',help='Verify export hashes and read a sample without loading model weights')
p.add_argument('--resume',type=Path);p.add_argument('--output',type=Path)
a=p.parse_args();cfg=OmegaConf.load(a.config)
root=Path(cfg.dataset_root);receipt=json.loads((root/'DATA_ACCEPTANCE.json').read_text())
check_dimensions(cfg.task_id,len(receipt['joint_names']))
assert receipt['task']==cfg.task_id
assert receipt['color']==('legacy_bgr' if cfg.task_id=='109' else 'rgb')
for path,h in receipt['export_hashes'].items():
    assert sha(root/path)==h,('modified export',path)
if a.check_data:
    for split in ('train', 'val'):
        if (root / split / 'index.json').is_file():
            data = ArenaDataset(root, split, cfg.text_cache)
            sample = data[0]
            print(f'{split}: {len(data)} samples; video {tuple(sample["video"].shape)}, '
                  f'action {tuple(sample["action"].shape)}, context {tuple(sample["context"].shape)}')
    raise SystemExit(0)
assert int(os.environ.get('WORLD_SIZE','1'))==4,'Four GPUs required by frozen global32 recipe'
assert cfg.batch_size*cfg.gradient_accumulation_steps*4==32
# Data identity must be verified before worker startup; no silent train-as-validation fallback.
if a.steps is not None:
    assert a.qualification and a.steps>0;cfg.max_steps=a.steps;cfg.save_every=a.steps;cfg.eval_every=0
if a.resume:cfg.resume=str(a.resume)
if a.output:cfg.output_dir=str(a.output)
assert not Path(cfg.output_dir,'checkpoints').exists() or a.resume,'Refusing overwrite of previous run'
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK","0")))
set_seed(int(cfg.seed))
train=ArenaDataset(root,'train',cfg.text_cache)
val=ArenaDataset(root,'val',cfg.text_cache) if (root/'val/index.json').exists() else None
model=instantiate(cfg.model,device=f"cuda:{int(os.environ.get('LOCAL_RANK','0'))}",model_dtype=torch.bfloat16)
trainer=ArenaTrainer(model,train,val,cfg=cfg)
if trainer.accelerator.is_main_process:
    Path(cfg.output_dir).mkdir(parents=True,exist_ok=True)
    OmegaConf.save(cfg,Path(cfg.output_dir)/'resolved_config.yaml')
trainer.train()
