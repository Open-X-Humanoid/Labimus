"""Bounded checkpoints and masked validation for the private native-joint adapter."""
import json,shutil
from pathlib import Path
import torch
from torch.utils.data._utils.collate import default_collate
from fastwam.trainer import Wan22Trainer
class ArenaTrainer(Wan22Trainer):
    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:return None
        model=self.accelerator.unwrap_model(self.model);model.eval()
        values=[]
        # Fixed validation frames; include original padding masks; never use test scenes.
        with torch.random.fork_rng(devices=[self.accelerator.device.index]):
            torch.manual_seed(1)
            for i in range(8):
                idx=i*(len(self.val_dataset)-1)//7
                sample=default_collate([self.val_dataset[idx]])
                with self.accelerator.autocast():loss,_=model.training_loss(sample)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite validation loss')
                values.append(loss.detach().float())
        value=self.accelerator.gather(torch.stack(values).mean().reshape(1)).mean().item()
        if self.accelerator.is_main_process:
            with open(Path(self.output_dir)/'validation.jsonl','a') as f:f.write(json.dumps({'step':self.global_step,'masked_validation_loss':value,'fixed_frames_per_rank':8})+'\n')
        self._set_dit_only_train_mode()
        return None
    def save_checkpoint(self):
        paths=super().save_checkpoint()
        if self.accelerator.is_main_process:
            root=Path(self.state_dir)
            completed=sorted(p for p in root.glob('step_*') if p.is_dir() and (p/'trainer_state.json').is_file())
            for p in completed[:-2]:
                if p.is_symlink() or p.parent!=root:raise RuntimeError('Unsafe checkpoint path')
                shutil.rmtree(p)
                weights=Path(self.weights_dir)/(p.name+'.pt')
                if weights.is_file() and not weights.is_symlink():weights.unlink()
        self.accelerator.wait_for_everyone()
        return paths
