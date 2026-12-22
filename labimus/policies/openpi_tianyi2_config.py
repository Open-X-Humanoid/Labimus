"""TianYi2 configuration for pinned official OpenPI (isolated environment only)."""
import dataclasses
from pathlib import Path

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.training import config, weight_loaders

from labimus.policies.pi0_transforms import TianyiInputs, TianyiOutputs
from labimus.policies.openpi_transport import tianyi_metadata


@dataclasses.dataclass(frozen=True)
class TianyiDataConfig(config.DataConfigFactory):
    def create(self, assets_dirs: Path, model_config):
        if (not isinstance(model_config, Pi0Config) or not model_config.pi05
                or model_config.action_dim not in (32, 56)):
            raise ValueError('This configuration requires official PI05 with a 32-D padded H2 or 56-D H3 head')
        model_transforms = config.ModelTransformFactory()(model_config)
        if model_config.action_dim == 56:
            from labimus.policies.openpi_hand_runtime import ExactTokenBudget
            if model_config.max_token_len != 256 or not model_config.discrete_state_input:
                raise ValueError('H3 requires 256-token discrete-state PI05')
            model_transforms = dataclasses.replace(model_transforms, inputs=[
                dataclasses.replace(item, tokenizer=ExactTokenBudget(item.tokenizer))
                if isinstance(item, transforms.TokenizePrompt) else item for item in model_transforms.inputs])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform({
                'images': {'camera_head': 'observation.images.head'},
                'state': 'observation.state', 'actions': 'action', 'prompt': 'prompt',
            })]),
            data_transforms=transforms.Group(inputs=[TianyiInputs(model_type=model_config.model_type,
                                                                    action_dim=model_config.action_dim)],
                                              outputs=[TianyiOutputs(action_dim=model_config.action_dim)]),
            model_transforms=model_transforms,
            action_sequence_keys=('action',),
            prompt_from_task=True,
        )


def build_train_config(*, assets_dir: Path, output_dir: Path, repo_id='pi05_101_A_v21',
                       base_params='gs://openpi-assets/checkpoints/pi05_base/params',
                       exp_name='smoke', steps=10, hand='h2'):
    if steps < 1:
        raise ValueError('Training steps must be positive')
    if hand not in ('h2', 'h3'):
        raise ValueError(f'Unknown TianYi2 hand: {hand}')
    model = Pi0Config(pi05=True, action_dim=56 if hand == 'h3' else 32, action_horizon=50,
                      max_token_len=256 if hand == 'h3' else None,
                      paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    loader = weight_loaders.CheckpointWeightLoader(base_params)
    if hand == 'h3':
        from labimus.policies.openpi_hand_runtime import H3CheckpointWeightLoader
        loader = H3CheckpointWeightLoader(base_params)
    return config.TrainConfig(
        name='pi05_tianyi2_101_a', exp_name=exp_name, model=model,
        weight_loader=loader,
        data=TianyiDataConfig(repo_id=repo_id),
        assets_base_dir=str(assets_dir), checkpoint_base_dir=str(output_dir),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        batch_size=1, num_workers=0, num_train_steps=steps,
        log_interval=1, save_interval=steps, keep_period=None,
        wandb_enabled=False, overwrite=False, resume=False,
        policy_metadata=tianyi_metadata(hand=hand),
    )
