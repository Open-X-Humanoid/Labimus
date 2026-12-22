"""GR00T modality definition for TianYi2 arm/hand absolute positions."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

_groups = ["left_arm", "right_arm", "left_hand", "right_hand"]
tianyi2_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["head"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=_groups, sin_cos_embedding_keys=_groups),
    "action": ModalityConfig(
        delta_indices=list(range(16)), modality_keys=_groups,
        action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT) for _ in _groups],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.action.task_description"]),
}
register_modality_config(tianyi2_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
