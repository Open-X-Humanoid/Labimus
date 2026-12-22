"""Runtime behavior registry for collection tasks."""

from benchmark.collection.runtime_behaviors.base import (
    NoOpRuntimeBehavior,
    RuntimeBehavior,
    create_runtime_behavior,
    is_runtime_behavior_registered,
    register_runtime_behavior,
)
from benchmark.collection.runtime_behaviors import balance_tare
from benchmark.collection.runtime_behaviors.balance_tare import BalanceTareRuntimeBehavior
from benchmark.collection.runtime_behaviors.pipette_dispense import create_pipette_dispense_behavior
from benchmark.collection.runtime_behaviors.stirrer import StirrerRuntimeBehavior


register_runtime_behavior("pipette_liquid_transfer_task", create_pipette_dispense_behavior)
register_runtime_behavior("stirrer-activation", StirrerRuntimeBehavior)
register_runtime_behavior(balance_tare.TASK_NAME, BalanceTareRuntimeBehavior)

__all__ = [
    "NoOpRuntimeBehavior",
    "RuntimeBehavior",
    "BalanceTareRuntimeBehavior",
    "StirrerRuntimeBehavior",
    "create_runtime_behavior",
    "is_runtime_behavior_registered",
    "register_runtime_behavior",
]
