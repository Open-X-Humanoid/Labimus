from __future__ import annotations

from typing import Any, Callable, Protocol


class RuntimeBehavior(Protocol):
    def reset(self) -> None: ...

    def update(self) -> None: ...


RuntimeBehaviorFactory = Callable[[Any], RuntimeBehavior]
_FACTORIES: dict[str, RuntimeBehaviorFactory] = {}


class NoOpRuntimeBehavior:
    def reset(self) -> None:
        pass

    def update(self) -> None:
        pass


def register_runtime_behavior(task_name: str, factory: RuntimeBehaviorFactory) -> None:
    if not task_name:
        raise ValueError("Runtime behavior task name must not be empty")
    _FACTORIES[task_name] = factory


def is_runtime_behavior_registered(task_name: str) -> bool:
    """Whether a task has a behavior, without building one. ``create_runtime_behavior``
    constructs immediately and every real behavior needs a live scene, so this is the only
    way to assert the registry wiring in a plain pytest run."""
    return task_name in _FACTORIES


def create_runtime_behavior(task_name: str, env: Any) -> RuntimeBehavior:
    factory = _FACTORIES.get(task_name)
    return NoOpRuntimeBehavior() if factory is None else factory(env)
