from __future__ import annotations

from benchmark.collection.config_models import CollectionConfigError, ResolvedCollectionProfile


class RigidSceneFeature:
    name = "rigid"

    def validate(self, profile: ResolvedCollectionProfile) -> None:
        if profile.task.physics_backend not in {"physx", "newton"}:
            raise CollectionConfigError(
                f"Rigid task {profile.task.task_id} has unsupported backend {profile.task.physics_backend!r}"
            )
