from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from benchmark.collection.config_models import CollectionConfigError

if TYPE_CHECKING:
    from benchmark.collection.config_models import ResolvedCollectionProfile


class SceneFeature(Protocol):
    name: str

    def validate(self, profile: ResolvedCollectionProfile) -> None: ...


_FEATURES: dict[str, SceneFeature] = {}


def register_scene_feature(feature: SceneFeature) -> None:
    if not feature.name:
        raise CollectionConfigError("Scene feature name must not be empty")
    _FEATURES[feature.name] = feature


def get_scene_feature(name: str) -> SceneFeature:
    try:
        return _FEATURES[name]
    except KeyError as exc:
        raise CollectionConfigError(
            f"Scene feature {name!r} is not registered; available features: {', '.join(sorted(_FEATURES))}"
        ) from exc
