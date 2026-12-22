"""Save and restore particle poses across chained collection subtasks.

``benchmark/workflow/subtasks.py`` stores the robot pose and the grabable/layout object
poses at the end of each subtask and restores them at the start of the next one. Particles
were not part of that: they are spawned once per process by a ``mode="prestartup"`` event
(``benchmark/envs/tianyi2/data_collection_env.py``) anchored to the scene's *authored*
layout. Every subtask is a separate process, so subtask B would start with its particles
back above the reagent bottle's original spot on the table, while the bottle itself had
already been restored to where subtask A left it -- held in the air and tilted.

This module adds the missing third field. Two things make it more than a dict copy:

* **Poses must go through the PhysX tensor view, not USD.** The simulation runs with
  ``use_fabric=True``, which disables physics-to-USD synchronization, so a particle prim's
  USD transform stays frozen at its spawn pose forever -- readable, plausible, and always
  wrong. ``benchmark/collection/runtime_behaviors/balance_display.py`` already documents this at length for the
  read path; the write path has the same constraint.
* **Restoring cannot always happen immediately.** The PhysX simulation view may not be
  ready on the exact frame the scene resets, so ``ParticleRestorer`` retries on later
  frames and says out loud whether it succeeded. A silent failure here produces a whole
  episode of particles sitting in the wrong place, which looks fine in the recording right
  up until someone trains on it.

The pure bookkeeping (path scoping, name/row alignment, validation) lives here as plain
functions so it can be tested without Isaac Sim; every ``omni``/``warp`` import is deferred
inside a function body for the same reason.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.collection.scene_features.particles import (
    _environment_relative_root,
    particle_config_from_json,
)

PARTICLE_STATE_KEY = "particles"
TRANSFORM_LENGTH = 7  # (x, y, z, qx, qy, qz, qw)

# restore_particle_state / ParticleRestorer status codes.
STATUS_OK = "ok"
STATUS_NO_STATE = "no_state"
STATUS_NOT_READY = "not_ready"
STATUS_NO_PARTICLES = "no_particles"
STATUS_UNSUPPORTED = "unsupported"
STATUS_ERROR = "error"
RETRYABLE_STATUSES = frozenset({STATUS_NOT_READY, STATUS_NO_PARTICLES})


def particle_root_path(env_prim_path: str, config_root_path: str) -> str:
    """Scope the TOML's particle root to one env, matching spawn_particles_prestartup."""
    return f"{env_prim_path.rstrip('/')}/{_environment_relative_root(config_root_path)}"


def view_prim_names(view: Any) -> list[str]:
    """Return the view's particle prim names, in the view's own row order.

    The snapshot is keyed by name rather than row index so that a view whose enumeration
    order differs between two runs cannot silently scatter every particle to the wrong
    place. Returns ``[]`` when this build's view exposes no prim listing at all.
    """
    for attribute in ("prim_paths", "prims", "_prim_paths"):
        value = getattr(view, attribute, None)
        if value:
            return [str(item).rsplit("/", 1)[-1] for item in value]
    return []


def _is_valid_transform(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != TRANSFORM_LENGTH:
        return False
    try:
        return all(math.isfinite(float(item)) for item in value)
    except (TypeError, ValueError):
        return False


def serialize_particle_transforms(
    names: Sequence[str],
    rows: Sequence[Sequence[float]],
) -> dict[str, list[float]]:
    """Build the on-disk ``{prim_name: [x, y, z, qx, qy, qz, qw]}`` snapshot."""
    if len(names) != len(rows):
        raise ValueError(
            f"Particle name count ({len(names)}) does not match transform row count ({len(rows)})"
        )
    return {str(name): [float(value) for value in row] for name, row in zip(names, rows)}


def align_particle_transforms(
    stored: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[list[list[float] | None], list[str], list[str]]:
    """Order a stored snapshot to match the live view.

    Returns ``(rows, missing, unused)`` where ``rows[i]`` is the pose to write for the
    view's row ``i`` -- or ``None`` to leave that particle where it currently is. A row
    that is absent or malformed (wrong length, NaN, inf) becomes ``None`` and is reported
    in ``missing``: writing a NaN into the solver would take the whole simulation down.
    ``unused`` lists snapshot entries the current scene has no particle for.
    """
    rows: list[list[float] | None] = []
    missing: list[str] = []
    for name in names:
        value = stored.get(name)
        if _is_valid_transform(value):
            rows.append([float(item) for item in value])
        else:
            rows.append(None)
            missing.append(str(name))
    unused = sorted(set(map(str, stored)) - set(map(str, names)))
    return rows, missing, unused


def create_particle_view(root_path: str) -> tuple[Any | None, str]:
    """Create a PhysX rigid-body view over the particles; returns ``(view, status)``."""
    import omni.usd
    from isaaclab_physx.physics import PhysxManager

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if root is None or not root.IsValid() or not root.GetChildren():
        return None, STATUS_NO_PARTICLES
    simulation_view = PhysxManager.get_physics_sim_view()
    if simulation_view is None:
        return None, STATUS_NOT_READY
    try:
        return simulation_view.create_rigid_body_view(f"{root_path}/*"), STATUS_OK
    except Exception as exc:  # noqa: BLE001 - caller decides whether to retry or give up
        return None, f"{STATUS_ERROR}: create_rigid_body_view {type(exc).__name__}: {exc}"


def _rows_from_warp(transforms: Any) -> list[list[float]]:
    """Convert a ``(count, 7)`` warp transform array into plain Python floats."""
    import warp as wp

    array = wp.to_torch(transforms)
    return [[float(value) for value in array[index]] for index in range(array.shape[0])]


def _read_transform_rows(view: Any) -> list[list[float]]:
    return _rows_from_warp(view.get_transforms())


def resolve_particle_root(env_prim_path: str, particles_payload: str | None) -> str | None:
    """Return this env's particle root, or ``None`` for a task with no particles."""
    if not particles_payload:
        return None
    return particle_root_path(env_prim_path, particle_config_from_json(particles_payload).root_path)


def capture_particle_state(env_prim_path: str, particles_payload: str | None) -> dict[str, Any] | None:
    """Snapshot every particle's world pose, or ``None`` when there is nothing to snapshot."""
    root_path = resolve_particle_root(env_prim_path, particles_payload)
    if root_path is None:
        return None
    view, status = create_particle_view(root_path)
    if view is None:
        print(f"[ParticleState] Could not snapshot particles ({status}); root={root_path}", flush=True)
        return None
    rows = _read_transform_rows(view)
    names = view_prim_names(view) or [f"particle_{index:05d}" for index in range(len(rows))]
    if len(names) != len(rows):
        print(
            f"[ParticleState] Could not snapshot particles: view reported {len(names)} prims "
            f"but {len(rows)} transforms; root={root_path}",
            flush=True,
        )
        return None
    return {
        "root_path": root_path,
        "count": len(rows),
        "transforms": serialize_particle_transforms(names, rows),
    }


def restore_particle_state(
    env_prim_path: str,
    particles_payload: str | None,
    stored: Mapping[str, Any] | None,
) -> str:
    """Write a snapshot back into the running simulation. Returns a status code."""
    if not isinstance(stored, Mapping):
        return STATUS_NO_STATE
    transforms = stored.get("transforms")
    if not isinstance(transforms, Mapping) or not transforms:
        return STATUS_NO_STATE
    root_path = resolve_particle_root(env_prim_path, particles_payload)
    if root_path is None:
        return STATUS_NO_STATE

    view, status = create_particle_view(root_path)
    if view is None:
        return status
    if not hasattr(view, "set_transforms"):
        return STATUS_UNSUPPORTED

    import numpy as np
    import warp as wp

    live = view.get_transforms()
    current = _rows_from_warp(live)
    names = view_prim_names(view)
    if not names:
        # No prim listing on this build: fall back to row order, but only when the counts
        # agree -- otherwise every particle would land on the wrong one.
        if len(current) != len(transforms):
            return (
                f"{STATUS_ERROR}: view exposes no prim names and the counts differ "
                f"(live {len(current)} vs stored {len(transforms)})"
            )
        names = [f"particle_{index:05d}" for index in range(len(current))]
    rows, missing, unused = align_particle_transforms(transforms, names)
    target = [row if row is not None else current[index] for index, row in enumerate(rows)]

    # Everything written back must live on the view's own device and be float32 with
    # int32/uint32 indices: omni.physics.tensors' warp frontend checks the dtype
    # (as_contiguous_float32 / as_contiguous_uint32 raise TypeError) but NOT the device,
    # so a host array handed to a CUDA backend fails late and confusingly.
    device = live.device
    try:
        data = wp.array(
            np.asarray(target, dtype=np.float32).reshape(len(target), TRANSFORM_LENGTH),
            dtype=wp.float32,
            device=device,
        )
        indices = wp.array(np.arange(len(target), dtype=np.int32), dtype=wp.int32, device=device)
        view.set_transforms(data, indices)
        if hasattr(view, "set_velocities"):
            # Zero the velocities too: the snapshot describes where the particles rest, and
            # re-injecting the momentum they happened to have at save time would let them
            # drift away from the pose we just restored.
            view.set_velocities(wp.zeros((len(target), 6), dtype=wp.float32, device=device), indices)
    except Exception as exc:  # noqa: BLE001 - reported to the operator, not propagated
        return f"{STATUS_ERROR}: {type(exc).__name__}: {exc}"

    if missing or unused:
        print(
            f"[ParticleState] Restored {len(target) - len(missing)}/{len(target)} particles; "
            f"{len(missing)} left in place (not in snapshot), {len(unused)} snapshot entries "
            f"had no matching particle.",
            flush=True,
        )
    return STATUS_OK


class ParticleRestorer:
    """Restore a particle snapshot, retrying until PhysX is ready, and say what happened.

    ``schedule()`` on every scene reset, ``pump()`` once per main-loop iteration. Both are
    no-ops for tasks without particles and for subtask states saved before this existed.
    """

    def __init__(
        self,
        env_prim_path: str,
        particles_payload: str | None,
        *,
        log_prefix: str,
        max_attempts: int = 600,
    ) -> None:
        self._env_prim_path = env_prim_path
        self._particles_payload = particles_payload
        self._log_prefix = log_prefix
        self._max_attempts = max_attempts
        self._pending: Mapping[str, Any] | None = None
        self._attempts = 0

    def schedule(self, state: Mapping[str, Any] | None) -> None:
        """Queue the ``particles`` field of a subtask start state for restoration."""
        self._pending = None
        self._attempts = 0
        if not self._particles_payload or not isinstance(state, Mapping):
            return
        stored = state.get(PARTICLE_STATE_KEY)
        if not isinstance(stored, Mapping):
            # Task has particles but this subtask state predates particle snapshots. Say so
            # once: the operator is about to collect with the particles in their spawn pose.
            print(
                f"{self._log_prefix} subtask start state has no particle snapshot; "
                f"particles will start at their spawn pose.",
                flush=True,
            )
            return
        self._pending = stored

    def pump(self) -> None:
        """Attempt a pending restore. Cheap no-op once there is nothing pending."""
        if self._pending is None:
            return
        self._attempts += 1
        status = restore_particle_state(self._env_prim_path, self._particles_payload, self._pending)
        if status == STATUS_OK:
            count = self._pending.get("count")
            print(
                f"{self._log_prefix} restored {count} particles from the subtask snapshot "
                f"(attempt {self._attempts}).",
                flush=True,
            )
            self._pending = None
            return
        if status in RETRYABLE_STATUSES and self._attempts < self._max_attempts:
            return
        print(
            f"{self._log_prefix} FAILED to restore particles after {self._attempts} attempts "
            f"(status={status}). The particles are NOT where the previous subtask left them -- "
            f"do not keep this episode.",
            flush=True,
        )
        self._pending = None


__all__ = [
    "PARTICLE_STATE_KEY",
    "ParticleRestorer",
    "align_particle_transforms",
    "capture_particle_state",
    "create_particle_view",
    "particle_root_path",
    "resolve_particle_root",
    "restore_particle_state",
    "serialize_particle_transforms",
    "view_prim_names",
]
