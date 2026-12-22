"""Play task 106 B/C's baked liquid meshes on plunger release/press.

The cache has its own clock: warmup, Kit Play and recording resets cannot consume
it. Geometry is authored into visual meshes only; physics and the global timeline
are untouched. B reverses the pipette cache on rebound and retains its loaded
first frame. C starts loaded and dispenses on press, ending with D's static water.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from benchmark.collection.runtime_behaviors.base import NoOpRuntimeBehavior

BUTTON_JOINT_SUFFIX = "/E_button_2/PrismaticJoint_manual_single_channel_adjustable_pipette_down02"
BUTTON_PRESS_POSITION_M = -0.003
BUTTON_REBOUND_DISTANCE_M = 0.0001  # Ignore sub-0.1 mm jitter while held down.
FLASK_SETTLING_START_FRAME = 200


@dataclass
class DispenseClock:
    fps: float = 25.0
    end_frame: int = 400
    playback_speed: float = 2.0
    settling_start_frame: int | None = None
    settling_speed: float = 8.0
    elapsed: float = 0.0
    started: bool = False
    finished: bool = False

    def advance(self, position: float, dt: float) -> int | None:
        if self.finished:
            return self.end_frame
        if not self.started:
            if position > BUTTON_PRESS_POSITION_M:
                return None
            self.started = True
            return 0
        self.elapsed += dt
        progress = (self.elapsed + 1e-9) * self.fps * self.playback_speed
        if self.settling_start_frame is not None and progress > self.settling_start_frame:
            progress = self.settling_start_frame + (
                progress - self.settling_start_frame
            ) * self.settling_speed / self.playback_speed
        frame = min(int(progress), self.end_frame)
        self.finished = frame == self.end_frame
        return frame


@dataclass
class AspirationClock(DispenseClock):
    pressed_position: float | None = None

    def advance(self, position: float, dt: float) -> int | None:
        if not self.started:
            if position <= BUTTON_PRESS_POSITION_M:
                if self.pressed_position is None:
                    self.pressed_position = position
                else:
                    self.pressed_position = min(position, self.pressed_position)
            if self.pressed_position is None or position - self.pressed_position < BUTTON_REBOUND_DISTANCE_M:
                return None
            self.started = True
            return self.end_frame
        return self.end_frame - super().advance(position, dt)


def create_pipette_dispense_behavior(env: Any):
    from pxr import Usd
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    roots = [stage.GetPrimAtPath(f"{path}/generated_scene/grabable_items") for path in env.scene.env_prim_paths]
    meshes = [
        prim for root in roots if root for prim in Usd.PrimRange(root)
        if prim.GetAttribute("liquid:cache")
    ]
    if not meshes:
        return NoOpRuntimeBehavior()
    sources = sorted(mesh.GetAttribute("liquid:sourcePrim").Get() for mesh in meshes)
    reverse = sources == ["/root/PipetteLiquid"]
    if len(roots) != 1 or (not reverse and sources != ["/root/FlaskLiquid", "/root/PipetteLiquid"]):
        raise RuntimeError("106 B/C expects one environment with a pipette cache and, for C, a flask cache")
    return PipetteDispenseRuntimeBehavior(env, stage, meshes, reverse=reverse)


class PipetteDispenseRuntimeBehavior:
    def __init__(self, env: Any, stage: Any, meshes: list[Any], *, reverse: bool = False) -> None:
        import warp as wp
        from pxr import Usd

        self._wp = wp
        self._reverse = reverse
        self._stage = stage
        self._dt = float(env.cfg.sim.dt * env.cfg.decimation)
        matches = [
            (entity, index) for entity in env.scene.articulations.values()
            for index, path in enumerate(entity.root_view.dof_paths[0])
            if str(path).endswith(BUTTON_JOINT_SUFFIX)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"106 B/C: expected one pipette plunger joint, found {len(matches)}")
        self._pipette, self._button_index = matches[0]
        self._meshes = meshes
        self._sources = []
        self._attributes = []
        self._filled = None
        for mesh in meshes:
            asset = mesh.GetAttribute("liquid:cache").Get()
            if not asset.resolvedPath:
                raise FileNotFoundError(f"Unresolved liquid cache: {asset.path}")
            source = Usd.Stage.Open(asset.resolvedPath)
            self._sources.append(source)  # Keep the stages alive while sampling attributes.
            source_prim = source.GetPrimAtPath(mesh.GetAttribute("liquid:sourcePrim").Get())
            self._attributes.extend(
                (attr, mesh.GetAttribute(attr.GetName())) for attr in source_prim.GetAttributes()
                if attr.GetNumTimeSamples() > 1
            )
            if source_prim.GetName() == "FlaskLiquid":
                self._filled = mesh.GetParent().GetChild("E_water_10")
        if not self._reverse and not self._filled:
            raise RuntimeError("106 C: missing static end-state water")
        self._fps = self._sources[0].GetTimeCodesPerSecond()
        self._end_frame = int(self._sources[0].GetEndTimeCode())
        if self._reverse:
            # The shared cache runs until the FLASK settles, long after the
            # pipette empties (~130). Reversing from 400 would show no liquid
            # for 5.4 seconds at 2x. Start at the pipette's empty boundary.
            pipette = self._sources[0].GetPrimAtPath("/root/PipetteLiquid")
            faces = pipette.GetAttribute("faceVertexCounts")
            last_geometry_time = next(
                (time for time in reversed(faces.GetTimeSamples()) if len(faces.Get(time))), None
            )
            if last_geometry_time is None:
                raise RuntimeError("106 B: pipette liquid cache contains no visible geometry")
            self._end_frame = min(self._end_frame, math.ceil(last_geometry_time))
        self.reset()

    @staticmethod
    def _visible(prim: Any, visible: bool) -> None:
        from pxr import UsdGeom

        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("inherited" if visible else "invisible")

    def reset(self) -> None:
        clock_type = AspirationClock if self._reverse else DispenseClock
        self.clock = clock_type(fps=self._fps, end_frame=self._end_frame)
        if not self._reverse:
            # Preserve the first four seconds of transfer; halve the remaining
            # settling time (frames 200..400) from four seconds to two.
            self.clock.settling_start_frame = FLASK_SETTLING_START_FRAME
        self._last_frame = None
        for source, target in self._attributes:
            target.Set(source.Get(self._end_frame if self._reverse else 0))
        for mesh in self._meshes:
            # C starts with a loaded pipette; the flask animation waits for a press.
            loaded = not self._reverse and mesh.GetAttribute("liquid:sourcePrim").Get() == "/root/PipetteLiquid"
            self._visible(mesh, loaded)
        if self._filled:
            self._visible(self._filled, False)

    def update(self) -> None:
        positions = self._wp.to_torch(self._pipette.root_view.get_dof_positions())
        frame = self.clock.advance(float(positions[0, self._button_index].item()), self._dt)
        if frame is None or frame == self._last_frame:
            return
        if self._last_frame is None:
            action = (
                "plunger rebounding; aspirating at 2x speed" if self._reverse
                else "plunger pressed; dispensing at 2x, settling at 4x speed"
            )
            print(f"[PipetteDispense] {action}", flush=True)
            for mesh in self._meshes:
                self._visible(mesh, True)
        for source, target in self._attributes:
            target.Set(source.Get(frame))
        if self.clock.finished:
            if self._reverse:
                print("[PipetteDispense] aspiration complete; pipette now matches subtask C", flush=True)
            else:
                for mesh in self._meshes:
                    self._visible(mesh, False)
                self._visible(self._filled, True)
                print("[PipetteDispense] complete; flask now matches subtask D", flush=True)
        self._last_frame = frame
