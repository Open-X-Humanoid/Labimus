__all__ = [
    "TienKung3GamepadLocomanipulationRetargeter",
    "TienKung3GamepadLocomanipulationRetargeterCfg",
    "TienKung3LowerBodyStandingRetargeter",
    "TienKung3LowerBodyStandingRetargeterCfg",
    "TienKung3Retargeter",
    "TienKung3RetargeterCfg",
]


def __getattr__(name: str):
    if name in {"TienKung3Retargeter", "TienKung3RetargeterCfg"}:
        from benchmark.teleop.tienkung3_retargeter import TienKung3Retargeter, TienKung3RetargeterCfg

        return {"TienKung3Retargeter": TienKung3Retargeter, "TienKung3RetargeterCfg": TienKung3RetargeterCfg}[name]
    if name in {"TienKung3LowerBodyStandingRetargeter", "TienKung3LowerBodyStandingRetargeterCfg"}:
        from benchmark.teleop.tienkung3_lower_body_standing import (
            TienKung3LowerBodyStandingRetargeter,
            TienKung3LowerBodyStandingRetargeterCfg,
        )

        return {
            "TienKung3LowerBodyStandingRetargeter": TienKung3LowerBodyStandingRetargeter,
            "TienKung3LowerBodyStandingRetargeterCfg": TienKung3LowerBodyStandingRetargeterCfg,
        }[name]
    if name in {"TienKung3GamepadLocomanipulationRetargeter", "TienKung3GamepadLocomanipulationRetargeterCfg"}:
        from benchmark.teleop.tienkung3_gamepad_locomanipulation import (
            TienKung3GamepadLocomanipulationRetargeter,
            TienKung3GamepadLocomanipulationRetargeterCfg,
        )

        return {
            "TienKung3GamepadLocomanipulationRetargeter": TienKung3GamepadLocomanipulationRetargeter,
            "TienKung3GamepadLocomanipulationRetargeterCfg": TienKung3GamepadLocomanipulationRetargeterCfg,
        }[name]
    raise AttributeError(name)
