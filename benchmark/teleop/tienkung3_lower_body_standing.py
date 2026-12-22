# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from dataclasses import dataclass

from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg


@dataclass
class TienKung3LowerBodyStandingRetargeterCfg(RetargeterCfg):
    """Configuration for Tiangong3 lower-body standing retargeter."""


class TienKung3LowerBodyStandingRetargeter(RetargeterBase):
    """Provides fixed lower-body standing commands for Tiangong3."""

    def __init__(self, cfg: TienKung3LowerBodyStandingRetargeterCfg):
        self.cfg = cfg

    def retarget(self, data: dict) -> torch.Tensor:
        # Walkamp command layout: [vx, vy, yaw_rate]
        return torch.tensor([0.0, 0.0, 0.0], device=self.cfg.sim_device)


TienKung3LowerBodyStandingRetargeterCfg.retargeter_type = TienKung3LowerBodyStandingRetargeter
