"""相机超采样降采样的纯函数。

`camera_head` 以 2 倍分辨率渲染（让 1.45mm 的天平数显笔画在渲染阶段占到 3.46 像素、
覆盖率能被正确估计），取图时再降采样回 1280x720 存盘。这个模块只放不依赖 Isaac Sim
的纯计算，方便在没有仿真器的环境里直接单测。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _check_divisible(height: int, width: int, factor: int) -> None:
    if height % factor or width % factor:
        raise ValueError(
            f"图像尺寸 {height}x{width} 必须能被超采样倍数整除（factor={factor}）"
        )


def downsample_rgb(rgb: Any, factor: int) -> Any:
    """对 (H, W, C) 的彩色图做 factor x factor 的面积平均降采样。

    面积平均等价于真实镜头的光学积分，能把亚像素的细结构正确地平均成灰阶，
    而不是像随机采样那样时有时无。uint8 输入会先升到 float32 求平均再四舍五入回 uint8。
    """
    import torch

    if factor <= 1:
        return rgb
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    _check_divisible(height, width, factor)

    original_dtype = rgb.dtype
    work = rgb.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
    pooled = torch.nn.functional.avg_pool2d(work, kernel_size=factor, stride=factor)
    pooled = pooled.squeeze(0).permute(1, 2, 0)
    if original_dtype == torch.uint8:
        return pooled.round().clamp_(0, 255).to(torch.uint8)
    return pooled.to(original_dtype)


def downsample_depth(depth: Any, factor: int) -> Any:
    """对 (H, W) 的深度图做等间隔抽样降采样。

    **刻意不做任何插值。** 深度图做双线性/双三次/LANCZOS 会在物体边缘插出输入里不存在的
    中间深度值（例如桌沿处凭空出现一个悬空的深度点），而且不会报错。等间隔抽样保证
    每个输出像素都是一次真实测量，语义与真实深度相机一致。

    代价是相对 RGB 的面积平均有 0.25 个输出像素的中心偏移，可以忽略。
    """
    if factor <= 1:
        return depth
    height, width = int(depth.shape[0]), int(depth.shape[1])
    _check_divisible(height, width, factor)
    return depth[::factor, ::factor].contiguous()


def scale_intrinsic_matrix(matrix: np.ndarray, factor: int) -> np.ndarray:
    """把渲染分辨率下的 3x3 内参换算到降采样后的分辨率。

    用像素中心约定：输出像素 i 覆盖输入像素 [i*f, (i+1)*f)，因此
    fx' = fx / f，cx' = (cx + 0.5) / f - 0.5（cy 同理）。
    直接除以 f 会有 0.25 像素的主点偏差。

    不修改入参，返回新数组。
    """
    source = np.asarray(matrix, dtype=np.float64)
    if factor <= 1:
        return np.array(matrix, copy=True)
    offset = 0.5 / factor - 0.5
    scale = np.array(
        [[1.0 / factor, 0.0, offset], [0.0, 1.0 / factor, offset], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scaled = scale @ source
    return scaled.astype(np.asarray(matrix).dtype)


__all__ = [
    "downsample_depth",
    "downsample_rgb",
    "scale_intrinsic_matrix",
]
