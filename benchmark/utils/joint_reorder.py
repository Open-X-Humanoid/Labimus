"""Single source of truth for TianYi2 26-DOF joint ordering.

Order 1 (pi0 state/action):  [ l_arm(7) | l_hand(6) | r_arm(7) | r_hand(6) ]
Order 2 (Arena Tianyi2JointActionCfg declaration order
         left_arm -> right_arm -> left_hand -> right_hand):
                             [ l_arm(7) | r_arm(7) | l_hand(6) | r_hand(6) ]
"""
from __future__ import annotations

import numpy as np

ARM_DOF = 7
HAND_DOF = 6
ACTION_DIM = 26

# order 1 slices
_O1_L_ARM = slice(0, 7)
_O1_L_HAND = slice(7, 13)
_O1_R_ARM = slice(13, 20)
_O1_R_HAND = slice(20, 26)

# order 2 slices
_O2_L_ARM = slice(0, 7)
_O2_R_ARM = slice(7, 14)
_O2_L_HAND = slice(14, 20)
_O2_R_HAND = slice(20, 26)


def order1_to_order2(a: np.ndarray, hand_dof: int = HAND_DOF) -> np.ndarray:
    """Order-1 [l_arm, l_hand, r_arm, r_hand] -> Arena [l_arm, r_arm, l_hand, r_hand]."""
    a = np.asarray(a)
    if hand_dof == HAND_DOF:
        out = np.empty_like(a)
        out[..., _O2_L_ARM] = a[..., _O1_L_ARM]
        out[..., _O2_R_ARM] = a[..., _O1_R_ARM]
        out[..., _O2_L_HAND] = a[..., _O1_L_HAND]
        out[..., _O2_R_HAND] = a[..., _O1_R_HAND]
        return out
    if hand_dof != 21 or a.shape[-1] != 56:
        raise ValueError("H3 reorder expects hand_dof=21 and a (..., 56) vector")
    out = np.empty_like(a)
    out[..., 0:7] = a[..., 0:7]
    out[..., 7:14] = a[..., 28:35]
    out[..., 14:35] = a[..., 7:28]
    out[..., 35:56] = a[..., 35:56]
    return out


def order2_to_order1(a: np.ndarray, hand_dof: int = HAND_DOF) -> np.ndarray:
    """Arena [l_arm, r_arm, l_hand, r_hand] -> order-1 [l_arm, l_hand, r_arm, r_hand]."""
    a = np.asarray(a)
    if hand_dof == HAND_DOF:
        out = np.empty_like(a)
        out[..., _O1_L_ARM] = a[..., _O2_L_ARM]
        out[..., _O1_L_HAND] = a[..., _O2_L_HAND]
        out[..., _O1_R_ARM] = a[..., _O2_R_ARM]
        out[..., _O1_R_HAND] = a[..., _O2_R_HAND]
        return out
    if hand_dof != 21 or a.shape[-1] != 56:
        raise ValueError("H3 reorder expects hand_dof=21 and a (..., 56) vector")
    out = np.empty_like(a)
    out[..., 0:7] = a[..., 0:7]
    out[..., 7:28] = a[..., 14:35]
    out[..., 28:35] = a[..., 7:14]
    out[..., 35:56] = a[..., 35:56]
    return out
