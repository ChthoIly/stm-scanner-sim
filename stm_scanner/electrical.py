"""电学部分：象限电容、驱动电流、电流（电荷）驱动。

对驱动电路来说，每个象限电极近似是一个电容 C_q（整片电容 / 4）。
在远低于机械谐振的频率下：
  - 形变由电压决定（更准确地说由电荷 q = C_q·V 决定）
  - 电流 i = C_q·dV/dt 只决定电压变化的快慢，所以电流对应针尖速度：
        v_tip = J · dV/dt = J · i / C_q
电流驱动（电荷驱动）时，先对电流积分得到电荷，再除以 C_q 得到等效电压。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .params import ScannerParams


def quadrant_capacitance(p: ScannerParams) -> float:
    """单个象限的电容 [F]（忽略切割缝损失的电极面积）。"""
    return p.capacitance_total / 4.0


def currents_from_volts(volts_t, t, c_q: float) -> np.ndarray:
    """i_k(t) = C_q · dV_k/dt，volts_t 形状 (T, 4)。"""
    return c_q * np.gradient(np.asarray(volts_t, dtype=float), np.asarray(t, dtype=float), axis=0)


def volts_from_currents(currents_t, t, c_q: float, v0=None) -> np.ndarray:
    """电流驱动：V_k(t) = V_k(0) + (1/C_q)∫ i_k dt。"""
    currents_t = np.asarray(currents_t, dtype=float)
    v0 = np.zeros(currents_t.shape[1]) if v0 is None else np.asarray(v0, dtype=float)
    return v0 + cumulative_trapezoid(currents_t, np.asarray(t, dtype=float), axis=0, initial=0.0) / c_q


def tip_velocity(jacobian: np.ndarray, currents_t, c_q: float) -> np.ndarray:
    """由电流求针尖速度 v = J·i/C_q（线性化），返回 (T, 3) [m/s]。"""
    return np.asarray(currents_t, dtype=float) @ jacobian.T / c_q


@dataclass
class DriveSummary:
    peak_voltage: float   # V
    peak_slew: float      # V/s
    peak_current: float   # A
    rms_current: float    # A（四路中最大的 RMS）
    peak_power: float     # 无功功率峰值 Σ|V·i| [W]


def summarize_drive(volts_t, t, c_q: float) -> DriveSummary:
    volts_t = np.asarray(volts_t, dtype=float)
    cur = currents_from_volts(volts_t, t, c_q)
    return DriveSummary(
        peak_voltage=float(np.max(np.abs(volts_t))),
        peak_slew=float(np.max(np.abs(cur)) / c_q),
        peak_current=float(np.max(np.abs(cur))),
        rms_current=float(np.max(np.sqrt(np.mean(cur**2, axis=0)))),
        peak_power=float(np.max(np.sum(np.abs(volts_t * cur), axis=1))),
    )
