"""扫描轨迹：光栅扫描目标、逆解驱动 vs 简单解耦驱动的对比。

两种驱动方式：
- "ik"：用完整运动学模型（含探针倾斜、安装偏移、非线性）逐点逆解四路电压
- "naive"：常见的简单做法——按理想扫描头（探针居中、不倾斜）标定的
  三个模式增益直接给电压：V = (x/s_x)·X推挽 + (y/s_y)·Y推挽 + (z/s_z)·共模，
  不考虑任何耦合。实际扫描头用这组电压时的针尖轨迹 = 畸变后的轨迹
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .electrical import currents_from_volts, quadrant_capacitance
from .kinematics import MODES, ScannerKinematics


@dataclass(frozen=True)
class RasterScan:
    x_span: float = 10e-6        # 快轴（x）扫描范围 [m]
    y_span: float = 10e-6        # 慢轴（y）扫描范围 [m]
    lines: int = 20              # 行数
    points_per_line: int = 200   # 每次正扫的采样点（回扫同样多）
    line_rate: float = 1.0       # 行频 [Hz]（一次正扫 + 一次回扫）
    z_offset: float = 0.0        # 目标高度（相对静止针尖）[m]


def raster_targets(scan: RasterScan) -> tuple[np.ndarray, np.ndarray]:
    """返回时间 t (T,) 与相对静止针尖的目标位移 (T, 3)。

    快轴为三角波（正扫 + 回扫），慢轴在整帧内连续线性上升（避免电压阶跃）。
    """
    pts = scan.points_per_line
    total = scan.lines * 2 * pts
    k = np.arange(total)
    u = (k % (2 * pts)) / pts
    tri = np.where(u <= 1.0, u, 2.0 - u)
    x = -scan.x_span / 2 + scan.x_span * tri
    y = -scan.y_span / 2 + scan.y_span * k / (total - 1)
    z = np.full(total, scan.z_offset)
    t = k / (scan.line_rate * 2 * pts)
    return t, np.column_stack([x, y, z])


@dataclass
class ScanResult:
    method: str
    t: np.ndarray          # (T,)
    target: np.ndarray     # (T, 3) 目标位移（相对静止针尖）[m]
    volts: np.ndarray      # (T, 4) 四路电压 [V]
    tip: np.ndarray        # (T, 3) 实际针尖位移 [m]
    currents: np.ndarray   # (T, 4) 驱动电流 [A]
    reachable: np.ndarray  # (T,) 是否在电压范围内

    @property
    def error(self) -> np.ndarray:
        return self.tip - self.target


def ideal_kinematics(kin: ScannerKinematics) -> ScannerKinematics:
    """同一圆片、同一探针长度，但探针居中且不倾斜的“理想”扫描头。"""
    p = kin.params.with_(probe_dx=0.0, probe_dy=0.0, probe_tilt_deg=0.0)
    return ScannerKinematics(p, plate=kin.plate)


def decoupled_volts(ideal: ScannerKinematics, delta: np.ndarray) -> np.ndarray:
    """按理想扫描头的三个模式增益生成电压（不做耦合补偿）。"""
    sens = ideal.mode_sensitivity()
    s_x, s_y, s_z = sens["x"][0], sens["y"][1], sens["z"][2]
    if min(abs(s_x), abs(s_y), abs(s_z)) < 1e-15:
        raise ValueError("理想扫描头的模式增益为 0（探针根部在中心固定区内），无法做解耦驱动")
    delta = np.atleast_2d(delta)
    return (np.outer(delta[:, 0] / s_x, MODES["x"])
            + np.outer(delta[:, 1] / s_y, MODES["y"])
            + np.outer(delta[:, 2] / s_z, MODES["z"]))


def run_scan(kin: ScannerKinematics, scan: RasterScan, method: str = "ik") -> ScanResult:
    t, target = raster_targets(scan)
    if method == "ik":
        volts, reachable, _ = kin.inverse_many(kin.tip0 + target)
    elif method == "naive":
        volts = decoupled_volts(ideal_kinematics(kin), target)
        reachable = np.max(np.abs(volts), axis=1) <= kin.params.v_max
    else:
        raise ValueError("method 只能是 'ik' 或 'naive'")
    tip = kin.forward_many(volts) - kin.tip0
    cur = currents_from_volts(volts, t, quadrant_capacitance(kin.params))
    return ScanResult(method, t, target, volts, tip, cur, reachable)
