"""双层（金属 + 压电陶瓷）层合板截面：中性面、弯曲刚度、每伏感应弯矩。

截面坐标 z 从金属片底面量起：金属 [0, t_s]，陶瓷 [t_s, t_s + t_p]。
采用经典层合板理论（Kirchhoff），各层为平面应力各向同性材料。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .params import ScannerParams

EPS0 = 8.8541878128e-12  # 真空介电常数 F/m


@dataclass(frozen=True)
class Section:
    z_n: float               # 叠层中性面高度（从金属底面量起）[m]
    D_lam: float             # 叠层区弯曲刚度 D11 [N·m]
    nu_lam: float            # 叠层区等效泊松比 D12/D11
    rho_h_lam: float         # 叠层区面密度 [kg/m²]
    D_metal: float           # 纯金属环区弯曲刚度 [N·m]
    nu_metal: float
    rho_h_metal: float
    moment_per_volt: float   # μ：每伏电压在电极区产生的感应弯矩 [N·m/m/V]
    t_metal: float
    t_piezo: float

    @property
    def total_thickness(self) -> float:
        return self.t_metal + self.t_piezo


def compute_section(p: ScannerParams) -> Section:
    ts, tp = p.metal_thickness, p.ceramic_thickness
    q_s = p.metal_E / (1 - p.metal_nu**2)   # 平面应力模量 E/(1−ν²)
    q_p = p.piezo_E / (1 - p.piezo_nu**2)

    # 中性面：使拉弯耦合项 B11 = Σ Q_i ∫(z − z_n) dz = 0
    z_n = (q_s * ts * ts / 2 + q_p * tp * (ts + tp / 2)) / (q_s * ts + q_p * tp)

    def second_moment(z1: float, z2: float) -> float:
        return ((z2 - z_n) ** 3 - (z1 - z_n) ** 3) / 3

    i_s = second_moment(0.0, ts)
    i_p = second_moment(ts, ts + tp)
    d11 = q_s * i_s + q_p * i_p
    d12 = p.metal_nu * q_s * i_s + p.piezo_nu * q_p * i_p

    # 感应弯矩：陶瓷自由应变 Λ = d31·V/t_p（面内各向同性），
    # 对应双轴感应应力 E_p·Λ/(1−ν_p)，对中性面取矩
    mu = p.piezo_E / (1 - p.piezo_nu) * p.piezo_d31 * (ts + tp / 2 - z_n)

    return Section(
        z_n=z_n,
        D_lam=d11,
        nu_lam=d12 / d11,
        rho_h_lam=p.metal_rho * ts + p.piezo_rho * tp,
        D_metal=p.metal_E * ts**3 / (12 * (1 - p.metal_nu**2)),
        nu_metal=p.metal_nu,
        rho_h_metal=p.metal_rho * ts,
        moment_per_volt=mu,
        t_metal=ts,
        t_piezo=tp,
    )


def implied_relative_permittivity(p: ScannerParams) -> float:
    """由数据手册电容反推陶瓷相对介电常数 ε33^T/ε0（用于自洽性检查）。"""
    area = math.pi * p.electrode_radius**2
    return p.capacitance_total * p.ceramic_thickness / (EPS0 * area)
