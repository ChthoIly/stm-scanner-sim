"""径向一维有限元（Hermite 三次单元），按傅里叶阶数求解圆板弯曲。

用途：
1. 独立校验解析解。有限元走的是能量法（应变能 + 感应弯矩功），
   与解析解的平衡方程推导是两条路线，两者吻合说明推导和代码都没问题。
2. 计算固有频率，与数据手册的谐振频率对比，检验刚度与质量参数。

第 n 阶挠度 w = f(ρ)·cos nθ，曲率：
  k_rr = f''，k_θθ = f'/ρ − n² f/ρ²，k_rθ = n (f'/ρ − f/ρ²)
应变能密度 ½ D [k_rr² + k_θθ² + 2ν k_rr k_θθ + 2(1−ν) k_rθ²]，
感应弯矩功 M_p (k_rr + k_θθ)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .params import ScannerParams
from .plate import Region, boundary_types, build_regions
from .laminate import compute_section

_GX, _GW = np.polynomial.legendre.leggauss(8)
_GX = (_GX + 1.0) / 2.0
_GW = _GW / 2.0


def build_mesh(regions: list[Region], n_elements: int = 400, grade_center: bool = True) -> np.ndarray:
    """节点落在所有分区边界上。

    grade_center=True 时含圆心的分区向圆心平方加密（静力解在圆心附近有 r² ln r 型局部行为）；
    模态计算用均匀网格，否则极小单元会让广义特征值问题病态。
    """
    total = regions[-1].rho_out - regions[0].rho_in
    nodes: list[float] = []
    for j, reg in enumerate(regions):
        length = reg.rho_out - reg.rho_in
        ne = max(8, int(round(n_elements * length / total)))
        t = np.linspace(0.0, 1.0, ne + 1)
        if grade_center and reg.rho_in == 0.0:
            t = t**2
        pts = reg.rho_in + length * t
        nodes.extend(pts if j == 0 else pts[1:])
    return np.array(nodes)


def _region_of(regions: list[Region], rho: float) -> Region:
    for reg in regions:
        if reg.rho_in <= rho <= reg.rho_out:
            return reg
    raise ValueError(f"ρ = {rho} 不在任何分区内")


def _shape(h: float):
    xi = _GX
    n = np.array([1 - 3 * xi**2 + 2 * xi**3, h * (xi - 2 * xi**2 + xi**3), 3 * xi**2 - 2 * xi**3, h * (-(xi**2) + xi**3)])
    dn = np.array([(-6 * xi + 6 * xi**2) / h, 1 - 4 * xi + 3 * xi**2, (6 * xi - 6 * xi**2) / h, -2 * xi + 3 * xi**2])
    ddn = np.array([(-6 + 12 * xi) / h**2, (-4 + 6 * xi) / h, (6 - 12 * xi) / h**2, (-2 + 6 * xi) / h])
    return n, dn, ddn


def assemble(n: int, regions: list[Region], nodes: np.ndarray):
    """组装刚度矩阵 K、感应弯矩载荷 F（单位幅值）、质量矩阵 M（无量纲）。"""
    ndof = 2 * len(nodes)
    k_glob = np.zeros((ndof, ndof))
    f_glob = np.zeros(ndof)
    m_glob = np.zeros((ndof, ndof))
    nn = n * n
    for e in range(len(nodes) - 1):
        ra, rb = nodes[e], nodes[e + 1]
        h = rb - ra
        reg = _region_of(regions, 0.5 * (ra + rb))
        rho = ra + h * _GX
        sh, dsh, ddsh = _shape(h)
        b_rr = ddsh
        b_tt = dsh / rho - nn * sh / rho**2
        b_rt = n * (dsh / rho - sh / rho**2)
        wt = _GW * h * rho
        ke = reg.d * (
            (b_rr * wt) @ b_rr.T
            + (b_tt * wt) @ b_tt.T
            + reg.nu * ((b_rr * wt) @ b_tt.T + (b_tt * wt) @ b_rr.T)
            + 2 * (1 - reg.nu) * (b_rt * wt) @ b_rt.T
        )
        fe = reg.m * (b_rr + b_tt) @ wt
        me = reg.rho_h * (sh * wt) @ sh.T
        idx = slice(2 * e, 2 * e + 4)
        k_glob[idx, idx] += ke
        f_glob[idx] += fe
        m_glob[idx, idx] += me
    return k_glob, f_glob, m_glob


def fixed_dofs(n: int, ndof: int, inner: str, outer: str) -> list[int]:
    fixed: list[int] = []
    if inner == "regular":  # 圆心正则条件
        fixed += [1] if n == 0 else ([0] if n == 1 else [0, 1])
    else:
        fixed += [0, 1]
    if outer == "clamped":
        fixed += [ndof - 2, ndof - 1]
    elif outer == "simple":  # 只约束挠度；M_r = 0 是能量法的自然边界条件
        fixed += [ndof - 2]
    return sorted(set(fixed))


@dataclass
class FEMSolution:
    n: int
    nodes: np.ndarray
    dofs: np.ndarray

    def eval(self, rho) -> tuple[np.ndarray, np.ndarray]:
        """Hermite 插值求 f(ρ)、f'(ρ)；刚性区（ρ < 第一个节点）为 0。"""
        rho = np.atleast_1d(np.asarray(rho, dtype=float))
        f = np.zeros_like(rho)
        fp = np.zeros_like(rho)
        inside = (rho >= self.nodes[0]) & (rho <= self.nodes[-1])
        e = np.clip(np.searchsorted(self.nodes, rho[inside], side="right") - 1, 0, len(self.nodes) - 2)
        ra = self.nodes[e]
        h = self.nodes[e + 1] - ra
        xi = (rho[inside] - ra) / h
        d = self.dofs
        f0, s0, f1, s1 = d[2 * e], d[2 * e + 1], d[2 * e + 2], d[2 * e + 3]
        f[inside] = (1 - 3 * xi**2 + 2 * xi**3) * f0 + h * (xi - 2 * xi**2 + xi**3) * s0 \
            + (3 * xi**2 - 2 * xi**3) * f1 + h * (-(xi**2) + xi**3) * s1
        fp[inside] = (-6 * xi + 6 * xi**2) / h * f0 + (1 - 4 * xi + 3 * xi**2) * s0 \
            + (6 * xi - 6 * xi**2) / h * f1 + (-2 * xi + 3 * xi**2) * s1
        f[rho > self.nodes[-1]] = np.nan
        fp[rho > self.nodes[-1]] = np.nan
        return f, fp


def solve_static(n: int, regions: list[Region], inner: str, outer: str, n_elements: int = 400) -> FEMSolution:
    nodes = build_mesh(regions, n_elements)
    k, f, _ = assemble(n, regions, nodes)
    fixed = fixed_dofs(n, k.shape[0], inner, outer)
    free = np.setdiff1d(np.arange(k.shape[0]), fixed)
    dofs = np.zeros(k.shape[0])
    dofs[free] = np.linalg.solve(k[np.ix_(free, free)], -f[free])
    return FEMSolution(n, nodes, dofs)


def eigenvalues(n: int, regions: list[Region], inner: str, outer: str, n_modes: int = 3, n_elements: int = 300) -> np.ndarray:
    """无量纲特征值 λ̂（K φ = λ̂ M φ），ω² = λ̂ · D_ref / (ρh_ref · b⁴)。"""
    nodes = build_mesh(regions, n_elements, grade_center=False)
    k, _, m = assemble(n, regions, nodes)
    fixed = fixed_dofs(n, k.shape[0], inner, outer)
    free = np.setdiff1d(np.arange(k.shape[0]), fixed)
    vals = eigh(k[np.ix_(free, free)], m[np.ix_(free, free)], eigvals_only=True, subset_by_index=[0, n_modes - 1])
    return vals


def natural_frequencies(p: ScannerParams, n: int, n_modes: int = 2) -> np.ndarray:
    """圆片（不含探针质量）第 n 阶周向波数的固有频率 [Hz]。

    n = 0：轴对称“活塞”振型（对应 Z 方向）；n = 1：“摇摆”振型（对应 XY 扫描）。
    """
    sec = compute_section(p)
    regions = build_regions(p, sec)
    inner, outer = boundary_types(p)
    lam = eigenvalues(n, regions, inner, outer, n_modes)
    omega = np.sqrt(lam * sec.D_lam / (sec.rho_h_lam * p.plate_radius**4))
    return omega / (2 * math.pi)
