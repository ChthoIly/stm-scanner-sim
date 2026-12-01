"""四象限驱动压电蜂鸣片的解析板模型（Kirchhoff 薄板 + 压电感应弯矩）。

建模思路
--------
1. 四路象限电压 V(θ) 展开成傅里叶级数。每个象限是宽 90° 的扇区，
   第 n 阶系数 c_n = 2 sin(nπ/4)/(nπ)，c_0 = 1/4；n 为 4 的倍数时 c_n = 0。
2. 电极区的感应弯矩 M_p(r, θ) = μ·V(θ)，板方程 D∇⁴w = −∇²M_p。
   圆片在径向是分区轴对称的（电极区 / 无电极陶瓷环 / 纯金属环），
   所以 cos nθ、sin nθ 各阶互不耦合，每一阶化为一个径向四阶常微分方程，分区有闭式解：
     齐次解  n=0: 1, r², ln r, r² ln r
             n=1: r, r³, 1/r, r ln r
             n≥2: rⁿ, rⁿ⁺², r⁻ⁿ, r²⁻ⁿ
     电极区特解（每单位 m/D）：n=1: −r²/3；n=2: −r² ln r / 4；n≥3: r²/(n²−4)
3. 分区交界处连续：挠度 w、转角 w'、径向弯矩 M_r（含 −M_p）、Kirchhoff 等效剪力 V_r。
   边界条件：
     edge   边缘支撑，中心取正则解；r = b 处
              clamped 夹死：w = w' = 0（转动完全被约束，灵敏度下界）
              simple  简支：w = 0, M_r = 0（只约束挠度、可自由转动，灵敏度上界）
            实际胶粘/夹持环介于两者之间
     center 中心固定：r = r_mount 处 w = w' = 0（刚性粘接柱），外缘自由 M_r = V_r = 0
4. 无量纲化：ρ = r/b，刚度以叠层区 D_ref 为基准；每伏挠度 w = (μ b²/D_ref)·f̂(ρ)。

坐标：原点在圆片中心的叠层中性面上，z 轴由金属片指向陶瓷片，
象限 X+ 中心在 +x 方向（θ = 0），Y+ 在 θ = 90°，切割线沿 ±45°。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .laminate import Section, compute_section
from .params import ScannerParams

# 通道顺序 X+, X−, Y+, Y−：各象限中心的方位角
QUADRANT_ANGLES = np.array([0.0, math.pi, 0.5 * math.pi, 1.5 * math.pi])
QUADRANT_HALF_WIDTH = math.pi / 4


def quadrant_fourier(n: int) -> float:
    """宽 90° 扇区指示函数的第 n 阶余弦系数（相位零点取扇区中心）。"""
    if n == 0:
        return 0.25
    return 2.0 * math.sin(n * QUADRANT_HALF_WIDTH) / (n * math.pi)


@dataclass(frozen=True)
class Region:
    """径向分区 [rho_in, rho_out]（无量纲）。

    d：弯曲刚度比 D/D_ref；nu：泊松比；m：感应弯矩幅值（电极区 1，其余 0）；
    rho_h：面密度比（仅模态计算使用）。
    """

    rho_in: float
    rho_out: float
    d: float
    nu: float
    m: float
    rho_h: float = 1.0


def _falling(k: float, j: int) -> float:
    """下降阶乘 P_j(k) = k(k−1)…(k−j+1)，满足 d^j/dρ^j ρ^k = P_j(k)·ρ^(k−j)。"""
    out = 1.0
    for i in range(j):
        out *= k - i
    return out


def _dfalling(k: float, j: int) -> float:
    """Q_j(k) = dP_j/dk，满足 d^j/dρ^j (ρ^k ln ρ) = ρ^(k−j)·[P_j ln ρ + Q_j]。"""
    total = 0.0
    for i in range(j):
        prod = 1.0
        for l in range(j):
            if l != i:
                prod *= k - l
        total += prod
    return total


@dataclass(frozen=True)
class _Basis:
    """基函数 φ(ρ) = (ρ/s)^k·[ln(ρ/s)]^log；s 为缩放半径，防止高阶时数值溢出。"""

    k: int
    log: bool
    s: float

    def derivs(self, rho, order: int = 3) -> list[np.ndarray]:
        rho = np.asarray(rho, dtype=float)
        ratio_pow = (rho / self.s) ** self.k
        out = []
        for j in range(order + 1):
            base = ratio_pow * rho ** (-j)
            if self.log:
                out.append(base * (_falling(self.k, j) * np.log(rho / self.s) + _dfalling(self.k, j)))
            else:
                out.append(base * _falling(self.k, j))
        return out


def _particular(n: int):
    """电极区特解（每单位 m/d），返回 (系数, 基函数)；n = 0 时无特解。"""
    if n == 0:
        return None
    if n == 1:
        return -1.0 / 3.0, _Basis(2, False, 1.0)
    if n == 2:
        return -0.25, _Basis(2, True, 1.0)
    return 1.0 / (n * n - 4.0), _Basis(2, False, 1.0)


def _basis_for(n: int, reg: Region, regular: bool) -> list[_Basis]:
    if n == 0:
        specs = [(0, False), (2, False), (0, True), (2, True)]
    elif n == 1:
        specs = [(1, False), (3, False), (-1, False), (1, True)]
    else:
        specs = [(n, False), (n + 2, False), (-n, False), (2 - n, False)]
    if regular:  # 含圆心的分区只保留在 ρ = 0 处有界、单值的解
        specs = specs[:2]
    return [_Basis(k, lg, reg.rho_in if k < 0 else reg.rho_out) for k, lg in specs]


def _ops(vals, rho: float, n: int, d: float, nu: float) -> np.ndarray:
    """由 [f, f', f'', f'''] 求 [f, f', M_el, V_el]（无量纲，不含感应弯矩）。"""
    f, f1, f2, f3 = vals
    nn = n * n
    m_el = -d * (f2 + nu * (f1 / rho - nn * f / rho**2))
    v_el = -d * (f3 + f2 / rho - (1 + (2 - nu) * nn) * f1 / rho**2 + (3 - nu) * nn * f / rho**3)
    return np.array([f, f1, m_el, v_el], dtype=float)


def _quantities(n: int, reg: Region, basis: list[_Basis], rho: float):
    """在半径 rho 处：phi[q, i] 为第 i 个基函数的量 q ∈ {w, w', M_r, V_r}；
    const[q] 为特解与感应弯矩的贡献（与待定系数无关）。"""
    phi = np.empty((4, len(basis)))
    for i, bf in enumerate(basis):
        phi[:, i] = _ops(bf.derivs(rho), rho, n, reg.d, reg.nu)
    const = np.zeros(4)
    if reg.m != 0.0:
        part = _particular(n)
        if part is not None:
            coef, bf = part
            const += (reg.m / reg.d) * coef * _ops(bf.derivs(rho), rho, n, reg.d, reg.nu)
        const[2] -= reg.m  # M_r = M_el − M_p
    return phi, const


# 外边界条件 → 置零的量（下标：0 挠度 w，1 转角 w'，2 径向弯矩 M_r，3 等效剪力 V_r）
OUTER_ROWS = {"clamped": (0, 1), "simple": (0, 2), "free": (2, 3)}


@dataclass
class HarmonicSolution:
    """第 n 阶径向解 f̂_n(ρ)（每单位感应弯矩幅值）。"""

    n: int
    regions: list[Region]
    bases: list[list[_Basis]]
    coeffs: list[np.ndarray]
    rigid_core: float  # ρ < rigid_core 为刚性固定区（中心固定时），f = 0

    def eval(self, rho) -> tuple[np.ndarray, np.ndarray]:
        rho = np.atleast_1d(np.asarray(rho, dtype=float))
        f = np.full(rho.shape, np.nan)
        fp = np.full(rho.shape, np.nan)
        core = rho < self.rigid_core
        f[core] = 0.0
        fp[core] = 0.0
        safe = np.maximum(rho, 1e-100)
        part = _particular(self.n)
        for reg, basis, coeffs in zip(self.regions, self.bases, self.coeffs):
            mask = (rho >= reg.rho_in) & (rho <= reg.rho_out) & ~core
            if not mask.any():
                continue
            r = safe[mask]
            val = np.zeros_like(r)
            der = np.zeros_like(r)
            for c, bf in zip(coeffs, basis):
                d0, d1 = bf.derivs(r, order=1)
                val += c * d0
                der += c * d1
            if reg.m != 0.0 and part is not None:
                coef, bf = part
                d0, d1 = bf.derivs(r, order=1)
                val += reg.m / reg.d * coef * d0
                der += reg.m / reg.d * coef * d1
            f[mask] = val
            fp[mask] = der
        return f, fp


def solve_harmonic(n: int, regions: list[Region], inner: str, outer: str) -> HarmonicSolution:
    """求第 n 阶分区闭式解的待定系数。

    inner: "regular"（含圆心）| "clamped"（ρ = rho_in 处 w = w' = 0）
    outer: "clamped"（ρ = 1 处 w = w' = 0）| "simple"（w = 0, M_r = 0）| "free"（M_r = V_r = 0）
    """
    if inner not in ("regular", "clamped") or outer not in OUTER_ROWS:
        raise ValueError("边界条件类型错误")
    if inner == "regular" and regions[0].rho_in != 0.0:
        raise ValueError("正则内边界要求第一个分区从 ρ = 0 开始")
    bases = [_basis_for(n, reg, inner == "regular" and j == 0) for j, reg in enumerate(regions)]
    offsets = np.cumsum([0] + [len(b) for b in bases])
    size = int(offsets[-1])
    rows: list[np.ndarray] = []
    rhs: list[float] = []

    def add_row(entries: list[tuple[int, np.ndarray]], value: float) -> None:
        row = np.zeros(size)
        for j, vals in entries:
            row[offsets[j]:offsets[j + 1]] += vals
        rows.append(row)
        rhs.append(value)

    if inner == "clamped":
        reg = regions[0]
        phi, const = _quantities(n, reg, bases[0], reg.rho_in)
        for q in (0, 1):
            add_row([(0, phi[q])], -const[q])

    for j in range(len(regions) - 1):
        rho = regions[j].rho_out
        phi_l, c_l = _quantities(n, regions[j], bases[j], rho)
        phi_r, c_r = _quantities(n, regions[j + 1], bases[j + 1], rho)
        for q in range(4):  # w, w', M_r, V_r 连续
            add_row([(j + 1, phi_r[q]), (j, -phi_l[q])], c_l[q] - c_r[q])

    last = len(regions) - 1
    phi, const = _quantities(n, regions[last], bases[last], regions[last].rho_out)
    for q in OUTER_ROWS[outer]:
        add_row([(last, phi[q])], -const[q])

    a = np.array(rows)
    b = np.array(rhs)
    col = np.max(np.abs(a), axis=0)
    col[col == 0] = 1.0
    a_scaled = a / col
    row_scale = np.max(np.abs(a_scaled), axis=1)
    row_scale[row_scale == 0] = 1.0
    sol = np.linalg.solve(a_scaled / row_scale[:, None], b / row_scale) / col
    coeffs = [sol[offsets[j]:offsets[j + 1]] for j in range(len(regions))]
    rigid = regions[0].rho_in if inner == "clamped" else 0.0
    return HarmonicSolution(n, list(regions), bases, coeffs, rigid)


def build_regions(p: ScannerParams, sec: Section) -> list[Region]:
    """按参数生成径向分区：电极区 / 无电极陶瓷环（若有）/ 纯金属环。"""
    b = p.plate_radius
    rho0 = p.center_mount_radius / b if p.mount == "center" else 0.0
    rho_e = p.electrode_radius / b
    rho_c = p.ceramic_radius / b
    mass_ratio = sec.rho_h_metal / sec.rho_h_lam
    regions = [Region(rho0, rho_e, 1.0, sec.nu_lam, 1.0, 1.0)]
    if rho_c > rho_e + 1e-12:
        regions.append(Region(rho_e, rho_c, 1.0, sec.nu_lam, 0.0, 1.0))
    regions.append(Region(rho_c, 1.0, sec.D_metal / sec.D_lam, sec.nu_metal, 0.0, mass_ratio))
    return regions


def boundary_types(p: ScannerParams) -> tuple[str, str]:
    """(内边界, 外边界)。"""
    if p.mount == "center":
        return "clamped", "free"
    return "regular", p.edge_support


class PlateModel:
    """给定参数下圆片对四路象限电压的线性响应（挠度场与转角场）。"""

    def __init__(self, p: ScannerParams):
        self.params = p
        self.section = sec = compute_section(p)
        self.b = p.plate_radius
        self.D_ref = sec.D_lam
        self.regions = build_regions(p, sec)
        self.inner, self.outer = boundary_types(p)
        self.harmonics = np.array(
            [n for n in range(p.n_harmonics + 1) if n == 0 or n % 4 != 0], dtype=int
        )
        self.solutions = [solve_harmonic(int(n), self.regions, self.inner, self.outer) for n in self.harmonics]
        self.fourier = np.array([quadrant_fourier(int(n)) for n in self.harmonics])
        mu = sec.moment_per_volt
        self.scale_w = mu * self.b**2 / self.D_ref  # 每伏挠度 [m] = scale_w · f̂
        self.scale_s = mu * self.b / self.D_ref     # 每伏转角 ∂w/∂r = scale_s · f̂'

    @property
    def rigid_radius(self) -> float:
        return self.params.center_mount_radius if self.params.mount == "center" else 0.0

    def radial(self, rho) -> tuple[np.ndarray, np.ndarray]:
        """各阶 f̂_n(ρ)、f̂_n'(ρ)，形状 (阶数, 点数)。"""
        vals = [s.eval(rho) for s in self.solutions]
        return np.vstack([v[0] for v in vals]), np.vstack([v[1] for v in vals])

    def angular_coefficients(self, volts) -> tuple[np.ndarray, np.ndarray]:
        """感应弯矩场的傅里叶系数 A_n、B_n（单位：伏）。"""
        volts = np.asarray(volts, dtype=float)
        phase = np.outer(self.harmonics, QUADRANT_ANGLES)
        a = self.fourier * (np.cos(phase) @ volts)
        b = self.fourier * (np.sin(phase) @ volts)
        return a, b

    def field(self, x, y, volts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """任意点 (x, y) 的挠度 w 与转角 ∂w/∂x、∂w/∂y（圆片外为 NaN）。"""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        shape = np.broadcast(x, y).shape
        xr = np.broadcast_to(x, shape).ravel()
        yr = np.broadcast_to(y, shape).ravel()
        r = np.hypot(xr, yr)
        th = np.arctan2(yr, xr)
        rho = r / self.b
        f, fp = self.radial(rho)
        a, b = self.angular_coefficients(volts)
        n = self.harmonics[:, None]
        cos_n = np.cos(n * th[None, :])
        sin_n = np.sin(n * th[None, :])
        ang = a[:, None] * cos_n + b[:, None] * sin_n
        dang = n * (-a[:, None] * sin_n + b[:, None] * cos_n)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_over_rho = np.where(rho[None, :] > 1e-12, f / rho[None, :], fp)
        w = self.scale_w * np.sum(f * ang, axis=0)
        w_r = self.scale_s * np.sum(fp * ang, axis=0)
        w_t = self.scale_s * np.sum(f_over_rho * dang, axis=0)  # (1/r)·∂w/∂θ
        w_x = w_r * np.cos(th) - w_t * np.sin(th)
        w_y = w_r * np.sin(th) + w_t * np.cos(th)
        return w.reshape(shape), w_x.reshape(shape), w_y.reshape(shape)

    def point_influence(self, x: float, y: float) -> np.ndarray:
        """3×4 影响矩阵 G：[w, ∂w/∂x, ∂w/∂y]ᵀ = G·[V_X+, V_X−, V_Y+, V_Y−]ᵀ。"""
        g = np.empty((3, 4))
        for k in range(4):
            volts = np.zeros(4)
            volts[k] = 1.0
            w, wx, wy = self.field(x, y, volts)
            g[:, k] = (float(w), float(wx), float(wy))
        return g
