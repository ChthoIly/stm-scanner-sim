"""探针运动学：四路电压 → 针尖坐标（正解）、雅可比矩阵、逆解（冗余分辨）、工作空间。

运动链（齐次变换，从圆片坐标系 {0} 到针尖）：

  ⁰T_tip = Trans(x_b, y_b, z_ref + w) · Rot_x(φx) · Rot_y(φy)     ← 圆片变形（“虚拟关节” P-R-R）
           · Trans(0, 0, h)                                         ← 中性面 → 粘接面
           · Rot_z(β) · Rot_y(σα) · Trans(0, 0, σL)                 ← 探针安装姿态与长度

  (x_b, y_b) = (dx, dy)  探针根部在圆片上的安装位置
  w, ∂w/∂x, ∂w/∂y        圆片在根部的挠度与斜率，由四路电压线性决定：[w, w_x, w_y]ᵀ = G·V
  φx = atan(w_y), φy = −atan(w_x / √(1 + w_y²))   使根部 z 轴恰好转到变形后的法线
  h                      中性面到粘接面（金属面或陶瓷面）的距离
  α, β                   探针倾斜角、倾斜方向；σ = −1 探针在金属面（朝 −z），+1 在陶瓷面（朝 +z）
  L                      探针长度

关节空间 q = [w, w_x, w_y]（3 维）由 4 路电压驱动，所以电压 → 针尖是 3×4 的冗余映射，
零空间对应“鞍形”驱动 [+1, +1, −1, −1]（探针在圆心时该模式完全不移动针尖）。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.spatial import ConvexHull, QhullError

from .params import ScannerParams
from .plate import PlateModel

# 通道顺序：X+, X−, Y+, Y−
MODES = {
    "z": np.array([1.0, 1.0, 1.0, 1.0]),        # 共模：四路同电压
    "x": np.array([1.0, -1.0, 0.0, 0.0]),       # X 推挽
    "y": np.array([0.0, 0.0, 1.0, -1.0]),       # Y 推挽
    "saddle": np.array([1.0, 1.0, -1.0, -1.0]),  # 鞍形（冗余方向）
}


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _d_rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[0.0, 0.0, 0.0], [0.0, -s, -c], [0.0, c, -s]])


def _d_rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[-s, 0.0, c], [0.0, 0.0, 0.0], [-c, 0.0, -s]])


def homogeneous(rot: np.ndarray | None = None, trans=None) -> np.ndarray:
    t = np.eye(4)
    if rot is not None:
        t[:3, :3] = rot
    if trans is not None:
        t[:3, 3] = trans
    return t


def normal_angles(w_x, w_y):
    """由斜率求 φx、φy，使 Rot_x(φx)·Rot_y(φy)·ẑ 等于变形后的单位法线。"""
    w_x = np.asarray(w_x, dtype=float)
    w_y = np.asarray(w_y, dtype=float)
    phi_x = np.arctan(w_y)
    phi_y = -np.arctan2(w_x, np.sqrt(1.0 + w_y**2))
    return phi_x, phi_y


@dataclass
class IKResult:
    volts: np.ndarray   # 四路电压 [X+, X−, Y+, Y−]
    reachable: bool     # 收敛且在电压范围内
    residual: float     # 针尖位置残差 [m]
    iterations: int


class ScannerKinematics:
    """给定参数下的完整运动学模型。"""

    def __init__(self, p: ScannerParams, plate: PlateModel | None = None):
        self.params = p
        self.plate = plate if plate is not None else PlateModel(p)
        sec = self.plate.section
        r_base = math.hypot(p.probe_dx, p.probe_dy)
        self.on_laminate = r_base <= p.ceramic_radius
        self.in_rigid_core = r_base < self.plate.rigid_radius
        # 根部所在分区的中性面高度（全局坐标原点取在叠层区中性面上）
        z_ref = 0.0 if self.on_laminate else sec.t_metal / 2 - sec.z_n
        if p.probe_side == "metal":
            self.sigma = -1.0
            self.h = -sec.z_n if self.on_laminate else -sec.t_metal / 2
        else:
            self.sigma = 1.0
            self.h = (sec.t_metal + sec.t_piezo - sec.z_n) if self.on_laminate else sec.t_metal / 2
        self.base_ref = np.array([p.probe_dx, p.probe_dy, z_ref])
        self.alpha = math.radians(p.probe_tilt_deg)
        self.beta = math.radians(p.probe_tilt_dir_deg)
        self.r_probe = rot_z(self.beta) @ rot_y(self.sigma * self.alpha)
        self.probe_vec = self.r_probe @ np.array([0.0, 0.0, self.sigma * p.probe_length])
        self.c = self.probe_vec + np.array([0.0, 0.0, self.h])  # 根部坐标系中：粘接面偏移 + 探针
        self.G = self.plate.point_influence(p.probe_dx, p.probe_dy)
        self.tip0 = self.forward(np.zeros(4))
        self.J0 = self.jacobian(np.zeros(4))

    # ------------------------------------------------------------------ 正解
    def joint_state(self, volts) -> np.ndarray:
        """虚拟关节量 q = [w, ∂w/∂x, ∂w/∂y]（根部挠度与斜率）。"""
        return self.G @ np.asarray(volts, dtype=float)

    def forward(self, volts) -> np.ndarray:
        """正运动学：四路电压 → 针尖绝对坐标 [m]。"""
        w, w_x, w_y = self.joint_state(volts)
        phi_x, phi_y = normal_angles(w_x, w_y)
        rot = rot_x(float(phi_x)) @ rot_y(float(phi_y))
        return self.base_ref + np.array([0.0, 0.0, w]) + rot @ self.c

    def forward_many(self, volts_t) -> np.ndarray:
        """批量正解，volts_t 形状 (T, 4)，返回 (T, 3)。"""
        q = np.asarray(volts_t, dtype=float) @ self.G.T
        phi_x, phi_y = normal_angles(q[:, 1], q[:, 2])
        c0, c1, c2 = self.c
        u0 = c0 * np.cos(phi_y) + c2 * np.sin(phi_y)
        u2 = -c0 * np.sin(phi_y) + c2 * np.cos(phi_y)
        tip = np.empty((q.shape[0], 3))
        tip[:, 0] = u0
        tip[:, 1] = c1 * np.cos(phi_x) - u2 * np.sin(phi_x)
        tip[:, 2] = c1 * np.sin(phi_x) + u2 * np.cos(phi_x) + q[:, 0]
        return tip + self.base_ref

    def transforms(self, volts) -> list[tuple[str, np.ndarray]]:
        """运动链中每一节的齐次变换矩阵（用于报告/核对）。"""
        w, w_x, w_y = self.joint_state(volts)
        phi_x, phi_y = normal_angles(w_x, w_y)
        p = self.params
        return [
            ("Trans(x_b, y_b, z_ref + w)", homogeneous(trans=self.base_ref + np.array([0.0, 0.0, w]))),
            ("Rot_x(phi_x)", homogeneous(rot_x(float(phi_x)))),
            ("Rot_y(phi_y)", homogeneous(rot_y(float(phi_y)))),
            ("Trans(0, 0, h)", homogeneous(trans=[0.0, 0.0, self.h])),
            ("Rot_z(beta)", homogeneous(rot_z(self.beta))),
            ("Rot_y(sigma*alpha)", homogeneous(rot_y(self.sigma * self.alpha))),
            ("Trans(0, 0, sigma*L)", homogeneous(trans=[0.0, 0.0, self.sigma * p.probe_length])),
        ]

    def tip_transform(self, volts) -> np.ndarray:
        out = np.eye(4)
        for _, t in self.transforms(volts):
            out = out @ t
        return out

    # ------------------------------------------------------------------ 雅可比
    def jacobian(self, volts) -> np.ndarray:
        """解析雅可比 J = ∂p_tip/∂V（3×4，单位 m/V）= (∂p/∂q)·G。"""
        w, w_x, w_y = self.joint_state(volts)
        s = math.sqrt(1.0 + w_y**2)
        denom = w_x**2 + s**2
        phi_x, phi_y = (float(a) for a in normal_angles(w_x, w_y))
        rx, ry = rot_x(phi_x), rot_y(phi_y)
        dtip_dphix = _d_rot_x(phi_x) @ ry @ self.c
        dtip_dphiy = rx @ _d_rot_y(phi_y) @ self.c
        dphix_dwy = 1.0 / (1.0 + w_y**2)
        dphiy_dwx = -s / denom
        dphiy_dwy = w_x * w_y / (s * denom)
        jq = np.column_stack([
            np.array([0.0, 0.0, 1.0]),
            dtip_dphiy * dphiy_dwx,
            dtip_dphix * dphix_dwy + dtip_dphiy * dphiy_dwy,
        ])
        return jq @ self.G

    def jacobian_numeric(self, volts, step: float = 0.1) -> np.ndarray:
        """中心差分雅可比（校验用）。针尖坐标 ~3e-2 m 而每伏位移 ~1e-7 m，
        步长太小会被舍入误差淹没；映射近似线性，0.1 V 步长的截断误差可忽略。"""
        volts = np.asarray(volts, dtype=float)
        jac = np.empty((3, 4))
        for k in range(4):
            dv = np.zeros(4)
            dv[k] = step
            jac[:, k] = (self.forward(volts + dv) - self.forward(volts - dv)) / (2 * step)
        return jac

    def null_vector(self, volts=None) -> np.ndarray:
        """雅可比零空间的单位向量（不移动针尖的电压组合）。"""
        jac = self.J0 if volts is None else self.jacobian(volts)
        return np.linalg.svd(jac)[2][-1]

    # ------------------------------------------------------------------ 逆解
    def inverse(self, target, v0=None, tol: float = 1e-13, max_iter: int = 30) -> IKResult:
        """逆运动学：针尖绝对坐标 → 四路电压。

        牛顿迭代，每步取最小范数解（伪逆）；若超出 ±v_max，
        沿零空间平移到范围内（取离原解最近的可行点，保证轨迹连续）。
        """
        target = np.asarray(target, dtype=float)
        volts = np.zeros(4) if v0 is None else np.asarray(v0, dtype=float).copy()
        iterations = 0
        for iterations in range(1, max_iter + 1):
            err = target - self.forward(volts)
            if np.linalg.norm(err) < tol:
                break
            volts = volts + np.linalg.pinv(self.jacobian(volts), rcond=1e-10) @ err
        vmax = self.params.v_max
        if np.max(np.abs(volts)) > vmax:
            volts = self._shift_into_limits(volts)
            for _ in range(5):
                err = target - self.forward(volts)
                if np.linalg.norm(err) < tol:
                    break
                volts = volts + np.linalg.pinv(self.jacobian(volts), rcond=1e-10) @ err
        residual = float(np.linalg.norm(target - self.forward(volts)))
        within = bool(np.max(np.abs(volts)) <= vmax * (1 + 1e-9))
        return IKResult(volts, within and residual < max(10 * tol, 1e-12), residual, iterations)

    def inverse_delta(self, delta, v0=None) -> IKResult:
        """以静止针尖为原点的位移目标 → 电压。"""
        return self.inverse(self.tip0 + np.asarray(delta, dtype=float), v0)

    def inverse_many(self, targets, tol: float = 1e-13, max_iter: int = 8):
        """批量逆解（扫描轨迹用）：固定用静止点雅可比 J0 的弦线迭代。

        映射近似线性（非线性只有 ~1e-3 量级），几次迭代即收敛到亚皮米。
        伪逆修正量与 J0 零空间正交，所以零空间平移（限幅）在迭代中保持不变。
        返回 (volts (T,4), reachable (T,), residual (T,))。
        """
        targets = np.atleast_2d(np.asarray(targets, dtype=float))
        if np.allclose(self.J0, 0.0):
            volts = np.zeros((targets.shape[0], 4))
            residual = np.linalg.norm(targets - self.tip0, axis=1)
            return volts, residual < 1e-12, residual
        pinv = np.linalg.pinv(self.J0, rcond=1e-10)
        volts = (targets - self.tip0) @ pinv.T

        def refine(v: np.ndarray) -> np.ndarray:
            for _ in range(max_iter):
                err = targets - self.forward_many(v)
                if np.max(np.linalg.norm(err, axis=1)) < tol:
                    break
                v = v + err @ pinv.T
            return v

        volts = refine(volts)
        vmax = self.params.v_max
        over = np.max(np.abs(volts), axis=1) > vmax
        feasible = np.ones(len(volts), dtype=bool)
        if over.any():
            nvec = self.null_vector()
            for i in np.flatnonzero(over):
                lo, hi, ok = -math.inf, math.inf, True
                for vi, ni in zip(volts[i], nvec):
                    if abs(ni) < 1e-12:
                        ok &= abs(vi) <= vmax
                        continue
                    a, b = (-vmax - vi) / ni, (vmax - vi) / ni
                    lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
                if ok and lo <= hi:
                    volts[i] = volts[i] + min(max(0.0, lo), hi) * nvec
                else:
                    feasible[i] = False
            volts = refine(volts)
        residual = np.linalg.norm(targets - self.forward_many(volts), axis=1)
        within = np.max(np.abs(volts), axis=1) <= vmax * (1 + 1e-9)
        return volts, feasible & within & (residual < max(10 * tol, 1e-12)), residual

    def _shift_into_limits(self, volts: np.ndarray) -> np.ndarray:
        vmax = self.params.v_max
        nvec = self.null_vector(volts)
        lo, hi, feasible = -math.inf, math.inf, True
        for vi, ni in zip(volts, nvec):
            if abs(ni) < 1e-12:
                feasible &= abs(vi) <= vmax
                continue
            a, b = (-vmax - vi) / ni, (vmax - vi) / ni
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        if feasible and lo <= hi:
            t = min(max(0.0, lo), hi)
        else:  # 不可达：取峰值电压最小的点（尽力而为）
            t = minimize_scalar(lambda s: np.max(np.abs(volts + s * nvec)),
                                bounds=(-10 * vmax, 10 * vmax), method="bounded").x
        return volts + t * nvec

    # ------------------------------------------------------------------ 指标
    def mode_sensitivity(self) -> dict[str, np.ndarray]:
        """各驱动模式每伏（模式幅值）引起的针尖位移 [m/V]。"""
        return {name: self.J0 @ vec for name, vec in MODES.items()}

    def bow(self, mode: str = "x", amplitude: float | None = None) -> np.ndarray:
        """满幅驱动时的非线性误差：实际位移 − 线性（雅可比）预测 [m]。"""
        amp = self.params.v_max if amplitude is None else amplitude
        volts = amp * MODES[mode]
        return self.forward(volts) - self.tip0 - self.J0 @ volts

    def workspace_vertices(self) -> np.ndarray:
        """四路电压取 ±v_max 的 16 个角点对应的针尖位移（工作空间凸包的候选顶点）。"""
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=4))) * self.params.v_max
        return self.forward_many(corners) - self.tip0

    def workspace_hull(self) -> ConvexHull | None:
        try:
            return ConvexHull(self.workspace_vertices())
        except QhullError:  # 探针在刚性区，工作空间退化
            return None

    def axis_range(self, axis: int) -> tuple[float, float]:
        """另外两个方向保持不动时，沿 axis（0/1/2 = x/y/z）可达的最小/最大位移（线性化）。"""
        others = [i for i in range(3) if i != axis]
        bounds = [(-self.params.v_max, self.params.v_max)] * 4
        out = []
        for sign in (1.0, -1.0):
            res = linprog(sign * self.J0[axis], A_eq=self.J0[others], b_eq=np.zeros(2), bounds=bounds, method="highs")
            out.append(float(self.J0[axis] @ res.x) if res.success else 0.0)
        return min(out), max(out)
