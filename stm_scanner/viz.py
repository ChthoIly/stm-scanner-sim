"""绘图：圆片挠度图、三维扫描头、串扰曲线、扫描畸变、驱动信号、工作空间。

配色遵循 dataviz 规范：
- 挠度等有正负的量用发散色图（蓝 ↔ 红，中点中性灰），红色一侧按蓝色阶梯的
  OKLCH 明度/彩度匹配计算，保证两侧等距
- 四路通道 X+、X−、Y+、Y− 固定使用分类色前四个槽位（已用校验脚本验证）；
  青、黄两色对浅色背景对比度不足 3:1，所以曲线都带图例 + 端点直接标注
- 网格线、坐标轴用细实线、低调灰色；图中文字一律用中性墨色
图中文字用英文（课程报告/演示为英文，也避免中文字体缺字）。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .kinematics import MODES, ScannerKinematics, normal_angles, rot_x, rot_y
from .params import CHANNELS, ScannerParams
from .plate import PlateModel
from .trajectory import RasterScan, run_scan

# ---- 调色板（dataviz 参考调色板，浅色模式）----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # 槽位 1–4：X+、X−、Y+、Y−
CHANNEL_COLOR = dict(zip(CHANNELS, SERIES))
BLUE_FILL = "#b7d3f6"
BLUE_EDGE = "#256abf"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red",
    ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb", "#f0efec",
     "#fad6d2", "#ea9a93", "#d75853", "#9e3432", "#621b1a"],
)

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 8,
}


# --------------------------------------------------------------------------- 工具
class DiscGrid:
    """极坐标网格上的挠度场，径向解只算一次，改电压时只做一次矩阵乘法。"""

    def __init__(self, plate: PlateModel, nr: int = 90, nt: int = 181):
        self.plate = plate
        self.rho = np.linspace(0.0, 1.0, nr)
        self.theta = np.linspace(0.0, 2 * np.pi, nt)
        self.f, _ = plate.radial(self.rho)
        n = plate.harmonics[:, None]
        self.cos = np.cos(n * self.theta[None, :])
        self.sin = np.sin(n * self.theta[None, :])
        r, t = np.meshgrid(self.rho * plate.b, self.theta, indexing="ij")
        self.x, self.y = r * np.cos(t), r * np.sin(t)

    def w(self, volts) -> np.ndarray:
        a, b = self.plate.angular_coefficients(volts)
        return self.plate.scale_w * (self.f.T @ (a[:, None] * self.cos + b[:, None] * self.sin))


def _disc_outline(ax, p: ScannerParams, kin: ScannerKinematics | None = None) -> None:
    """叠加：象限切割线、电极/陶瓷/金属片外圆、中心固定柱、探针根部。"""
    t = np.linspace(0, 2 * np.pi, 361)
    for radius in (p.electrode_radius, p.ceramic_radius, p.plate_radius):
        ax.plot(radius * 1e3 * np.cos(t), radius * 1e3 * np.sin(t), color=MUTED, lw=0.6)
    for ang in (np.pi / 4, 3 * np.pi / 4):
        r = p.electrode_radius * 1e3
        ax.plot([-r * np.cos(ang), r * np.cos(ang)], [-r * np.sin(ang), r * np.sin(ang)], color=MUTED, lw=0.6)
    if p.mount == "center":
        r = p.center_mount_radius * 1e3
        ax.fill(r * np.cos(t), r * np.sin(t), color=AXIS, lw=0)
    lab = 0.62 * p.electrode_radius * 1e3
    for name, ang in zip(CHANNELS, (0.0, np.pi, np.pi / 2, 1.5 * np.pi)):
        ax.text(lab * np.cos(ang), lab * np.sin(ang), name, ha="center", va="center", color=INK2, fontsize=8)
    if kin is not None:
        ax.plot(p.probe_dx * 1e3, p.probe_dy * 1e3, "o", ms=6, mfc=INK, mec=SURFACE, mew=1.5)


def _map_axes(ax, p: ScannerParams, ylabel: bool = True) -> None:
    lim = p.plate_radius * 1e3 * 1.04
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([-15, 0, 15])
    ax.set_yticks([-15, 0, 15])
    ax.set_xlabel("x (mm)")
    if ylabel:
        ax.set_ylabel("y (mm)")


def _vec_label(vec) -> str:
    return "[" + ", ".join(f"{v:+.0f}" for v in vec) + "]"


def _label_ends(ax, x_end: float, ys, labels, min_gap_frac: float = 0.07) -> None:
    """曲线末端直接标注；标签过近时拉开并用细引线连回曲线端点。"""
    ys = np.asarray(ys, dtype=float)
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    order = np.argsort(ys)
    placed = ys[order].copy()
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    shift = max(0.0, placed[-1] - (hi - gap / 2))
    placed -= shift
    for i in range(len(placed) - 2, -1, -1):
        placed[i] = min(placed[i], placed[i + 1] - gap)
    x0, x1 = ax.get_xlim()
    x_text = x_end + (x1 - x0) * 0.035
    for idx, y_lab in zip(order, placed):
        if abs(y_lab - ys[idx]) > gap * 0.15:
            ax.plot([x_end, x_text - (x1 - x0) * 0.008], [ys[idx], y_lab], color=MUTED, lw=0.6, clip_on=False)
        ax.text(x_text, y_lab, labels[idx], va="center", ha="left", color=INK2, fontsize=8, clip_on=False)


# --------------------------------------------------------------------------- 图 1
def plot_deflection_modes(kin: ScannerKinematics, path: Path) -> Path:
    p = kin.params
    grid = DiscGrid(kin.plate)
    titles = {"z": "Common mode (Z)", "x": "X push-pull", "y": "Y push-pull", "saddle": "Saddle (null space)"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.7), constrained_layout=True)
        for i, (ax, (mode, vec)) in enumerate(zip(axes, MODES.items())):
            w = grid.w(vec) * 1e9  # nm/V
            lim = max(np.nanmax(np.abs(w)), 1e-12)
            mesh = ax.pcolormesh(grid.x * 1e3, grid.y * 1e3, w, shading="gouraud", cmap=DIVERGING,
                                 norm=TwoSlopeNorm(0.0, -lim, lim))
            _disc_outline(ax, p, kin)
            _map_axes(ax, p, ylabel=(i == 0))
            ax.set_title(f"{titles[mode]}\nV(X+, X−, Y+, Y−) = {_vec_label(vec)}", fontsize=9)
            cb = fig.colorbar(mesh, ax=ax, shrink=0.78, pad=0.02)
            cb.set_label("w per volt (nm/V)", color=INK2)
            cb.outline.set_visible(False)
            cb.ax.tick_params(color=AXIS, labelcolor=INK2)
        fig.suptitle(f"Disc deflection for each drive mode ({'edge-clamped' if p.mount == 'edge' else 'center-mounted'}; "
                     f"dot = probe base)", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 图 2
def plot_scanner_3d(kin: ScannerKinematics, volts, path: Path, exaggeration: float = 300.0) -> Path:
    """三维示意：变形后的圆片（挠度放大）+ 探针。探针姿态按放大后的斜率画出。"""
    p = kin.params
    grid = DiscGrid(kin.plate, nr=40, nt=121)
    w = grid.w(volts)
    lim = max(np.nanmax(np.abs(w)), 1e-15)
    colors = DIVERGING(TwoSlopeNorm(0.0, -lim, lim)(w))
    w_b, wx_b, wy_b = kin.joint_state(volts)

    def probe_line(scale: float):
        phi_x, phi_y = normal_angles(scale * wx_b, scale * wy_b)
        rot = rot_x(float(phi_x)) @ rot_y(float(phi_y))
        base = kin.base_ref + np.array([0.0, 0.0, scale * w_b]) + rot @ np.array([0.0, 0.0, kin.h])
        tip = base + rot @ kin.probe_vec
        return np.vstack([base, tip]) * 1e3

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.4, 6.0))
        ax = fig.add_subplot(projection="3d")
        ax.plot_surface(grid.x * 1e3, grid.y * 1e3, exaggeration * w * 1e3, facecolors=colors,
                        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        rest = probe_line(0.0)
        ax.plot(*rest.T, color=AXIS, lw=2.0)
        moved = probe_line(exaggeration)
        ax.plot(*moved.T, color=INK, lw=2.0)
        ax.scatter(*moved[1], s=30, color=INK, depthshade=False)
        ax.text(*rest[1], "  rest", color=MUTED, fontsize=8)
        ax.text(*moved[1], "  tip", color=INK, fontsize=8)
        span = p.plate_radius * 1e3
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        z_lo = min(rest[:, 2].min(), moved[:, 2].min(), -2.0)
        z_hi = max(rest[:, 2].max(), moved[:, 2].max(), 2.0)
        ax.set_zlim(z_lo, z_hi)
        ax.set_box_aspect((2 * span, 2 * span, z_hi - z_lo))
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.view_init(elev=18, azim=-62)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor(SURFACE)
            axis.pane.set_edgecolor(GRID)
            axis._axinfo["grid"]["color"] = GRID
        disp = (kin.forward(volts) - kin.tip0) * 1e6
        v_txt = ", ".join(f"{c} {v:+.0f} V" for c, v in zip(CHANNELS, volts))
        ax.set_title(f"Scanner at {v_txt}\nDisc deflection and probe tilt exaggerated ×{exaggeration:g}\n"
                     f"True tip displacement: Δx = {disp[0]:+.2f} µm, Δy = {disp[1]:+.2f} µm, Δz = {disp[2]:+.3f} µm",
                     fontsize=9, loc="left")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 图 3
def crosstalk_sweeps(p: ScannerParams, plate: PlateModel | None = None) -> dict:
    """倾斜角与安装偏移扫描：返回各项串扰（%）。"""
    plate = plate if plate is not None else PlateModel(p)
    tilts = np.linspace(0.0, 20.0, 41)
    tilt_curves = {}
    for beta in (0.0, 45.0, 90.0):
        vals = []
        for a in tilts:
            k = ScannerKinematics(p.with_(probe_tilt_deg=a, probe_tilt_dir_deg=beta, probe_dx=0.0, probe_dy=0.0), plate)
            s = k.mode_sensitivity()["x"]
            vals.append(100 * abs(s[2]) / np.hypot(s[0], s[1]))
        tilt_curves[beta] = np.array(vals)
    offsets = np.linspace(0.0, 3.0e-3, 31)
    z_to_lat, x_to_z, saddle = [], [], []
    for d in offsets:
        k = ScannerKinematics(p.with_(probe_dx=d, probe_dy=0.0, probe_tilt_deg=0.0), plate)
        s = k.mode_sensitivity()
        z_to_lat.append(100 * np.hypot(s["z"][0], s["z"][1]) / max(abs(s["z"][2]), 1e-30))
        x_to_z.append(100 * abs(s["x"][2]) / max(np.hypot(s["x"][0], s["x"][1]), 1e-30))
        saddle.append(100 * np.linalg.norm(s["saddle"]) / max(np.linalg.norm(s["x"]), 1e-30))
    return {"tilts": tilts, "tilt_curves": tilt_curves, "offsets": offsets,
            "z_to_lat": np.array(z_to_lat), "x_to_z": np.array(x_to_z), "saddle": np.array(saddle)}


def plot_crosstalk(p: ScannerParams, path: Path, plate: PlateModel | None = None) -> Path:
    data = crosstalk_sweeps(p, plate)
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
        t = data["tilts"]
        a1.plot(t, 100 * np.tan(np.radians(t)), color=AXIS, lw=1.2)
        for (beta, vals), color in zip(data["tilt_curves"].items(), SERIES):
            a1.plot(t, vals, color=color, label=f"tilt direction β = {beta:.0f}°")
        a1.set_xlim(0, 22.5)
        a1.set_ylim(0, None)
        a1.text(20.3, 100 * np.tan(np.radians(20)), "tan α", color=MUTED, va="center", fontsize=8)
        a1.set_xlabel("probe tilt α (deg)")
        a1.set_ylabel("X→Z crosstalk |Δz| / |Δxy| (%)")
        a1.set_title("X scan leaks into Z when the probe is tilted")
        a1.legend(loc="upper left")
        off = data["offsets"] * 1e3
        a2.plot(off, data["z_to_lat"], color=SERIES[0], label="Z drive → lateral motion")
        a2.plot(off, data["x_to_z"], color=SERIES[1], label="X drive → Z motion")
        a2.plot(off, data["saddle"], color=SERIES[2], label="saddle drive → tip motion (vs X)")
        a2.set_xlim(0, 3)
        a2.set_ylim(0, None)
        a2.set_xlabel("probe mounting offset from disc center (mm)")
        a2.set_ylabel("crosstalk (%)")
        a2.set_title("Off-center mounting couples Z and XY")
        a2.legend(loc="upper left")
        fig.suptitle("Crosstalk caused by probe tilt and mounting offset (per-volt sensitivities at rest)",
                     x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 图 4/5
def plot_scan_distortion(kin: ScannerKinematics, scan: RasterScan, path: Path) -> Path:
    ik = run_scan(kin, scan, "ik")
    naive = run_scan(kin, scan, "naive")
    p = kin.params
    pts = scan.points_per_line
    fwd = np.concatenate([np.arange(i * 2 * pts, i * 2 * pts + pts) for i in range(scan.lines)])
    tx = naive.target[fwd, 0].reshape(scan.lines, pts) * 1e6
    ty = naive.target[fwd, 1].reshape(scan.lines, pts) * 1e6
    ez = naive.error[fwd, 2].reshape(scan.lines, pts) * 1e9
    ik_err = np.max(np.linalg.norm(ik.error, axis=1))
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.9), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.0, 1.18]})
        a1.plot(naive.target[:, 0] * 1e6, naive.target[:, 1] * 1e6, color=AXIS, lw=0.9, label="target raster")
        a1.plot(naive.tip[:, 0] * 1e6, naive.tip[:, 1] * 1e6, color=SERIES[0], lw=0.9,
                label="tip path, decoupled drive")
        a1.set_aspect("equal")
        a1.set_xlabel("Δx (µm)")
        a1.set_ylabel("Δy (µm)")
        a1.set_title("XY path: decoupled drive vs target")
        a1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2)
        lim = max(np.max(np.abs(ez)), 1e-9)
        mesh = a2.pcolormesh(tx, ty, ez, shading="gouraud", cmap=DIVERGING, norm=TwoSlopeNorm(0.0, -lim, lim))
        a2.set_aspect("equal")
        a2.grid(False)
        a2.set_xlabel("target Δx (µm)")
        a2.set_ylabel("target Δy (µm)")
        a2.set_title("Z error of decoupled drive (forward traces)")
        cb = fig.colorbar(mesh, ax=a2, shrink=0.85)
        cb.set_label("tip z error (nm)", color=INK2)
        cb.outline.set_visible(False)
        cb.ax.tick_params(color=AXIS, labelcolor=INK2)
        fig.suptitle(
            f"{scan.x_span * 1e6:g} × {scan.y_span * 1e6:g} µm raster, probe tilt {p.probe_tilt_deg:g}° toward "
            f"{p.probe_tilt_dir_deg:g}°, offset ({p.probe_dx * 1e3:g}, {p.probe_dy * 1e3:g}) mm\n"
            f"Decoupled drive (ideal-scanner gains) vs model-based IK drive (max error {ik_err * 1e12:.2g} pm)",
            x=0.01, ha="left", fontsize=10, fontweight="bold")
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_drive_signals(kin: ScannerKinematics, scan: RasterScan, path: Path, lines_shown: int = 3) -> Path:
    res = run_scan(kin, scan, "ik")
    n = min(len(res.t), lines_shown * 2 * scan.points_per_line)
    t = res.t[:n] * 1e3
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, constrained_layout=True)
        for k, name in enumerate(CHANNELS):
            a1.plot(t, res.volts[:n, k], color=SERIES[k], label=name)
            a2.plot(t, res.currents[:n, k] * 1e9, color=SERIES[k], label=name)
        x_end = t[-1]
        a1.set_xlim(0, x_end * 1.1)
        a1.set_ylabel("electrode voltage (V)")
        a1.set_title("Quadrant voltages from inverse kinematics")
        a1.legend(loc="upper left", ncol=4)
        a2.set_ylabel("drive current (nA)")
        a2.set_xlabel("time (ms)")
        a2.set_title(f"Drive currents i = C_q·dV/dt  (C_q = {kin.params.capacitance_total / 4 * 1e9:.2f} nF per quadrant)")
        for ax, data in ((a1, res.volts[:n]), (a2, res.currents[:n] * 1e9)):
            pad = 0.12 * (np.max(data) - np.min(data) + 1e-12)
            ax.set_ylim(np.min(data) - pad, np.max(data) + pad)
            _label_ends(ax, x_end, data[-1], list(CHANNELS))
        fig.suptitle(f"Drive signals for the first {lines_shown} raster lines "
                     f"({scan.line_rate:g} Hz line rate, {scan.x_span * 1e6:g} µm fast axis)",
                     x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 图 6
def plot_workspace(kin: ScannerKinematics, path: Path) -> Path:
    hull = kin.workspace_hull()
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.4, 5.8))
        ax = fig.add_subplot(projection="3d")
        if hull is not None:
            pts = hull.points * 1e6
            faces = [pts[s] for s in hull.simplices]
            ax.add_collection3d(Poly3DCollection(faces, facecolor=BLUE_FILL, edgecolor=BLUE_EDGE,
                                                 linewidths=0.3, alpha=0.45))
            for i, lbl in enumerate("xyz"):
                lo, hi = pts[:, i].min(), pts[:, i].max()
                getattr(ax, f"set_{lbl}lim")(lo * 1.1, hi * 1.1)
            spans = np.ptp(pts, axis=0)
            ax.set_box_aspect(spans / spans.max())
        ranges = [kin.axis_range(i) for i in range(3)]
        ax.set_xlabel("Δx (µm)")
        ax.set_ylabel("Δy (µm)")
        ax.set_zlabel("Δz (µm)")
        ax.view_init(elev=22, azim=-55)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor(SURFACE)
            axis.pane.set_edgecolor(GRID)
            axis._axinfo["grid"]["color"] = GRID
        ax.set_title(
            f"Reachable tip workspace at ±{kin.params.v_max:g} V per quadrant\n"
            f"single-axis ranges: x ±{ranges[0][1] * 1e6:.1f} µm, y ±{ranges[1][1] * 1e6:.1f} µm, "
            f"z ±{ranges[2][1] * 1e6:.2f} µm", fontsize=9, loc="left")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 图 7
def edge_bound_sweep(p: ScannerParams, diameters_mm=None) -> dict:
    """有效夹持直径扫描：夹死与简支两种极限下的 Z、X 灵敏度（nm/V，取绝对值）。"""
    diameters = np.linspace(31.0, 35.0, 9) if diameters_mm is None else np.asarray(diameters_mm, dtype=float)
    out = {"diameters": diameters}
    for support in ("clamped", "simple"):
        z, x = [], []
        for d in diameters:
            k = ScannerKinematics(p.with_(mount="edge", edge_support=support, plate_diameter=d * 1e-3))
            s = k.mode_sensitivity()
            z.append(abs(s["z"][2]) * 1e9)
            x.append(abs(s["x"][0]) * 1e9)
        out[support] = {"z": np.array(z), "x": np.array(x)}
    return out


def plot_edge_bounds(p: ScannerParams, path: Path) -> Path:
    labels = {"clamped": "clamped edge (lower bound)", "simple": "simply supported edge (upper bound)"}
    colors = {"clamped": SERIES[0], "simple": SERIES[1]}
    sweep = edge_bound_sweep(p)
    xs = np.linspace(-p.plate_radius, p.plate_radius, 401)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
        ax = axes[0]
        for support in ("clamped", "simple"):
            plate = PlateModel(p.with_(mount="edge", edge_support=support))
            w, _, _ = plate.field(xs, 0.0, MODES["z"])
            ax.plot(xs * 1e3, w * 1e9, color=colors[support], label=labels[support])
        for r in (-p.ceramic_radius, p.ceramic_radius):
            ax.axvline(r * 1e3, color=AXIS, lw=0.8)
        y_lo = ax.get_ylim()[0]
        ax.text(p.ceramic_radius * 1e3 + 0.5, y_lo * 0.97, "ceramic\nedge", color=MUTED, fontsize=8, va="bottom")
        ax.set_xlim(-p.plate_radius * 1e3, p.plate_radius * 1e3)
        ax.set_xlabel("position along x (mm)")
        ax.set_ylabel("deflection w per volt (nm/V)")
        ax.set_title("Disc profile, common-mode (Z) drive")
        d = sweep["diameters"]
        for ax, key, title in ((axes[1], "z", "Z sensitivity at the tip"), (axes[2], "x", "X sensitivity at the tip")):
            lo, hi = sweep["clamped"][key], sweep["simple"][key]
            ax.fill_between(d, lo, hi, color=AXIS, alpha=0.25, lw=0)
            ax.plot(d, lo, color=colors["clamped"], label=labels["clamped"])
            ax.plot(d, hi, color=colors["simple"], label=labels["simple"])
            ax.text(d[len(d) // 2], 0.5 * (lo[len(d) // 2] + hi[len(d) // 2]), "real glued rim\nlies in between",
                    ha="center", va="center", color=INK2, fontsize=8)
            ax.set_ylim(0, hi.max() * 1.12)
            ax.set_xlim(d.min(), d.max())
            ax.set_xlabel("effective clamp diameter (mm)")
            ax.set_ylabel(f"|Δ{key}| per volt of {key.upper()}-mode drive (nm/V)")
            ax.set_title(title)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper right", ncol=2)
        fig.suptitle("Edge support bounds: fully clamped vs simply supported rim (35 mm disc, ceramic Ø25 mm)",
                     x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.savefig(path)
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- 汇总
def make_all(kin: ScannerKinematics, outdir: Path, scan_kin: ScannerKinematics, scan: RasterScan) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    vmax = kin.params.v_max
    return [
        plot_deflection_modes(kin, outdir / "fig1_deflection_modes.png"),
        plot_scanner_3d(kin, vmax * MODES["x"], outdir / "fig2_scanner_3d.png"),
        plot_crosstalk(kin.params, outdir / "fig3_crosstalk.png", kin.plate),
        plot_scan_distortion(scan_kin, scan, outdir / "fig4_scan_distortion.png"),
        plot_drive_signals(scan_kin, scan, outdir / "fig5_drive_signals.png"),
        plot_workspace(kin, outdir / "fig6_workspace.png"),
        plot_edge_bounds(kin.params, outdir / "fig7_edge_bounds.png"),
    ]
