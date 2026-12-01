"""交互界面：滑块调四路电压与探针参数，实时显示圆片挠度和针尖位移。

运行：python -m stm_scanner app（可加 --mount center --length 40 等初始参数）
左图：圆片挠度场（nm，蓝 = 朝金属面，红 = 朝陶瓷面），黑点为探针根部
右图：针尖 XY 位移（µm）与工作空间投影；右侧竖条：针尖 Z 位移
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.widgets import Button, RadioButtons, Slider
from scipy.spatial import ConvexHull, QhullError

from .kinematics import ScannerKinematics
from .params import CHANNELS, MAX_TILT_DEG, ScannerParams
from .plate import PlateModel
from .viz import (AXIS, BLUE_EDGE, BLUE_FILL, DIVERGING, INK, INK2, MUTED, SERIES, STYLE, DiscGrid,
                  _disc_outline, _map_axes)

# 单选框标签 → (mount, edge_support)
MOUNT_OPTIONS = {
    "edge, clamped": ("edge", "clamped"),
    "edge, simple": ("edge", "simple"),
    "center": ("center", "clamped"),
}


class ScannerApp:
    def __init__(self, params: ScannerParams):
        self.params = params
        self.volts = np.zeros(4)
        self._rebuild_plate()
        self.kin = ScannerKinematics(params, self.plate)
        # 界面是独立进程，重绘发生在回调里，所以样式要全局生效
        plt.rcParams.update(STYLE)
        self._build_figure()
        self._redraw_map_static()
        self._refresh_geometry()

    # ------------------------------------------------------------------ 构建
    def _rebuild_plate(self) -> None:
        self.plate = PlateModel(self.params)
        self.grid = DiscGrid(self.plate, nr=70, nt=145)

    def _build_figure(self) -> None:
        p = self.params
        fig = self.fig = plt.figure(figsize=(12.5, 8.0))
        self.ax_map = fig.add_axes([0.05, 0.42, 0.38, 0.53])
        self.ax_cb = fig.add_axes([0.445, 0.46, 0.010, 0.44])
        self.ax_xy = fig.add_axes([0.58, 0.47, 0.28, 0.46])
        self.ax_z = fig.add_axes([0.92, 0.47, 0.025, 0.46])
        self.info = fig.text(0.58, 0.385, "", fontsize=9, color=INK, va="top")

        def slider(rect, label, lo, hi, init, color):
            ax = fig.add_axes(rect)
            s = Slider(ax, label, lo, hi, valinit=init, color=color, track_color="#e1e0d9")
            s.label.set_color(INK2)
            s.valtext.set_color(INK2)
            return s

        self.v_sliders = []
        for k, name in enumerate(CHANNELS):
            s = slider([0.09, 0.27 - 0.045 * k, 0.30, 0.028], f"{name} (V)", -p.v_max, p.v_max, 0.0, SERIES[k])
            s.on_changed(lambda val, k=k: self._on_volt(k, val))
            self.v_sliders.append(s)
        geo = [
            ("probe_tilt_deg", "tilt α (°)", 0.0, MAX_TILT_DEG, p.probe_tilt_deg, 1.0),
            ("probe_tilt_dir_deg", "tilt dir β (°)", 0.0, 360.0, p.probe_tilt_dir_deg, 1.0),
            ("probe_dx", "offset dx (mm)", -6.0, 6.0, p.probe_dx * 1e3, 1e-3),
            ("probe_dy", "offset dy (mm)", -6.0, 6.0, p.probe_dy * 1e3, 1e-3),
            ("probe_length", "length L (mm)", 5.0, 60.0, p.probe_length * 1e3, 1e-3),
        ]
        self.g_sliders = {}
        for i, (field, label, lo, hi, init, scale) in enumerate(geo):
            s = slider([0.68, 0.27 - 0.045 * i, 0.23, 0.028], label, lo, hi, init, BLUE_EDGE)
            s.on_changed(lambda val, field=field, scale=scale: self._on_geometry(field, val * scale))
            self.g_sliders[field] = s
        ax_mount = fig.add_axes([0.45, 0.155, 0.13, 0.13])
        ax_mount.set_title("mount", fontsize=8, color=INK2, loc="left")
        labels = list(MOUNT_OPTIONS)
        current = next(k for k, v in MOUNT_OPTIONS.items()
                       if v[0] == p.mount and (p.mount == "center" or v[1] == p.edge_support))
        self.r_mount = RadioButtons(ax_mount, labels, active=labels.index(current))
        self.r_mount.on_clicked(self._on_mount)
        ax_side = fig.add_axes([0.45, 0.03, 0.13, 0.09])
        ax_side.set_title("probe side", fontsize=8, color=INK2, loc="left")
        self.r_side = RadioButtons(ax_side, ["metal", "ceramic"], active=0 if p.probe_side == "metal" else 1)
        self.r_side.on_clicked(lambda label: self._on_geometry("probe_side", label))
        self.b_zero = Button(fig.add_axes([0.09, 0.05, 0.12, 0.045]), "zero voltages", color="#f0efec", hovercolor="#e1e0d9")
        self.b_zero.on_clicked(lambda _: self._zero_volts())
        self.status = fig.text(0.05, 0.965, "", fontsize=9, color=MUTED)

    def _redraw_map_static(self) -> None:
        ax = self.ax_map
        ax.clear()
        self.mesh = ax.pcolormesh(self.grid.x * 1e3, self.grid.y * 1e3, np.zeros_like(self.grid.x),
                                  shading="gouraud", cmap=DIVERGING, norm=Normalize(-1.0, 1.0))
        _disc_outline(ax, self.params)
        _map_axes(ax, self.params)
        (self.base_marker,) = ax.plot([], [], "o", ms=7, mfc=INK, mec="#fcfcfb", mew=1.5)
        ax.set_title("Disc deflection w (nm)")
        self.ax_cb.clear()
        self.cbar = self.fig.colorbar(self.mesh, cax=self.ax_cb)
        self.cbar.outline.set_visible(False)
        self.cbar.ax.tick_params(color=AXIS, labelcolor=INK2, labelsize=8)

    # ------------------------------------------------------------------ 回调
    def _on_volt(self, k: int, val: float) -> None:
        self.volts[k] = val
        self._refresh_volts()

    def _zero_volts(self) -> None:
        for s in self.v_sliders:
            s.set_val(0.0)

    def _on_geometry(self, field: str, value) -> None:
        try:
            self.params = self.params.with_(**{field: value})
        except ValueError as exc:
            self.status.set_text(f"invalid: {exc}")
            self.fig.canvas.draw_idle()
            return
        self.status.set_text("")
        self.kin = ScannerKinematics(self.params, self.plate)
        self._refresh_geometry()

    def _on_mount(self, label: str) -> None:
        mount, support = MOUNT_OPTIONS[label]
        try:
            self.params = self.params.with_(mount=mount, edge_support=support)
        except ValueError as exc:
            self.status.set_text(f"invalid: {exc}")
            self.fig.canvas.draw_idle()
            return
        self._rebuild_plate()
        self.kin = ScannerKinematics(self.params, self.plate)
        self._redraw_map_static()
        self._refresh_geometry()

    # ------------------------------------------------------------------ 刷新
    def _refresh_geometry(self) -> None:
        """探针参数或固定方式变化：更新根部位置、工作空间投影与 Z 范围。"""
        kin = self.kin
        self.base_marker.set_data([self.params.probe_dx * 1e3], [self.params.probe_dy * 1e3])
        ax = self.ax_xy
        ax.clear()
        verts = kin.workspace_vertices() * 1e6
        try:
            hull2d = ConvexHull(verts[:, :2])
            poly = verts[hull2d.vertices, :2]
            ax.fill(poly[:, 0], poly[:, 1], color=BLUE_FILL, alpha=0.6, lw=0)
            ax.plot(np.r_[poly[:, 0], poly[:1, 0]], np.r_[poly[:, 1], poly[:1, 1]], color=BLUE_EDGE, lw=0.8)
            span = np.max(np.abs(poly)) * 1.12
        except QhullError:
            span = 1.0
            ax.text(0, 0, "probe base inside the fixed center region:\nthe tip cannot move (on either face)",
                    ha="center", va="center", color=INK2)
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        ax.set_aspect("equal")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("tip Δx (µm)")
        ax.set_ylabel("tip Δy (µm)")
        ax.set_title("Tip XY displacement and reachable range (projection)")
        (self.tip_dot,) = ax.plot([0], [0], "o", ms=9, mfc=INK, mec="#fcfcfb", mew=2)
        z_lo, z_hi = verts[:, 2].min(), verts[:, 2].max()
        zspan = max(abs(z_lo), abs(z_hi), 1e-3) * 1.1
        az = self.ax_z
        az.clear()
        az.set_ylim(-zspan, zspan)
        az.set_xlim(0, 1)
        az.set_xticks([])
        az.axhline(0, color=AXIS, lw=0.8)
        az.set_title("Δz (µm)", fontsize=8)
        az.grid(False)
        self.z_bar = az.bar([0.5], [0.0], width=0.8, color=BLUE_FILL, edgecolor=BLUE_EDGE, linewidth=0.8)[0]
        self._refresh_volts()

    def _refresh_volts(self) -> None:
        kin = self.kin
        w = self.grid.w(self.volts) * 1e9
        lim = max(float(np.nanmax(np.abs(w))), 1e-3)
        self.mesh.set_array(w)
        self.mesh.set_norm(Normalize(-lim, lim))
        self.cbar.update_normal(self.mesh)
        tip = kin.forward(self.volts)
        d = (tip - kin.tip0) * 1e6
        q = kin.joint_state(self.volts)
        self.tip_dot.set_data([d[0]], [d[1]])
        self.z_bar.set_height(d[2])
        self.info.set_text(
            f"tip Δ = ({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.4f}) µm\n"
            f"tip = ({tip[0] * 1e3:+.4f}, {tip[1] * 1e3:+.4f}, {tip[2] * 1e3:+.4f}) mm\n"
            f"probe base: w = {q[0] * 1e9:+.1f} nm, slope ({q[1] * 1e6:+.2f}, {q[2] * 1e6:+.2f}) µrad"
        )
        self.fig.canvas.draw_idle()


def run_app(params: ScannerParams) -> None:
    app = ScannerApp(params)
    app.fig.canvas.manager.set_window_title("STM quadrant-buzzer scanner")
    plt.show()
