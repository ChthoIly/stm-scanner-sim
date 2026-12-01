"""文字摘要：参数、模型校验、灵敏度、行程、串扰、雅可比、电学量。"""
from __future__ import annotations

import unicodedata

import numpy as np

from .electrical import quadrant_capacitance
from .fem import natural_frequencies
from .kinematics import MODES, ScannerKinematics
from .laminate import implied_relative_permittivity
from .params import CHANNELS

DATASHEET_F_RES = (1500.0, 2000.0, 2500.0)       # Hz：min / typ / max
DATASHEET_V_RATING = 30.0                         # Vp-p（数据手册 operating voltage）


def _width(text: str) -> int:
    """终端显示宽度：中文等全角字符占 2 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _ljust(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _rjust(text: str, width: int) -> str:
    return " " * max(0, width - _width(text)) + text


def warnings_for(kin: ScannerKinematics) -> list[str]:
    p = kin.params
    out = []
    if kin.in_rigid_core:
        out.append("探针根部位于中心固定区内，针尖完全不动——探针装在哪一面都一样。"
                   "固定柱粘住的是这一点圆片的整个厚度（0.35 mm），陶瓷面和金属面在同一位置一起被固定；"
                   "压电力是圆片内部的力，单点支撑时圆片只能绕固定点弯曲，动的是外缘。"
                   "中心固定时探针要装到远离圆心的位置（用 --dx/--dy 调整）。")
    if 2 * p.v_max > DATASHEET_V_RATING:
        field = p.v_max / p.ceramic_thickness / 1e6
        out.append(f"±{p.v_max:g} V = {2 * p.v_max:g} Vp-p，超过数据手册额定 {DATASHEET_V_RATING:g} Vp-p；"
                   f"陶瓷中电场 {field:.2f} kV/mm，负半周与极化方向相反，有退极化风险，建议先拿一片做实测。")
    return out


def mount_label(p) -> str:
    if p.mount == "center":
        return f"中心固定（柱直径 {p.center_mount_diameter * 1e3:g} mm）"
    return "边缘夹持（夹死）" if p.edge_support == "clamped" else "边缘夹持（简支）"


def edge_bounds(kin: ScannerKinematics) -> dict[str, dict[str, float]]:
    """同一圆片、同一探针，边缘夹死（下界）与简支（上界）两种极限下的关键指标。"""
    out = {}
    for support in ("clamped", "simple"):
        p = kin.params.with_(mount="edge", edge_support=support)
        k = ScannerKinematics(p)
        s = k.mode_sensitivity()
        out[support] = {
            "z": s["z"][2], "x": s["x"][0], "y": s["y"][1],
            "x_range": k.axis_range(0)[1], "z_range": k.axis_range(2)[1],
            "f0": natural_frequencies(p, 0, 1)[0], "f1": natural_frequencies(p, 1, 1)[0],
        }
    return out


def summary_text(kin: ScannerKinematics, with_modal: bool = True) -> str:
    p = kin.params
    sec = kin.plate.section
    lines: list[str] = []
    add = lines.append
    mount = mount_label(p)
    add("=== 扫描头配置 ===")
    add(f"固定方式      {mount}")
    add(f"探针          L = {p.probe_length * 1e3:g} mm，粘在{'金属面（朝 −z）' if p.probe_side == 'metal' else '陶瓷面（朝 +z）'}，"
        f"安装偏移 ({p.probe_dx * 1e3:g}, {p.probe_dy * 1e3:g}) mm，"
        f"倾斜 {p.probe_tilt_deg:g}° 朝 {p.probe_tilt_dir_deg:g}°")
    add(f"驱动          每路 ±{p.v_max:g} V，通道顺序 {', '.join(CHANNELS)}")
    add(f"静止针尖坐标  ({kin.tip0[0] * 1e3:.4f}, {kin.tip0[1] * 1e3:.4f}, {kin.tip0[2] * 1e3:.4f}) mm")
    add("")
    add("=== 层合板截面 ===")
    add(f"中性面高度 z_n = {sec.z_n * 1e3:.4f} mm（从金属底面量起）")
    add(f"弯曲刚度 D：叠层区 {sec.D_lam:.4f} N·m，纯金属环 {sec.D_metal:.4f} N·m；叠层等效泊松比 {sec.nu_lam:.3f}")
    add(f"每伏感应弯矩 μ = {sec.moment_per_volt * 1e3:.4f} mN·m/m/V")
    add("")
    add("=== 模型校验（与数据手册对比）===")
    if with_modal:
        f0 = natural_frequencies(p, 0, 1)[0]
        f1 = natural_frequencies(p, 1, 1)[0]
        lo, typ, hi = DATASHEET_F_RES
        add(f"一阶固有频率（轴对称/活塞）{f0:7.0f} Hz   数据手册谐振 {typ:.0f} Hz（{lo:.0f}–{hi:.0f}）")
        add(f"一阶摇摆振型（XY 扫描）    {f1:7.0f} Hz   （裸圆片，未计探针质量）")
    add(f"由电容反推陶瓷 ε_r = {implied_relative_permittivity(p):.0f}（软 PZT 常见 1200–3400）")
    add("")
    add("=== 各驱动模式灵敏度（每伏模式幅值，静止点）===")
    add(_ljust("模式", 8) + _ljust("电压向量", 22) + _rjust("Δx nm/V", 11) + _rjust("Δy nm/V", 11)
        + _rjust("Δz nm/V", 11))
    for name, s in kin.mode_sensitivity().items():
        vec = "[" + ", ".join(f"{v:+.0f}" for v in MODES[name]) + "]"
        add(f"{name:<8}{vec:<22}{s[0] * 1e9:11.2f}{s[1] * 1e9:11.2f}{s[2] * 1e9:11.2f}")
    add("")
    add("=== 单轴行程（另外两轴保持不动）===")
    for i, axis in enumerate("xyz"):
        lo, hi = kin.axis_range(i)
        add(f"{axis}: {lo * 1e6:+.3f} … {hi * 1e6:+.3f} µm")
    bow = kin.bow("x")
    add(f"X 满幅时的非线性（弓形）误差：Δz = {bow[2] * 1e9:+.2f} nm，Δx = {bow[0] * 1e9:+.3f} nm")
    add("")
    if p.mount == "edge" and with_modal:
        b = edge_bounds(kin)
        c, s = b["clamped"], b["simple"]
        add("=== 边缘支撑上下界（实际胶粘/夹持环介于两者之间）===")
        add(_ljust("", 16) + _rjust("夹死（下界）", 14) + _rjust("简支（上界）", 14) + _rjust("上界/下界", 11))
        rows = [
            ("Z 灵敏度 nm/V", c["z"] * 1e9, s["z"] * 1e9, "{:.1f}"),
            ("X 灵敏度 nm/V", c["x"] * 1e9, s["x"] * 1e9, "{:.1f}"),
            ("X 行程 ±µm", c["x_range"] * 1e6, s["x_range"] * 1e6, "{:.1f}"),
            ("Z 行程 ±µm", c["z_range"] * 1e6, s["z_range"] * 1e6, "{:.2f}"),
            ("活塞振型 Hz", c["f0"], s["f0"], "{:.0f}"),
            ("摇摆振型 Hz", c["f1"], s["f1"], "{:.0f}"),
        ]
        for name, lo, hi, fmt in rows:
            add(_ljust(name, 16) + _rjust(fmt.format(lo), 14) + _rjust(fmt.format(hi), 14)
                + _rjust(f"{hi / lo:.2f}", 11))
        add("装好后实测活塞振型频率，看它落在两个极限之间的哪里，就知道实际夹持更接近哪一种。")
        add("")
    add("=== 雅可比 J0 = ∂p_tip/∂V（nm/V，列为 X+, X−, Y+, Y−）===")
    for axis, row in zip("xyz", kin.J0 * 1e9):
        add(f"  {axis}: " + "  ".join(f"{v:10.3f}" for v in row))
    if np.linalg.matrix_rank(kin.J0, tol=1e-15) == 3:
        nvec = kin.null_vector()
        nvec = nvec / nvec[np.argmax(np.abs(nvec))]
        add("零空间（不移动针尖的电压组合）：[" + ", ".join(f"{v:+.3f}" for v in nvec) + "]")
    add("")
    add("=== 电学 ===")
    c_q = quadrant_capacitance(p)
    sx = np.linalg.norm(kin.mode_sensitivity()["x"])
    add(f"每象限电容 C_q = {c_q * 1e9:.2f} nF；电流 i = C_q·dV/dt")
    add(f"X 推挽时每 1 µA 驱动电流对应针尖速度 {sx / c_q * 1e-6 * 1e6:.1f} µm/s")
    warns = warnings_for(kin)
    if warns:
        add("")
        add("=== 注意 ===")
        lines.extend(f"- {w}" for w in warns)
    return "\n".join(lines)
