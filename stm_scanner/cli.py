"""命令行入口：python -m stm_scanner <命令> [选项]

命令
  summary              打印配置、模型校验、灵敏度、行程、串扰、雅可比
  fk V1 V2 V3 V4       正解：四路电压（X+ X− Y+ Y−，V）→ 针尖坐标
  ik DX DY DZ          逆解：针尖位移（µm，相对静止位置）→ 四路电压
  chain V1 V2 V3 V4    打印运动链每一节的齐次变换矩阵
  demo [--out DIR]     生成全部图表并打印摘要
  app                  打开交互界面（滑块调电压、探针参数）

通用选项（长度单位 mm，角度单位 °）
  --mount edge|center  --edge clamped|simple  --length 30  --dx 0  --dy 0  --tilt 0  --tilt-dir 0
  --side metal|ceramic  --vmax 40  --set 字段名=值（SI 单位，可重复，覆盖任意参数）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .kinematics import ScannerKinematics
from .params import CHANNELS, ScannerParams, field_names, parse_override


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("扫描头参数")
    g.add_argument("--mount", choices=["edge", "center"], help="固定方式：edge 边缘夹持 / center 中心固定")
    g.add_argument("--edge", choices=["clamped", "simple"], help="边缘支撑：clamped 夹死 / simple 简支")
    g.add_argument("--length", type=float, metavar="MM", help="探针长度 (mm)")
    g.add_argument("--dx", type=float, metavar="MM", help="探针安装偏移 x (mm)")
    g.add_argument("--dy", type=float, metavar="MM", help="探针安装偏移 y (mm)")
    g.add_argument("--tilt", type=float, metavar="DEG", help="探针倾斜角 0–20°")
    g.add_argument("--tilt-dir", type=float, metavar="DEG", help="探针倾斜方向 0–360°")
    g.add_argument("--side", choices=["metal", "ceramic"], help="探针粘接面")
    g.add_argument("--vmax", type=float, metavar="V", help="每路电压上限 ±V")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="覆盖任意参数（SI 单位），可用字段：" + ", ".join(field_names()))
    return common


def build_params(args: argparse.Namespace) -> ScannerParams:
    p = ScannerParams()
    mapping = {
        "mount": ("mount", 1.0), "edge": ("edge_support", 1.0), "length": ("probe_length", 1e-3), "dx": ("probe_dx", 1e-3),
        "dy": ("probe_dy", 1e-3), "tilt": ("probe_tilt_deg", 1.0), "tilt_dir": ("probe_tilt_dir_deg", 1.0),
        "side": ("probe_side", 1.0), "vmax": ("v_max", 1.0),
    }
    changes = {}
    for arg, (field, scale) in mapping.items():
        value = getattr(args, arg, None)
        if value is not None:
            changes[field] = value * scale if isinstance(value, float) else value
    p = p.with_(**changes)
    for text in args.set:
        p = parse_override(p, text)
    return p


def _fmt_vec(v, scale: float, unit: str, digits: int = 4) -> str:
    return "(" + ", ".join(f"{x * scale:.{digits}f}" for x in v) + f") {unit}"


def cmd_fk(kin: ScannerKinematics, volts) -> None:
    volts = np.asarray(volts, dtype=float)
    tip = kin.forward(volts)
    q = kin.joint_state(volts)
    print("电压 " + ", ".join(f"{c} = {v:+g} V" for c, v in zip(CHANNELS, volts)))
    if np.max(np.abs(volts)) > kin.params.v_max:
        print(f"注意：超出 ±{kin.params.v_max:g} V 范围")
    print(f"根部挠度 w = {q[0] * 1e9:+.3f} nm，斜率 ∂w/∂x = {q[1] * 1e6:+.4f} µrad，∂w/∂y = {q[2] * 1e6:+.4f} µrad")
    print("针尖坐标 " + _fmt_vec(tip, 1e3, "mm", 6))
    print("针尖位移 " + _fmt_vec(tip - kin.tip0, 1e6, "µm", 5))


def cmd_ik(kin: ScannerKinematics, delta_um) -> None:
    delta = np.asarray(delta_um, dtype=float) * 1e-6
    res = kin.inverse_delta(delta)
    print("目标位移 " + _fmt_vec(delta, 1e6, "µm", 4))
    print("四路电压 " + ", ".join(f"{c} = {v:+.4f} V" for c, v in zip(CHANNELS, res.volts)))
    print(f"残差 {res.residual * 1e12:.3g} pm，迭代 {res.iterations} 次")
    if not res.reachable:
        print(f"不可达：需要的电压超出 ±{kin.params.v_max:g} V（上面是峰值电压最小的近似解），或探针在刚性区")


def cmd_chain(kin: ScannerKinematics, volts) -> None:
    np.set_printoptions(precision=9, suppress=False, linewidth=120)
    for name, mat in kin.transforms(np.asarray(volts, dtype=float)):
        print(f"--- {name}")
        print(mat)
    print("--- ⁰T_tip（乘积）")
    print(kin.tip_transform(volts))


def demo_scan_params(p: ScannerParams) -> ScannerParams:
    """扫描畸变演示：若用户没设倾斜/偏移，就用一个典型的“装歪了”的探针。"""
    if p.probe_tilt_deg == 0 and p.probe_dx == 0 and p.probe_dy == 0:
        p = p.with_(probe_tilt_deg=5.0, probe_tilt_dir_deg=30.0, probe_dx=0.5e-3, probe_dy=0.3e-3)
    return p


def cmd_demo(kin: ScannerKinematics, outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # 只保存图片，不弹窗
    from .report import summary_text
    from .trajectory import RasterScan
    from .viz import make_all, plot_crosstalk, plot_deflection_modes, plot_edge_bounds

    print(summary_text(kin))
    outdir.mkdir(parents=True, exist_ok=True)
    scan_p = demo_scan_params(kin.params)
    scan_kin = ScannerKinematics(scan_p, plate=kin.plate)
    if kin.in_rigid_core or scan_kin.in_rigid_core:
        print("\n探针在中心固定区内，跳过扫描相关图表")
        paths = [plot_deflection_modes(kin, outdir / "fig1_deflection_modes.png"),
                 plot_crosstalk(kin.params, outdir / "fig3_crosstalk.png", kin.plate),
                 plot_edge_bounds(kin.params, outdir / "fig7_edge_bounds.png")]
    else:
        paths = make_all(kin, outdir, scan_kin, RasterScan())
        print(f"\n扫描演示所用探针：倾斜 {scan_p.probe_tilt_deg:g}° 朝 {scan_p.probe_tilt_dir_deg:g}°，"
              f"偏移 ({scan_p.probe_dx * 1e3:g}, {scan_p.probe_dy * 1e3:g}) mm")
    print("\n已生成：")
    for path in paths:
        print(f"  {path}")


def main(argv: list[str] | None = None) -> int:
    common = _common_parser()
    parser = argparse.ArgumentParser(prog="python -m stm_scanner", description="四象限压电蜂鸣片 STM 扫描头运动学仿真",
                                     parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", parents=[common], help="打印配置、校验与灵敏度")
    p_fk = sub.add_parser("fk", parents=[common], help="正解：四路电压 → 针尖坐标")
    p_fk.add_argument("volts", type=float, nargs=4, metavar="V", help="X+ X− Y+ Y−（V）")
    p_ik = sub.add_parser("ik", parents=[common], help="逆解：针尖位移 (µm) → 四路电压")
    p_ik.add_argument("delta", type=float, nargs=3, metavar="UM", help="Δx Δy Δz（µm）")
    p_ch = sub.add_parser("chain", parents=[common], help="打印运动链齐次变换")
    p_ch.add_argument("volts", type=float, nargs=4, metavar="V")
    p_demo = sub.add_parser("demo", parents=[common], help="生成全部图表")
    p_demo.add_argument("--out", type=Path, default=Path("outputs"), help="输出目录（默认 outputs/）")
    sub.add_parser("app", parents=[common], help="打开交互界面")
    args = parser.parse_args(argv)

    try:
        params = build_params(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "app":
        from .app import run_app
        run_app(params)
        return 0
    kin = ScannerKinematics(params)
    if args.command == "summary":
        from .report import summary_text
        print(summary_text(kin))
    elif args.command == "fk":
        cmd_fk(kin, args.volts)
    elif args.command == "ik":
        cmd_ik(kin, args.delta)
    elif args.command == "chain":
        cmd_chain(kin, args.volts)
    elif args.command == "demo":
        cmd_demo(kin, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
