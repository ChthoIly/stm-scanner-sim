"""命令行、参数校验、交互界面、图表生成。"""
import numpy as np
import pytest

from stm_scanner.cli import main
from stm_scanner.params import ScannerParams, parse_override


def test_param_validation():
    with pytest.raises(ValueError):
        ScannerParams(probe_tilt_deg=25)
    with pytest.raises(ValueError):
        ScannerParams(probe_dx=20e-3)
    with pytest.raises(ValueError):
        ScannerParams(mount="side")
    with pytest.raises(ValueError):
        ScannerParams(edge_support="glued")
    assert ScannerParams(probe_tilt_dir_deg=370).probe_tilt_dir_deg == pytest.approx(10.0)
    assert parse_override(ScannerParams(), "piezo_d31=-1.5e-10").piezo_d31 == pytest.approx(-1.5e-10)


def test_cli_commands(capsys):
    assert main(["fk", "10", "-10", "0", "0", "--tilt", "5"]) == 0
    assert "针尖位移" in capsys.readouterr().out
    assert main(["ik", "5", "-3", "0.5", "--mount", "edge", "--length", "40"]) == 0
    out = capsys.readouterr().out
    assert "四路电压" in out and "不可达" not in out
    assert main(["summary", "--mount", "center", "--dx", "6"]) == 0
    assert "单轴行程" in capsys.readouterr().out
    assert main(["summary", "--edge", "simple"]) == 0
    out = capsys.readouterr().out
    assert "边缘夹持（简支）" in out and "上下界" in out
    assert main(["chain", "1", "2", "3", "4"]) == 0
    assert "T_tip" in capsys.readouterr().out


def test_app_updates_without_errors():
    from stm_scanner.app import ScannerApp

    app = ScannerApp(ScannerParams())
    app.v_sliders[0].set_val(20.0)
    app.v_sliders[1].set_val(-20.0)
    first = app.info.get_text()
    app.g_sliders["probe_tilt_deg"].set_val(10.0)
    app.r_mount.set_active(1)                 # 边缘简支：同样电压位移更大
    assert app.params.edge_support == "simple" and app.info.get_text() != first
    app.r_mount.set_active(2)                 # 中心固定，探针仍在圆心 → 不动
    assert "(+0.000, +0.000, +0.0000)" in app.info.get_text()
    app.g_sliders["probe_dx"].set_val(6.0)    # 移出固定柱 → 可以动
    assert app.info.get_text() != first
    app.g_sliders["probe_dx"].set_val(-6.0)
    assert np.isfinite(app.kin.tip0).all()


def test_demo_writes_all_figures(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert len(names) == 7 and names[0].startswith("fig1") and names[-1].startswith("fig7")
