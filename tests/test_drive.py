"""电学与扫描轨迹。"""
import numpy as np
import pytest

from stm_scanner.electrical import currents_from_volts, quadrant_capacitance, volts_from_currents
from stm_scanner.kinematics import ScannerKinematics
from stm_scanner.params import ScannerParams
from stm_scanner.trajectory import RasterScan, raster_targets, run_scan


def test_ramp_voltage_gives_constant_current():
    c_q = quadrant_capacitance(ScannerParams())
    t = np.linspace(0, 1, 101)
    volts = np.outer(t, [10.0, -10.0, 4.0, 0.0])  # dV/dt = 10, −10, 4, 0 V/s
    cur = currents_from_volts(volts, t, c_q)
    assert np.allclose(cur, c_q * np.array([10.0, -10.0, 4.0, 0.0]))


def test_current_drive_round_trip():
    c_q = quadrant_capacitance(ScannerParams())
    t = np.linspace(0, 1, 4001)
    volts = 20 * np.column_stack([np.sin(2 * np.pi * t), -np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), 0 * t])
    back = volts_from_currents(currents_from_volts(volts, t, c_q), t, c_q, volts[0])
    assert np.max(np.abs(back - volts)) < 1e-3


def test_raster_targets_cover_the_frame():
    scan = RasterScan(x_span=8e-6, y_span=6e-6, lines=5, points_per_line=50)
    t, target = raster_targets(scan)
    assert target.shape == (5 * 2 * 50, 3)
    assert target[:, 0].min() == pytest.approx(-4e-6) and target[:, 0].max() == pytest.approx(4e-6)
    assert target[0, 1] == pytest.approx(-3e-6) and target[-1, 1] == pytest.approx(3e-6)
    assert np.all(np.diff(t) > 0)


def test_ik_scan_is_exact_and_naive_scan_is_distorted_by_tilt():
    scan = RasterScan(lines=6, points_per_line=60)
    tilted = ScannerKinematics(ScannerParams(probe_tilt_deg=5, probe_tilt_dir_deg=30, probe_dx=0.5e-3))
    ik = run_scan(tilted, scan, "ik")
    naive = run_scan(tilted, scan, "naive")
    assert ik.reachable.all() and np.max(np.abs(ik.error)) < 1e-12
    assert np.max(np.abs(naive.error[:, 2])) > 100e-9  # 5° 倾斜：10 µm 扫描约 0.4 µm 以上的 Z 误差
    ideal = run_scan(ScannerKinematics(ScannerParams()), scan, "naive")
    assert np.max(np.abs(ideal.error)) < 1e-9          # 理想探针只剩亚纳米级弓形误差
