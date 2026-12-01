"""运动学：雅可比、逆解、冗余、倾斜串扰、刚性区、工作空间。"""
import math

import numpy as np
import pytest

from stm_scanner.kinematics import MODES, ScannerKinematics
from stm_scanner.params import ScannerParams

CONFIGS = [
    ScannerParams(),
    ScannerParams(probe_tilt_deg=12, probe_tilt_dir_deg=200, probe_dx=0.8e-3, probe_dy=-0.4e-3),
    ScannerParams(probe_side="ceramic", probe_length=45e-3, probe_tilt_deg=5),
    ScannerParams(mount="center", probe_dx=8e-3, probe_dy=3e-3),
    ScannerParams(probe_dx=14e-3),  # 根部在纯金属环上
]


@pytest.mark.parametrize("p", CONFIGS)
def test_analytic_jacobian_matches_finite_difference(p):
    kin = ScannerKinematics(p)
    volts = np.array([12.0, -30.0, 25.0, 5.0])
    jac = kin.jacobian(volts)
    assert np.max(np.abs(jac - kin.jacobian_numeric(volts))) <= 1e-8 * np.max(np.abs(jac))


@pytest.mark.parametrize("p", CONFIGS)
def test_inverse_kinematics_round_trip(p):
    kin = ScannerKinematics(p)
    volts_true = np.array([6.0, -9.0, 3.0, 2.0])
    target = kin.forward(volts_true)
    res = kin.inverse(target)
    assert res.reachable
    assert np.linalg.norm(kin.forward(res.volts) - target) < 1e-12


def test_forward_many_matches_forward():
    kin = ScannerKinematics(CONFIGS[1])
    volts = np.random.default_rng(0).uniform(-40, 40, size=(20, 4))
    batch = kin.forward_many(volts)
    single = np.array([kin.forward(v) for v in volts])
    assert np.allclose(batch, single, rtol=0, atol=1e-15)


def test_tilt_crosstalk_matches_lever_geometry():
    p = ScannerParams(probe_tilt_deg=10.0, probe_tilt_dir_deg=0.0)
    kin = ScannerKinematics(p)
    s = kin.mode_sensitivity()["x"]
    a = math.radians(10.0)
    z_n = kin.plate.section.z_n
    expected = p.probe_length * math.sin(a) / (z_n + p.probe_length * math.cos(a))  # ≈ tan α
    assert abs(s[2] / s[0]) == pytest.approx(expected, rel=1e-6)


def test_null_space_is_saddle_for_centered_probe():
    kin = ScannerKinematics(ScannerParams())
    nvec = kin.null_vector()
    saddle = MODES["saddle"] / np.linalg.norm(MODES["saddle"])
    assert abs(abs(nvec @ saddle) - 1.0) < 1e-9


def test_center_mount_with_centered_probe_cannot_move():
    kin = ScannerKinematics(ScannerParams(mount="center"))
    assert kin.in_rigid_core
    assert np.allclose(kin.forward([40, -40, 40, -40]), kin.tip0, atol=0)
    assert not kin.inverse_delta([1e-6, 0, 0]).reachable


def test_null_space_shift_brings_voltages_into_range():
    kin = ScannerKinematics(ScannerParams())
    volts = 25 * MODES["z"] + 25 * MODES["x"]  # 最小范数解峰值 50 V，沿鞍形方向平移后可以落回 ±40 V
    target = kin.forward(volts)
    min_norm = np.linalg.pinv(kin.J0) @ (target - kin.tip0)
    assert np.max(np.abs(min_norm)) > 45.0
    res = kin.inverse(target)
    assert res.reachable
    assert np.max(np.abs(res.volts)) <= 40.0 + 1e-9  # 取离最小范数解最近的可行点，正好落在边界上


def test_unreachable_target_is_flagged():
    kin = ScannerKinematics(ScannerParams())
    assert not kin.inverse_delta([100e-6, 0, 0]).reachable


def test_inverse_many_matches_single_inverse():
    kin = ScannerKinematics(CONFIGS[1])
    deltas = np.array([[3e-6, -2e-6, 0.5e-6], [-8e-6, 1e-6, -1e-6], [0, 0, 0]])
    volts, ok, residual = kin.inverse_many(kin.tip0 + deltas)
    assert ok.all() and residual.max() < 1e-12
    for v, d in zip(volts, deltas):
        assert np.linalg.norm(kin.forward(v) - kin.tip0 - d) < 1e-12


def test_simple_support_bounds_clamped_from_above():
    clamped = ScannerKinematics(ScannerParams(edge_support="clamped")).mode_sensitivity()
    simple = ScannerKinematics(ScannerParams(edge_support="simple")).mode_sensitivity()
    assert abs(simple["z"][2]) > 1.5 * abs(clamped["z"][2])  # Z 对边缘条件最敏感
    assert abs(simple["x"][0]) > abs(clamped["x"][0])
    assert abs(simple["x"][2]) < 1e-15                        # 居中探针仍然解耦


def test_workspace_ranges_are_symmetric_for_ideal_probe():
    kin = ScannerKinematics(ScannerParams())
    lo, hi = kin.axis_range(0)
    assert lo == pytest.approx(-hi, rel=1e-9) and hi > 10e-6
    assert kin.workspace_hull() is not None
