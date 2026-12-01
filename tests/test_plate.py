"""板模型：闭式解、有限元交叉校验、傅里叶展开、对称性。"""
import math

import numpy as np
import pytest

from stm_scanner import fem
from stm_scanner.laminate import compute_section
from stm_scanner.params import ScannerParams
from stm_scanner.plate import (QUADRANT_ANGLES, PlateModel, Region, boundary_types, build_regions,
                               quadrant_fourier, solve_harmonic)


def test_uniform_plate_closed_form_center_deflection():
    # 均匀圆板，内圈 r<a 受均匀感应弯矩，边缘夹持：w(0) = (m a²/2D)·ln(b/a)
    a = 1 / 1.4
    regions = [Region(0, a, 1.0, 0.3, 1.0), Region(a, 1.0, 1.0, 0.3, 0.0)]
    sol = solve_harmonic(0, regions, "regular", "clamped")
    assert sol.eval(0.0)[0][0] == pytest.approx(a**2 / 2 * math.log(1 / a), rel=1e-12)


def test_uniform_plate_simply_supported_closed_form():
    # 简支时边缘可以转动：w(0) = (m a²/2D)·[ln(b/a) + 1/(1+ν)]
    a, nu = 1 / 1.4, 0.3
    regions = [Region(0, a, 1.0, nu, 1.0), Region(a, 1.0, 1.0, nu, 0.0)]
    sol = solve_harmonic(0, regions, "regular", "simple")
    expected = a**2 / 2 * (math.log(1 / a) + 1 / (1 + nu))
    assert sol.eval(0.0)[0][0] == pytest.approx(expected, rel=1e-12)


def test_fully_covered_clamped_plate_does_not_deflect():
    # 整片均匀感应弯矩 + 边缘夹持：弯矩被夹持边完全平衡，挠度为 0
    sol = solve_harmonic(0, [Region(0, 1.0, 1.0, 0.3, 1.0)], "regular", "clamped")
    f, fp = sol.eval(np.linspace(0, 1, 11))
    assert np.max(np.abs(f)) < 1e-14 and np.max(np.abs(fp)) < 1e-14


@pytest.mark.parametrize("mount, support", [("edge", "clamped"), ("edge", "simple"), ("center", "clamped")])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 7, 15])
def test_analytic_solution_matches_fem(mount, support, n):
    p = ScannerParams(mount=mount, edge_support=support)
    regions = build_regions(p, compute_section(p))
    inner, outer = boundary_types(p)
    analytic = solve_harmonic(n, regions, inner, outer)
    numeric = fem.solve_static(n, regions, inner, outer, n_elements=800)
    rho = np.array([0.0, 0.03, 0.15, 0.4, 0.66, 0.70, 0.85, 1.0])
    fa, fpa = analytic.eval(rho)
    fn, fpn = numeric.eval(rho)
    assert np.max(np.abs(fa - fn)) <= 5e-5 * np.max(np.abs(fa))
    assert np.max(np.abs(fpa - fpn)) <= 5e-5 * np.max(np.abs(fpa))


def test_quadrant_fourier_series_rebuilds_sector():
    n = np.arange(0, 2001)
    coef = np.array([quadrant_fourier(int(k)) for k in n])
    for theta, expected in [(0.0, 1.0), (0.6, 1.0), (math.pi / 2, 0.0), (math.pi, 0.0)]:
        value = np.sum(coef * np.cos(n * (theta - QUADRANT_ANGLES[0])))
        assert value == pytest.approx(expected, abs=2e-3)
    assert all(quadrant_fourier(k) == pytest.approx(0.0, abs=1e-16) for k in (4, 8, 12))


def test_center_probe_symmetry():
    plate = PlateModel(ScannerParams())
    w, wx, wy = plate.field(0.0, 0.0, [1, -1, 0, 0])   # X 推挽：只有 x 方向斜率
    assert abs(float(w)) < 1e-15 and abs(float(wy)) < 1e-12 and abs(float(wx)) > 1e-6
    w, wx, wy = plate.field(0.0, 0.0, [1, 1, 1, 1])    # 共模：只有挠度
    assert abs(float(wx)) < 1e-12 and abs(float(wy)) < 1e-12 and float(w) < 0
    w, wx, wy = plate.field(0.0, 0.0, [1, 1, -1, -1])  # 鞍形：圆心不动
    assert max(abs(float(w)), abs(float(wx)), abs(float(wy))) < 1e-14


def test_rotating_the_pattern_rotates_the_field():
    plate = PlateModel(ScannerParams())
    w1, _, _ = plate.field(3e-3, 1e-3, [2.0, -1.0, 0.5, 0.0])
    # 电压整体转 90°（X+→Y+，Y+→X−，X−→Y−，Y−→X+），场点也转 90°
    w2, _, _ = plate.field(-1e-3, 3e-3, [0.0, 0.5, 2.0, -1.0])
    assert float(w2) == pytest.approx(float(w1), rel=1e-9)


def test_superposition_and_rigid_core():
    plate = PlateModel(ScannerParams(mount="center"))
    v1, v2 = np.array([3.0, -1.0, 0.0, 2.0]), np.array([-1.0, 4.0, 2.5, 0.0])
    x, y = 6e-3, -2e-3
    lhs = np.array(plate.field(x, y, v1 + v2))
    rhs = np.array(plate.field(x, y, v1)) + np.array(plate.field(x, y, v2))
    assert np.allclose(lhs, rhs, rtol=1e-12, atol=1e-20)
    core = np.array(plate.field(1e-3, 0.5e-3, [10, -10, 5, 0]))
    assert np.all(core == 0.0)
