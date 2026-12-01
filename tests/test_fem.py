"""有限元模态：经典圆板解析解、与数据手册谐振频率对比。"""
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import iv, jv

from stm_scanner import fem
from stm_scanner.params import ScannerParams
from stm_scanner.plate import Region

UNIFORM = [Region(0, 1.0, 1.0, 0.3, 0.0)]


@pytest.mark.parametrize("n, lam2", [(0, 10.2158), (1, 21.260), (2, 34.877)])
def test_clamped_circular_plate_eigenvalues(n, lam2):
    # Leissa《Vibration of Plates》：夹持圆板 ω = (λ²/b²)·√(D/ρh)
    lam = fem.eigenvalues(n, UNIFORM, "regular", "clamped", 1, 300)[0]
    assert math.sqrt(lam) == pytest.approx(lam2, rel=2e-4)


def _simply_supported_root(n: int, nu: float) -> float:
    """简支圆板频率方程 J_{n+1}/J_n + I_{n+1}/I_n = 2λ/(1−ν) 的最小正根 λ。"""
    def h(x):
        return jv(n + 1, x) * iv(n, x) + iv(n + 1, x) * jv(n, x) - 2 * x * jv(n, x) * iv(n, x) / (1 - nu)
    xs = np.linspace(0.3, 12.0, 4000)
    hv = h(xs)
    i = np.flatnonzero(np.sign(hv[:-1]) != np.sign(hv[1:]))[0]
    return brentq(h, xs[i], xs[i + 1])


@pytest.mark.parametrize("n", [0, 1, 2])
def test_simply_supported_circular_plate_eigenvalues(n):
    lam = fem.eigenvalues(n, UNIFORM, "regular", "simple", 1, 300)[0]
    assert math.sqrt(lam) == pytest.approx(_simply_supported_root(n, 0.3) ** 2, rel=2e-4)


def test_buzzer_fundamental_within_datasheet_range():
    f0 = fem.natural_frequencies(ScannerParams(), 0, 1)[0]
    assert 1500 <= f0 <= 2500  # 数据手册：谐振 1.5–2.5 kHz，典型 2 kHz


def test_simple_support_is_softer_than_clamped():
    clamped = fem.natural_frequencies(ScannerParams(edge_support="clamped"), 0, 1)[0]
    simple = fem.natural_frequencies(ScannerParams(edge_support="simple"), 0, 1)[0]
    assert simple < clamped
