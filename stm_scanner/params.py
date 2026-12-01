"""仿真参数定义（内部全部使用 SI 单位：m、V、F、Pa、kg/m³）。

默认值来源：
- 圆片几何、电容、金属材料：35 mm 压电蜂鸣片数据手册
  （Ø35 × 0.35 mm，陶瓷 Ø25 mm，金属片厚 0.25 mm，镀锡钢，55 nF @100 Hz）
- 压电陶瓷常数（d31、E、ν、ρ）：数据手册未给出，按软 PZT（PZT-5A）典型值假设，
  结果与 d31 成正比，后续可用实测灵敏度反推校准
- 探针与驱动参数：本项目设计值（L = 30 mm，±40 V）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

MOUNT_KINDS = ("edge", "center")
EDGE_SUPPORTS = ("clamped", "simple")
PROBE_SIDES = ("metal", "ceramic")
CHANNELS = ("X+", "X-", "Y+", "Y-")
MAX_TILT_DEG = 20.0


@dataclass(frozen=True)
class ScannerParams:
    """四象限压电蜂鸣片扫描头的全部可调参数。"""

    # ---- 圆片几何（数据手册）----
    plate_diameter: float = 35.0e-3      # 金属片直径 Ø35 ±0.1 mm
    ceramic_diameter: float = 25.0e-3    # 陶瓷片直径 Ø25 ±0.5 mm
    electrode_diameter: float = 23.5e-3  # 陶瓷面银电极直径（图纸未标注，按图纸比例估算）
    metal_thickness: float = 0.25e-3     # 金属片厚 0.25 ±0.03 mm
    ceramic_thickness: float = 0.10e-3   # 陶瓷厚 = 总厚 0.35 − 金属 0.25 mm

    # ---- 金属基片：镀锡钢（典型值）----
    metal_E: float = 200e9
    metal_nu: float = 0.30
    metal_rho: float = 7850.0

    # ---- 压电陶瓷（数据手册未给出，PZT-5A 典型值）----
    piezo_E: float = 61e9          # 1 / s11^E
    piezo_nu: float = 0.35
    piezo_rho: float = 7750.0
    piezo_d31: float = -171e-12    # m/V。约定：正电压 = 电场与极化同向 → 陶瓷面内收缩

    # ---- 电学 ----
    capacitance_total: float = 55e-9  # 整片电容（数据手册典型值，38.5–71.5 nF）
    v_max: float = 40.0               # 每路驱动电压范围 ±v_max

    # ---- 固定方式 ----
    mount: str = "edge"                   # "edge" 边缘夹持 | "center" 中心固定
    edge_support: str = "clamped"         # 边缘夹持时的支撑：clamped 夹死（灵敏度下界）| simple 简支（上界）
    center_mount_diameter: float = 4.0e-3  # 中心固定时刚性粘接柱的直径

    # ---- 探针 ----
    probe_length: float = 30e-3        # 从圆片表面到针尖的长度
    probe_dx: float = 0.0              # 探针根部相对圆心的安装偏移
    probe_dy: float = 0.0
    probe_tilt_deg: float = 0.0        # 探针相对圆片法线的倾斜角，0–20°
    probe_tilt_dir_deg: float = 0.0    # 倾斜方向（方位角），从 +x 轴逆时针量，0–360°
    probe_side: str = "metal"          # 探针粘在 "metal" 金属面 | "ceramic" 陶瓷面

    # ---- 数值 ----
    n_harmonics: int = 60              # 象限电压分布展开的最高傅里叶阶数

    def __post_init__(self) -> None:
        positive = (
            "plate_diameter", "ceramic_diameter", "electrode_diameter",
            "metal_thickness", "ceramic_thickness", "metal_E", "metal_rho",
            "piezo_E", "piezo_rho", "capacitance_total", "v_max",
            "probe_length", "center_mount_diameter",
        )
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} 必须为正数，当前为 {getattr(self, name)!r}")
        if not self.electrode_diameter <= self.ceramic_diameter < self.plate_diameter:
            raise ValueError("要求 电极直径 ≤ 陶瓷直径 < 金属片直径")
        for name in ("metal_nu", "piezo_nu"):
            if not 0.0 <= getattr(self, name) < 0.5:
                raise ValueError(f"{name} 必须在 [0, 0.5) 内")
        if self.piezo_d31 == 0:
            raise ValueError("piezo_d31 不能为 0")
        if self.mount not in MOUNT_KINDS:
            raise ValueError(f"mount 只能是 {MOUNT_KINDS}，当前为 {self.mount!r}")
        if self.edge_support not in EDGE_SUPPORTS:
            raise ValueError(f"edge_support 只能是 {EDGE_SUPPORTS}，当前为 {self.edge_support!r}")
        if self.probe_side not in PROBE_SIDES:
            raise ValueError(f"probe_side 只能是 {PROBE_SIDES}，当前为 {self.probe_side!r}")
        if self.mount == "center" and self.center_mount_diameter >= self.electrode_diameter:
            raise ValueError("中心固定柱直径必须小于电极直径")
        if not 0.0 <= self.probe_tilt_deg <= MAX_TILT_DEG:
            raise ValueError(f"probe_tilt_deg 必须在 0–{MAX_TILT_DEG:g}° 之间")
        if not math.isfinite(self.probe_tilt_dir_deg):
            raise ValueError("probe_tilt_dir_deg 必须是有限数")
        object.__setattr__(self, "probe_tilt_dir_deg", self.probe_tilt_dir_deg % 360.0)
        if math.hypot(self.probe_dx, self.probe_dy) >= self.plate_radius:
            raise ValueError("探针安装位置必须在圆片范围内")
        if self.n_harmonics < 1:
            raise ValueError("n_harmonics 至少为 1")

    # ---- 便捷属性 ----
    @property
    def plate_radius(self) -> float:
        return self.plate_diameter / 2

    @property
    def ceramic_radius(self) -> float:
        return self.ceramic_diameter / 2

    @property
    def electrode_radius(self) -> float:
        return self.electrode_diameter / 2

    @property
    def center_mount_radius(self) -> float:
        return self.center_mount_diameter / 2

    def with_(self, **changes) -> "ScannerParams":
        """返回修改了部分字段的新参数对象。"""
        return replace(self, **changes)


_TYPE_MAP = {"float": float, "int": int, "str": str}


def field_names() -> list[str]:
    return [f.name for f in fields(ScannerParams)]


def parse_override(params: ScannerParams, text: str) -> ScannerParams:
    """解析 "字段名=值"（SI 单位），返回新的参数对象。"""
    key, sep, raw = text.partition("=")
    key = key.strip()
    if not sep:
        raise ValueError(f"覆盖参数格式应为 key=value：{text!r}")
    types = {f.name: f.type for f in fields(ScannerParams)}
    if key not in types:
        raise ValueError(f"未知参数 {key!r}，可选：{', '.join(types)}")
    caster = _TYPE_MAP[str(types[key])]
    return params.with_(**{key: caster(raw.strip())})
