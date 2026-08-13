# =============================================================================
# src/health/iso_reference.py
#
# Documented ISO 20816-3 reference data + an explicit applicability checker.
#
# VERIFIED (2026-08-12, cross-referenced across multiple industry sources --
# NOT the purchased ISO document itself; treat exact zone mm/s numbers as
# APPROXIMATE pending verification against the actual standard, since
# secondary sources disagree on the exact Zone C/D boundary for some
# categories):
#
# ISO 20816-3:2022 explicitly states its own scope: "industrial equipment
# with power rating above 15 kW and rotational speeds from 120 to
# 30,000 r/min." Broadband RMS velocity is integrated over 10-1000 Hz
# (extended to 2-1000 Hz for low-speed machines -- but "low-speed" in the
# standard's own sense still means >=120 RPM).
#
# THE PLUMMER BLOCK HEAD SHAFT ROTATES AT ~27.7 RPM -- EXPLICITLY BELOW THE
# STANDARD'S STATED APPLICABLE RANGE FLOOR OF 120 RPM. This is the
# standard's own stated scope, not an inference. Even the 2 Hz "low-speed"
# extended lower bound sits ABOVE this shaft's fundamental frequency
# (fr ~ 0.46 Hz) and its first three harmonics (0.46/0.92/1.38 Hz) -- a
# broadband integration from 2 Hz upward would miss the exact energy that
# diagnoses imbalance/misalignment/looseness on THIS shaft.
#
# ISO_Applicability_Status for the plummer block measurement point remains
# CONTEXT_ONLY. This module is retained as documented, reusable reference
# infrastructure in case a future measurement point on this machine (e.g.
# the ~1441 rpm motor shaft, which DOES fall in the standard's 120-30,000
# rpm range) becomes available.
# =============================================================================
from __future__ import annotations
from dataclasses import dataclass

ISO_20816_3_SCOPE_RPM_MIN = 120
ISO_20816_3_SCOPE_RPM_MAX = 30000
ISO_20816_3_SCOPE_POWER_KW_MIN = 15
ISO_20816_3_MEASUREMENT_BAND_HZ = (10.0, 1000.0)
ISO_20816_3_LOW_SPEED_BAND_HZ = (2.0, 1000.0)  # for machines still >=120 rpm


@dataclass
class IsoZoneBoundaries:
    """mm/s RMS velocity. SOURCE_CONFIDENCE notes that secondary sources
    disagree on some exact boundaries -- do not treat as authoritative
    without checking the purchased standard."""
    group: str
    foundation: str
    ab_boundary_mm_s: float
    bc_boundary_mm_s: float
    cd_boundary_mm_s: float
    source_confidence: str = "APPROXIMATE -- cross-referenced secondary sources disagree on exact C/D boundary for some categories; verify against purchased ISO 20816-3 before operational use"


# Commonly-cited figures for Group 2 (15-300 kW). Cross-referenced sources
# agree on the A/B and B/C boundaries; C/D boundary saw a genuine
# discrepancy (4.5 vs 7.1 mm/s for rigid) across sources during
# verification -- both are recorded below rather than silently picking one.
ISO_ZONE_TABLE = {
    ("Group2", "Rigid"): IsoZoneBoundaries("Group2_Medium_15to300kW", "Rigid", 1.4, 2.8, 4.5,
        source_confidence="C/D boundary DISPUTED across sources: some cite 4.5 mm/s, others 7.1 mm/s for this exact category -- verify before use"),
    ("Group2", "Flexible"): IsoZoneBoundaries("Group2_Medium_15to300kW", "Flexible", 2.3, 4.5, 7.1),
    ("Group1", "Rigid"): IsoZoneBoundaries("Group1_Large_300kWto50MW", "Rigid", 2.3, 4.5, 7.1),
    ("Group1", "Flexible"): IsoZoneBoundaries("Group1_Large_300kWto50MW", "Flexible", 3.5, 7.1, 11.0),
}


def check_iso_20816_3_applicability(rpm: float, power_kw: float) -> dict:
    """
    Returns the honest applicability status for a given measurement point,
    using the framework already established in this project
    (config/project.yaml -> iso.applicability_status):
      APPLICABLE_VERIFIED | CONTEXT_ONLY | NOT_APPLICABLE | PENDING_MACHINE_CLASSIFICATION
    """
    in_rpm_range = ISO_20816_3_SCOPE_RPM_MIN <= rpm <= ISO_20816_3_SCOPE_RPM_MAX
    in_power_range = power_kw >= ISO_20816_3_SCOPE_POWER_KW_MIN

    if not in_rpm_range:
        return {
            "status": "NOT_APPLICABLE",
            "reason": f"Shaft speed {rpm:.1f} rpm is outside ISO 20816-3's stated scope "
                       f"({ISO_20816_3_SCOPE_RPM_MIN}-{ISO_20816_3_SCOPE_RPM_MAX} rpm). "
                       f"The standard's own text excludes this measurement point, not an assumption.",
        }
    if not in_power_range:
        return {
            "status": "NOT_APPLICABLE",
            "reason": f"Power rating {power_kw} kW is below ISO 20816-3's stated {ISO_20816_3_SCOPE_POWER_KW_MIN} kW floor.",
        }
    return {
        "status": "CONTEXT_ONLY",
        "reason": "RPM/power fall within ISO 20816-3's stated scope, but zone boundary numbers used here "
                   "are APPROXIMATE (cross-referenced secondary sources, not the purchased standard) and "
                   "this measurement point's real machine group/foundation classification has not been "
                   "independently confirmed. Upgrade to APPLICABLE_VERIFIED only after checking the "
                   "purchased ISO 20816-3 document and confirming machine group/foundation type.",
    }


def get_zone_boundaries(group: str, foundation: str) -> IsoZoneBoundaries | None:
    return ISO_ZONE_TABLE.get((group, foundation))


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.utilities.config import load_config

    cfg = load_config()
    rpm = cfg["machine"]["head_shaft_rpm_nominal"]
    power = cfg["machine"]["motor_power_kw"]

    print("=== Plummer block measurement point (output shaft) ===")
    result = check_iso_20816_3_applicability(rpm, power)
    print(f"RPM={rpm}, Power={power}kW -> {result['status']}")
    print(f"  {result['reason']}")

    print("\n=== Hypothetical motor-side measurement point (for contrast) ===")
    motor_rpm = cfg["machine"]["motor_speed_rpm"]
    result2 = check_iso_20816_3_applicability(motor_rpm, power)
    print(f"RPM={motor_rpm}, Power={power}kW -> {result2['status']}")
    print(f"  {result2['reason']}")
