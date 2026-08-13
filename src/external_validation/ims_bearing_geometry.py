# =============================================================================
# src/external_validation/ims_bearing_geometry.py
#
# CONFIRMED real bearing geometry for the NASA/IMS (Center for Intelligent
# Maintenance Systems, University of Cincinnati) bearing dataset -- used
# ONLY to validate this project's envelope/BPFO/BPFI/BSF pipeline against a
# genuinely independent, real, documented bearing. NEVER mixed with the
# Cuttack Plummer-block data (different bearing, different machine, 70x the
# shaft speed, different load, different mounting -- see Section 57 domain-
# shift discussion in reports/research_basis.md).
#
# Source: Rexnord ZA-2115 double-row bearing, as documented in the dataset's
# own README and widely-cited literature (Qiu, Lee & Lin 2006, J. Sound &
# Vibration 289). Values converted from the published imperial units.
# =============================================================================
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import BearingGeometry

IMS_RUN_RPM = 2000.0          # constant, confirmed -- NOT the ~27.7 rpm Cuttack shaft
IMS_RADIAL_LOAD_LBS = 6000.0  # confirmed
IMS_SAMPLING_RATE_HZ = 20000.0
IMS_SAMPLES_PER_FILE = 20480  # 1.024 s snapshot

IMS_BEARING_GEOMETRY = BearingGeometry(
    Nb=16,                      # rollers per row (double-row bearing)
    d_mm=0.331 * 25.4,          # roller diameter: 0.331 in -> mm
    D_mm=2.815 * 25.4,          # pitch diameter:   2.815 in -> mm
    theta_deg=15.17,            # tapered contact angle
    status="IMS_REXNORD_ZA2115_CONFIRMED",  # genuinely real, not synthetic
)

# Set/channel layout as documented across the dataset's own README and
# reproduced consistently in third-party write-ups. Channel indices are
# 0-based (column order in the raw ASCII files).
IMS_SET_LAYOUT = {
    "1st_test": {"n_channels": 8, "channels_per_bearing": 2,
                  "note": "2 accelerometers (roughly X/Y) per bearing, 4 bearings"},
    "2nd_test": {"n_channels": 4, "channels_per_bearing": 1,
                  "note": "1 accelerometer per bearing, 4 bearings. Documented outer-race "
                          "failure on bearing 1 (channel 0) near end of run."},
    "3rd_test": {"n_channels": 4, "channels_per_bearing": 1,
                  "note": "1 accelerometer per bearing, 4 bearings."},
}


if __name__ == "__main__":
    freqs = IMS_BEARING_GEOMETRY.frequencies(rpm=IMS_RUN_RPM)
    print(f"IMS Rexnord ZA-2115 geometry status: {IMS_BEARING_GEOMETRY.status}")
    print(f"d={IMS_BEARING_GEOMETRY.d_mm:.3f} mm, D={IMS_BEARING_GEOMETRY.D_mm:.3f} mm, "
          f"theta={IMS_BEARING_GEOMETRY.theta_deg} deg")
    print(f"At {IMS_RUN_RPM:.0f} rpm (fr={freqs['fr']:.3f} Hz):")
    for k in ("FTF", "BPFO", "BPFI", "BSF"):
        print(f"  {k}: {freqs[k]:.3f} Hz")
