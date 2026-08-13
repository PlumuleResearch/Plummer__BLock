# =============================================================================
# dashboard/chart_theme.py
#
# Shared visual theme + reusable Plotly chart builders for the dashboard.
# Centralizing this means every tab renders consistently (same colors, same
# fonts, same hover style) instead of each chart being styled ad hoc.
# =============================================================================
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---- Palette -----------------------------------------------------------
STATUS_COLORS = {
    "NORMAL": "#10B981",
    "OBSERVE": "#F59E0B",
    "WARNING": "#F97316",
    "HIGH_PRIORITY_REVIEW": "#EF4444",
    "NO_ASSESSMENT_DATA_REJECTED": "#94A3B8",
}
ASSET_COLORS = {"PB-01": "#2563EB", "PB-02": "#DC2626", "PB-03": "#D97706"}
AXIS_COLORS = {"X": "#2563EB", "Y": "#059669", "Z": "#D97706"}
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"
ACCENT_BG = "#F8FAFC"

FONT = dict(family="Inter, -apple-system, Segoe UI, Roboto, sans-serif", color=INK, size=13)

BASE_LAYOUT = dict(
    font=FONT,
    plot_bgcolor="white",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=50, r=30, t=50, b=40),
    hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT["family"], bordercolor=GRID),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                 bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, showline=True, linecolor=GRID),
    yaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, showline=True, linecolor=GRID),
)


def _apply(fig: go.Figure, title: str = None, height: int = 360) -> go.Figure:
    layout = dict(BASE_LAYOUT)
    if title:
        layout["title"] = dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left")
    fig.update_layout(**layout, height=height)
    return fig


def waveform_chart(t: np.ndarray, y: np.ndarray, axis_label: str, color: str, unit: str = "g") -> go.Figure:
    fig = go.Figure(go.Scatter(x=t, y=y, mode="lines", line=dict(color=color, width=1),
                                  hovertemplate="t=%{x:.3f}s<br>%{y:.4f} " + unit + "<extra></extra>"))
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title=f"{axis_label} ({unit})")
    return _apply(fig, f"Raw Waveform -- {axis_label} axis")


def spectrum_chart(freq: np.ndarray, amp: np.ndarray, order_markers: dict, max_freq: float = 5.0) -> go.Figure:
    mask = freq <= max_freq
    fig = go.Figure(go.Scatter(x=freq[mask], y=amp[mask], mode="lines", line=dict(color=AXIS_COLORS["X"], width=1.3),
                                  fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
                                  hovertemplate="%{x:.3f} Hz<br>%{y:.5f} g<extra></extra>"))
    ymax = float(np.max(amp[mask])) if mask.any() else 1.0
    for n in range(1, 6):
        target = order_markers.get(f"{n}X_hz_target")
        if target is not None and target <= max_freq:
            fig.add_vline(x=target, line=dict(color=MUTED, width=1, dash="dash"))
            fig.add_annotation(x=target, y=ymax * 1.05, text=f"{n}X", showarrow=False,
                                  font=dict(size=10, color=MUTED))
    fig.update_xaxes(title="Frequency (Hz)")
    fig.update_yaxes(title="Amplitude (g)")
    return _apply(fig, "FFT Spectrum -- STEADY_SPEED_ORDER_FEATURES")


def envelope_chart(freq: np.ndarray, amp: np.ndarray, bearing_freqs: dict, max_freq: float = 15.0) -> go.Figure:
    mask = freq <= max_freq
    fig = go.Figure(go.Scatter(x=freq[mask], y=amp[mask], mode="lines", line=dict(color="#DC2626", width=1.3),
                                  fill="tozeroy", fillcolor="rgba(220,38,38,0.08)",
                                  hovertemplate="%{x:.3f} Hz<br>%{y:.6f} g<extra></extra>"))
    ymax = float(np.max(amp[mask])) if mask.any() else 1.0
    marker_colors = {"FTF": "#94A3B8", "BPFO": "#2563EB", "BPFI": "#059669", "BSF": "#D97706"}
    for name, color in marker_colors.items():
        f0 = bearing_freqs.get(name)
        if f0 is not None and f0 <= max_freq:
            fig.add_vline(x=f0, line=dict(color=color, width=1.3, dash="dash"))
            fig.add_annotation(x=f0, y=ymax * 1.05, text=name, showarrow=False,
                                  font=dict(size=10, color=color))
    fig.update_xaxes(title="Frequency (Hz)")
    fig.update_yaxes(title="Envelope Amplitude (g)")
    return _apply(fig, "Envelope Spectrum -- SYNTHETIC_BEARING_GEOMETRY Markers")


def trend_chart_multi_asset(df: pd.DataFrame, value_col: str, title: str, unit: str = "",
                              thresholds: dict = None) -> go.Figure:
    """One line per asset, optional shaded OBSERVE/WARNING/HIGH_PRIORITY bands."""
    fig = go.Figure()
    if thresholds:
        y0, y1 = df[value_col].min(), df[value_col].max()
        pad = (y1 - y0) * 0.15 + 1e-9
        bands = [("high_priority", "#FEE2E2"), ("warning", "#FFEDD5"), ("observe", "#FEF3C7")]
        for key, color in bands:
            if key in thresholds:
                fig.add_hrect(y0=thresholds[key], y1=y1 + pad, fillcolor=color, opacity=0.5, line_width=0, layer="below")
    for asset, g in df.groupby("Plummer_Block_ID"):
        g = g.sort_values("Timestamp")
        fig.add_trace(go.Scatter(x=g["Timestamp"], y=g[value_col], mode="lines+markers", name=asset,
                                    line=dict(color=ASSET_COLORS.get(asset, INK), width=2),
                                    marker=dict(size=6),
                                    hovertemplate="%{x}<br>%{y:.4f}" + unit + "<extra>" + asset + "</extra>"))
    fig.update_yaxes(title=f"{title} ({unit})" if unit else title)
    return _apply(fig, title)


def condition_gauge(value: float, state: str) -> go.Figure:
    color = STATUS_COLORS.get(state, MUTED)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=0 if value is None or (isinstance(value, float) and np.isnan(value)) else value,
        number=dict(suffix="", font=dict(size=30, color=INK)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=MUTED, tickfont=dict(size=9)),
            bar=dict(color=color, thickness=0.28),
            bgcolor="white", borderwidth=0,
            steps=[
                dict(range=[0, 80], color="#ECFDF5"),
                dict(range=[80, 92], color="#FFFBEB"),
                dict(range=[92, 98], color="#FFF7ED"),
                dict(range=[98, 100], color="#FEF2F2"),
            ],
        ),
    ))
    layout = {k: v for k, v in BASE_LAYOUT.items() if k not in ("margin",)}
    fig.update_layout(**layout, height=180, margin=dict(l=20, r=20, t=10, b=10))
    return fig


def evidence_radar(signals: dict) -> go.Figure:
    """signals: {label: normalized_0_to_1_value}"""
    labels = list(signals.keys())
    values = list(signals.values())
    fig = go.Figure(go.Scatterpolar(r=values + [values[0]], theta=labels + [labels[0]],
                                       fill="toself", fillcolor="rgba(37,99,235,0.15)",
                                       line=dict(color=ASSET_COLORS["PB-01"], width=2)))
    layout = {k: v for k, v in BASE_LAYOUT.items() if k not in ("xaxis", "yaxis", "margin")}
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor=GRID),
                                    angularaxis=dict(gridcolor=GRID)),
                        **layout, height=300, margin=dict(l=30, r=30, t=30, b=30), showlegend=False)
    return fig


def status_badge_html(state: str) -> str:
    color = STATUS_COLORS.get(state, MUTED)
    label = state.replace("_", " ")
    return (f'<span style="background:{color}1A;color:{color};border:1px solid {color}55;'
            f'padding:3px 12px;border-radius:999px;font-weight:600;font-size:12.5px;'
            f'letter-spacing:.02em;">{label}</span>')


def fleet_card_html(asset: str, state: str, mechanism: str, index_val, rpm, temp) -> str:
    color = STATUS_COLORS.get(state, MUTED)

    def _fmt(v, fmt="{:.1f}", suffix=""):
        """Missing values render as an em-dash, never a raw 'nan'."""
        if v is None:
            return "&mdash;"
        try:
            if isinstance(v, float) and np.isnan(v):
                return "&mdash;"
            return fmt.format(v) + suffix
        except (ValueError, TypeError):
            return "&mdash;"

    index_txt = _fmt(index_val, "{:.0f}")
    rpm_txt = _fmt(rpm, "{:.1f}")
    temp_txt = _fmt(temp, "{:.1f}", "&deg;C")
    return f"""
    <div style="background:white;border:1px solid {GRID};border-left:5px solid {color};
                border-radius:10px;padding:16px 18px;box-shadow:0 1px 3px rgba(0,0,0,0.04);">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:16px;font-weight:700;color:{INK};">{asset}</span>
        {status_badge_html(state)}
      </div>
      <div style="color:{MUTED};font-size:12.5px;margin-top:6px;">{mechanism}</div>
      <div style="display:flex;gap:18px;margin-top:12px;">
        <div><div style="font-size:20px;font-weight:700;color:{INK};">{index_txt}</div>
             <div style="font-size:10.5px;color:{MUTED};">CONDITION INDEX</div></div>
        <div><div style="font-size:20px;font-weight:700;color:{INK};">{rpm_txt}</div>
             <div style="font-size:10.5px;color:{MUTED};">RPM</div></div>
        <div><div style="font-size:20px;font-weight:700;color:{INK};">{temp_txt}</div>
             <div style="font-size:10.5px;color:{MUTED};">TEMP</div></div>
      </div>
    </div>
    """


DASHBOARD_CSS = f"""
<style>
    .block-container {{ padding-top: 1.6rem; max-width: 1300px; }}
    h1, h2, h3 {{ letter-spacing: -0.01em; }}
    div[data-testid="stMetric"] {{
        background: white; border: 1px solid {GRID}; border-radius: 10px;
        padding: 10px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: 11.5px; letter-spacing: .03em; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{ font-size: 13.5px; }}
</style>
"""
