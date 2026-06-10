# =============================================================================
#  Flood Prediction using Design Rainfall — Streamlit Dashboard
#  Design Flood Analysis — Pamaluan Sub Basin, East Kalimantan
#  Method: SCS-CN + SCS Unit Hydrograph + HEC-HMS (Mononobe ABM)
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import differential_evolution
import io
import tempfile
import os

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Flood Prediction using Design Rainfall",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1F3864; }
  [data-testid="stSidebar"] * { color: white !important; }
  [data-testid="stSidebar"] .stRadio label { color: white !important; }
  .block-header {
      background: linear-gradient(135deg,#1F3864,#2E75B6);
      color:white; padding:1.2rem 1.6rem; border-radius:10px;
      margin-bottom:1.2rem;
  }
  .metric-box {
      background:#f0f6ff; border-left:5px solid #2E75B6;
      padding:0.7rem 1rem; border-radius:0 8px 8px 0; margin:0.25rem 0;
  }
  .good { border-left-color:#28a745; background:#f0fff4; }
  .warn { border-left-color:#ffc107; background:#fffdf0; }
  .bad  { border-left-color:#dc3545; background:#fff5f5; }
  .param-box {
      background:#eef4fb; border:1px solid #c5d8f0;
      padding:0.8rem 1rem; border-radius:8px; margin:0.3rem 0;
  }
</style>
""", unsafe_allow_html=True)


# =============================================================================
#  HYDROLOGY CORE
# =============================================================================

# ─── Metrics ─────────────────────────────────────────────────────────────────

def nse(obs, sim):
    obs, sim = np.array(obs, float), np.array(sim, float)
    denom = np.sum((obs - obs.mean())**2)
    return float(1 - np.sum((obs - sim)**2) / denom) if denom > 0 else -999.0

def kge(obs, sim):
    obs, sim = np.array(obs, float), np.array(sim, float)
    if obs.std() == 0 or sim.std() == 0: return -999.0
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = sim.std() / obs.std()
    beta  = sim.mean() / obs.mean() if obs.mean() != 0 else 0
    return float(1 - np.sqrt((r-1)**2 + (alpha-1)**2 + (beta-1)**2))

def rmse(obs, sim):
    return float(np.sqrt(np.mean((np.array(obs, float) - np.array(sim, float))**2)))

def pbias(obs, sim):
    obs, sim = np.array(obs, float), np.array(sim, float)
    return float(100 * np.sum(obs - sim) / np.sum(obs)) if np.sum(obs) != 0 else 0.0

def metric_grade(nse_val):
    if nse_val >= 0.75: return "good", "Sangat Baik (Very Good)"
    if nse_val >= 0.65: return "good", "Baik (Good)"
    if nse_val >= 0.50: return "warn", "Memuaskan (Satisfactory)"
    return "bad", "Tidak Memuaskan (Unsatisfactory)"


# ─── Mock (1973) Monthly Water Balance ───────────────────────────────────────

def mock_model(P, PET, m, i_f, k, S_maks, S0=None, GWS0=None):
    """
    Mock (1973) monthly water balance — standard Indonesian version.
    Returns dict of output arrays (all in mm/month unless noted).
    """
    n = len(P)
    S0   = S_maks / 2 if S0   is None else S0
    GWS0 = 50.0       if GWS0 is None else GWS0

    AET  = np.zeros(n)
    SM   = np.zeros(n)
    WS   = np.zeros(n)
    DRO  = np.zeros(n)
    Inf  = np.zeros(n)
    GWS  = np.zeros(n)
    BF   = np.zeros(n)
    Q_mm = np.zeros(n)

    SM_p = S0; GWS_p = GWS0
    for t in range(n):
        # 1. Actual ET — bounded by available water (soil + rain)
        aet = min(m * PET[t], P[t] + SM_p)
        AET[t] = aet

        # 2. Soil moisture balance
        d = P[t] - aet
        if d >= 0:
            sm_new = min(SM_p + d, S_maks)
            ws     = max(0.0, (SM_p + d) - S_maks)
        else:
            sm_new = max(0.0, SM_p + d)
            ws     = 0.0
        SM[t] = sm_new
        WS[t] = ws

        # 3. Partition water surplus
        dro = (1.0 - i_f) * ws
        inf = i_f * ws
        DRO[t] = dro; Inf[t] = inf

        # 4. Groundwater balance
        gws_new = k * GWS_p + inf
        bf      = (1.0 - k) * gws_new    # proportional withdrawal
        GWS[t]  = k * gws_new            # storage carried forward
        BF[t]   = bf

        Q_mm[t] = dro + bf
        SM_p  = sm_new
        GWS_p = GWS[t]

    return dict(AET=AET, SM=SM, WS=WS, DRO=DRO, Inf=Inf, GWS=GWS, BF=BF, Q_mm=Q_mm)

def mm_to_m3s(Q_mm, area_km2, days_in_month):
    """Convert mm/month → m³/s."""
    return Q_mm / 1000.0 * area_km2 * 1e6 / (days_in_month * 86400.0)


# ─── SCS-CN Event Model ───────────────────────────────────────────────────────

def scs_cn_runoff(P_mm, CN, ia_factor=0.2):
    S  = 25400.0 / CN - 254.0
    Ia = ia_factor * S
    if P_mm <= Ia: return 0.0
    return (P_mm - Ia)**2 / (P_mm - Ia + S)

def kt_interpolate(T_yr, Cs):
    """K_T table for Log Pearson III (Cs range -3.0 to +3.0)."""
    table = {
        -3.0: {2:-0.396,5:-1.180,10:-1.437,25:-1.643,50:-1.757,100:-1.864,200:-1.962},
        -1.0: {2: 0.069,5:-0.857,10:-1.128,25:-1.366,50:-1.492,100:-1.616,200:-1.733},
         0.0: {2: 0.000,5: 0.842,10: 1.282,25: 1.751,50: 2.054,100: 2.326,200: 2.576},
         0.1: {2:-0.017,5: 0.836,10: 1.270,25: 1.785,50: 2.107,100: 2.400,200: 2.670},
         1.0: {2:-0.164,5: 0.758,10: 1.340,25: 2.043,50: 2.542,100: 3.022,200: 3.489},
         2.0: {2:-0.307,5: 0.609,10: 1.302,25: 2.219,50: 2.912,100: 3.605,200: 4.298},
         3.0: {2:-0.396,5: 0.420,10: 1.180,25: 2.278,50: 3.152,100: 4.051,200: 4.970},
    }
    cs_keys = sorted(table.keys())
    T_vals  = [2, 5, 10, 25, 50, 100, 200]
    if T_yr not in T_vals: T_yr = min(T_vals, key=lambda t: abs(t - T_yr))
    cs_lo = max([c for c in cs_keys if c <= Cs], default=cs_keys[0])
    cs_hi = min([c for c in cs_keys if c >= Cs], default=cs_keys[-1])
    if cs_lo == cs_hi: return table[cs_lo][T_yr]
    frac = (Cs - cs_lo) / (cs_hi - cs_lo)
    return table[cs_lo][T_yr] + frac * (table[cs_hi][T_yr] - table[cs_lo][T_yr])

def design_rainfall(log_xr, log_sd, log_cs, T_yr, ARF=1.0):
    """Log Pearson III design rainfall (mm)."""
    K = kt_interpolate(T_yr, log_cs)
    return 10.0 ** (log_xr + K * log_sd) * ARF

def mononobe_distribute(R24, n_jam=8):
    """Alternating Block Method hourly distribution.
    Full R24 distributed over n_jam hours: cumR(t) = R24*(t/n_jam)^(1/3).
    """
    hours    = np.arange(1, n_jam + 1)
    cumR     = R24 * (hours / n_jam) ** (1.0 / 3.0)
    delta    = np.diff(cumR, prepend=0.0)     # incremental hourly rainfall (decreasing)
    sorted_d = np.sort(delta)[::-1]           # largest first

    out      = np.zeros(n_jam)
    peak_idx = n_jam // 2                     # e.g. index 4 (hour 5) for n_jam=8

    # Build position list: peak, then alternate left/right outward
    positions = [peak_idx]
    left, right = peak_idx - 1, peak_idx + 1
    while len(positions) < n_jam:
        if left >= 0:
            positions.append(left); left -= 1
        if right < n_jam:
            positions.append(right); right += 1

    for pos, val in zip(positions, sorted_d):
        out[pos] = val
    return out

def hss_scs_uh(A_km2, Tc_hr, dt_hr=1.0):
    """Build SCS Synthetic Unit Hydrograph ordinates."""
    tp = dt_hr / 2.0 + 0.6 * Tc_hr
    T0 = 2.67 * tp
    qp = 0.2083 * A_km2 / tp
    n_steps = int(np.ceil(T0 / dt_hr)) + 2
    t = np.arange(n_steps) * dt_hr
    uh = np.zeros(n_steps)
    for i, ti in enumerate(t):
        if ti <= tp:
            uh[i] = qp * (ti / tp) ** 2.0
        elif ti <= T0:
            uh[i] = qp * (1.0 - (ti - tp) / (T0 - tp)) ** 1.5
    return t, uh, tp, qp

def convolve_hydrograph(eff_rain, uh):
    n_r, n_u = len(eff_rain), len(uh)
    Q = np.zeros(n_r + n_u - 1)
    for i, p in enumerate(eff_rain):
        Q[i:i + n_u] += p * uh
    return Q

def scs_event_hydrograph(R24, CN, A_km2, Tc_hr, ia_factor=0.2, n_jam=8, dt_hr=1.0):
    """Full SCS-CN event model: rain -> hydrograph.
    SCS-CN applied to cumulative rainfall then differenced for incremental eff rain.
    """
    rain_h   = mononobe_distribute(R24, n_jam)
    cum_rain = np.cumsum(rain_h)
    cum_eff  = np.array([scs_cn_runoff(p, CN, ia_factor) for p in cum_rain])
    eff_h    = np.maximum(np.diff(cum_eff, prepend=0.0), 0.0)
    t_uh, uh, tp, qp = hss_scs_uh(A_km2, Tc_hr, dt_hr)
    Q   = convolve_hydrograph(eff_h, uh)
    t_Q = np.arange(len(Q)) * dt_hr
    return t_Q, Q, eff_h, rain_h, tp, qp

def manning_Q(TMA_m, B_m=31.1, S_slope=0.005, n_mann=0.035, side_z=2.0):
    """Trapezoidal channel — Manning's equation → discharge (m³/s)."""
    h = TMA_m
    A_x = (B_m + side_z * h) * h
    P   = B_m + 2 * h * np.sqrt(1 + side_z**2)
    R   = A_x / P if P > 0 else 0
    return (1.0 / n_mann) * A_x * R**(2/3) * S_slope**0.5 if R > 0 else 0.0


# =============================================================================
#  SAMPLE / DEFAULT DATA
# =============================================================================

def make_sample_monthly():
    """36-year monthly rainfall/PET/observed-Q for a humid tropical watershed."""
    np.random.seed(42)
    months = pd.date_range("1986-01", periods=432, freq="MS")
    # seasonal pattern: wet Nov-Mar, dry Jun-Sep
    month_idx = np.tile(np.arange(1, 13), 36)
    wet_mask  = np.isin(month_idx, [11, 12, 1, 2, 3])
    dry_mask  = np.isin(month_idx, [6, 7, 8, 9])
    base_P    = np.where(wet_mask, 280, np.where(dry_mask, 65, 160))
    P  = np.maximum(0, base_P + np.random.normal(0, 40, 432))
    base_PET  = np.where(wet_mask, 100, np.where(dry_mask, 140, 115))
    PET = base_PET + np.random.normal(0, 8, 432)
    # "true" observed Q using mock params (m=0.75, if=0.4, k=0.7, Smaks=200)
    res = mock_model(P, PET, m=0.75, i_f=0.40, k=0.70, S_maks=200)
    Q_m3s = mm_to_m3s(res["Q_mm"], area_km2=132.999,
                       days_in_month=np.tile([31,28,31,30,31,30,31,31,30,31,30,31], 36))
    Q_obs = np.maximum(0, Q_m3s * (1 + np.random.normal(0, 0.07, 432)))
    df = pd.DataFrame({"Tahun": months.year, "Bulan": months.month,
                        "P_mm": P.round(1), "PET_mm": PET.round(1),
                        "Q_obs_m3s": Q_obs.round(3)})
    return df

PAMALUAN = dict(
    A_km2     = 132.999,
    L_km      = 34.13,
    S_slope   = 0.00790,
    Tc_hr     = 6.48,
    CN        = 65.73,
    log_xr    = 1.986264,
    log_sd    = 0.152252,
    log_cs    = 0.043463,
    ARF       = 0.8567,
    Q_obs_m3s = 237.20,    # Banjir 30 Des 2021 → Manning (Q_ch=140.23 + Q_fp=96.97)
    TMA_m     = 1.0,       # flood height above bankfull
    ws_name   = "Pamaluan Sub Basin",
    ia_factor = 0.20,
    storm_dur = 8,
)

DAYS_PER_MONTH = np.tile([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 50)


# =============================================================================
#  SESSION STATE INIT
# =============================================================================

def ss_init():
    defaults = dict(
        page="🏠 Beranda",
        monthly_df=None,
        das_params=PAMALUAN.copy(),
        mock_calibrated=False,
        mock_params=dict(m=0.75, i_f=0.40, k=0.70, S_maks=200.0),
        mock_metrics=None,
        scs_calibrated=False,
        scs_params=dict(CN=65.73, ia_factor=0.20),
        scs_T=10,
        scs_metrics=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

ss_init()


# =============================================================================
#  SIDEBAR NAVIGATION
# =============================================================================

with st.sidebar:
    st.markdown("## 🌊 **Flood Prediction**")
    st.markdown("---")
    _PAGES = ["🏠 Home", "📥 Input Data", "🏗️ HEC-HMS", "⚡ SCS-CN Model",
              "📐 Manning Q_obs", "📊 Results & Export"]
    page = st.radio(
        "Navigation:",
        _PAGES,
        index=_PAGES.index(
            st.session_state.page if st.session_state.page in _PAGES else "🏠 Home"),
        key="nav_radio",
    )
    st.session_state.page = page
    st.markdown("---")
    # ── Active Basin — only show if data has been loaded ─────────────────────
    das = st.session_state.das_params
    _data_loaded = das.get("A_km2", 0) > 0
    if _data_loaded:
        st.markdown("**Active Basin:**")
        st.markdown(f"A = **{das['A_km2']} km²**")
        st.markdown(f"Tc = **{das['Tc_hr']} hr**")
        st.markdown(f"CN = **{das['CN']}**")
        st.markdown("---")


# =============================================================================
#  HELPER UI
# =============================================================================

def header(title, subtitle=""):
    sub = f"<p style='margin:0;font-size:0.95rem;opacity:0.85'>{subtitle}</p>" if subtitle else ""
    st.markdown(f"<div class='block-header'><h2 style='margin:0'>{title}</h2>{sub}</div>",
                unsafe_allow_html=True)

def metric_row(label, value, unit="", css="metric-box"):
    st.markdown(f"<div class='{css}'><b>{label}</b>: {value} {unit}</div>",
                unsafe_allow_html=True)

def show_metrics_bar(m_dict):
    g1, g2, g3, g4 = st.columns(4)
    nse_v = m_dict.get("NSE", -999)
    kge_v = m_dict.get("KGE", -999)
    css_n, label_n = metric_grade(nse_v)
    css_k, _       = metric_grade(kge_v)
    g1.markdown(f"<div class='metric-box {css_n}'><b>NSE</b><br><span style='font-size:1.5rem'>{nse_v:.3f}</span><br><small>{label_n}</small></div>", unsafe_allow_html=True)
    g2.markdown(f"<div class='metric-box {css_k}'><b>KGE</b><br><span style='font-size:1.5rem'>{kge_v:.3f}</span></div>", unsafe_allow_html=True)
    g3.markdown(f"<div class='metric-box'><b>RMSE</b><br><span style='font-size:1.5rem'>{m_dict.get('RMSE',0):.3f}</span> m³/s</div>", unsafe_allow_html=True)
    g4.markdown(f"<div class='metric-box'><b>PBIAS</b><br><span style='font-size:1.5rem'>{m_dict.get('PBIAS',0):.1f}</span> %</div>", unsafe_allow_html=True)


# =============================================================================
#  PAGE: BERANDA
# =============================================================================

if page == "🏠 Home":
    header("🌊 Flood Prediction using Design Rainfall",
           "Enter your watershed data below → click Run → get design flood discharge Q (m³/s)")

    st.markdown("""
Fill in the three steps below. Each field has a **tooltip** — hover over the label to see what to enter.
Fields are pre-filled with **Pamaluan Sub Basin** (East Kalimantan) as a worked example.
Change any value to your own watershed and click **Run Analysis**.
    """)

    if st.button("📥 Load Pamaluan Example Data (reset all fields)",
                 help="Fill all fields with the Pamaluan Sub Basin dataset"):
        st.session_state["qs_loaded"] = True
        st.session_state.pop("qs_run", None)
        st.rerun()

    qs = st.session_state.get("qs_loaded", True)

    st.markdown("---")
    # ═══════════════════════════════════════════════════════════════
    # STEP 1 — WATERSHED PARAMETERS
    # ═══════════════════════════════════════════════════════════════
    st.markdown("### 📍 Step 1 — Watershed Parameters")

    col1, col2, col3 = st.columns(3)
    with col1:
        ws_name = st.text_input(
            "Watershed / Basin Name",
            value="Pamaluan Sub Basin" if qs else "",
            help="Name of your watershed for the report. Example: 'Ciliwung Upper Basin'")
        A_km2 = st.number_input(
            "Catchment Area  A  (km²)",
            value=132.999 if qs else 100.0,
            min_value=0.1, step=0.001, format="%.3f",
            help="Total drainage area in km². Measure from DEM or topographic map using GIS. "
                 "Pamaluan = 132.999 km².")
    with col2:
        L_km = st.number_input(
            "Main Channel Length  L  (km)",
            value=34.13 if qs else 10.0,
            min_value=0.1, step=0.01,
            help="Length of the longest flow path from watershed divide to outlet, in km. "
                 "Trace using DEM or topo map. Pamaluan = 34.13 km.")
        So = st.number_input(
            "Channel Slope  S₀  (m/m)",
            value=0.00790 if qs else 0.005,
            min_value=0.0001, step=0.00001, format="%.5f",
            help="Average main-channel slope = (elevation_upstream - elevation_outlet) / channel_length. "
                 "Compute from DEM. Pamaluan = 0.00790 m/m.")
    with col3:
        CN = st.number_input(
            "Composite Curve Number  CN",
            value=65.73 if qs else 70.0,
            min_value=30.0, max_value=98.0, step=0.01,
            help="SCS-CN represents soil type + land use. Higher CN = more runoff.\n"
                 "Typical values: Dense forest=45, Mixed forest=60, "
                 "Agriculture=72, Settlements=82, Urban=90. "
                 "Weighted average from land-use map. Pamaluan = 65.73.")
        ARF = st.number_input(
            "Areal Reduction Factor  ARF",
            value=0.8567 if qs else 1.0,
            min_value=0.50, max_value=1.0, step=0.001, format="%.4f",
            help="Reduces point rainfall to basin-average rainfall. "
                 "Use 1.0 for small basins (< 50 km²). "
                 "For larger basins compute from isohyet or use: ARF = 1 - 0.048·A^0.36. "
                 "Pamaluan = 0.8567.")
        ia_factor = st.number_input(
            "Initial Abstraction factor  λ  (Ia = λ × S)",
            value=0.20 if qs else 0.20,
            min_value=0.05, max_value=0.30, step=0.01,
            help="Fraction of potential retention S lost before runoff starts. "
                 "USDA default = 0.20. Indonesian studies often use 0.10–0.15. "
                 "Lower λ = more runoff for same rainfall.")

    # Auto-compute Tc
    Tc_min_calc = 0.0195 * (L_km * 1000) ** 0.77 * So ** (-0.385)
    Tc_hr_calc  = round(Tc_min_calc / 60.0, 2)
    storm_dur   = max(8, int(np.ceil(Tc_hr_calc)))

    st.info(
        f"⏱️ **Time of Concentration Tc = {Tc_hr_calc} hr** — auto-computed from "
        f"L = {L_km} km and S₀ = {So} using Kirpich (1940): "
        f"Tc = 0.0195 × L^0.77 × S^(−0.385).  "
        f"Storm duration (ABM) set to **{storm_dur} hr** (smallest integer ≥ Tc)."
    )

    # ═══════════════════════════════════════════════════════════════
    # STEP 2 — RAINFALL DATA
    # ═══════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 🌧️ Step 2 — Annual Maximum Rainfall Data")
    st.caption(
        "Provide your annual maximum 24-hr rainfall series. "
        "The app will fit a **Log Pearson Type III (LP3)** distribution automatically.")

    input_mode = st.radio(
        "How do you want to enter rainfall data?",
        ["📋 Type / paste annual maximum R24 data  (recommended — easiest)",
         "🔢 I already have LP3 statistics (Log Mean, Log Sd, Log Cs)"],
        horizontal=True,
        help="Option 1: just enter one value per year. "
             "Option 2: if you already ran frequency analysis elsewhere.")

    if "Type" in input_mode or "paste" in input_mode:
        st.markdown(
            "Enter each year and its **annual maximum 24-hr rainfall** (mm). "
            "You can add or delete rows. Minimum 3 years required.")

        default_rain_df = pd.DataFrame({
            "Year": list(range(1986, 2022)),
            "R24 max (mm)": [
                108, 95, 142, 118,  87, 156, 103, 134,  98, 167,
                112, 79, 189, 144,  96, 131, 105, 158,  88, 173,
                117, 92, 146, 121,  99, 163, 109, 138,  93, 177,
                115, 84, 194, 148, 101, 136
            ],
        }) if qs else pd.DataFrame({
            "Year":        [2020, 2021, 2022],
            "R24 max (mm)":[100.0, 120.0, 110.0],
        })

        df_rain_input = st.data_editor(
            default_rain_df, num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "Year":         st.column_config.NumberColumn(
                    "Year", min_value=1900, max_value=2100, step=1),
                "R24 max (mm)": st.column_config.NumberColumn(
                    "R24 max (mm)", min_value=1.0, format="%.1f",
                    help="Largest single-day or 24-hr rainfall recorded that year (mm)."),
            })

        rain_vals = df_rain_input["R24 max (mm)"].dropna().values
        rain_vals = rain_vals[rain_vals > 0]
        n_r = len(rain_vals)
        if n_r >= 3:
            log_r  = np.log10(rain_vals)
            log_xr = float(log_r.mean())
            log_sd = float(log_r.std(ddof=1))
            if log_sd > 0:
                log_cs = float(
                    n_r * np.sum((log_r - log_xr) ** 3) /
                    ((n_r - 1) * (n_r - 2) * log_sd ** 3))
            else:
                log_cs = 0.0
            st.success(
                f"✅ LP3 statistics from {n_r} years of data —  "
                f"Log Mean = **{log_xr:.4f}**  |  "
                f"Log Sd = **{log_sd:.4f}**  |  "
                f"Skew Cs = **{log_cs:.4f}**")
        else:
            st.warning("⚠️ Please enter at least 3 years of data.")
            log_xr, log_sd, log_cs = 1.9863, 0.1523, 0.0435

    else:
        st.markdown("Enter the LP3 parameters (from your frequency analysis software):")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            log_xr = st.number_input(
                "Log Mean  X̄ (log₁₀)",
                value=1.9863 if qs else 2.0, format="%.4f",
                help="Mean of log₁₀(R24). For Pamaluan: 1.9863 "
                     "(corresponds to mean R24 ≈ 96.9 mm).")
        with rc2:
            log_sd = st.number_input(
                "Log Std Dev  Sd (log₁₀)",
                value=0.1523 if qs else 0.15, format="%.4f",
                help="Standard deviation of log₁₀(R24). Pamaluan: 0.1523.")
        with rc3:
            log_cs = st.number_input(
                "Log Skew  Cs",
                value=0.0435 if qs else 0.0, format="%.4f",
                help="Coefficient of skewness. Pamaluan: 0.0435. "
                     "Use 0 if unknown (assumes symmetric log-normal).")

    # ═══════════════════════════════════════════════════════════════
    # RUN BUTTON
    # ═══════════════════════════════════════════════════════════════
    st.markdown("---")
    run_clicked = st.button(
        "▶  Run Design Flood Analysis",
        type="primary", use_container_width=True,
        help="Compute design rainfall and peak discharge for T = 2, 5, 10, 25, 50, 100, 200 years")

    if run_clicked:
        st.session_state["qs_run"] = {
            "ws_name": ws_name, "A_km2": A_km2, "L_km": L_km, "So": So,
            "Tc_hr": Tc_hr_calc, "storm_dur": storm_dur,
            "CN": CN, "ARF": ARF, "ia_factor": ia_factor,
            "log_xr": log_xr, "log_sd": log_sd, "log_cs": log_cs,
        }
        # Propagate to das_params so all pages use live values
        st.session_state.das_params.update({
            "ws_name": ws_name, "A_km2": A_km2, "L_km": L_km,
            "S_slope": So, "Tc_hr": Tc_hr_calc,
            "CN": CN, "ARF": ARF, "ia_factor": ia_factor,
            "storm_dur": storm_dur,
            "log_xr": log_xr, "log_sd": log_sd, "log_cs": log_cs,
        })
        st.session_state.scs_params.update(CN=CN, ia_factor=ia_factor)
        st.session_state.pop("live_flood_results", None)  # force recompute

    # auto-show with default params on first visit
    run_params = st.session_state.get("qs_run", None)
    if run_params is None and qs:
        run_params = {
            "ws_name": "Pamaluan Sub Basin", "A_km2": 132.999,
            "L_km": 34.13, "So": 0.00790,
            "Tc_hr": 6.48, "storm_dur": 8,
            "CN": 65.73, "ARF": 0.8567, "ia_factor": 0.20,
            "log_xr": 1.9863, "log_sd": 0.1523, "log_cs": 0.0435,
        }

    # ═══════════════════════════════════════════════════════════════
    # STEP 3 — RESULTS
    # ═══════════════════════════════════════════════════════════════
    if run_params:
        st.markdown("---")
        st.markdown(f"### 📊 Step 3 — Results: **{run_params['ws_name']}**")

        T_LIST_QS = [2, 5, 10, 25, 50, 100, 200]
        rows_qs = []
        for T in T_LIST_QS:
            R24 = design_rainfall(
                run_params["log_xr"], run_params["log_sd"],
                run_params["log_cs"], T, run_params["ARF"])
            _, Q_h, eff_h, _, tp_h, _ = scs_event_hydrograph(
                R24, run_params["CN"], run_params["A_km2"],
                run_params["Tc_hr"], run_params["ia_factor"],
                n_jam=run_params["storm_dur"])
            rows_qs.append({
                "Return Period T (yr)":       T,
                "Design Rainfall R24 (mm)":   round(R24, 2),
                "Effective Rainfall Pe (mm)": round(float(eff_h.sum()), 2),
                "Peak Discharge Qp (m³/s)":  round(float(Q_h.max()), 2),
                "Time to Peak Tp (hr)":       round(float(tp_h), 1),
            })
        df_qs = pd.DataFrame(rows_qs)

        qm1, qm2, qm3, qm4 = st.columns(4)
        qm1.metric("Qp  T = 2 yr",   f"{df_qs.iloc[0]['Peak Discharge Qp (m³/s)']:.1f} m³/s")
        qm2.metric("Qp  T = 10 yr",  f"{df_qs.iloc[2]['Peak Discharge Qp (m³/s)']:.1f} m³/s")
        qm3.metric("Qp  T = 50 yr",  f"{df_qs.iloc[4]['Peak Discharge Qp (m³/s)']:.1f} m³/s")
        qm4.metric("Qp  T = 100 yr", f"{df_qs.iloc[5]['Peak Discharge Qp (m³/s)']:.1f} m³/s")

        st.dataframe(df_qs, use_container_width=True, hide_index=True)

        fig_qs = go.Figure()
        fig_qs.add_trace(go.Bar(
            x=[f"T={t} yr" for t in T_LIST_QS],
            y=df_qs["Peak Discharge Qp (m³/s)"].tolist(),
            marker_color=["#A8C4E0","#A8C4E0","#5BA3D9","#5BA3D9","#F59E0B","#EF4444","#EF4444"],
            text=[f"{q:.0f}" for q in df_qs["Peak Discharge Qp (m³/s)"]],
            textposition="outside",
        ))
        fig_qs.add_trace(go.Scatter(
            x=[f"T={t} yr" for t in T_LIST_QS],
            y=df_qs["Peak Discharge Qp (m³/s)"].tolist(),
            mode="lines+markers",
            line=dict(color="#1F3864", width=1.5, dash="dot"),
            marker=dict(size=6),
            showlegend=False,
        ))
        fig_qs.update_layout(
            title=f"Design Flood Discharge — {run_params['ws_name']}",
            xaxis_title="Return Period",
            yaxis_title="Peak Discharge Qp (m³/s)",
            height=380, margin=dict(t=50, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig_qs, use_container_width=True)

        with st.expander("📋 Input Parameters Summary", expanded=False):
            st.markdown(f"""
| Parameter | Value |
|---|---|
| Watershed | {run_params['ws_name']} |
| Area A | {run_params['A_km2']} km² |
| River Length L | {run_params['L_km']} km |
| Channel Slope S₀ | {run_params['So']} m/m |
| Tc (Kirpich) | {run_params['Tc_hr']} hr |
| Storm Duration | {run_params['storm_dur']} hr |
| Curve Number CN | {run_params['CN']} |
| ARF | {run_params['ARF']} |
| λ (Ia/S) | {run_params['ia_factor']} |
| Log Mean (LP3) | {run_params['log_xr']:.4f} |
| Log Sd (LP3) | {run_params['log_sd']:.4f} |
| Log Cs (LP3) | {run_params['log_cs']:.4f} |
            """)

        buf_qs = io.BytesIO()
        df_qs.to_excel(buf_qs, index=False)
        st.download_button(
            "⬇️  Download Results (Excel)",
            buf_qs.getvalue(),
            f"DesignFlood_{run_params['ws_name'].replace(' ','_')}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


# =============================================================================
#  PAGE: INPUT DATA
# =============================================================================

elif page == "📥 Input Data":
    header("📥 Input Data", "Upload data DAS atau gunakan data sample Pamaluan Sub Basin")

    tab1, tab2 = st.tabs(["🗂️ Watershed Parameters", "📊 Rainfall & Monthly Data"])

    with tab1:
        st.markdown("#### Parameter Watershed (DAS)")
        c1, c2 = st.columns(2)
        with c1:
            A    = st.number_input("Catchment Area — A (km²)", 0.1, 10000.0, st.session_state.das_params["A_km2"], 0.001)
            L    = st.number_input("River Length — L (km)", 0.1, 500.0, st.session_state.das_params["L_km"], 0.01)
            S    = st.number_input("Channel Slope — S (m/m)", 0.00001, 0.5, st.session_state.das_params["S_slope"], format="%.5f")
            Tc   = st.number_input("Time of Concentration — Tc (hr)", 0.1, 72.0, st.session_state.das_params["Tc_hr"], 0.01)
        with c2:
            CN_i = st.number_input("CN Komposit (awal)", 40.0, 98.0, st.session_state.das_params["CN"], 0.1)
            ARF  = st.number_input("ARF (Area Reduction Factor)", 0.5, 1.0, st.session_state.das_params["ARF"], 0.001)
            Q_obs_val = st.number_input("Q_obs lapangan (m³/s) — untuk validasi", 0.0, 5000.0, st.session_state.das_params["Q_obs_m3s"], 0.01)
            TMA  = st.number_input("Flood stage TMA (m above bankfull)", 0.0, 10.0, st.session_state.das_params["TMA_m"], 0.01)

        st.markdown("#### Rainfall Statistics (Log Pearson Type III)")
        c3, c4, c5 = st.columns(3)
        lxr = c3.number_input("Log X̄ (Log Xr)", 1.0, 3.0, st.session_state.das_params["log_xr"], 0.000001, format="%.6f")
        lsd = c4.number_input("Log Sd", 0.01, 1.0, st.session_state.das_params["log_sd"], 0.000001, format="%.6f")
        lcs = c5.number_input("Log Cs (Skewness)", -3.0, 3.0, st.session_state.das_params["log_cs"], 0.001, format="%.6f")

        if st.button("💾 Simpan Watershed Parameters", type="primary"):
            st.session_state.das_params.update(
                A_km2=A, L_km=L, S_slope=S, Tc_hr=Tc,
                CN=CN_i, ARF=ARF, Q_obs_m3s=Q_obs_val, TMA_m=TMA,
                log_xr=lxr, log_sd=lsd, log_cs=lcs,
            )
            st.success("Watershed Parameters tersimpan!")

    with tab2:
        st.markdown("#### Upload atau Generate Data Bulanan")
        col_up, col_gen = st.columns(2)

        with col_up:
            st.markdown("**Upload file CSV/Excel** (kolom: `Tahun`, `Bulan`, `P_mm`, `PET_mm`, `Q_obs_m3s`)")
            uploaded = st.file_uploader("Upload data bulanan", type=["csv", "xlsx"])
            if uploaded:
                try:
                    if uploaded.name.endswith(".csv"):
                        df_up = pd.read_csv(uploaded)
                    else:
                        df_up = pd.read_excel(uploaded)
                    req_cols = {"P_mm", "PET_mm"}
                    if req_cols.issubset(df_up.columns):
                        st.session_state.monthly_df = df_up
                        st.success(f"Upload sukses: {len(df_up)} baris data")
                        st.dataframe(df_up.head(12))
                    else:
                        st.error(f"Kolom wajib: {req_cols} tidak ditemukan")
                except Exception as e:
                    st.error(f"Error: {e}")

        with col_gen:
            st.markdown("**Generate data sample** — Synthetic 36-year Kalimantan humid-tropical watershed")
            st.markdown("Pre-loaded: Pamaluan Sub Basin (1986–2021), seasonal wet/dry pattern, n=432 bulan")
            if st.button("🔄 Generate / Reload Sample Data", use_container_width=True):
                st.session_state.monthly_df = make_sample_monthly()
                st.success("Sample data Pamaluan di-generate!")

        if st.session_state.monthly_df is not None:
            df = st.session_state.monthly_df
            st.markdown(f"**Data aktif:** {len(df)} baris · "
                        f"Bulan: {int(df['Bulan'].min())}–{int(df['Bulan'].max())} · "
                        f"P rata-rata: {df['P_mm'].mean():.1f} mm/bln")

            fig_data = go.Figure()
            fig_data.add_trace(go.Bar(name="Rainfall P (mm)", y=df["P_mm"].values, opacity=0.6,
                                      marker_color="#2E75B6"))
            if "Q_obs_m3s" in df.columns:
                fig_data.add_trace(go.Scatter(name="Q Observasi (m³/s)", y=df["Q_obs_m3s"].values,
                                              yaxis="y2", line=dict(color="#C00000", width=1.5)))
            fig_data.update_layout(
                title="Preview Data Bulanan", height=320,
                yaxis=dict(title="P (mm)"),
                yaxis2=dict(title="Q (m³/s)", overlaying="y", side="right"),
                legend=dict(orientation="h", y=-0.2),
                margin=dict(t=40, b=10),
            )
            st.plotly_chart(fig_data, use_container_width=True)
            st.markdown("**Format template untuk upload:**")
            template_df = pd.DataFrame({"Tahun": [1986]*3, "Bulan": [1,2,3],
                                         "P_mm": [150.0,200.0,180.0],
                                         "PET_mm": [110.0,105.0,108.0],
                                         "Q_obs_m3s": [5.2, 8.4, 6.1]})
            st.dataframe(template_df, use_container_width=True)
            buf = io.BytesIO()
            template_df.to_excel(buf, index=False)
            st.download_button("⬇️ Download Template Excel", buf.getvalue(),
                               "template_data_bulanan.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# =============================================================================
#  PAGE: MODEL MOCK
# =============================================================================

elif page == "🏗️ HEC-HMS":
    header("🏗️ Design Flood Discharge — SCS-SUH Calculator",
           "Live computation from your inputs | LP3 Design Rainfall → SCS-CN → SCS Unit Hydrograph")

    _tmpdir = tempfile.mkdtemp(prefix="hms_session_")
    das = st.session_state.das_params
    sp  = st.session_state.scs_params

    ia_factor_h = das.get("ia_factor", sp.get("ia_factor", 0.20))
    storm_dur_h = int(das.get("storm_dur", 8))
    CN_h        = das.get("CN", sp.get("CN", 65.73))
    Q_obs_h     = das.get("Q_obs_m3s", 237.20)
    ws_nm       = das.get("ws_name", "Watershed")

    # ── Info banner ──────────────────────────────────────────────────────────
    st.info(
        f"**Active watershed: {ws_nm}**  ·  "
        f"A={das.get('A_km2',132.999)} km²  ·  Tc={das.get('Tc_hr',6.48)} hr  ·  "
        f"CN={CN_h}  ·  Storm={storm_dur_h} hr  ·  ARF={das.get('ARF',0.8567)}  ·  λ={ia_factor_h}\n\n"
        "→ Go to 🏠 Home and click ▶ Run Analysis to use different watershed parameters."
    )

    # ── Live computation ─────────────────────────────────────────────────────
    T_LIST_H = [2, 5, 10, 25, 50, 100, 200]
    with st.spinner("Computing design flood for all return periods..."):
        LIVE_H = []
        for T in T_LIST_H:
            R24_h = design_rainfall(
                das.get("log_xr", 1.9863), das.get("log_sd", 0.1523),
                das.get("log_cs", 0.0435), T, das.get("ARF", 0.8567))
            t_Qh, Q_hh, eff_hh, rain_hh, tp_hh, qp_uh_h = scs_event_hydrograph(
                R24_h, CN_h, das.get("A_km2", 132.999),
                das.get("Tc_hr", 6.48), ia_factor_h, storm_dur_h)
            LIVE_H.append({
                "T (yr)":             T,
                "R24×ARF (mm)":       round(R24_h, 2),
                "Eff. Rain Pe (mm)":  round(float(eff_hh.sum()), 2),
                "Qp (m³/s)":          round(float(Q_hh.max()), 2),
                "Tp (hr)":            round(float(t_Qh[int(Q_hh.argmax())]), 1),
            })
    st.session_state["live_flood_results"] = LIVE_H

    df_live_h = pd.DataFrame(LIVE_H)
    T_vals_h  = [r["T (yr)"]    for r in LIVE_H]
    QP_vals_h = [r["Qp (m³/s)"] for r in LIVE_H]

    # Find best-match T vs Q_obs
    best_idx_h = int(np.argmin([abs(q - Q_obs_h) for q in QP_vals_h]))
    best_T_h   = T_vals_h[best_idx_h]
    best_Qp_h  = QP_vals_h[best_idx_h]
    best_err_h = abs(best_Qp_h - Q_obs_h) / Q_obs_h * 100 if Q_obs_h > 0 else 0

    # ── Metrics ──────────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Qp T={best_T_h} yr (m³/s)", f"{best_Qp_h:.2f}")
    m2.metric("Q_obs (m³/s)", f"{Q_obs_h:.2f}")
    m3.metric("Validation Error",
              f"{best_err_h:.1f}%",
              delta="< 5% ✅" if best_err_h < 5 else f"{best_err_h:.1f}%")
    m4.metric("Best Match", f"T = {best_T_h} yr",
              delta=f"Tp = {LIVE_H[best_idx_h]['Tp (hr)']} hr from storm start")

    st.markdown("---")

    # ── Results table ────────────────────────────────────────────────────────
    st.markdown("### 📋 Design Flood Results Table")
    st.caption(
        f"Method: SCS-CN (CN={CN_h}, AMC-II, λ={ia_factor_h}) · "
        f"SCS Unit Hydrograph · Mononobe + ABM ({storm_dur_h} hr storm)")
    df_h_disp = df_live_h.copy()
    df_h_disp["Note"] = [
        f"← Validation match (error {best_err_h:.1f}%)" if r["T (yr)"] == best_T_h else ""
        for _, r in df_h_disp.iterrows()
    ]
    st.dataframe(df_h_disp, use_container_width=True, hide_index=True)

    # ── Bar chart ────────────────────────────────────────────────────────────
    st.markdown("### 📊 Peak Discharge by Return Period")
    _bar_clrs = ["#A8C4E0","#A8C4E0","#5BA3D9","#5BA3D9","#F59E0B","#EF4444","#EF4444"]
    fig_hb = go.Figure()
    fig_hb.add_trace(go.Bar(
        x=[f"T={t} yr" for t in T_vals_h], y=QP_vals_h,
        marker_color=_bar_clrs,
        text=[f"{q:.0f}" for q in QP_vals_h], textposition="outside",
    ))
    if Q_obs_h > 0:
        fig_hb.add_hline(
            y=Q_obs_h, line=dict(color="#C00000", dash="dash", width=2),
            annotation_text=f"Q_obs = {Q_obs_h:.2f} m³/s",
            annotation_position="top left")
    fig_hb.update_layout(
        title=f"Peak Discharge — {ws_nm}",
        xaxis_title="Return Period", yaxis_title="Qp (m³/s)",
        height=400, margin=dict(t=50, b=10), showlegend=False)
    st.plotly_chart(fig_hb, use_container_width=True)

    # ── Flood frequency curve ────────────────────────────────────────────────
    fig_hf = go.Figure()
    fig_hf.add_trace(go.Scatter(
        x=T_vals_h, y=QP_vals_h, mode="lines+markers",
        line=dict(color="#2E75B6", width=2.5), marker=dict(size=9),
        name="SCS-SUH Qp"))
    if Q_obs_h > 0:
        fig_hf.add_hline(
            y=Q_obs_h, line=dict(color="#C00000", dash="dash", width=1.8),
            annotation_text=f"Q_obs = {Q_obs_h:.2f} m³/s (T≈{best_T_h} yr)")
    fig_hf.update_xaxes(type="log", title="Return Period T (years, log scale)")
    fig_hf.update_yaxes(title="Qp (m³/s)")
    fig_hf.update_layout(title="Flood Frequency Curve", height=360, margin=dict(t=50, b=10))
    st.plotly_chart(fig_hf, use_container_width=True)

    # ── Hyetograph ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🌧️ Design Storm Hyetograph — All Return Periods (Mononobe + ABM)")
    st.caption(
        f"Storm duration = {storm_dur_h} hr. "
        f"Largest rainfall block placed at hour {storm_dur_h//2 + 1} (ABM rule).")
    _hyet_clrs = ["#BDD7EE","#9DC3E6","#5BA3D9","#2E75B6","#F59E0B","#EF4444","#7B2D8B"]
    fig_hhyet = go.Figure()
    for idx_h2, row_h2 in enumerate(LIVE_H):
        rain_arr_h = mononobe_distribute(row_h2["R24×ARF (mm)"], n_jam=storm_dur_h)
        fig_hhyet.add_trace(go.Scatter(
            x=list(range(1, storm_dur_h+1)), y=rain_arr_h.tolist(),
            mode="lines+markers",
            name=f"T={row_h2['T (yr)']} yr  ({row_h2['R24×ARF (mm)']} mm)",
            line=dict(color=_hyet_clrs[idx_h2], width=2), marker=dict(size=6),
        ))
    fig_hhyet.update_layout(
        title="Mononobe + ABM Design Storm Hyetograph",
        xaxis=dict(title="Hour", tickvals=list(range(1, storm_dur_h+1))),
        yaxis=dict(title="Rainfall Intensity (mm/hr)"),
        legend=dict(orientation="h", y=-0.25),
        height=420, margin=dict(t=50, b=80))
    st.plotly_chart(fig_hhyet, use_container_width=True)

    # ── Parameter summary ────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("⚙️ Full Parameter Summary", expanded=False):
        pc1h, pc2h, pc3h = st.columns(3)
        with pc1h:
            st.markdown(f"""**Watershed Parameters**
| Parameter | Value |
|---|---|
| Name | {ws_nm} |
| Area A | {das.get('A_km2',132.999)} km² |
| Length L | {das.get('L_km',34.13)} km |
| Slope S₀ | {das.get('S_slope', das.get('So',0.00790))} m/m |
| Tc (Kirpich) | {das.get('Tc_hr',6.48)} hr |""")
        with pc2h:
            st.markdown(f"""**SCS Parameters**
| Parameter | Value |
|---|---|
| Composite CN | {CN_h} |
| λ (Ia/S) | {ia_factor_h} |
| Storm Duration | {storm_dur_h} hr |
| AMC | II (normal) |""")
        with pc3h:
            st.markdown(f"""**LP3 Statistics**
| Parameter | Value |
|---|---|
| Log Mean | {das.get('log_xr',1.9863):.4f} |
| Log Sd | {das.get('log_sd',0.1523):.4f} |
| Log Cs | {das.get('log_cs',0.0435):.4f} |
| ARF | {das.get('ARF',0.8567):.4f} |""")

    # ── Export ───────────────────────────────────────────────────────────────
    st.markdown("---")
    buf_lh = io.BytesIO()
    df_live_h.to_excel(buf_lh, index=False)
    st.download_button(
        "⬇️ Download Results (Excel)",
        buf_lh.getvalue(),
        f"DesignFlood_{ws_nm.replace(' ','_')}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True)

# =============================================================================
#  PAGE: MODEL SCS-CN
# =============================================================================

elif page == "⚡ SCS-CN Model":
    header("⚡ Model SCS-CN — Design Flood Hydrograph",
           "CN Calibration | SCS-SUH | Model Validation TMA 30 Desember 2021")

    das = st.session_state.das_params

    # ── Design Rainfall Table ─────────────────────────────────────────────────
    T_list = [2, 5, 10, 25, 50, 100, 200]
    R_list = [design_rainfall(das["log_xr"], das["log_sd"], das["log_cs"], T, das["ARF"])
              for T in T_list]
    df_rain = pd.DataFrame({"Kala Ulang T (tahun)": T_list, "R24 × ARF (mm)": [round(r,2) for r in R_list]})

    c_left, c_right = st.columns([1.5, 2])
    with c_left:
        st.markdown("#### 🌧️ Design Rainfall (Log Pearson Type III)")
        st.dataframe(df_rain, use_container_width=True, hide_index=True)

    with c_right:
        st.markdown("#### ⚙️ Parameter Model SCS-CN")
        T_sel    = st.select_slider("Select Return Period (years)", T_list,
                                    value=st.session_state.scs_T)
        CN_val   = st.slider("**CN Komposit**", 40.0, 98.0,
                              st.session_state.scs_params["CN"], 0.1,
                              help="CN = 65.73 dari tutupan lahan aktual SHP")
        ia_val   = st.slider("**λ — Ia / S factor**", 0.05, 0.30,
                              st.session_state.scs_params["ia_factor"], 0.01,
                              help="Default λ=0.2 (USDA); λ=0.05 sering lebih cocok untuk Indonesia")
        n_jam    = st.slider("Storm duration (hr)", 6, 24, 8)

        st.session_state.scs_T = T_sel
        st.session_state.scs_params.update(CN=CN_val, ia_factor=ia_val)

    # ── Run SCS Model ─────────────────────────────────────────────────────────
    idx_T = T_list.index(T_sel)
    R24   = R_list[idx_T]
    t_Q, Q_hydro, eff_h, rain_h, tp, qp_uh = scs_event_hydrograph(
        R24, CN_val, das["A_km2"], das["Tc_hr"], ia_val, n_jam)

    Qp_sim = float(Q_hydro.max())
    Q_obs_v = das["Q_obs_m3s"]
    err_pct = abs(Qp_sim - Q_obs_v) / Q_obs_v * 100 if Q_obs_v > 0 else 0

    # ── Metrics Row ───────────────────────────────────────────────────────────
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("R24 × ARF (mm)", f"{R24:.2f}")
    mc2.metric("Qp Simulasi (m³/s)", f"{Qp_sim:.2f}")
    mc3.metric("Qp Observasi (m³/s)", f"{Q_obs_v:.2f}")
    err_css = "normal" if err_pct < 10 else "inverse"
    mc4.metric("Error Qp (%)", f"{err_pct:.1f}%", delta=f"{'OK' if err_pct<10 else 'Calibration needed'}",
               delta_color=err_css)
    mc5.metric("CN Efektif", f"{CN_val:.1f}", delta=f"S = {25400/CN_val-254:.1f} mm")

    # ── Hydrograph Chart ──────────────────────────────────────────────────────
    fig_hyd = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.35, 0.65],
                            subplot_titles=[f"Effective Rainfall Distribution — T={T_sel} yr",
                                            f"Design Flood Hydrograph — T={T_sel} yr"])

    t_rain = np.arange(n_jam)
    fig_hyd.add_trace(go.Bar(x=t_rain, y=rain_h, name="Total Rainfall (mm)",
                             marker_color="rgba(46,117,182,0.4)"), row=1, col=1)
    fig_hyd.add_trace(go.Bar(x=t_rain, y=eff_h, name="Effective Rainfall (mm)",
                             marker_color="rgba(192,0,0,0.7)"), row=1, col=1)
    fig_hyd.add_trace(go.Scatter(x=t_Q, y=Q_hydro,
                                 name=f"Hidrograf T={T_sel}yr",
                                 line=dict(color="#2E75B6", width=2.5),
                                 fill="tozeroy", fillcolor="rgba(46,117,182,0.15)"), row=2, col=1)
    fig_hyd.add_hline(y=Q_obs_v, row=2, col=1,
                      line=dict(color="#C00000", dash="dash", width=1.5),
                      annotation_text=f"Q_obs TMA (30/12/21) = {Q_obs_v:.1f} m³/s",
                      annotation_position="top right")
    fig_hyd.add_annotation(x=t_Q[Q_hydro.argmax()], y=Qp_sim,
                            text=f"Qp = {Qp_sim:.1f} m³/s",
                            showarrow=True, arrowhead=2, ax=40, ay=-30, row=2, col=1)
    fig_hyd.update_xaxes(title_text="Time (hr)", row=2, col=1)
    fig_hyd.update_yaxes(title_text="P efektif (mm)", row=1, col=1)
    fig_hyd.update_yaxes(title_text="Q (m³/s)", row=2, col=1)
    fig_hyd.update_layout(height=520, margin=dict(t=50, b=10),
                          legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig_hyd, use_container_width=True)

    # ── Return Period Comparison ───────────────────────────────────────────────
    with st.expander("📊 Peak Discharge — All Return Periods"):
        qp_rows = []
        for T, R in zip(T_list, R_list):
            _, Q_h, _, _, _, _ = scs_event_hydrograph(R, CN_val, das["A_km2"], das["Tc_hr"], ia_val, n_jam)
            qp_rows.append({"T (tahun)": T, "R24×ARF (mm)": round(R, 2),
                             "Qp (m³/s)": round(Q_h.max(), 2)})
        df_qp = pd.DataFrame(qp_rows)
        diffs = abs(df_qp["Qp (m³/s)"] - Q_obs_v)
        closest_T = df_qp.loc[diffs.idxmin(), "T (tahun)"]
        df_qp["Keterangan"] = df_qp["T (tahun)"].apply(
            lambda t: f"← Q_obs setara (error {diffs[T_list.index(t)]:.1f} m³/s)"
            if t == closest_T else "")
        st.dataframe(df_qp, use_container_width=True, hide_index=True)
        st.success(f"Dec 30 2021 flood equivalent to return period **T ≈ {closest_T} yr** (CN={CN_val:.1f})")

    # ── Manning Validation ────────────────────────────────────────────────────
    with st.expander("🌊 Manning Validation — Stage → Discharge"):
        mc_1, mc_2, mc_3 = st.columns(3)
        B_m = mc_1.number_input("Lebar dasar B (m)", 5.0, 200.0, 31.1, 0.1)
        S_s = mc_2.number_input("Channel Slope S (m/m)", 0.0001, 0.05, 0.005, 0.0001, format="%.4f")
        n_m = mc_3.number_input("Manning n", 0.010, 0.080, 0.035, 0.001, format="%.3f")
        z_m = mc_1.number_input("Kemiringan tebing (z:1)", 0.5, 5.0, 2.0, 0.1)
        TMA_test = mc_2.number_input("TMA lapangan (m di atas bankfull)", 0.1, 5.0, das["TMA_m"], 0.05)

        Q_manning = manning_Q(TMA_test, B_m, S_s, n_m, z_m)
        mc_3.metric("Q Manning (m³/s)", f"{Q_manning:.2f}")
        if st.button("💾 Update Q_obs dari Manning"):
            st.session_state.das_params["Q_obs_m3s"] = round(Q_manning, 2)
            st.session_state.das_params["TMA_m"]     = TMA_test
            st.success(f"Q_obs diupdate: {Q_manning:.2f} m³/s")

    # ── Auto Calibrate CN ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🤖 Auto CN Calibration")
    calib_c1, calib_c2 = st.columns([2, 1])
    with calib_c2:
        CN_lo, CN_hi = st.slider("Rentang CN kalibrasi", 40.0, 98.0, (50.0, 90.0), 0.5)
        ia_lo, ia_hi = st.slider("Rentang λ (Ia/S)", 0.05, 0.30, (0.05, 0.25), 0.01)
        calib_T_list = st.multiselect("Calibrate against return period:", T_list, default=[T_sel])

    with calib_c1:
        if st.button("▶️ Run Auto CN Calibration", type="primary", use_container_width=True):
            Q_target = das["Q_obs_m3s"]

            def obj_cn(params):
                cn_c, ia_c = params
                errors = []
                for T_c in (calib_T_list or [T_sel]):
                    R_c = design_rainfall(das["log_xr"], das["log_sd"], das["log_cs"], T_c, das["ARF"])
                    _, Q_c, _, _, _, _ = scs_event_hydrograph(
                        R_c, cn_c, das["A_km2"], das["Tc_hr"], ia_c, n_jam)
                    errors.append((Q_c.max() - Q_target)**2)
                return sum(errors)

            with st.spinner("Calibrating CN..."):
                res_cn = differential_evolution(obj_cn, [(CN_lo, CN_hi), (ia_lo, ia_hi)],
                                                maxiter=300, seed=42, tol=1e-8,
                                                workers=1, polish=True)
                CN_opt, ia_opt = res_cn.x
                st.session_state.scs_params = dict(CN=round(CN_opt, 2), ia_factor=round(ia_opt, 4))
                st.session_state.scs_calibrated = True

            _, Q_opt_h, _, _, _, _ = scs_event_hydrograph(
                R_list[T_list.index(T_sel)], CN_opt, das["A_km2"], das["Tc_hr"], ia_opt, n_jam)
            Qp_opt = Q_opt_h.max()

            st.success("✅ CN Calibration complete!")
            r1, r2, r3 = st.columns(3)
            r1.metric("CN Terkalibrasi", f"{CN_opt:.2f}", delta=f"Δ = {CN_opt - das['CN']:+.2f} dari awal")
            r2.metric("λ (Ia/S) Terkalibrasi", f"{ia_opt:.4f}")
            r3.metric("Error Qp", f"{abs(Qp_opt - Q_target)/Q_target*100:.2f}%")
            m_dict_cn = dict(NSE=-999, KGE=-999,
                             RMSE=abs(Qp_opt - Q_target),
                             PBIAS=pbias([Q_target], [Qp_opt]))
            st.session_state.scs_metrics = m_dict_cn


# =============================================================================
#  PAGE: MANNING Q_OBS CALCULATOR
# =============================================================================

elif page == "📐 Manning Q_obs":
    import tempfile as _tf2
    _tmpdir_mn = _tf2.mkdtemp(prefix="manning_session_")

    header("📐 Manning Q_obs — Observed Discharge Calculator",
           "Composite Manning: Channel (cross-section survey) + Floodplain | Validasi HEC-HMS")

    st.markdown("""
Manning's equation digunakan untuk mengkonversi **TMA (water surface level)** hasil
field observations into discharge Q_obs. The **composite** method is used because flood flow occupies two zones: the **main channel** and the **floodplain**.

$$Q_{total} = Q_{ch} + Q_{fp} = \\frac{1}{n_{ch}} A_{ch} R_{ch}^{2/3} S_0^{1/2} +
\\frac{1}{n_{fp}} A_{fp} R_{fp}^{2/3} S_0^{1/2}$$
    """)

    st.markdown("---")
    col_ch, col_fp = st.columns(2)

    # ── A. CHANNEL SECTION ────────────────────────────────────────────────────
    with col_ch:
        st.markdown("### 🌊 A. Channel Cross-Section")
        st.markdown("*Cross-section L-23 — Pamaluan River*")

        wse_ch = st.number_input("WSE — Water Surface Elevation (m)", value=2.95, step=0.01, format="%.3f")
        n_ch   = st.number_input("Manning n — channel", value=0.035, step=0.001, format="%.3f",
                                  help="Vegetated river channel")
        So     = st.number_input("Channel slope S₀ (m/m)", value=0.002038, step=0.000001, format="%.6f")

        st.markdown("**Survey Points — Cross Section L-23:**")
        default_cs = [
            {"No": 1, "Sta (m)": 20.00, "Soil Elev (m)": 1.66},
            {"No": 2, "Sta (m)": 25.00, "Soil Elev (m)": 1.27},
            {"No": 3, "Sta (m)": 28.00, "Soil Elev (m)":-0.45},
            {"No": 4, "Sta (m)": 33.06, "Soil Elev (m)":-0.45},
            {"No": 5, "Sta (m)": 38.12, "Soil Elev (m)":-0.55},
            {"No": 6, "Sta (m)": 41.09, "Soil Elev (m)": 1.70},
            {"No": 7, "Sta (m)": 46.05, "Soil Elev (m)": 1.87},
        ]
        df_cs = st.data_editor(
            pd.DataFrame(default_cs),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
        )

        # ── Compute y = WSE - Elev ─────────────────────────────────────────
        df_cs["y (m)"] = (wse_ch - df_cs["Soil Elev (m)"]).round(3)

        st.markdown("**Step 1 — y = WSE − Elev:**")
        st.dataframe(df_cs[["No","Sta (m)","Soil Elev (m)","y (m)"]],
                     use_container_width=True, hide_index=True)

        # ── Step 2: Wetted Area (Trapezoidal Rule) ─────────────────────────
        sta = df_cs["Sta (m)"].values
        y   = df_cs["y (m)"].values
        n_pts = len(sta)

        seg_rows_A = []
        A_total = 0.0
        for i in range(n_pts - 1):
            dx   = sta[i+1] - sta[i]
            y_avg = (y[i] + y[i+1]) / 2.0
            Ai    = max(y_avg, 0) * dx   # only positive depth
            A_total += Ai
            seg_rows_A.append({
                "Segment": f"{i+1}>{i+2}",
                "Δx (m)": round(dx, 3),
                "y_avg (m)": round(y_avg, 3),
                "A_i (m²)": round(Ai, 3),
            })
        df_A = pd.DataFrame(seg_rows_A)

        st.markdown("**Step 2 — Wetted Area A (Trapezoidal Rule):**")
        st.dataframe(df_A, use_container_width=True, hide_index=True)
        st.markdown(f"**A_ch = {A_total:.3f} m²**")

        # ── Step 3: Wetted Perimeter (Slant Distance) ─────────────────────
        elev = df_cs["Soil Elev (m)"].values
        seg_rows_P = []
        P_total = 0.0
        for i in range(n_pts - 1):
            dx   = sta[i+1] - sta[i]
            dz   = elev[i+1] - elev[i]
            Pi   = (dx**2 + dz**2)**0.5
            P_total += Pi
            seg_rows_P.append({
                "Segment": f"{i+1}>{i+2}",
                "Δx (m)": round(dx, 3),
                "Δz (m)": round(dz, 3),
                "P_i (m)": round(Pi, 3),
            })
        df_P = pd.DataFrame(seg_rows_P)

        st.markdown("**Step 3 — Wetted Perimeter P (Slant Distance):**")
        st.dataframe(df_P, use_container_width=True, hide_index=True)
        st.markdown(f"**P_ch = {P_total:.3f} m**")

        # ── Step 4 & 5: R and Q ────────────────────────────────────────────
        R_ch  = A_total / P_total if P_total > 0 else 0
        Q_ch  = (1/n_ch) * A_total * (R_ch**(2/3)) * (So**0.5)

        st.markdown(f"**Step 4 — Hydraulic Radius R_ch = A/P = {R_ch:.4f} m**")
        st.markdown(f"**R^(2/3) = {R_ch**(2/3):.4f}**")
        st.metric("Q_ch (Channel Discharge)", f"{Q_ch:.2f} m³/s")

    # ── B. FLOODPLAIN SECTION ──────────────────────────────────────────────────
    with col_fp:
        st.markdown("### 🌊 B. Floodplain")
        st.markdown("*Wide shallow flow — area near river > 188 m*")

        B_fp   = st.number_input("Lebar floodplain B (m)", value=188.0, step=1.0)
        n_fp   = st.number_input("Manning n — floodplain", value=0.06, step=0.001, format="%.3f",
                                  help="Vegetated floodplain / agricultural area")
        tma_fp = st.number_input("TMA floodplain h̄ (m)", value=0.80, step=0.01, format="%.2f",
                                  help="Average flood depth in floodplain (avg 60–100 cm = 0.80 m)")

        # Step 1: A_fp = B × h
        A_fp = B_fp * tma_fp
        # Step 2: P_fp = B + 2h (wide shallow)
        P_fp = B_fp + 2 * tma_fp
        # Step 3: R_fp
        R_fp = A_fp / P_fp if P_fp > 0 else 0
        # Step 4: Q_fp
        Q_fp = (1/n_fp) * A_fp * (R_fp**(2/3)) * (So**0.5)

        st.markdown("---")
        st.markdown("**Step 1 — Wetted Area:**")
        st.latex(r"A_{fp} = B \times \bar{y} = " + f"{B_fp:.1f} \\times {tma_fp:.2f} = {A_fp:.2f} \\text{{ m²}}")

        st.markdown("**Step 2 — Wetted Perimeter** *(wide shallow: B >> y)*:")
        st.latex(r"P_{fp} = B + 2\bar{y} = " + f"{B_fp:.1f} + 2 \\times {tma_fp:.2f} = {P_fp:.2f} \\text{{ m}}")

        st.markdown(f"**Step 3 — Hydraulic Radius:**")
        st.markdown(f"R_fp = {A_fp:.2f} / {P_fp:.2f} = **{R_fp:.4f} m** | R^(2/3) = **{R_fp**(2/3):.4f}**")

        st.metric("Q_fp (Floodplain Discharge)", f"{Q_fp:.2f} m³/s")

        st.info("*Catatan: Perhitungan floodplain adalah estimasi karena tidak ada survei langsung "
                "di lapangan dan kemiringan landai/tidak curam.*")

    # ── FINAL RESULT ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🎯 Final Result — Q_total = Q_ch + Q_fp")

    Q_total = Q_ch + Q_fp

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Q_ch (m³/s)", f"{Q_ch:.2f}")
    r2.metric("Q_fp (m³/s)", f"{Q_fp:.2f}")
    r3.metric("Q_total = Q_obs (m³/s)", f"{Q_total:.2f}", delta="Manning composite")
    # Compare with HEC-HMS T=10
    err_mn = abs(Q_total - 233.77) / Q_total * 100
    css_mn = "good" if err_mn < 5 else ("warn" if err_mn < 15 else "bad")
    r4.metric("HEC-HMS T=10 (m³/s)", "233.77", delta=f"Error {err_mn:.1f}%")

    st.markdown(
        f"<div class='metric-box {'good' if err_mn<5 else 'warn'}'>"
        f"Validasi: Q_obs = <b>{Q_total:.2f} m³/s</b> vs HEC-HMS T=10 = <b>233.77 m³/s</b> "
        f"→ Error = <b>{err_mn:.1f}%</b> {'✅ Model Valid' if err_mn<5 else '⚠️'}"
        f"</div>",
        unsafe_allow_html=True)

    # ── Calculation summary table ─────────────────────────────────────────────
    st.markdown("### 📋 Calculation Summary")
    summary_df = pd.DataFrame([
        {"Zone": "Channel (L-23)", "A (m²)": round(A_total,2), "P (m)": round(P_total,3),
         "R (m)": round(R_ch,4), "n": n_ch, "S₀": So, "Q (m³/s)": round(Q_ch,2)},
        {"Zone": "Floodplain",    "A (m²)": round(A_fp,2),    "P (m)": round(P_fp,2),
         "R (m)": round(R_fp,4), "n": n_fp, "S₀": So, "Q (m³/s)": round(Q_fp,2)},
        {"Zone": "TOTAL",         "A (m²)": round(A_total+A_fp,2), "P (m)": "-",
         "R (m)": "-",           "n": "-",  "S₀": "-", "Q (m³/s)": round(Q_total,2)},
    ])
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ── Export ────────────────────────────────────────────────────────────────
    buf_mn = io.BytesIO()
    with pd.ExcelWriter(buf_mn, engine="openpyxl") as wr:
        df_cs[["No","Sta (m)","Soil Elev (m)","y (m)"]].to_excel(wr, sheet_name="CrossSection", index=False)
        df_A.to_excel(wr, sheet_name="WettedArea", index=False)
        df_P.to_excel(wr, sheet_name="WettedPerimeter", index=False)
        summary_df.to_excel(wr, sheet_name="Summary", index=False)
    st.download_button(
        "⬇️ Download Perhitungan Manning (Excel)",
        buf_mn.getvalue(),
        "Manning_Qobs_Pamaluan_30Des2021.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


# =============================================================================
#  PAGE: HASIL & EKSPOR
# =============================================================================

elif page == "📊 Results & Export":
    _tmpdir2 = tempfile.mkdtemp(prefix="ekspor_session_")

    header("📊 Results & Export — Design Flood Summary",
           "Live SCS-SUH computation · All return periods · Download Excel")

    das = st.session_state.das_params
    sp  = st.session_state.scs_params

    ws_nm_r    = das.get("ws_name", "Watershed")
    CN_r       = das.get("CN", sp.get("CN", 65.73))
    ia_r       = das.get("ia_factor", sp.get("ia_factor", 0.20))
    storm_r    = int(das.get("storm_dur", 8))
    Q_obs_r    = das.get("Q_obs_m3s", 237.20)
    T_LIST_R   = [2, 5, 10, 25, 50, 100, 200]

    # ── Load or (re)compute live results ─────────────────────────────────────
    if "live_flood_results" not in st.session_state:
        with st.spinner("Computing design flood results…"):
            tmp_res = []
            for T in T_LIST_R:
                R24_r = design_rainfall(
                    das.get("log_xr", 1.9863), das.get("log_sd", 0.1523),
                    das.get("log_cs", 0.0435), T, das.get("ARF", 0.8567))
                t_r, Q_r, eff_r, rain_r, tp_r, _ = scs_event_hydrograph(
                    R24_r, CN_r, das.get("A_km2", 132.999),
                    das.get("Tc_hr", 6.48), ia_r, storm_r)
                tmp_res.append({
                    "T (yr)":            T,
                    "R24×ARF (mm)":      round(R24_r, 2),
                    "Eff. Rain Pe (mm)": round(float(eff_r.sum()), 2),
                    "Qp (m³/s)":         round(float(Q_r.max()), 2),
                    "Tp (hr)":           round(float(t_r[int(Q_r.argmax())]), 1),
                })
            st.session_state["live_flood_results"] = tmp_res

    LIVE_R  = st.session_state["live_flood_results"]
    T_vals_r  = [r["T (yr)"]    for r in LIVE_R]
    QP_vals_r = [r["Qp (m³/s)"] for r in LIVE_R]

    best_idx_r = int(np.argmin([abs(q - Q_obs_r) for q in QP_vals_r]))
    best_T_r   = T_vals_r[best_idx_r]
    best_Qp_r  = QP_vals_r[best_idx_r]
    best_err_r = abs(best_Qp_r - Q_obs_r) / Q_obs_r * 100 if Q_obs_r > 0 else 0

    # ── Key metrics ───────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Qp T={best_T_r} yr (m³/s)", f"{best_Qp_r:.2f}")
    m2.metric("Q_obs (m³/s)", f"{Q_obs_r:.2f}")
    m3.metric("Validation Error", f"{best_err_r:.1f}%",
              delta="< 5% ✅" if best_err_r < 5 else f"{best_err_r:.1f}%")
    m4.metric("Best-match T", f"T = {best_T_r} yr",
              delta=f"CN = {CN_r}")

    st.info(
        f"**Active watershed: {ws_nm_r}**  ·  "
        f"A={das.get('A_km2',132.999)} km²  ·  Tc={das.get('Tc_hr',6.48)} hr  ·  "
        f"CN={CN_r}  ·  Storm={storm_r} hr  ·  ARF={das.get('ARF',0.8567)}  ·  λ={ia_r}\n\n"
        "→ Go to 🏠 Home and click ▶ Run Analysis to use different watershed parameters."
    )

    st.markdown("---")

    # ── Parameter summary ────────────────────────────────────────────────────
    st.markdown("### 📋 Model Parameters")
    pc1r, pc2r, pc3r = st.columns(3)
    with pc1r:
        st.markdown(f"""**Watershed**
| Parameter | Value |
|---|---|
| Name | {ws_nm_r} |
| Area A | {das.get('A_km2',132.999)} km² |
| Length L | {das.get('L_km',34.13)} km |
| Slope S₀ | {das.get('S_slope', das.get('So',0.00790))} m/m |
| Tc (Kirpich) | {das.get('Tc_hr',6.48)} hr |""")
    with pc2r:
        st.markdown(f"""**SCS Parameters**
| Parameter | Value |
|---|---|
| Composite CN | {CN_r} |
| λ (Ia/S) | {ia_r} |
| Storm Duration | {storm_r} hr |
| Transform | SCS Unit Hydrograph |
| Loss method | SCS-CN (AMC-II) |""")
    with pc3r:
        st.markdown(f"""**LP3 Statistics**
| Parameter | Value |
|---|---|
| Log Mean | {das.get('log_xr',1.9863):.4f} |
| Log Sd | {das.get('log_sd',0.1523):.4f} |
| Log Cs | {das.get('log_cs',0.0435):.4f} |
| ARF | {das.get('ARF',0.8567):.4f} |
| Distribution | Log Pearson III |""")

    st.markdown("---")

    # ── Results table ────────────────────────────────────────────────────────
    st.markdown("### 📊 Design Flood Results — All Return Periods")
    st.caption(
        f"Method: SCS-CN (CN={CN_r}, AMC-II, λ={ia_r}) · "
        f"SCS Unit Hydrograph · Mononobe + ABM ({storm_r} hr storm)")

    df_live_r = pd.DataFrame(LIVE_R)
    df_live_r_disp = df_live_r.copy()
    df_live_r_disp["Note"] = [
        f"← Best match Q_obs (error {best_err_r:.1f}%)" if r["T (yr)"] == best_T_r else ""
        for _, r in df_live_r_disp.iterrows()
    ]
    st.dataframe(df_live_r_disp, use_container_width=True, hide_index=True)

    # ── Bar chart ─────────────────────────────────────────────────────────────
    st.markdown("### 📊 Peak Discharge by Return Period")
    _bar_clrs_r = ["#A8C4E0","#A8C4E0","#5BA3D9","#5BA3D9","#F59E0B","#EF4444","#EF4444"]
    fig_rb = go.Figure()
    fig_rb.add_trace(go.Bar(
        x=[f"T={t} yr" for t in T_vals_r], y=QP_vals_r,
        marker_color=_bar_clrs_r,
        text=[f"{q:.0f}" for q in QP_vals_r], textposition="outside",
    ))
    if Q_obs_r > 0:
        fig_rb.add_hline(
            y=Q_obs_r, line=dict(color="#C00000", dash="dash", width=2),
            annotation_text=f"Q_obs = {Q_obs_r:.2f} m³/s",
            annotation_position="top left")
    fig_rb.update_layout(
        title=f"Peak Discharge — {ws_nm_r}",
        xaxis_title="Return Period", yaxis_title="Qp (m³/s)",
        height=400, margin=dict(t=50, b=10), showlegend=False)
    st.plotly_chart(fig_rb, use_container_width=True)

    # ── Flood frequency curve ─────────────────────────────────────────────────
    fig_rf = go.Figure()
    fig_rf.add_trace(go.Scatter(
        x=T_vals_r, y=QP_vals_r, mode="lines+markers",
        line=dict(color="#2E75B6", width=2.5), marker=dict(size=9),
        name="SCS-SUH Qp"))
    if Q_obs_r > 0:
        fig_rf.add_hline(
            y=Q_obs_r, line=dict(color="#C00000", dash="dash", width=1.8),
            annotation_text=f"Q_obs = {Q_obs_r:.2f} m³/s (T≈{best_T_r} yr)")
    fig_rf.update_xaxes(type="log", title="Return Period T (years, log scale)")
    fig_rf.update_yaxes(title="Qp (m³/s)")
    fig_rf.update_layout(
        title=f"Flood Frequency Curve — {ws_nm_r}",
        height=360, margin=dict(t=50, b=10))
    st.plotly_chart(fig_rf, use_container_width=True)

    # ── Hyetograph ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🌧️ Design Storm Hyetograph — All Return Periods")
    st.caption(
        f"Storm duration = {storm_r} hr. "
        f"Largest rainfall block placed at hour {storm_r//2 + 1} (ABM rule).")

    _R_COLORS = ["#BDD7EE","#9DC3E6","#5BA3D9","#2E75B6","#F59E0B","#EF4444","#7B2D8B"]
    fig_hyet_r = go.Figure()
    for idx_r, row_r in enumerate(LIVE_R):
        rain_hrs_r = mononobe_distribute(row_r["R24×ARF (mm)"], n_jam=storm_r)
        hrs_r = list(range(1, storm_r+1))
        fig_hyet_r.add_trace(go.Bar(
            x=hrs_r, y=rain_hrs_r.tolist(),
            name=f"T={row_r['T (yr)']} yr  ({row_r['R24×ARF (mm)']} mm)",
            marker_color=_R_COLORS[idx_r], opacity=0.82,
            hovertemplate=(f"T={row_r['T (yr)']} yr<br>Hour %{{x}}<br>%{{y:.2f}} mm/hr<extra></extra>"),
        ))
    fig_hyet_r.add_trace(go.Scatter(
        x=list(range(1, storm_r+1)),
        y=mononobe_distribute(LIVE_R[-1]["R24×ARF (mm)"], n_jam=storm_r).tolist(),
        mode="lines", name="T=200 yr envelope",
        line=dict(color="#1F3864", width=2, dash="dot"), showlegend=False,
    ))
    fig_hyet_r.update_layout(
        title=f"ABM Design Storm Hyetograph — {ws_nm_r} (T = 2–200 yr)",
        xaxis=dict(title="Hour", tickvals=list(range(1, storm_r+1))),
        yaxis=dict(title="Rainfall Intensity (mm/hr)"),
        barmode="group",
        legend=dict(orientation="h", y=-0.28),
        height=430, margin=dict(t=50, b=90),
    )
    st.plotly_chart(fig_hyet_r, use_container_width=True)

    # ── Interactive SCS-CN panel ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### ⚡ Interactive SCS-CN Check")
    st.caption("Compare any CN / λ value against the live results above.")
    T_sel = st.session_state.scs_T
    R24_v = design_rainfall(das["log_xr"], das["log_sd"], das["log_cs"], T_sel, das["ARF"])
    _, Q_sel, _, _, _, _ = scs_event_hydrograph(R24_v, sp["CN"], das["A_km2"],
                                                 das["Tc_hr"], sp["ia_factor"])
    Qp_v  = Q_sel.max()
    err_v = abs(Qp_v - Q_obs_r) / Q_obs_r * 100
    css_e = "good" if err_v < 5 else ("warn" if err_v < 15 else "bad")
    scs_df = pd.DataFrame({
        "Parameter": ["CN Composite", "λ = Ia/S", "Tc (hr)",
                      f"Qp T={T_sel}yr (m³/s)", "Q_obs (m³/s)"],
        "Value":     [sp["CN"], sp["ia_factor"], das["Tc_hr"],
                      round(Qp_v, 2), Q_obs_r],
    })
    st.dataframe(scs_df, use_container_width=True, hide_index=True)
    if st.session_state.scs_calibrated:
        st.success("✅ CN auto-calibrated")
    else:
        st.info("⚙️ CN from slider / initial SHP value")
    st.markdown(f"<div class='metric-box {css_e}'>Error Qp vs Q_obs: <b>{err_v:.1f}%</b></div>",
                unsafe_allow_html=True)

    # ── Export ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📤 Download Results")
    e1, e2, e3 = st.columns(3)

    # Export 1: Main results table
    buf1 = io.BytesIO()
    df_live_r.to_excel(buf1, index=False)
    e1.download_button("⬇️ Design Flood Results (Excel)",
                       buf1.getvalue(),
                       f"DesignFlood_{ws_nm_r.replace(' ','_')}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)

    # Export 2: Parameter summary
    buf2 = io.BytesIO()
    pd.DataFrame([{
        "Watershed": ws_nm_r, "A_km2": das.get('A_km2',132.999),
        "L_km": das.get('L_km',34.13), "Tc_hr": das.get('Tc_hr',6.48),
        "CN": CN_r, "ia_factor": ia_r, "storm_dur_hr": storm_r,
        "ARF": das.get('ARF',0.8567), "log_xr": das.get('log_xr',1.9863),
        "log_sd": das.get('log_sd',0.1523), "log_cs": das.get('log_cs',0.0435),
    }]).to_excel(buf2, index=False)
    e2.download_button("⬇️ Parameters (Excel)",
                       buf2.getvalue(), "WatershedParameters.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)

    # Export 3: Hydrograph for selected T
    T_exp = st.selectbox("Select return period to export hydrograph:", T_vals_r, index=min(2, len(T_vals_r)-1))
    R_exp = design_rainfall(das["log_xr"], das["log_sd"], das["log_cs"], T_exp, das["ARF"])
    t_exp, Q_exp, _, _, _, _ = scs_event_hydrograph(
        R_exp, CN_r, das["A_km2"], das["Tc_hr"], ia_r, storm_r)
    df_hydro_exp = pd.DataFrame({"Time_hr": t_exp, f"Q_T{T_exp}yr_m3s": Q_exp.round(3)})
    buf3 = io.BytesIO()
    df_hydro_exp.to_excel(buf3, index=False)
    e3.download_button(f"⬇️ Hydrograph T={T_exp}yr (Excel)",
                       buf3.getvalue(), f"hydrograph_T{T_exp}yr.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    st.markdown("---")
    st.caption("Flood Prediction using Design Rainfall · HEC-HMS + SCS-CN HSS · "
               "Pamaluan Basin, East Kalimantan · 2026")
