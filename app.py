import streamlit as st
import pandas as pd
import numpy as np
import os
from openai import OpenAI
import plotly.express as px
import plotly.graph_objects as go

import matplotlib.pyplot as plt
import io
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV, LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, accuracy_score


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Predictive Modeling • Concrete Strength",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# CSS: THEME + DROPDOWN FIX (Streamlit 1.50) + INPUT FIXES
# =========================
st.markdown(
    r"""
<style>
/* ─── Base & Background ─── */
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(ellipse 900px 600px at 8% 12%, rgba(37,99,235,0.15), transparent),
    radial-gradient(ellipse 900px 600px at 92% 15%, rgba(16,185,129,0.11), transparent),
    #080f1d;
  color: #e5e7eb;
}
header[data-testid="stHeader"]{
  background: rgba(8,15,29,0.95);
  border-bottom: 1px solid rgba(148,163,184,0.10);
  backdrop-filter: blur(12px);
}

/* ─── Sidebar ─── */
section[data-testid="stSidebar"]{
  background: linear-gradient(180deg, #0d1526 0%, #070e1b 100%);
  border-right: 1px solid rgba(148,163,184,0.10);
}
section[data-testid="stSidebar"] > div { padding-top: 1.6rem; }

/* ─── Global text ─── */
html, body, [class*="css"], p, span, label, div, h1, h2, h3, h4, h5, h6{
  color: #e5e7eb !important;
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ─── Subheaders ─── */
[data-testid="stMarkdownContainer"] h3 {
  font-size: 1.05rem !important;
  font-weight: 700 !important;
  color: #f1f5f9 !important;
  letter-spacing: 0.01em !important;
  margin-top: 1.5rem !important;
}

/* ─── Select control ─── */
div[data-baseweb="select"] > div{
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(148,163,184,0.20) !important;
  border-radius: 10px !important;
  transition: border-color 0.2s;
}
div[data-baseweb="select"] > div:focus-within{
  border-color: rgba(37,99,235,0.60) !important;
}
div[data-baseweb="select"] *{ color: #ffffff !important; }

/* ─── Dropdown fix (Streamlit 1.50+) ─── */
div[data-baseweb="popover"],
div[data-baseweb="popover"] * {
    background-color: #0d1829 !important;
    color: #ffffff !important;
}
ul[role="listbox"] {
    background-color: #0d1829 !important;
    border: 1px solid rgba(148,163,184,0.22) !important;
    border-radius: 10px !important;
    padding: 4px !important;
}
li[role="option"] {
    background-color: transparent !important;
    color: #e5e7eb !important;
    border-radius: 7px !important;
    margin: 1px 0 !important;
}
li[role="option"]:hover {
    background-color: rgba(37,99,235,0.25) !important;
}
li[aria-selected="true"] {
    background-color: rgba(16,185,129,0.20) !important;
    color: #ffffff !important;
}

/* ─── Number input ─── */
div[data-testid="stNumberInput"] input{
  background: rgba(13,21,38,0.95) !important;
  color: #ffffff !important;
  border: 1px solid rgba(148,163,184,0.20) !important;
  border-radius: 8px !important;
}
div[data-testid="stNumberInput"] input:focus{
  border-color: rgba(37,99,235,0.55) !important;
}
div[data-testid="stNumberInput"] button{
  background: rgba(255,255,255,0.08) !important;
  color: #ffffff !important;
  border: 1px solid rgba(148,163,184,0.18) !important;
}

/* ─── Sliders ─── */
div[data-testid="stSlider"] [role="slider"]{
  background: #3b82f6 !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.25) !important;
}
div[data-testid="stSlider"] *{ color: #ffffff !important; }
div[data-testid="stSlider"] [data-testid="stSliderTrack"] {
  background: rgba(255,255,255,0.12) !important;
}

/* ─── Buttons ─── */
.stButton > button{
  background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
  color: #ffffff !important;
  border: 0 !important;
  border-radius: 10px !important;
  padding: 0.65rem 1.5rem !important;
  font-weight: 700 !important;
  font-size: 14px !important;
  letter-spacing: 0.02em !important;
  box-shadow: 0 4px 14px rgba(37,99,235,0.35) !important;
  transition: all 0.18s ease !important;
}
.stButton > button:hover{
  filter: brightness(1.12) !important;
  box-shadow: 0 6px 20px rgba(37,99,235,0.50) !important;
  transform: translateY(-1px) !important;
}
.stButton > button:active{ transform: translateY(0) !important; }

.stDownloadButton > button{
  background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
  color: #ffffff !important;
  border: 0 !important;
  border-radius: 10px !important;
  padding: 0.65rem 1.5rem !important;
  font-weight: 700 !important;
  font-size: 14px !important;
  box-shadow: 0 4px 14px rgba(22,163,74,0.30) !important;
  transition: all 0.18s ease !important;
}
.stDownloadButton > button:hover{
  filter: brightness(1.10) !important;
  box-shadow: 0 6px 20px rgba(22,163,74,0.45) !important;
  transform: translateY(-1px) !important;
}

/* ─── Toggle ─── */
[data-testid="stToggle"] * { color: #e5e7eb !important; }

/* ─── Dataframe ─── */
[data-testid="stDataFrame"] {
  border: 1px solid rgba(148,163,184,0.13) !important;
  border-radius: 12px !important;
  overflow: hidden !important;
}

/* ─── Caption ─── */
[data-testid="stCaptionContainer"] p {
  font-size: 12px !important;
  color: rgba(148,163,184,0.75) !important;
}

/* ─── st.metric ─── */
[data-testid="stMetric"] {
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(148,163,184,0.14);
  border-radius: 12px;
  padding: 14px 18px;
}

/* ─── Cards ─── */
.card{
  background: linear-gradient(145deg, rgba(255,255,255,0.075) 0%, rgba(255,255,255,0.032) 100%);
  border: 1px solid rgba(148,163,184,0.15);
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: 0 4px 20px rgba(0,0,0,0.28), inset 0 1px 0 rgba(255,255,255,0.06);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
}
.card:hover{
  transform: translateY(-2px);
  box-shadow: 0 8px 28px rgba(0,0,0,0.36), inset 0 1px 0 rgba(255,255,255,0.08);
}
.card-title{
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.10em;
  text-transform: uppercase;
  opacity: 0.55;
  margin-bottom: 6px;
}
.card-value{
  font-size: 30px;
  font-weight: 800;
  margin-top: 2px;
  letter-spacing: -0.5px;
  line-height: 1.15;
}
.card-sub{
  font-size: 11px;
  opacity: 0.55;
  margin-top: 5px;
  font-weight: 500;
}

/* ─── Hero ─── */
.hero{
  border-radius: 16px;
  padding: 24px 28px;
  background: linear-gradient(115deg,
    rgba(37,99,235,0.20) 0%,
    rgba(16,185,129,0.12) 55%,
    rgba(244,63,94,0.07) 100%
  );
  border: 1px solid rgba(148,163,184,0.14);
  box-shadow: 0 12px 40px rgba(0,0,0,0.32), inset 0 1px 0 rgba(255,255,255,0.06);
}
.hero-title{
  font-size: 26px;
  font-weight: 800;
  margin: 0;
  letter-spacing: -0.3px;
}
.hero-sub{
  margin: 8px 0 0 0;
  opacity: 0.65;
  font-size: 14px;
  letter-spacing: 0.01em;
}

/* ─── Sidebar nav label ─── */
.nav-label{
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: rgba(148,163,184,0.50) !important;
  padding: 0 4px;
  margin-bottom: 6px;
  display: block;
}

/* ─── Section rule ─── */
.section-rule{
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(148,163,184,0.18) 30%, rgba(148,163,184,0.18) 70%, transparent);
  margin: 26px 0 20px 0;
}

/* ─── Hide sidebar collapse button icon label everywhere ─── */
[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"] * {
  font-size: 0 !important;
  width: 0 !important;
  height: 0 !important;
  overflow: hidden !important;
  display: none !important;
}
button[data-testid="collapsedControl"],
button[data-testid="baseButton-headerNoPadding"],
[data-testid="stSidebarCollapsedControl"] {
  overflow: hidden !important;
  font-size: 0 !important;
}
button[data-testid="collapsedControl"] *,
button[data-testid="baseButton-headerNoPadding"] *,
[data-testid="stSidebarCollapsedControl"] * {
  font-size: 0 !important;
  color: transparent !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# =========================
# DATA
# =========================
EXPECTED_COLS = [
    "cement", "slag", "ash", "water", "superplastic",
    "coarseagg", "fineagg", "age", "strength"
]

@st.cache_data
def load_data():
    df = pd.read_csv("concrete.csv")
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def validate_df(df):
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        st.error(
            f"CSV schema mismatch.\nMissing columns: {missing}\nFound columns: {list(df.columns)}"
        )
        st.stop()

df = load_data()
validate_df(df)
FEATURES = [c for c in df.columns if c != "strength"]

UNITS = {
    "cement": "kg/m³",
    "slag": "kg/m³",
    "ash": "kg/m³",
    "water": "kg/m³",
    "superplastic": "kg/m³",
    "coarseagg": "kg/m³",
    "fineagg": "kg/m³",
    "age": "days",
    "strength": "MPa",
}

LABEL = {
    "cement": "Cement",
    "slag": "Slag",
    "ash": "Ash",
    "water": "Water",
    "superplastic": "Superplasticizer",
    "coarseagg": "Coarse Aggregate",
    "fineagg": "Fine Aggregate",
    "age": "Age",
    "strength": "Strength",
}

# =========================
# MODELS
# =========================
@st.cache_data
def train_ridge(df):
    X = df.drop(columns=["strength"])
    y = df["strength"].astype(float)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.30, random_state=42)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5))
    ])
    model.fit(X_train, y_train)
    return model

@st.cache_data
def train_linear(df):
    X = df.drop(columns=["strength"])
    y = df["strength"].astype(float)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lin", LinearRegression())
    ])
    model.fit(X, y)
    return model

@st.cache_data
def train_tree(df, max_depth=3):
    X = df.drop(columns=["strength"])
    y = df["strength"].astype(float)
    reg = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    reg.fit(X, y)
    return reg

ridge_model = train_ridge(df)
lin_model = train_linear(df)
tree_model = train_tree(df, max_depth=3)


# =========================
# HELPERS
# =========================
def card(col, title, value, sub):
    col.markdown(
        f"""
<div class="card">
  <div class="card-title">{title}</div>
  <div class="card-value">{value}</div>
  <div class="card-sub">{sub}</div>
</div>
""",
        unsafe_allow_html=True
    )


def build_pdf_report_minimal(
    inputs: dict,
    target_strength: float,
    predicted_strength: float,
    margin: float,
    gauge_fig,               # kept for compatibility, not used in cloud-safe PDF
    recommendations_md: str,
) -> bytes:
    """
    One-page professional PDF report:
    - Summary (target/pred/margin)
    - Inputs (2-column layout)
    - Cloud-safe gauge (drawn via ReportLab; no Plotly export)
    - Condensed GenAI recommendations (fits on 1 page)
    """
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    W, H = letter

    # Page margins + cursor
    left = 54
    right = W - 54
    top = H - 54
    bottom = 54
    y = top

    def hrule(ypos):
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.6)
        c.line(left, ypos, right, ypos)

    def draw_wrapped_text(text, font_name="Helvetica", font_size=9.3, leading=12):
        """Draw wrapped text lines within margins. Uses current y and updates it."""
        nonlocal y
        c.setFont(font_name, font_size)
        max_width = right - left

        cleaned = (
            text.replace("\r\n", "\n")
                .replace("**", "")
                .replace("* ", "• ")
                .replace("- ", "• ")
        )

        for raw_line in cleaned.splitlines():
            line = raw_line.strip()

            if not line:
                y -= leading
                if y <= bottom:
                    return
                continue

            words = line.split()
            current = ""
            for w in words:
                test = (current + " " + w).strip()
                if c.stringWidth(test, font_name, font_size) <= max_width:
                    current = test
                else:
                    c.drawString(left, y, current)
                    y -= leading
                    if y <= bottom:
                        return
                    current = w

            if current:
                c.drawString(left, y, current)
                y -= leading
                if y <= bottom:
                    return

    # ---------------- Header ----------------
    c.setFont("Helvetica-Bold", 16)
    c.drawString(left, y, "Concrete Strength Prediction Report")

    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#334155"))
    c.drawRightString(right, y, datetime.now().strftime("%Y-%m-%d %H:%M"))
    c.setFillColor(colors.black)

    y -= 16
    hrule(y)
    y -= 18

    # ---------------- Summary ----------------
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y, "Summary")
    y -= 14

    c.setFont("Helvetica", 10.5)
    c.drawString(left, y, f"Target Strength: {float(target_strength):.2f} MPa")
    y -= 12
    c.drawString(left, y, f"Predicted Strength: {float(predicted_strength):.2f} MPa")
    y -= 12
    c.drawString(left, y, f"Margin (Pred − Target): {float(margin):.2f} MPa")
    y -= 18

    # ---------------- Inputs (2 columns) ----------------
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y, "Inputs (kg/m³, Age in days)")
    y -= 14

    c.setFont("Helvetica", 10)
    items = [
        ("Cement", inputs.get("cement")),
        ("Slag", inputs.get("slag")),
        ("Ash", inputs.get("ash")),
        ("Water", inputs.get("water")),
        ("Superplasticizer", inputs.get("superplastic")),
        ("Coarse Aggregate", inputs.get("coarseagg")),
        ("Fine Aggregate", inputs.get("fineagg")),
        ("Age (days)", inputs.get("age")),
    ]

    col_gap = 30
    col_w = (right - left - col_gap) / 2
    col1_x = left
    col2_x = left + col_w + col_gap
    row_h = 12

    for i, (name, val) in enumerate(items):
        x = col1_x if i < 4 else col2_x
        yy = y - row_h * (i if i < 4 else i - 4)
        c.drawString(x, yy, f"{name}: {val}")
    y -= row_h * 4 + 16

    # ---------------- Gauge visualization (Cloud-safe PDF gauge) ----------------
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y, "Result Visualization")
    y -= 14

    gauge_width = right - left
    gauge_height = 16
    gauge_x = left
    gauge_y = y - gauge_height

    pred_val = float(predicted_strength)
    tgt_val = float(target_strength)

    lo = min(pred_val, tgt_val)
    hi = max(pred_val, tgt_val)
    padding = max((hi - lo) * 0.25, 1.0)
    lo -= padding
    hi += padding

    def x_position(value):
        return gauge_x + (float(value) - lo) / (hi - lo) * gauge_width

    # base bar
    c.setFillColor(colors.HexColor("#1f2937"))
    c.roundRect(gauge_x, gauge_y, gauge_width, gauge_height, 6, fill=1, stroke=0)

    target_x = x_position(tgt_val)

    # below target
    c.setFillColor(colors.HexColor("#fca5a5"))
    c.roundRect(gauge_x, gauge_y, max(target_x - gauge_x, 0), gauge_height, 6, fill=1, stroke=0)

    # above target
    c.setFillColor(colors.HexColor("#86efac"))
    c.roundRect(target_x, gauge_y, max((gauge_x + gauge_width) - target_x, 0), gauge_height, 6, fill=1, stroke=0)

    # predicted marker
    pred_x = x_position(pred_val)
    c.setStrokeColor(colors.HexColor("#2563eb"))
    c.setLineWidth(3)
    c.line(pred_x, gauge_y - 6, pred_x, gauge_y + gauge_height + 6)

    # target marker
    c.setStrokeColor(colors.HexColor("#facc15"))
    c.setLineWidth(3)
    c.line(target_x, gauge_y - 6, target_x, gauge_y + gauge_height + 6)

    # labels
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.black)
    c.drawString(gauge_x, gauge_y - 12, f"{lo:.1f} MPa")
    c.drawRightString(gauge_x + gauge_width, gauge_y - 12, f"{hi:.1f} MPa")

    c.setFont("Helvetica-Bold", 9)
    c.drawString(left, gauge_y - 24, f"Predicted: {pred_val:.2f} MPa")
    c.drawString(left + 200, gauge_y - 24, f"Target: {tgt_val:.2f} MPa")

    y = gauge_y - 34

    # ---------------- GenAI recommendations (condensed) ----------------
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y, "GenAI Recommendations")
    y -= 14

    txt = recommendations_md.replace("\r\n", "\n")
    lines = [ln.strip() for ln in txt.split("\n")]

    out = []
    mode = None
    bullets_kept = 0

    for ln in lines:
        if not ln:
            continue

        if "Executive Summary" in ln:
            mode = "exec"
            out.append("Executive Summary")
            continue
        if "Detailed Recommendations" in ln:
            mode = "recs"
            out.append("")
            out.append("Detailed Recommendations")
            continue
        if "Conclusion" in ln:
            mode = "conc"
            out.append("")
            out.append("Conclusion")
            continue
        if "Notes" in ln:
            break

        if mode == "exec":
            out.append(ln)
        elif mode == "recs":
            is_bullet = ln.startswith(("-", "•", "*"))
            if is_bullet:
                bullets_kept += 1
                if bullets_kept <= 4:
                    out.append(ln.replace("* ", "• ").replace("- ", "• "))
            else:
                if bullets_kept <= 4:
                    out.append(ln)
        elif mode == "conc":
            out.append(ln)

    condensed = "\n".join(out).strip()
    draw_wrapped_text(condensed, font_name="Helvetica", font_size=9.2, leading=12)

    # Footer
    c.setFont("Helvetica-Oblique", 8)
    c.setFillColor(colors.HexColor("#475569"))
    c.drawRightString(right, bottom - 6, "Generated by Concrete Strength Dashboard")
    c.setFillColor(colors.black)

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()


def gauge_figure(pred, target, df_strength_min, df_strength_max):
    low_col = "rgba(252,165,165,0.65)"
    high_col = "rgba(34,197,94,0.55)"
    lo = float(min(df_strength_min, target, pred))
    hi = float(max(df_strength_max, target, pred))

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=float(pred),
        number={"suffix": f" {UNITS['strength']}"},
        delta={"reference": float(target), "suffix": " vs target"},
        gauge={
            "axis": {"range": [lo, hi]},
            "threshold": {"line": {"color": "rgba(250,204,21,0.95)", "width": 4}, "value": float(target)},
            "steps": [
                {"range": [lo, float(target)], "color": low_col},
                {"range": [float(target), hi], "color": high_col},
            ],
            "bar": {"color": "rgba(37,99,235,0.90)"},
        },
        title={"text": "Predicted Strength"}
    ))
    fig.update_layout(template="plotly_dark", height=360, margin=dict(l=20, r=20, t=70, b=20))
    return fig


def better_recommendations(df, x_input, pred, target):
    meds = df.drop(columns=["strength"]).median(numeric_only=True)
    gap = float(pred) - float(target)
    tips = []

    if gap >= 0:
        tips.append("The predicted strength meets the target. For critical use cases, confirm with lab testing.")
        tips.append("To build extra margin, focus on cement content, curing age, and controlling water.")
        return tips[:4]

    if x_input["water"].iloc[0] > meds["water"]:
        tips.append("Reduce water content where feasible; higher water content is generally linked to lower strength.")
    else:
        tips.append("Keep water controlled; water is typically a strong negative driver of strength.")

    if x_input["cement"].iloc[0] < meds["cement"]:
        tips.append("Increase cement content; cement is usually the strongest single positive driver of strength.")
    else:
        tips.append("A moderate cement increase can improve strength, if cost and constraints allow.")

    if x_input["age"].iloc[0] < meds["age"]:
        tips.append("Allow longer curing time (age) if possible; strength increases as hydration progresses.")
    else:
        tips.append("If the timeline allows, extending curing time can still improve strength.")

    if x_input["superplastic"].iloc[0] < meds["superplastic"]:
        tips.append("Consider increasing superplasticizer to maintain workability while enabling lower water.")

    tips.append("Slag and ash can contribute to strength depending on proportions; adjust carefully and re-check results.")
    tips.append("Aggregates often show weaker direct influence; optimize them after cement, water, and age.")
    return tips[:6]
def genai_recommendations_openrouter(payload: dict) -> str:
    """
    Generate recommendations via OpenRouter using google/gemini-2.5-flash.
    Returns markdown text.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return "GenAI recommendations are unavailable because OPENROUTER_API_KEY is not set."

    site_url = os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501")
    app_name = os.getenv("OPENROUTER_APP_NAME", "Concrete Strength Dashboard")

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": site_url,
            "X-Title": app_name,
        },
    )

    system_msg = (
        "You are a concrete materials assistant. "
        "Give practical, engineering-appropriate recommendations grounded in the provided numbers. "
        "Be concise and actionable. Do not mention being an AI."
    )

    user_msg = f"""
We predicted compressive strength for a concrete mix.

Project conclusions:
- Cement: strongest positive driver
- Water: strong negative driver
- Age: strong positive driver
- Superplasticizer: moderate positive (supports lowering water while maintaining workability)
- Slag and Ash: weak/moderate positive depending on proportion
- Aggregates: weaker direct influence

Write the response in this exact structure:

**Executive Summary**
(4–5 sentences. Compare prediction vs target, include the margin magnitude and sign, and highlight the top 2–3 likely drivers based on the input values.)

**Detailed Recommendations**
- Provide 6–8 bullet points.
- Each bullet should include: (a) what to adjust, (b) why it helps strength, and (c) a practical note/trade-off (e.g., workability, curing time, cost).
- If below target, prioritize: reduce water, increase cement, increase age, adjust superplasticizer.
- Keep recommendations realistic and consistent with the dataset context.

**Conclusion**
(2–3 sentences summarizing the most efficient path to meet/exceed the target and the next step to validate.)

**Notes / Assumptions**
(2–3 bullets max; include “confirm via lab testing”.)

Data (units: kg/m³ except age in days; strength in MPa):
{payload}
"""

    resp = client.chat.completions.create(
        model="google/gemini-2.5-flash",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.4,
    )
    return resp.choices[0].message.content

def interpret_confusion(cm):
    tn, fp, fn, tp = cm.ravel()
    total_errors = fp + fn
    if total_errors == 0:
        return "This classifier made no errors on the test split (perfect separation in this run)."

    if fp > fn:
        return ("Most errors are **False Positives** (predicting a mix meets the threshold when it actually does not). "
                "This is riskier in practice because it may approve mixes that fail the requirement.")
    if fn > fp:
        return ("Most errors are **False Negatives** (predicting a mix fails the threshold when it actually meets it). "
                "This is more conservative and may reject acceptable mixes.")
    return ("False Positives and False Negatives are balanced in this run. "
            "That indicates the classifier is not strongly biased toward over-approving or over-rejecting.")


# =========================
# HERO
# =========================
st.markdown(
    """
<div class="hero">
  <div class="hero-title">🏗️ Predictive Modeling for Concrete Strength</div>
  <div class="hero-sub">KPI insights • model exploration • strength prediction and recommendations</div>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")


# =========================
# SIDEBAR
# =========================
st.sidebar.markdown("<span class='nav-label'>Navigation</span>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Go to",
    ["Overview", "KPI Insights", "Model Explorer", "Predict Strength"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")


# =========================
# OVERVIEW
# =========================
if page == "Overview":
    st.subheader("Project Summary")

    st.markdown(
        """
This project builds a **data-driven understanding of concrete compressive strength** using a standard concrete mix dataset.
Each record represents a concrete mix design (ingredients + curing age) and the measured **compressive strength (MPa)**.

### Why this matters
Concrete strength is influenced by multiple interacting factors (e.g., cement, water, curing time).  
Instead of relying only on intuition, we use statistical and machine-learning methods to:
- identify which inputs matter most,
- explain how they influence strength,
- and predict strength for new mix designs.

### What this dashboard contains
**1) KPI Insights (Strength-by-Bins)**  
You select one KPI (e.g., cement or water). The dashboard groups that KPI into low→high bins and plots the **average strength per bin**.  
This gives an intuitive “when this goes up/down, what happens to strength?” view.

**2) Model Explorer (multiple perspectives)**  
This section provides several modeling views to understand KPI impact:
- **Scatter + trendline**: quick visual relationship between a KPI and strength  
- **Linear Regression**: interpretable coefficients showing directional influence while holding other KPIs constant  
- **Ridge Regression**: a regularized version of linear regression that is more stable when inputs are correlated  
- **Decision Tree**: rule-based splits that reveal thresholds and interactions  
- **Classification models**: treats the problem as pass/fail (e.g., strength ≥ target) and explains outcomes with a confusion matrix  

**3) Predict Strength (decision support)**  
You enter values for all KPIs (with units) and the model predicts strength in MPa.  
A gauge highlights whether the prediction meets your **target strength**, and the dashboard provides practical recommendations on how to adjust the mix to increase strength.

Overall, the dashboard is designed to be both **explainable** (why strength changes) and **actionable** (how to reach a target strength).
"""
    )

    st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
    st.markdown("### Key Takeaways")

    st.markdown(
        """
<div style="
    background: linear-gradient(90deg, rgba(16,185,129,0.15), rgba(37,99,235,0.15));
    border: 1px solid rgba(148,163,184,0.25);
    padding: 16px;
    border-radius: 14px;
    margin-bottom: 28px;
">
<ul style="margin:0; padding-left:18px;">
<li><b>Cement</b> shows the strongest positive relationship with strength. Increasing cement content generally increases compressive strength.</li>
<li><b>Water</b> has a significant negative impact. Higher water content typically reduces strength due to weaker bonding.</li>
<li><b>Age</b> positively affects strength, especially during early curing. Strength increases as hydration progresses.</li>
<li><b>Superplasticizer</b> moderately improves strength by allowing lower water content while maintaining workability.</li>
<li><b>Slag and Ash</b> contribute positively but are often correlated with other variables, so their effect depends on proportions.</li>
<li><b>Aggregates</b> (coarse and fine) show weaker direct influence compared to cement, water, and age.</li>
</ul>
</div>
""",

        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    card(c1, "Observations", f"{df.shape[0]}", "Rows in dataset")
    card(c2, "KPIs", f"{len(FEATURES)}", "Predictor variables")
    card(c3, "Median Strength", f"{df['strength'].median():.1f} {UNITS['strength']}", "Dataset center")

    st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
    st.subheader("Dataset Preview")
    st.dataframe(df.head(12), use_container_width=True)
# =========================
# KPI INSIGHTS (single bin method only)
# =========================
elif page == "KPI Insights":
    st.subheader("KPI Insights")
    st.markdown(
        """
### Strength-by-Bins View
This view compares average strength across low-to-high ranges of a KPI.
Using **quantile bins** keeps bin sizes similar, so the averages are easier to compare.
"""
    )

    kpi = st.selectbox("Choose a KPI", FEATURES)
    bins = st.slider("Number of bins", min_value=3, max_value=10, value=5)

    tmp = df[[kpi, "strength"]].dropna().copy()
    tmp["bin"] = pd.qcut(tmp[kpi], q=bins, duplicates="drop")

    agg = tmp.groupby("bin", observed=True)["strength"].agg(["mean", "count", "std"]).reset_index()
    agg["sem"] = agg["std"] / np.sqrt(np.maximum(agg["count"], 1))
    agg["bin_label"] = agg["bin"].astype(str)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=agg["bin_label"],
        y=agg["mean"],
        error_y=dict(type="data", array=agg["sem"].fillna(0), visible=True, color="rgba(248,113,113,0.95)", thickness=2.5, width=8),
        marker_color="rgba(37,99,235,0.80)",
        name="Mean Strength"
    ))
    fig.update_layout(
        template="plotly_dark",
        height=420,
        title=f"Mean Strength by {LABEL[kpi]} bins",
        xaxis_title=f"{LABEL[kpi]} ({UNITS[kpi]}) bins",
        yaxis_title=f"Strength ({UNITS['strength']})",
        margin=dict(l=20, r=20, t=70, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    if len(agg) >= 2:
        direction = "increases" if agg["mean"].iloc[-1] > agg["mean"].iloc[0] else "decreases"
        st.markdown(
            f"**Interpretation:** As **{LABEL[kpi]}** moves from low to high, the average strength generally **{direction}** (based on bin averages)."
        )

    st.caption("Error bars show standard error of the mean (SEM). Bins with more observations have more stable averages.")


# =========================
# MODEL EXPLORER (polynomial removed, expanded descriptions)
# =========================
elif page == "Model Explorer":
    st.subheader("Model Explorer")
    st.markdown(
        """
Use Model Explorer to view KPI impact using different modeling approaches.
Each method provides a different lens: visual patterns, linear coefficients, rule-based splits, or pass/fail classification.
"""
    )

    method = st.selectbox(
        "Choose an analysis method",
        [
            "Scatter + Trendline (OLS)",
            "Multiple Linear Regression (standardized coefficients)",
            "Ridge Regression (standardized coefficients)",
            "Decision Tree Regressor (depth=3 visualization)",
            "Classification: Strength ≥ threshold (Logistic / LDA / QDA / KNN)",
        ],
    )

    # 1) Scatter + Trendline (NO statsmodels)
    if method == "Scatter + Trendline (OLS)":
        st.markdown(
            "This plot shows the raw KPI–strength relationship with a fitted linear trendline. "
            "It helps you see direction (positive/negative), spread, and outliers."
        )

        feat = st.selectbox("Choose a KPI", FEATURES, key="ols_kpi")

        fig = px.scatter(
            df,
            x=feat,
            y="strength",
            title=f"{LABEL[feat]} vs Strength (linear fit)"
        )

        x_vals = df[feat].astype(float).values
        y_vals = df["strength"].astype(float).values
        m, b = np.polyfit(x_vals, y_vals, 1)

        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_line = m * x_line + b

        fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines", name="Linear fit"))

        fig.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=20, r=20, t=70, b=20)
        )
        fig.update_xaxes(title=f"{LABEL[feat]} ({UNITS[feat]})")
        fig.update_yaxes(title=f"Strength ({UNITS['strength']})")

        st.plotly_chart(fig, use_container_width=True)

    # 2) Multiple Linear Regression
    elif method == "Multiple Linear Regression (standardized coefficients)":
        st.markdown(
            "Multiple Linear Regression models strength as a weighted sum of all KPIs. "
            "Standardized coefficients let you compare effect sizes across variables. "
            "Interpretation is “all else equal”: a coefficient reflects how strength changes when that KPI changes while others are held constant."
        )

        coefs = lin_model.named_steps["lin"].coef_
        coef_df = pd.DataFrame({"KPI": FEATURES, "Coefficient": coefs}).sort_values(
            by="Coefficient", key=lambda s: s.abs(), ascending=False
        )

        bar_colors = [
            "rgba(34,197,94,0.75)" if v > 0 else "rgba(252,165,165,0.75)"
            for v in coef_df["Coefficient"]
        ]

        fig = go.Figure(
            go.Bar(
                x=coef_df["KPI"].map(lambda x: LABEL[x]),
                y=coef_df["Coefficient"],
                marker_color=bar_colors
            )
        )
        fig.add_hline(y=0)
        fig.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=20, r=20, t=60, b=20),
            title="Multiple Linear Regression • Standardized Coefficients"
        )
        st.plotly_chart(fig, use_container_width=True)

    # 3) Ridge Regression
    elif method == "Ridge Regression (standardized coefficients)":
        st.markdown(
            "Ridge Regression is a regularized linear model designed to handle multicollinearity (when predictors overlap). "
            "It shrinks coefficients toward zero to improve stability, often producing more reliable coefficient estimates than plain linear regression "
            "when variables like slag and ash have related effects."
        )

        coefs = ridge_model.named_steps["ridge"].coef_
        coef_df = pd.DataFrame({"KPI": FEATURES, "Coefficient": coefs}).sort_values(
            by="Coefficient", key=lambda s: s.abs(), ascending=False
        )

        bar_colors = [
            "rgba(34,197,94,0.75)" if v > 0 else "rgba(252,165,165,0.75)"
            for v in coef_df["Coefficient"]
        ]

        fig = go.Figure(
            go.Bar(
                x=coef_df["KPI"].map(lambda x: LABEL[x]),
                y=coef_df["Coefficient"],
                marker_color=bar_colors
            )
        )
        fig.add_hline(y=0)
        fig.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=20, r=20, t=60, b=20),
            title="Ridge Regression • Standardized Coefficients"
        )
        st.plotly_chart(fig, use_container_width=True)

    # 4) Decision Tree
    elif method == "Decision Tree Regressor (depth=3 visualization)":
        st.markdown(
            "Decision Trees estimate strength through a sequence of split rules (if-then conditions). "
            "This captures non-linear effects and interactions (e.g., a cement threshold followed by age or water splits). "
            "A shallow depth keeps the explanation readable and avoids overly complex trees."
        )

        fig, ax = plt.subplots(figsize=(18, 7))
        plot_tree(
            tree_model,
            feature_names=[LABEL[f] for f in FEATURES],
            filled=True,
            rounded=True,
            fontsize=9
        )
        ax.set_title("Decision Tree Regressor (max_depth=3)")
        st.pyplot(fig)

    # 5) Classification
    elif method == "Classification: Strength ≥ threshold (Logistic / LDA / QDA / KNN)":
        st.markdown(
            "This converts the problem into a binary decision: whether strength meets a threshold (pass/fail). "
            "This is useful for screening mixes against a required strength level."
        )

        threshold = st.number_input(
            "Classification threshold (MPa)",
            min_value=0.0,
            value=40.0,
            step=1.0
        )

        X = df.drop(columns=["strength"])
        y = (df["strength"] >= threshold).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )

        model_choice = st.selectbox(
            "Choose classifier",
            ["Logistic Regression", "LDA", "QDA", "KNN"],
            key="clf_choice"
        )

        if model_choice == "Logistic Regression":
            st.markdown(
                "**Logistic Regression** learns a linear decision boundary and outputs probabilities. "
                "It’s interpretable and stable, but may underfit if the boundary is highly non-linear."
            )
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("logit", LogisticRegression(max_iter=2000))
            ])

        elif model_choice == "LDA":
            st.markdown(
                "**LDA (Linear Discriminant Analysis)** assumes each class is Gaussian and shares a common covariance structure. "
                "It can work well when these assumptions are approximately true."
            )
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("lda", LinearDiscriminantAnalysis())
            ])

        elif model_choice == "QDA":
            st.markdown(
                "**QDA (Quadratic Discriminant Analysis)** is like LDA but allows different covariance per class. "
                "That makes it more flexible, but it can overfit if sample sizes are small or noise is high."
            )
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("qda", QuadraticDiscriminantAnalysis())
            ])

        else:
            k = st.slider("K (neighbors)", 1, 25, 5)
            st.markdown(
                "**KNN (K-Nearest Neighbors)** predicts based on the majority class among nearby samples. "
                "Lower K can overfit; higher K smooths predictions but may miss complex local structure."
            )
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k))
            ])

        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        acc = accuracy_score(y_test, preds)
        st.metric("Test Accuracy", f"{acc:.3f}")

        cm = confusion_matrix(y_test, preds)

        cm_fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Below threshold", "Meets threshold"],
            y=["Below threshold", "Meets threshold"],
            title="Confusion Matrix"
        )
        cm_fig.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=20, r=20, t=70, b=20)
        )
        st.plotly_chart(cm_fig, use_container_width=True)

        tn, fp, fn, tp = cm.ravel()

        st.markdown("### How to read the confusion matrix")
        st.markdown(
            f"""
- **True Negative (TN = {tn})**: actually below threshold and predicted below  
- **False Positive (FP = {fp})**: actually below threshold but predicted meets threshold  
- **False Negative (FN = {fn})**: actually meets threshold but predicted below  
- **True Positive (TP = {tp})**: actually meets threshold and predicted meets  

**Interpretation for this run:** {interpret_confusion(cm)}
"""
        )
# =========================
# PREDICT STRENGTH
# =========================
elif page == "Predict Strength":
    st.subheader("Predict Strength")
    st.markdown(
        "Enter a mix design and run a prediction. Use the target value to check whether the mix meets your requirement."
    )

    target_strength = st.number_input("Target Strength (MPa)", min_value=0.0, value=40.0, step=1.0)
    st.caption("Units: Cement/Slag/Ash/Water/Superplasticizer/Coarse/Fine Aggregate in kg/m³. Age in days. Strength in MPa.")

    def rng(col):
        return float(df[col].min()), float(df[col].max()), float(df[col].median())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cement = st.slider(f"{LABEL['cement']} ({UNITS['cement']})", *rng("cement"))
        slag = st.slider(f"{LABEL['slag']} ({UNITS['slag']})", *rng("slag"))
    with c2:
        ash = st.slider(f"{LABEL['ash']} ({UNITS['ash']})", *rng("ash"))
        water = st.slider(f"{LABEL['water']} ({UNITS['water']})", *rng("water"))
    with c3:
        superplastic = st.slider(f"{LABEL['superplastic']} ({UNITS['superplastic']})", *rng("superplastic"))
        coarseagg = st.slider(f"{LABEL['coarseagg']} ({UNITS['coarseagg']})", *rng("coarseagg"))
    with c4:
        fineagg = st.slider(f"{LABEL['fineagg']} ({UNITS['fineagg']})", *rng("fineagg"))
        age = st.slider(
            f"{LABEL['age']} ({UNITS['age']})",
            int(df["age"].min()),
            int(df["age"].max()),
            int(df["age"].median())
        )

    X_input = pd.DataFrame([{
        "cement": cement,
        "slag": slag,
        "ash": ash,
        "water": water,
        "superplastic": superplastic,
        "coarseagg": coarseagg,
        "fineagg": fineagg,
        "age": age
    }])

    use_genai = st.toggle("Use GenAI recommendations (OpenRouter)", value=True)

    if st.button("Run Prediction", use_container_width=True):
        # 1) Predict
        pred = float(ridge_model.predict(X_input)[0])
        gap = pred - target_strength

        # 2) Summary cards
        k1, k2, k3 = st.columns(3)
        card(k1, "Predicted Strength", f"{pred:.2f} {UNITS['strength']}", "Ridge regression estimate")
        card(k2, "Meets Target?", "YES ✅" if pred >= target_strength else "NO ❌", f"Target: {target_strength:.0f} MPa")
        card(k3, "Margin", f"{gap:.2f} MPa", "Pred − Target")

        st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
        st.markdown("### Prediction Visualization")
        fig = gauge_figure(
            pred=pred,
            target=target_strength,
            df_strength_min=float(df["strength"].min()),
            df_strength_max=float(df["strength"].max())
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
        # 3) Recommendations
        st.markdown("### Recommendations")

        # Always generate rule-based tips (for fallback + optional PDF reference)
        tips_for_report = better_recommendations(df, X_input, pred, target_strength)

        recommendations_text = ""  # <-- ensure defined in all cases

        if use_genai:
            payload = {
                "cement": cement, "slag": slag, "ash": ash, "water": water,
                "superplastic": superplastic, "coarseagg": coarseagg, "fineagg": fineagg,
                "age": age,
                "predicted_strength_mpa": round(pred, 3),
                "target_strength_mpa": round(target_strength, 3),
                "margin_mpa": round(gap, 3),
            }
            with st.spinner("Generating recommendations..."):
                recommendations_text = genai_recommendations_openrouter(payload)

            st.markdown(recommendations_text)

            st.markdown(
    """
<div style="
  margin-top: 12px;
  display: inline-block;
  padding: 8px 12px;
  border-radius: 999px;
  background: linear-gradient(90deg, rgba(37,99,235,0.25), rgba(16,185,129,0.20), rgba(244,63,94,0.12));
  border: 1px solid rgba(148,163,184,0.22);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.2px;
  color: rgba(226,232,240,0.95);
">
Recommendations generated using GenAI
</div>
""",
    unsafe_allow_html=True
)

        else:
            for t in tips_for_report:
                st.write(f"- {t}")
            recommendations_text = "**Recommendations**\n" + "\n".join([f"- {t}" for t in tips_for_report])

        st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
        # 4) PDF Download (MUST stay inside button block so pred/fig exist)
        st.markdown("### Download Prediction Report (PDF)")

        inputs_for_report = {
            "cement": cement, "slag": slag, "ash": ash, "water": water,
            "superplastic": superplastic, "coarseagg": coarseagg, "fineagg": fineagg,
            "age": age
        }

        pdf_bytes = build_pdf_report_minimal(
            inputs=inputs_for_report,
            target_strength=float(target_strength),
            predicted_strength=float(pred),
            margin=float(gap),
            gauge_fig=fig,
            recommendations_md=recommendations_text
        )

        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name="concrete_strength_prediction_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )