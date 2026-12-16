from pathlib import Path
import base64
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "credit_scoring_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
DATA_PATH = ROOT / "data" / "credit_data.csv"
BG_PATH = ROOT / "assets" / "credilens_background.png"
BG64 = base64.b64encode(BG_PATH.read_bytes()).decode("ascii") if BG_PATH.exists() else ""

# Streamlit Community Cloud starts with a clean filesystem. Train the model
# automatically on first launch when the saved model is not present.
MODEL_TRAINING_ERROR = None
if not MODEL_PATH.exists():
    try:
        from train_model import main as train_model_main
        train_model_main()
    except Exception as exc:
        MODEL_TRAINING_ERROR = str(exc)

st.set_page_config(
    page_title="CrediLens | Credit Scoring Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Reference-matched CrediLens visual system.
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root {{ --cyan:#13baf2; --blue:#1675f8; --purple:#7445f7; --green:#2be6a2; }}
html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; }}
.stApp {{
  background:
    linear-gradient(90deg,rgba(2,9,29,.83),rgba(2,10,31,.68)),
    url("data:image/png;base64,{BG64}") center center / cover fixed;
  color:#f5f8ff;
}}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ max-width:1800px; padding:1.25rem 1.65rem 1rem; }}
[data-testid="stSidebar"] {{
  background:linear-gradient(180deg,rgba(3,12,39,.98),rgba(4,19,55,.97));
  border-right:1px solid rgba(63,139,255,.32);
}}
[data-testid="stSidebar"] * {{ color:#e9f1ff !important; }}
[data-testid="stSidebar"] .stRadio label {{
  padding:11px 12px; border-radius:11px; font-weight:600; font-size:15px;
}}
[data-testid="stSidebar"] .stRadio label:hover {{ background:rgba(27,111,255,.22); }}
.logo-wrap {{ text-align:center; padding:12px 0 23px; }}
.logo-icon {{
  width:76px;height:76px;margin:0 auto 10px;border-radius:50%;
  display:flex;align-items:center;justify-content:center;font-size:43px;
  color:#19d2fa;background:linear-gradient(145deg,#08295a,#071632);
  border:2px solid #168cf7;box-shadow:0 0 25px rgba(13,132,255,.45);
}}
.logo-title {{ font-family:Manrope,sans-serif;font-weight:800;font-size:29px;color:white; }}
.logo-title span {{ color:#13baf2; }}
.logo-caption {{ color:#b6c9e9;font-size:12px;margin-top:2px; }}
.side-quote {{ color:#c6d8f6;text-align:center;font-size:12px;line-height:1.7;margin-top:35px; }}
.side-line {{ width:50px;height:2px;background:#167cff;margin:17px auto; }}
.hero {{
  background:linear-gradient(100deg,rgba(4,14,39,.88),rgba(5,22,54,.70),rgba(4,17,44,.38));
  border:1px solid rgba(67,141,255,.19);border-radius:17px;padding:20px 24px;
  margin-bottom:16px;box-shadow:0 8px 24px rgba(0,0,0,.14);
}}
.hero h1 {{ font-family:Manrope,sans-serif;font-size:clamp(25px,2.5vw,38px);font-weight:800;color:white;margin:0 0 7px; }}
.hero h1 span {{ color:#17bdf3; }}
.hero p {{ color:#d3e1f7;margin:0;font-size:14px; }}
.stat-card {{
  min-height:102px;border-radius:16px;padding:14px 16px;display:flex;align-items:center;gap:14px;
  background:linear-gradient(130deg,rgba(9,34,75,.94),rgba(9,22,51,.91));
  border:1px solid rgba(78,143,255,.27);box-shadow:0 8px 22px rgba(0,0,0,.16);
}}
.stat-icon {{ min-width:58px;width:58px;height:58px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:27px; }}
.stat-kicker {{ color:#b7c9e8;font-size:12px; }}
.stat-value {{ color:white;font-family:Manrope,sans-serif;font-weight:800;font-size:23px;line-height:1.2;margin:2px 0; }}
.stat-foot {{ color:#b4c5e1;font-size:11px; }}
.panel {{
  background:linear-gradient(145deg,rgba(12,26,59,.96),rgba(11,23,52,.95));
  border:1px solid rgba(92,145,235,.28);border-radius:18px;padding:20px 21px;
  box-shadow:0 10px 26px rgba(0,0,0,.18);height:100%;
}}
.panel-heading {{ display:flex;align-items:center;gap:11px;margin-bottom:2px; }}
.panel-symbol {{ color:#11baf2;font-size:27px; }}
.panel-title {{ color:white;font-family:Manrope,sans-serif;font-size:20px;font-weight:800; }}
.panel-sub {{ color:#c1d0e8;font-size:12px;margin:0 0 17px 38px; }}
label {{ color:#edf4ff !important;font-size:12px !important;font-weight:600 !important; }}
.stNumberInput input,.stSelectbox div[data-baseweb="select"] > div {{
  background:rgba(25,40,78,.96)!important;color:#f7faff!important;
  border:1px solid rgba(126,157,219,.28)!important;border-radius:9px!important;
  min-height:42px;
}}
.stNumberInput button {{ background:#172d60!important;color:white!important; }}
.stButton button,.stFormSubmitButton button {{
  background:linear-gradient(100deg,#078ff0,#3159f5 58%,#8041f5)!important;
  color:white!important;border:0!important;border-radius:10px!important;
  font-weight:800!important;min-height:47px;box-shadow:0 6px 18px rgba(31,104,255,.28);
}}
div[data-testid="stForm"] {{ background:transparent;border:0;padding:0; }}
.result-panel {{
  background:linear-gradient(145deg,rgba(5,43,49,.97),rgba(6,31,48,.96));
  border:1px solid rgba(37,222,166,.46);border-radius:18px;padding:20px 21px;
  box-shadow:0 10px 26px rgba(0,0,0,.19);height:100%;
}}
.result-heading {{ display:flex;align-items:center;gap:10px;color:white;font-family:Manrope,sans-serif;font-size:20px;font-weight:800; }}
.result-sub {{ color:#b8d9d5;font-size:12px;margin:3px 0 2px 34px; }}
.result-note {{ background:rgba(5,112,79,.22);border:1px solid rgba(43,230,162,.40);border-radius:12px;padding:12px 13px;color:#edfff8;font-size:12px;margin-top:7px; }}
.feature-strip {{
  display:flex;justify-content:space-around;gap:12px;flex-wrap:wrap;
  background:rgba(4,15,40,.62);border-radius:13px;padding:13px 8px;margin-top:16px;
  border-top:1px solid rgba(108,150,222,.20);
}}
.feature {{ display:flex;align-items:center;gap:9px;color:#18baf1;font-size:23px; }}
.feature b {{ display:block;color:white;font-size:12px; }}
.feature small {{ display:block;color:#c0cfe7;font-size:10px; }}
.footer {{ color:#d0ddf3;text-align:center;font-size:10px;padding:12px 5px 3px;border-top:1px solid rgba(120,158,221,.22);margin-top:10px; }}
div[data-testid="stAlert"] {{ border-radius:11px; }}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div class="logo-wrap">
      <div class="logo-icon">↗</div>
      <div class="logo-title">Credi<span>Lens</span></div>
      <div class="logo-caption">Credit Intelligence Studio</div>
    </div>
    """, unsafe_allow_html=True)
    page = st.radio("Navigation", ["⌂  Home", "ⓘ  About", "▥  Insights"], label_visibility="collapsed")
    st.markdown("""
    <div class="side-quote">“Smarter Decisions.<br>A Stronger Financial Future.”</div>
    <div class="side-line"></div>
    """, unsafe_allow_html=True)

data = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()
metrics = {}
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass

def stat_card(icon, kicker, value, foot, color, tint):
    st.markdown(f"""
    <div class="stat-card">
      <div class="stat-icon" style="color:{color};background:{tint}">{icon}</div>
      <div><div class="stat-kicker">{kicker}</div><div class="stat-value">{value}</div><div class="stat-foot">{foot}</div></div>
    </div>""", unsafe_allow_html=True)

def credit_gauge(score=None):
    value = float(score or 0)
    fig = go.Figure(go.Indicator(
        mode="gauge+number" if score is not None else "gauge",
        value=value,
        number={"suffix":"%","font":{"size":43,"color":"white","family":"Manrope"}},
        gauge={
            "axis":{"range":[0,100],"tickwidth":0,"tickcolor":"rgba(0,0,0,0)","showticklabels":False},
            "bar":{"color":"#20d9c2" if value >= 50 else "#ffbd4a","thickness":.20},
            "bgcolor":"rgba(255,255,255,.035)","borderwidth":0,
            "steps":[
                {"range":[0,30],"color":"#ed354f"},
                {"range":[30,50],"color":"#ff843b"},
                {"range":[50,70],"color":"#ffc52f"},
                {"range":[70,85],"color":"#a9dc31"},
                {"range":[85,100],"color":"#19d68a"}
            ],
        }
    ))
    fig.update_layout(
        height=218,margin=dict(l=14,r=14,t=12,b=0),
        paper_bgcolor="rgba(0,0,0,0)",font={"color":"white"}
    )
    return fig

if page.startswith("⌂"):
    selected_model = metrics.get("selected_model", "Model pending")
    accuracy = metrics.get("results", {}).get(selected_model, {}).get("accuracy")
    accuracy_text = f"{accuracy*100:.1f}%" if accuracy is not None else "Ready to train"
    records_text = f"{len(data):,}+" if not data.empty else "—"

    st.markdown("""
    <div class="hero">
      <h1>Credit Scoring <span>Prediction</span></h1>
      <p>Check your creditworthiness with the power of Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    s1,s2,s3,s4 = st.columns(4, gap="small")
    with s1: stat_card("♟","Sample Applicants",records_text,"Synthetic demo records","#17c5ff","rgba(0,139,255,.19)")
    with s2: stat_card("✓","Model Accuracy",accuracy_text,f"{selected_model}" if accuracy is not None else "Train model to view","#35e8a6","rgba(0,213,145,.17)")
    with s3: stat_card("ϟ","Quick Result","In Seconds","Instant model estimate","#b18aff","rgba(122,69,255,.20)")
    with s4: stat_card("▥","Your Next Step","Build a","Better Credit Future","#ffc04a","rgba(255,166,34,.18)")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    form_col, result_col = st.columns([1.48,1.02], gap="medium")

    with form_col:
        st.markdown("""
        <div class="panel">
          <div class="panel-heading"><span class="panel-symbol">♟</span><span class="panel-title">Applicant Details</span></div>
          <div class="panel-sub">Enter the following information to check your credit score</div>
        """, unsafe_allow_html=True)
        if not MODEL_PATH.exists():
            st.error("The prediction model could not be prepared. Check the app logs and confirm the project dataset is present.")
            if MODEL_TRAINING_ERROR:
                st.caption(f"Training error: {MODEL_TRAINING_ERROR}")
        with st.form("credit_assessment"):
            col1,col2,col3 = st.columns(3, gap="small")
            with col1:
                annual_income = st.number_input("Annual Income (₹)", min_value=0, max_value=100000000, value=500000, step=10000)
            with col2:
                existing_debt = st.number_input("Total Debts (₹)", min_value=0, max_value=100000000, value=100000, step=5000)
            with col3:
                payment_history = st.selectbox("Payment History", ["Good","Average","Poor"])
            with col1:
                loan_amount = st.number_input("Loan Amount (₹)", min_value=0, max_value=100000000, value=200000, step=10000)
            with col2:
                previous_defaults = st.selectbox("Previous Defaults", ["No","Yes"])
            with col3:
                credit_history_years = st.number_input("Credit Age (Years)", min_value=0.0, max_value=60.0, value=5.0, step=.5)
            submitted = st.form_submit_button("🚀  Predict My Credit Score", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with result_col:
        st.markdown("""
        <div class="result-panel">
          <div class="result-heading"><span style="color:#27e6a4;font-size:25px">✦</span> Your Credit Result</div>
          <div class="result-sub">Your estimated creditworthiness</div>
        """, unsafe_allow_html=True)
        if submitted and MODEL_PATH.exists():
            missed_map = {"Good":0, "Average":1, "Poor":3}
            applicant = pd.DataFrame([{
                "annual_income":annual_income,
                "existing_debt":existing_debt,
                "missed_payments":missed_map[payment_history],
                "loan_amount":loan_amount,
                "previous_defaults":1 if previous_defaults == "Yes" else 0,
                "credit_history_years":credit_history_years
            }])
            model = joblib.load(MODEL_PATH)
            score = float(model.predict_proba(applicant)[0,1] * 100)
            st.plotly_chart(credit_gauge(score), use_container_width=True, config={"displayModeBar":False})
            if score >= 80:
                status, label, note, color = "Excellent", "✓", "You are a low predicted credit risk. Your entered details indicate a strong profile.", "#35e8a6"
            elif score >= 65:
                status, label, note, color = "Very Good", "✓", "Your estimated profile looks positive. Continue maintaining timely repayments.", "#8ee66c"
            elif score >= 50:
                status, label, note, color = "Good", "✓", "Your profile is around the positive range. Consistent repayments may help.", "#ffd05a"
            else:
                status, label, note, color = "Needs Attention", "!", "Some details may indicate higher predicted risk. Review debts and repayment history.", "#ff9b68"
            st.markdown(f'<div style="text-align:center;color:{color};font-size:20px;font-weight:800;margin-top:-4px">{status}</div>',unsafe_allow_html=True)
            st.markdown(f'<div class="result-note"><b>{label} &nbsp; {status} credit profile</b><br>{note}</div>',unsafe_allow_html=True)
        else:
            st.plotly_chart(credit_gauge(), use_container_width=True, config={"displayModeBar":False})
            st.markdown('<div style="text-align:center;color:#b9d0e7;font-size:13px;margin-top:-8px">Your result will appear here</div><div class="result-note">✓ &nbsp; Complete the applicant details and select <b>Predict My Credit Score</b>.</div>',unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-strip">
      <div class="feature">♢ <span><b>Secure & Reliable</b><small>Thoughtful data handling</small></span></div>
      <div class="feature">♧ <span><b>Powered by ML</b><small>Smart predictions</small></span></div>
      <div class="feature">◉ <span><b>Fast Results</b><small>Instant estimate</small></span></div>
      <div class="feature">♧ <span><b>Better Tomorrow</b><small>Plan finances wisely</small></span></div>
    </div>
    <div class="footer">© 2026 CrediLens &nbsp; | &nbsp; Credit Scoring with Machine Learning</div>
    """,unsafe_allow_html=True)

elif page.startswith("ⓘ"):
    st.markdown("""
    <div class="hero"><h1>About <span>CrediLens</span></h1>
    <p>A simple creditworthiness estimation experience powered by supervised machine learning.</p></div>
    """,unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div class="panel-title">Smarter Decisions. A Stronger Financial Future.</div>
      <p style="color:#d1def2;line-height:1.8">CrediLens is a student machine-learning project that estimates a sample applicant's creditworthiness from financial information such as annual income, existing debt, loan amount, payment history, previous defaults and credit history length.</p>
      <p style="color:#d1def2;line-height:1.8">The prediction is generated by a classification pipeline trained on a synthetic educational dataset. It is not connected to a bank or credit bureau.</p>
    </div>
    """,unsafe_allow_html=True)
    st.info("For demonstration only. Do not enter real sensitive financial or identity information. This output is not an official credit score, loan approval, or rejection.")

else:
    st.markdown("""
    <div class="hero"><h1>Model <span>Insights</span></h1>
    <p>Performance information from the trained model evaluation.</p></div>
    """,unsafe_allow_html=True)
    if not metrics:
        st.warning("Model insights will appear after the model is trained.")
    else:
        name = metrics.get("selected_model","Selected model")
        vals = metrics.get("results",{}).get(name,{})
        a,b,c,d = st.columns(4)
        for col,key,label in [(a,"accuracy","Accuracy"),(b,"precision","Precision"),(c,"recall","Recall"),(d,"f1_score","F1-score")]:
            with col:
                value=vals.get(key)
                stat_card("✦",label,f"{value*100:.1f}%" if value is not None else "—",name,"#20c8ff","rgba(0,139,255,.17)")
        cm = vals.get("confusion_matrix")
        if cm:
            st.markdown("<div class='panel' style='margin-top:16px'><div class='panel-title'>Prediction summary</div>",unsafe_allow_html=True)
            fig=px.imshow(cm,text_auto=True,labels=dict(x="Predicted",y="Actual",color="Count"),
                          x=["Higher risk","Creditworthy"],y=["Higher risk","Creditworthy"],
                          color_continuous_scale="Blues")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="white",height=350)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown("</div>",unsafe_allow_html=True)
        st.caption("Metrics are measured on a held-out test split of the synthetic learning dataset.")

st.markdown("""
<div style="text-align:center;color:#9eb5d9;font-size:10px;padding:9px 0 0">
CrediLens is an educational prototype using synthetic data — not a financial institution or credit bureau.
</div>
""",unsafe_allow_html=True)
