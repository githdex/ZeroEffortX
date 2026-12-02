"""
PROJECT AGAMOTTO
UAV Flight Anomaly Detection

Is application ka main kaam:
1. Pehle se trained Isolation Forest model load karna.
2. User se flight CSV lena.
3. CSV ke sensor data ko model ke liye prepare karna.
4. Har row ke liye anomaly prediction aur anomaly score nikalna.
5. Anomaly score ko smooth karke final anomaly detect karna.
6. Dashboard par graphs, accuracy aur results dikhana.
7. Final predictions ko CSV mein download karwana.

App run karne ke liye terminal mein:
streamlit run app.py
"""

# ============================================================
# STEP 1: LIBRARIES IMPORT KARNA
# ============================================================

import warnings

# Unnecessary warning messages ko terminal mein show hone se rokta hai.
warnings.filterwarnings("ignore")

from pathlib import Path

# File aur folder ke paths ko easily handle karne ke liye.
import joblib

# Saved machine learning model (.pkl) ko load karne ke liye.
import numpy as np

# Numerical calculations aur arrays ke liye.
import pandas as pd

# CSV read karne aur data process karne ke liye.
import plotly.graph_objects as go

# Interactive graphs aur charts banane ke liye.
import streamlit as st

# Ek figure mein multiple graphs/subplots banane ke liye.
from plotly.subplots import make_subplots


# ============================================================
# STEP 2: PROJECT CONFIGURATION
# ============================================================

# Current Python file jis folder mein hai uska absolute path nikalna.
BASE = Path(__file__).resolve().parent

# Trained Isolation Forest model ki location define karna.
MODEL_PATH = BASE / "train" / "flight_isolation_forest.pkl"

# Demo CSV files jis folder mein rakhi hain uska path.
DEMO_DIR = BASE / "train"

# CSV mein time aur actual anomaly label ke column names.
TIME = "timestamp"
LABEL = "is_anomaly"

# Dashboard graphs mein use hone wale colors.
BLUE = "#2583e8"
RED = "#e53935"
GREEN = "#2fbf8f"
AMBER = "#ffb020"
VIOLET = "#8b6cf6"

# Har severity level ke liye alag color define karna.
SEV_COLOR = {
    "Normal": "#2fbf8f",
    "Low": "#ffd166",
    "Medium": "#ff9f43",
    "Critical": "#e53935"
}

# Score 0.65 ya usse zyada hua toh Medium severity.
# Score 0.85 ya usse zyada hua toh Critical severity.
SEV_CUT_MEDIUM = 0.65
SEV_CUT_CRITICAL = 0.85

# Sensor ke naam mein ye words hon toh usko propulsion category mein rakhenge.
PROPULSION_WORDS = (
    "rpm", "throttle", "battery",
    "voltage", "current", "power", "motor"
)

# Sensor ke naam mein ye words hon toh usko control category mein rakhenge.
CONTROL_WORDS = (
    "roll", "pitch", "yaw",
    "aileron", "elevator", "rudder"
)


# ============================================================
# STEP 3: STREAMLIT PAGE CONFIGURATION
# ============================================================

# Browser tab ka title, icon aur dashboard ki width set karna.
st.set_page_config(
    page_title="UAV Flight Anomaly Detection",
    page_icon="🚁",
    layout="wide"
)

# Current Streamlit version check karna.
# Alag versions mein chart ko full width dikhane ka syntax alag ho sakta hai.
_v = [
    int("".join(ch for ch in x if ch.isdigit()) or 0)
    for x in st.__version__.split(".")[:2]
]

# New Streamlit version mein width="stretch" use karna.
# Old version mein use_container_width=True use karna.
STRETCH = (
    dict(width="stretch")
    if tuple(_v) >= (1, 50)
    else dict(use_container_width=True)
)


# ============================================================
# STEP 4: DASHBOARD KI LOOK AND FEEL / CSS
# ============================================================

# HTML aur CSS use karke dashboard ka appearance customize karna.
st.markdown("""
<style>

.block-container {
    padding-top: 1.2rem;
    max-width: 1300px;
}

.hero {
    padding: 1.5rem 1.8rem;
    border-radius: 20px;
    margin-bottom: 1.1rem;
    color: #fff;
    background: linear-gradient(135deg, #0b1f3a, #0d2f4f, #0b3b3a);
    box-shadow: 0 8px 28px rgba(8, 30, 60, .25);
}

.hero h1 {
    margin: 0;
    font-size: 2.1rem;
    color: #fff;
}

.hero p {
    margin: .4rem 0 .2rem 0;
    color: #b9d6f2;
    font-size: 1.02rem;
}

.chip {
    display: inline-block;
    padding: .15rem .7rem;
    border-radius: 999px;
    font-size: .74rem;
    margin: .5rem .4rem 0 0;
    border: 1px solid #5aa9ff88;
    color: #cfe6ff;
    background: #ffffff12;
}

.pill {
    display: inline-block;
    padding: .12rem .8rem;
    border-radius: 999px;
    font-weight: 700;
    color: #10201a;
}

.sub {
    color: gray;
    font-size: .85rem;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 8px 16px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    font-size: 1.55rem;
}

</style>
""", unsafe_allow_html=True)

# Dashboard ke top par main heading aur project information show karna.
st.markdown("""
<div class="hero">
  <h1>🚁 UAV Flight Anomaly Detection</h1>
  <p>Upload a flight log. The trained Isolation Forest detects unusual flight behaviour.</p>
  <span class="chip">PROJECT AGAMOTTO</span>
  <span class="chip">ML-E1</span>
  <span class="chip">ISOLATION FOREST</span>
  <span class="chip">SMOOTH + LATCH</span>
</div>
""", unsafe_allow_html=True)


# ============================================================
# STEP 5: REUSABLE HELPER FUNCTIONS
# ============================================================

# Ye function dashboard mein bordered container create karta hai.
# Agar purane Streamlit version mein border support nahi hua toh
# normal container return kar dega.
def card():
    try:
        return st.container(border=True)

    except TypeError:
        return st.container()


# Time ko readable format mein display karne ke liye.
# Agar value None hai toh dash show hoga.
# Nahi toh number ko one decimal place ke saath seconds mein dikhayega.
def fmt_s(x):
    return "-" if x is None else f"{x:,.1f} s"


# ============================================================
# STEP 6: TRAINED MODEL LOAD KARNA
# ============================================================

# Is decorator se Streamlit loaded model ko cache kar leta hai.
# Isse har interaction par model baar-baar load nahi hota.
@st.cache_resource
def load_model():

    # Joblib ki help se saved Isolation Forest model load karna.
    return joblib.load(MODEL_PATH)


# Check karna ki trained model file available hai ya nahi.
if not MODEL_PATH.exists():

    # Agar model nahi mila toh dashboard par error show karna.
    st.error(
        f"Trained model not found: `{MODEL_PATH}`. "
        "Train and save your Isolation Forest model at this path, then refresh."
    )

    # Model nahi hai toh application ko aage run nahi karna.
    st.stop()


# Saved model ko load karke model variable mein store karna.
model = load_model()


# Model ke training ke time use hue exact feature names nikalna.
if hasattr(model, "feature_names_in_"):

    # Feature names ko list mein convert karna.
    # Isse prediction ke time same columns aur order use honge.
    FEATURES = list(model.feature_names_in_)

else:

    # Agar model mein feature names available nahi hain,
    # toh baad mein uploaded CSV se numeric features select karenge.
    FEATURES = []


# ============================================================
# STEP 7: CSV READ KARNE KA FUNCTION
# ============================================================

def read_flight(source):

    # Selected CSV file ko Pandas DataFrame mein read karna.
    df = pd.read_csv(source)

    # Column names ke starting aur ending spaces remove karna.
    df.columns = [str(c).strip() for c in df.columns]

    # Check karna ki timestamp column available hai ya nahi.
    if TIME not in df.columns:

        # Agar timestamp nahi hai toh first column ko timestamp naam dena.
        df = df.rename(columns={df.columns[0]: TIME})

    # Timestamp ko numeric format mein convert karna.
    # Invalid values ko NaN bana dena.
    df[TIME] = pd.to_numeric(
        df[TIME],
        errors="coerce"
    )

    # Missing timestamps wali rows remove karna.
    df = df.dropna(subset=[TIME])

    # Flight data ko timestamp ke according sort karna.
    df = df.sort_values(TIME)

    # Same timestamp wali duplicate rows remove karna.
    df = df.drop_duplicates(TIME)

    # Index ko dobara 0 se start karna.
    df = df.reset_index(drop=True)

    # Cleaned DataFrame return karna.
    return df


# ============================================================
# STEP 8: MAIN POST-PROCESSING FUNCTION
# ============================================================

def postprocess(proba, dt, thr, smooth_s, persist_s, latch):

    # Isolation Forest ke anomaly scores ko Pandas Series mein convert karna.
    # Rolling window se moving average calculate karna.
    # Isse sudden score fluctuations smooth ho jaate hain.
    score = pd.Series(proba).rolling(
        max(1, int(round(smooth_s / dt))),
        min_periods=1
    ).mean().to_numpy()

    # Smoothed score ko threshold ke saath compare karna.
    # Score threshold se equal ya greater hua toh True milega.
    above = score >= thr

    # Agar latch False hai toh Raw mode execute hoga.
    if not latch:

        # Check karna ki koi bhi anomaly threshold cross kar rahi hai ya nahi.
        # Agar kar rahi hai toh first True ka index nikalna.
        # Agar koi anomaly nahi hai toh None return karna.
        first = int(np.argmax(above)) if above.any() else None

        # Boolean values True/False ko integer 1/0 mein convert karna.
        # Raw mode mein har row independently decide hogi.
        return score, above.astype(int), first, first

    # Smart mode mein persistence calculate karna.
    # Jaise 5 seconds persistence aur 1 second dt hai toh 5 rows required hongi.
    n = max(1, int(round(persist_s / dt)))

    # Initially har row ko normal yani 0 assign karna.
    flags = np.zeros(len(score), dtype=int)

    # Check karna ki dataset mein required number of rows available hain.
    if len(score) >= n:

        # Consecutive n rows ka sum calculate karna.
        # Agar sum n ke equal hai toh saari n rows threshold ke upar hain.
        run = np.convolve(
            above.astype(int),
            np.ones(n, dtype=int),
            "valid"
        ) == n

        # Check karna ki koi persistent anomaly mili hai ya nahi.
        if run.any():

            # Pehli baar persistent anomaly jahan confirm hui
            # uska starting index find karna.
            start = int(np.argmax(run))

            # Starting point se lekar end tak sab flags 1 kar dena.
            # Isko latch mechanism kehte hain.
            flags[start:] = 1

            # Smoothed score, final flags, starting index
            # aur confirmation index return karna.
            return score, flags, start, start + n - 1

    # Agar persistent anomaly nahi mili toh sab flags 0 rahenge.
    return score, flags, None, None


# ============================================================
# STEP 9: SEVERITY CALCULATE KARNE KA FUNCTION
# ============================================================

def severity(score, flags, dt):

    # Last 5 seconds ka maximum score calculate karna.
    # Isse recent peak anomaly score ke basis par severity decide hogi.
    peak = pd.Series(score).rolling(
        max(1, int(round(5 / dt))),
        min_periods=1
    ).max().to_numpy()

    # Score ke basis par severity level assign karna.
    # 0.85 ya above = Critical.
    # 0.65 ya above = Medium.
    # Otherwise = Low.
    level = np.where(
        peak >= SEV_CUT_CRITICAL,
        "Critical",
        np.where(
            peak >= SEV_CUT_MEDIUM,
            "Medium",
            "Low"
        )
    )

    # Jis row ka anomaly flag 1 hai usko severity dena.
    # Baaki sab rows ko Normal mark karna.
    return np.where(flags == 1, level, "Normal")


# ============================================================
# STEP 10: PERFORMANCE METRICS CALCULATE KARNA
# ============================================================

def prf(y, pred):

    # Actual aur predicted values ko NumPy integer arrays mein convert karna.
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)

    # Actual 1 aur predicted 1 = True Positive.
    tp = int(((y == 1) & (pred == 1)).sum())

    # Actual 0 aur predicted 1 = False Positive.
    fp = int(((y == 0) & (pred == 1)).sum())

    # Actual 1 aur predicted 0 = False Negative.
    fn = int(((y == 1) & (pred == 0)).sum())

    # Actual 0 aur predicted 0 = True Negative.
    tn = int(((y == 0) & (pred == 0)).sum())

    # Precision calculate karna.
    # Agar denominator zero hai toh 0 return karna.
    p = tp / (tp + fp) if tp + fp else 0.0

    # Recall calculate karna.
    r = tp / (tp + fn) if tp + fn else 0.0

    # F1 score calculate karna.
    f1 = (
        2 * p * r / (p + r)
        if p + r else 0.0
    )

    # Accuracy calculate karna.
    accuracy = (tp + tn) / max(len(y), 1)

    # Saare metrics ek dictionary mein return karna.
    return dict(
        precision=p,
        recall=r,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        accuracy=accuracy
    )


# ============================================================
# STEP 11: CONTINUOUS ANOMALY PERIODS FIND KARNA
# ============================================================

def runs(flags):

    # Array ke starting aur ending mein zero add karna.
    # Isse anomaly periods ke start aur end detect karna easy hota hai.
    f = np.r_[
        0,
        np.asarray(flags).astype(int),
        0
    ]

    # Consecutive values ka difference calculate karna.
    d = np.diff(f)

    # Difference +1 ka matlab anomaly start.
    # Difference -1 ka matlab anomaly end.
    # Dono indices ko pairs mein return karna.
    return list(zip(
        np.where(d == 1)[0],
        np.where(d == -1)[0] - 1
    ))


# ============================================================
# STEP 12: SENSOR SHIFT ANALYSIS
# ============================================================

def sensor_shift(df, feats, first):

    # Agar anomaly detect nahi hui ya bahut early detect hui,
    # toh comparison ke liye enough previous data nahi milega.
    if first is None or first < 10:
        return None

    # Anomaly start hone se pehle ka sensor data select karna.
    pre = df[feats].iloc[:first]

    # Anomaly start hone ke baad ki maximum 30 rows select karna.
    post = df[feats].iloc[first:first + 30]

    # Normal flight period ke sensor values ka standard deviation.
    # Missing standard deviations ko 0 karna.
    # Zero division avoid karne ke liye minimum value 1e-6 rakhna.
    spread = pre.std().fillna(0).clip(lower=1e-6)

    # Post-anomaly mean aur pre-anomaly median ka difference.
    # Absolute value lene se negative sign remove ho jayega.
    # Standard deviation se divide karke normalized change nikalna.
    # Extreme values ko 50 tak limit karna.
    # Highest changed sensor ko top par rakhna.
    return (
        (post.mean() - pre.median()).abs() / spread
    ).clip(upper=50).sort_values(ascending=False)


# ============================================================
# STEP 13: SUSPECTED AREA FIND KARNA
# ============================================================

def suspected_area(shift):

    # Agar sensor shift available nahi hai toh None return karna.
    if shift is None:
        return None

    # Propulsion category ke sensors ke changes collect karna.
    prop = [
        v for k, v in shift.items()
        if any(w in k.lower() for w in PROPULSION_WORDS)
    ]

    # Control category ke sensors ke changes collect karna.
    ctrl = [
        v for k, v in shift.items()
        if any(w in k.lower() for w in CONTROL_WORDS)
    ]

    # Dono categories mein sensors nahi hain toh comparison possible nahi.
    if not prop or not ctrl:
        return None

    # Propulsion sensors ka average change calculate karna.
    a = float(np.mean(prop))

    # Control sensors ka average change calculate karna.
    b = float(np.mean(ctrl))

    # Dono average changes mein 20% se kam difference hai
    # toh suspected area clearly decide nahi kar sakte.
    if abs(a - b) < 0.2 * max(a, b):
        return "Mixed / unclear"

    # Jis category ka average change zyada hoga usko return karna.
    return (
        "Propulsion / engine"
        if a > b
        else "Control surfaces"
    )


# ============================================================
# STEP 14: GRAPH MEIN ANOMALY SHADING ADD KARNA
# ============================================================

def add_shading(fig, t, segs, stacked=False, limit=30):

    # Har detected anomaly period ko one by one process karna.
    for i0, i1 in segs[:limit]:

        # Graph mein red transparent rectangle banane ke parameters.
        kw = dict(
            x0=t[i0],
            x1=t[i1],
            fillcolor=RED,
            opacity=0.10,
            line_width=0
        )

        # Agar multiple graphs stacked hain toh sab mein shading add karna.
        if stacked:
            fig.add_vrect(**kw, row="all", col=1)

        # Otherwise normal single graph mein shading add karna.
        else:
            fig.add_vrect(**kw)


# ============================================================
# STEP 15: GRAPH KA COMMON FORMAT SET KARNA
# ============================================================

def tidy(fig, height, **kw):

    # Graph ka size, margins, hover mode aur legend position set karna.
    fig.update_layout(
        height=height,
        margin=dict(l=40, r=20, t=40, b=30),
        hovermode="x unified",

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),

        # Extra layout settings bhi accept karna.
        **kw
    )

    # Formatted graph return karna.
    return fig


# ============================================================
# STEP 16: SIDEBAR CREATE KARNA
# ============================================================

# Sidebar ke andar likhe gaye saare elements left side par show honge.
with st.sidebar:

    # Sidebar ka heading.
    st.header("✈️ Flight input")

    # User ko do options dena:
    # 1. Apni CSV upload karna.
    # 2. Existing demo flight use karna.
    source = st.radio(
        "Source",
        ["Upload a flight CSV", "Try a demo flight"],
        key="source"
    )

    # Initially dono variables empty rakhna.
    uploaded, demo_path = None, None

    # Agar user CSV upload option select karta hai.
    if source == "Upload a flight CSV":

        # CSV upload karne ka option show karna.
        uploaded = st.file_uploader(
            "CSV with a `timestamp` column and the sensor columns",
            type=["csv"],
            key="upload"
        )

    # Agar user demo flight select karta hai.
    else:

        # Train folder mein available saari CSV files find karna.
        demos = sorted(DEMO_DIR.glob("*.csv"))

        # Check karna ki demo CSV files available hain ya nahi.
        if demos:

            # Dropdown create karna jisme demo files ke naam show honge.
            demo_path = st.selectbox(
                "Demo flight",
                demos,
                format_func=lambda p: p.name,
                key="demo"
            )

            # User ko batana ki demo data model ke training data ka part ho sakta hai.
            st.caption(
                "Demo flights come from the training folder, so the model may have seen them: "
                "their scores can look better than on a brand-new flight."
            )

        # Agar folder mein koi CSV nahi mili.
        else:
            st.info("No CSV files found in the train/ folder.")

    # Sidebar mein horizontal divider add karna.
    st.divider()

    # Detection settings ka heading.
    st.header("⚙️ Detection mode")

    # User ko Raw aur Smart mode mein se choose karne dena.
    mode = st.radio(
        "How to decide 0 or 1",
        ["Smart (smooth + latch)", "Raw model output"],
        key="mode",

        # User ko dono modes ka difference explain karna.
        help="Smart: smooth the score, wait until the anomaly persists, then keep the flag ON "
             "(the real labels also stay 1 after a fault). Raw: every second is decided alone."
    )

    # Check karna ki selected mode Smart se start ho raha hai ya nahi.
    smart = mode.startswith("Smart")

    # Smart mode ke additional controls ko expandable section mein rakhna.
    with st.expander("Fine-tune (Smart mode)", expanded=False):

        # Anomaly detect karne ke liye normalized anomaly-score threshold.
        # Default value 0.50 hai.
        thr = st.slider(
            "Threshold on the score",
            0.05, 0.95, 0.50, 0.05,
            disabled=not smart
        )

        # Moving average kitne seconds ka hona chahiye.
        smooth_s = st.slider(
            "Smoothing window (s)",
            1, 15, 3,
            disabled=not smart
        )

        # Anomaly kitne seconds tak continuously rehni chahiye.
        persist_s = st.slider(
            "Must persist for (s)",
            1, 30, 5,
            disabled=not smart
        )

    # Raw mode mein Smart mode ke controls ki zaroorat nahi hoti.
    # Isliye fixed values assign karna.
    if not smart:
        thr, smooth_s, persist_s = 0.5, 1, 1

    # Required CSV columns ko expandable section mein dikhana.
    with st.expander("Required CSV columns"):

        # Agar model ke features available hain toh unke naam show karna.
        # Otherwise numeric sensor columns ki requirement batana.
        st.write(
            "`timestamp` plus:"
            if FEATURES
            else "`timestamp` plus all numeric sensor columns"
        )

        # Model ke required feature names list mein display karna.
        if FEATURES:
            st.code("\n".join(FEATURES), language=None)

    # User ko batana ki actual anomaly label model ko input nahi diya jayega.
    st.caption(
        "`is_anomaly`, if present in the file, is never given to the model. "
        "It is only used to report accuracy and delay."
    )


# ============================================================
# STEP 17: SELECTED FLIGHT CSV READ KARNA
# ============================================================

# DataFrame aur file name ko initially empty rakhna.
df, name = None, None

# CSV read karte waqt error aa sakta hai, isliye try-except use karna.
try:

    # Agar user ne CSV upload ki hai.
    if uploaded is not None:

        # Uploaded CSV read karna aur uska naam save karna.
        df, name = read_flight(uploaded), uploaded.name

    # Agar user ne demo flight select ki hai.
    elif demo_path is not None:

        # Selected demo CSV read karna aur uska filename save karna.
        df, name = read_flight(demo_path), Path(demo_path).name

# Agar CSV read nahi ho payi toh error message show karna.
except Exception as e:

    st.error(f"Could not read that file as a CSV: {e}")


# ============================================================
# STEP 18: CHECK KARNA KI CSV SELECT HUI HAI YA NAHI
# ============================================================

# Agar DataFrame abhi bhi None hai toh user ne file select nahi ki.
if df is None:

    # Dashboard par instructions show karna.
    st.markdown("### How to use this app")

    # Instructions ko three columns mein divide karna.
    c1, c2, c3 = st.columns(3)

    # Har column mein ek instruction show karna.
    for col, icon, title, text in [

        (c1, "1️⃣", "Choose a flight",
         "Upload a CSV in the sidebar, or switch to *Try a demo flight*."),

        (c2, "2️⃣", "Read the verdict",
         "The banner and cards show whether, and exactly when, the flight went wrong."),

        (c3, "3️⃣", "Download",
         "Get `timestamp, anomaly, score` - the exact format the problem statement asks for.")

    ]:

        # Har instruction ko bordered card mein show karna.
        with col, card():

            st.markdown(f"#### {icon} {title}")
            st.write(text)

    # File select na hone par aage ka code execute nahi karna.
    st.stop()


# ============================================================
# STEP 19: DATA VALIDATION
# ============================================================

# Check karna ki dataset mein minimum 5 rows available hain.
if len(df) < 5:

    # Agar rows kam hain toh error show karna.
    st.error("This file has too few rows to analyse.")

    # Application ko stop karna.
    st.stop()


# Check karna ki model ke feature names available hain ya nahi.
if not FEATURES:

    # Agar available nahi hain toh CSV ke numeric columns select karna.
    # Timestamp, actual label aur prediction columns ko exclude karna.
    FEATURES = [
        c for c in df.select_dtypes(include="number").columns
        if c not in (
            TIME,
            LABEL,
            "anomaly",
            "predicted_anomaly"
        )
    ]


# Model ke required features mein se missing columns find karna.
missing = [
    c for c in FEATURES
    if c not in df.columns
]

# Check karna ki koi required column missing toh nahi.
if missing:

    # Missing column names ke saath error show karna.
    st.error(
        "This CSV is missing columns the model needs: "
        + ", ".join(missing)
    )

    # Required columns na milne par prediction stop karna.
    st.stop()


# ============================================================
# STEP 20: MODEL KE LIYE INPUT DATA PREPARE KARNA
# ============================================================

# Original DataFrame mein se sirf model ke required sensor columns select karna.
X = df[FEATURES]

# Sensor values ko numeric format mein convert karna.
# Agar koi invalid text value hai toh usko NaN bana dena.
X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

# Positive aur negative infinity ko NaN mein replace karna.
# Trained pipeline ka saved preprocessing pipeline (if included during training) missing values handle karta hai.
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# STEP 21: ISOLATION FOREST SE PREDICTION KARNA
# ============================================================

# Isolation Forest ka predict() output:
# 1 = Normal row, -1 = Anomaly row.
# Isliye anomaly ko 1 aur normal ko 0 mein convert kar rahe hain.
try:
    predictions = model.predict(X)
    raw_flags = (predictions == -1).astype(int)

    # decision_function mein normal rows ka score higher hota hai
    # aur anomalous rows ka score lower hota hai.
    # Minus sign lagakar anomaly score ki direction ulat rahe hain.
    raw_anomaly_score = -model.decision_function(X)

except ValueError as e:
    st.error(
        "Model prediction failed. Check that your Isolation Forest training "
        "pipeline handles missing values and that the CSV feature columns "
        f"match the training features. Details: {e}"
    )
    st.stop()

# Isolation Forest score probability nahi hota.
# Sigmoid transformation se decision score ko dashboard-friendly 0–1 scale
# par la rahe hain. Decision boundary (decision_function = 0) par score 0.5.
# Ye probability nahi hai, lekin same trained model ke flights mein
# score ka scale percentile-rank method ke comparison mein consistent rahega.
scaled_score = np.clip(10 * raw_anomaly_score, -60, 60)
proba = 1 / (1 + np.exp(-scaled_score))


# ============================================================
# STEP 22: TIMESTAMP AUR SAMPLING INTERVAL NIKALNA
# ============================================================

# Timestamp column ko NumPy float array mein convert karna.
t = df[TIME].to_numpy(float)

# Consecutive timestamps ka difference calculate karna.
# Median difference ko sampling interval dt maana gaya hai.
# Agar valid positive interval nahi milta toh default 1 second use karna.
dt = (
    float(np.median(np.diff(t)))
    if len(t) > 1 and np.median(np.diff(t)) > 0
    else 1.0
)


# ============================================================
# STEP 23: POST-PROCESSING APPLY KARNA
# ============================================================

# Normalized anomaly score ko smooth karke final anomaly flags generate karna.
# Smart mode mein persistence aur latch bhi apply honge.
score, flags, first, confirm = postprocess(
    proba,
    dt,
    thr,
    smooth_s,
    persist_s,
    smart
)

# Raw mode mein Isolation Forest ke original predict() labels use karna.
# Smart mode mein upar wala smoothed score + persistence + latch apply hota hai.
if not smart:
    flags = raw_flags
    first = int(np.argmax(flags)) if flags.any() else None
    confirm = first


# ============================================================
# STEP 24: SEVERITY CALCULATE KARNA
# ============================================================

# Har row ko Normal, Low, Medium ya Critical severity dena.
sev = severity(
    score,
    flags,
    dt
)


# ============================================================
# STEP 25: ANOMALY PERIODS FIND KARNA
# ============================================================

# Continuous anomaly flags ke starting aur ending indices find karna.
segs = runs(flags)


# ============================================================
# STEP 26: ACTUAL LABELS EXTRACT KARNA
# ============================================================

# Check karna ki uploaded CSV mein is_anomaly column available hai.
if LABEL in df.columns:

    # Actual labels ko integer NumPy array mein convert karna.
    # Missing labels ko yahan 0 yani normal maana gaya hai.
    y_true = df[LABEL].fillna(0).astype(int).to_numpy()

else:

    # Agar actual labels nahi hain toh None assign karna.
    y_true = None


# ============================================================
# STEP 27: DETECTION TIME AUR DELAY CALCULATE KARNA
# ============================================================

# First anomaly index ko actual timestamp mein convert karna.
# Agar anomaly nahi mili toh None.
first_t = (
    None
    if first is None
    else float(t[first])
)

# Actual fault ka first timestamp find karna.
# np.argmax(y_true == 1) first actual anomaly ka index deta hai.
# Agar actual anomaly nahi hai toh None.
fault_t = (
    float(t[int(np.argmax(y_true == 1))])
    if y_true is not None and y_true.sum()
    else None
)

# Detection delay initially None rakhna.
delay = None

# Agar actual fault ka timestamp available hai toh delay calculate karna.
if y_true is not None and fault_t is not None:

    # Predicted anomaly start aur actual fault start ka difference.
    delay = (
        first_t - fault_t
        if first_t is not None
        else None
    )


# ============================================================
# STEP 28: PEAK SEVERITY FIND KARNA
# ============================================================

# Check karna ki flight mein Critical, Medium ya Low mein se
# sabse highest severity kaunsi present hai.
# Agar koi anomaly nahi hai toh Normal return karna.
peak = next(
    (
        s for s in ("Critical", "Medium", "Low")
        if (sev == s).any()
    ),
    "Normal"
)


# ============================================================
# STEP 29: SENSOR SHIFT AUR SUSPECTED AREA
# ============================================================

# Anomaly start hone ke aas-paas sensors mein kitna change hua calculate karna.
shift = sensor_shift(
    df,
    FEATURES,
    first
)

# Sensor shift ke basis par suspected area ka simple estimate lagana.
area = suspected_area(shift)


# ============================================================
# STEP 30: MAIN DASHBOARD HEADLINE
# ============================================================

# Selected flight ka naam dashboard par show karna.
st.subheader(f"Flight: {name}")

# Check karna ki anomaly detect hui hai ya nahi.
if first_t is None:

    # Agar actual labels mein fault hai lekin model ne detect nahi kiya.
    if y_true is not None and y_true.sum():

        st.warning(
            "No anomaly was flagged, but this file says a fault exists: "
            "the model missed it."
        )

    # Agar koi anomaly detect nahi hui aur actual fault bhi nahi hai.
    else:

        st.success(
            "No anomaly detected: this flight looks normal."
        )

# Agar anomaly detect ho gayi hai.
else:

    # Smart mode mein confirmation time bhi message mein add karna.
    extra = (
        f" (confirmed at {t[confirm]:,.1f} s)"
        if smart and confirm is not None
        else ""
    )

    # First detected anomaly ka message create karna.
    msg = (
        f"Anomaly detected: the trouble begins at "
        f"**{first_t:,.1f} s**{extra}."
    )

    # Agar actual labels ke according flight normal hai,
    # toh detected anomaly false alarm ho sakti hai.
    if y_true is not None and not y_true.sum():

        st.warning(
            msg +
            " The file says this flight is normal, so this is a false alarm."
        )

    # Otherwise anomaly message ko error style mein show karna.
    else:

        st.error(msg)


# ============================================================
# STEP 31: KPI CARDS CREATE KARNA
# ============================================================

# Dashboard mein six equal columns create karna.
k = st.columns(6)

# Har KPI ke liye label, value aur short description define karna.
cards = [

    # Total rows aur flight duration.
    (
        "Rows / duration",
        f"{len(df):,}",
        f"{t[-1] - t[0]:,.0f} s at {1 / dt:.1f} Hz"
    ),

    # First detected anomaly ka time.
    (
        "First flag",
        fmt_s(first_t),
        "where the anomaly starts"
    ),

    # Actual fault aur detected fault ke beech ka delay.
    (
        "Detection delay",
        (
            "-"
            if y_true is None or fault_t is None
            else ("missed" if delay is None else fmt_s(delay))
        ),
        (
            "needs is_anomaly in the file"
            if y_true is None
            else (
                "no fault in file"
                if fault_t is None
                else f"fault began {fmt_s(fault_t)}"
            )
        )
    ),

    # Kitne percentage rows anomaly flagged hain.
    (
        "Flagged rows",
        f"{100 * flags.mean():.1f}%",
        f"{int(flags.sum()):,} of {len(flags):,}"
    ),

    # Dataset ka highest anomaly score.
    (
        "Max score",
        f"{score.max():.2f}",
        "highest anomaly score"
    ),

    # Flight ki highest severity.
    (
        "Peak severity",
        peak,
        "Low / Medium / Critical"
    )
]


# Six columns mein one by one KPI cards show karna.
for col, (label, value, sub) in zip(k, cards):

    # Har KPI ko bordered container mein show karna.
    with col, card():

        # Main metric show karna.
        st.metric(label, value)

        # Metric ke neeche small description show karna.
        st.markdown(
            f'<span class="sub">{sub}</span>',
            unsafe_allow_html=True
        )


# Thodi empty spacing add karna.
st.write("")


# ============================================================
# STEP 32: SEVEN DASHBOARD TABS CREATE KARNA
# ============================================================

# Dashboard ko seven sections mein divide karna.
# Har tab ka apna alag purpose hai.
tab_over, tab_sens, tab_score, tab_acc, tab_eda, tab_model, tab_out = st.tabs(
    [
        "📊 Overview",
        "📈 Sensors",
        "🎯 Score & severity",
        "✅ Accuracy",
        "🧪 Data & EDA",
        "🧠 Model",
        "⬇️ Predictions"
    ]
)


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

# Overview tab ke andar ka code.
with tab_over:

    # Dashboard ko two sections mein divide karna.
    left, right = st.columns([1, 1.6])

    # LEFT SIDE: GAUGE
    with left, card():

        # Plotly indicator se gauge create karna.
        gauge = go.Figure(
            go.Indicator(

                # Gauge ke saath numerical value bhi show karna.
                mode="gauge+number",

                # Maximum score ko percentage mein convert karna.
                value=float(score.max()) * 100,

                # Number ke end mein percentage symbol lagana.
                number=dict(suffix="%"),

                # Gauge ka title.
                title=dict(text="Highest anomaly score"),

                # Gauge ka appearance aur color ranges define karna.
                gauge=dict(

                    # Gauge ki range 0 se 100 percent rakhna.
                    axis=dict(range=[0, 100]),

                    # Gauge ki main bar ka color.
                    bar=dict(color="#1f2937"),

                    # Different score levels ke liye colors.
                    steps=[
                        dict(range=[0, 50], color="#b7ebd5"),
                        dict(range=[50, 65], color="#ffe29a"),
                        dict(range=[65, 85], color="#ffc08a"),
                        dict(range=[85, 100], color="#ff9a9a")
                    ],

                    # Current threshold ko gauge par mark karna.
                    threshold=dict(
                        line=dict(color=RED, width=4),
                        value=thr * 100
                    )
                )
            )
        )

        # Gauge ka size aur margins set karna.
        gauge.update_layout(
            height=250,
            margin=dict(l=20, r=20, t=50, b=10)
        )

        # Gauge ko Streamlit dashboard par display karna.
        st.plotly_chart(gauge, **STRETCH)

        # Total flagged rows ka percentage progress bar mein show karna.
        st.progress(
            float(flags.mean()),
            text=f"{100 * flags.mean():.1f}% of the flight is flagged"
        )


    # RIGHT SIDE: FLIGHT STATUS TIMELINE
    with right, card():

        # Timeline ka heading.
        st.markdown("#### Flight status timeline")

        # Har timestamp ke liye ek small bar create karna.
        # Bar ka color us row ki severity ke according hoga.
        strip = go.Figure(
            go.Bar(
                x=t,
                y=np.ones(len(t)),
                width=dt,

                marker=dict(
                    color=[SEV_COLOR[s] for s in sev],
                    line_width=0
                ),

                # Hover karne par severity aur time show karna.
                hovertext=sev,
                hoverinfo="text+x"
            )
        )

        # Timeline graph ka layout set karna.
        strip.update_layout(
            height=110,
            margin=dict(l=10, r=10, t=5, b=30),
            yaxis=dict(visible=False),
            xaxis_title="time (s)",
            bargap=0
        )

        # Timeline graph display karna.
        st.plotly_chart(strip, **STRETCH)

        # Severity counts display karne ke liye four columns.
        c = st.columns(4)

        # Dataset mein har severity kitni baar aayi uska count nikalna.
        counts = pd.Series(sev).value_counts()

        # Normal, Low, Medium aur Critical ke counts show karna.
        for col, lvl in zip(
            c,
            ["Normal", "Low", "Medium", "Critical"]
        ):

            col.markdown(
                f'<span class="pill" style="background:{SEV_COLOR[lvl]}">'
                f'{lvl}</span> {int(counts.get(lvl, 0)):,}',
                unsafe_allow_html=True
            )

        # Agar anomaly periods available hain toh unki table banana.
        if segs:

            st.write("")

            # Har anomaly period ka start, end, duration aur rows calculate karna.
            seg_table = pd.DataFrame([
                dict(
                    start_s=t[a],
                    end_s=t[b],
                    duration_s=t[b] - t[a] + dt,
                    rows=b - a + 1
                )
                for a, b in segs
            ])

            st.markdown("**Anomaly periods**")

            # Anomaly periods ki table display karna.
            st.dataframe(
                seg_table.round(1),
                hide_index=True,
                **STRETCH
            )


    # ========================================================
    # OVERVIEW: SENSOR SHIFT ANALYSIS
    # ========================================================

    st.markdown(
        "#### 🔍 What changed most when the anomaly started?"
    )

    # Agar sensor shift calculate nahi hua.
    if shift is None:

        st.info(
            "Needs a detected anomaly that starts after the first few seconds of the flight."
        )

    else:

        # Sensor graph aur metrics ko two columns mein divide karna.
        a, b = st.columns([1.5, 1])

        # LEFT: TOP CHANGED SENSORS GRAPH.
        with a, card():

            # Highest changed eight sensors select karna.
            # Reverse karne se highest value graph mein upar show hogi.
            top = shift.head(8)[::-1]

            # Horizontal bar graph create karna.
            fig = go.Figure(
                go.Bar(
                    x=top.values,
                    y=top.index,
                    orientation="h",
                    marker=dict(color=AMBER)
                )
            )

            # Graph ka layout aur x-axis title set karna.
            fig.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis_title="change vs normal part of the flight (sigma, capped at 50)"
            )

            # Sensor shift graph display karna.
            st.plotly_chart(fig, **STRETCH)

        # RIGHT: SENSOR AND AREA METRICS.
        with b, card():

            # Sabse zyada change hone wale sensor ka naam show karna.
            st.metric(
                "Most changed sensor",
                shift.index[0]
            )

            # Suspected area show karna.
            st.metric(
                "Suspected area",
                area or "Not clear"
            )

            # User ko batana ki ye actual trained classification nahi hai.
            st.caption(
                "The suspected area is a simple guess from sensor names "
                "(propulsion vs control surfaces), not a trained fault classifier."
            )


    # ========================================================
    # OVERVIEW: FLIGHT INSPECTOR
    # ========================================================

    st.markdown("#### ⏱️ Flight inspector")

    # Slider ka default time:
    # Agar anomaly mili hai toh first anomaly time.
    # Otherwise flight ka middle timestamp.
    default_t = (
        float(first_t)
        if first_t is not None
        else float(t[len(t) // 2])
    )

    # User ko flight ke kisi bhi timestamp par move karne dena.
    t_sel = st.slider(
        "Move through the flight (s)",
        float(t[0]),
        float(t[-1]),
        default_t,
        float(dt),
        key=f"tsel_{name}"
    )

    # Selected time ke sabse close timestamp ka index find karna.
    idx = int(
        np.abs(t - t_sel).argmin()
    )

    # Selected timestamp ki severity aur anomaly score show karna.
    st.markdown(
        f'At **{t[idx]:,.1f} s** the status is '
        f'<span class="pill" style="background:{SEV_COLOR[sev[idx]]}">'
        f'{sev[idx]}</span> '
        f'&nbsp; score **{score[idx]:.2f}** '
        f'&nbsp; raw anomaly score **{proba[idx]:.2f}**',
        unsafe_allow_html=True
    )

    # Sensor metrics show karne ke liye four columns.
    cols = st.columns(4)

    # Har feature ka selected timestamp par value show karna.
    for i, f in enumerate(FEATURES):

        # Selected sensor ka current value.
        v = df[f].iloc[idx]

        # Previous timestamp se sensor ka difference calculate karna.
        d = (
            None
            if idx == 0
            else v - df[f].iloc[idx - 1]
        )

        # Four columns ko repeat karke sensor metrics display karna.
        cols[i % 4].metric(
            f,

            # Missing value hai toh dash, otherwise two decimal places.
            "-" if pd.isna(v) else f"{v:,.2f}",

            # Previous reading se difference display karna.
            None if d is None or pd.isna(d) else f"{d:+,.2f}",

            # Delta color ko neutral rakhna.
            delta_color="off"
        )


# ============================================================
# TAB 2: SENSORS
# ============================================================

with tab_sens:

    # Sensor selection, graph view aur zoom settings ke liye columns.
    c1, c2, c3 = st.columns([3, 1.2, 1])

    # User ko multiple sensors select karne dena.
    # Default mein first six features selected honge.
    chosen = c1.multiselect(
        "Sensors to show",
        FEATURES,
        default=FEATURES[:6],
        key="sensors"
    )

    # User stacked ya single large chart select kar sakta hai.
    view = c2.radio(
        "View",
        ["Stacked", "One big chart"],
        key="view",
        horizontal=True
    )

    # Optional zoom slider.
    ranger = c3.checkbox(
        "Zoom slider",
        value=False,
        key="ranger"
    )

    # Agar user ne koi sensor select nahi kiya.
    if not chosen:

        st.info("Pick at least one sensor.")

    else:

        # Check karna ki selected view stacked hai ya nahi.
        stacked = view == "Stacked"

        # Total selected sensors ki count.
        n = len(chosen)

        # Stacked mode mein har sensor ke liye separate subplot banana.
        # Otherwise single Plotly figure create karna.
        fig = (
            make_subplots(
                rows=n,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=chosen
            )
            if stacked
            else go.Figure()
        )

        # Selected sensors ko one by one process karna.
        for j, s_name in enumerate(chosen):

            # Selected sensor values ko numeric format mein convert karna.
            y = pd.to_numeric(
                df[s_name],
                errors="coerce"
            )

            # Agar stacked mode hai.
            if stacked:

                # Current sensor ka subplot position.
                pos = dict(
                    row=j + 1,
                    col=1
                )

                # Normal sensor readings ki blue line add karna.
                fig.add_trace(
                    go.Scattergl(
                        x=t,
                        y=y,
                        mode="lines",
                        name="Normal",
                        legendgroup="n",
                        showlegend=(j == 0),
                        line=dict(color=BLUE, width=1.6)
                    ),
                    **pos
                )

                # Sirf anomalous rows ki red line aur markers add karna.
                fig.add_trace(
                    go.Scattergl(
                        x=t,
                        y=y.where(flags == 1),
                        mode="lines+markers",
                        name="Anomaly",
                        legendgroup="a",
                        showlegend=(j == 0),
                        line=dict(color=RED, width=2.4),
                        marker=dict(size=4, color=RED)
                    ),
                    **pos
                )

            # Agar single large chart mode hai.
            else:

                # Har sensor ko same graph mein line ke roop mein add karna.
                fig.add_trace(
                    go.Scattergl(
                        x=t,
                        y=y,
                        mode="lines",
                        name=s_name,
                        line=dict(width=1.8)
                    )
                )

        # Anomaly periods ke peeche light red shading add karna.
        add_shading(
            fig,
            t,
            segs,
            stacked
        )

        # Important timestamps ke vertical markers prepare karna.
        marks = (
            [(first_t, RED, "solid")]
            if first_t is not None
            else []
        ) + (
            [(fault_t, "gray", "dot")]
            if fault_t is not None
            else []
        ) + [
            (t[idx], VIOLET, "dash")
        ]

        # Har important timestamp ke liye vertical line add karna.
        for vx, colr, dash in marks:

            line = dict(
                color=colr,
                width=1.6,
                dash=dash
            )

            # Stacked graph mein sab subplots par line add karna.
            if stacked:

                fig.add_vline(
                    x=vx,
                    line=line,
                    row="all",
                    col=1
                )

            # Single graph mein normal vertical line add karna.
            else:

                fig.add_vline(
                    x=vx,
                    line=line
                )

        # Graph ko common formatting dena.
        tidy(
            fig,
            210 * n + 60 if stacked else 520
        )

        # Agar zoom slider selected hai toh x-axis par slider add karna.
        if ranger:

            if stacked:

                fig.update_xaxes(
                    rangeslider=dict(
                        visible=True,
                        thickness=0.05
                    ),
                    row=n,
                    col=1
                )

            else:

                fig.update_xaxes(
                    rangeslider=dict(visible=True)
                )

        # X-axis ka title time set karna.
        if stacked:

            fig.update_xaxes(
                title_text="time (s)",
                row=n,
                col=1
            )

        else:

            fig.update_xaxes(
                title_text="time (s)"
            )

        # Graph ke colors aur markers ka meaning batana.
        st.caption(
            "Blue = normal | Red = flagged by the model | "
            "shaded = anomaly period | dashed violet = "
            "the Flight inspector time (Overview tab)."
        )

        # Final sensor graph display karna.
        st.plotly_chart(fig, **STRETCH)


# ============================================================
# TAB 3: SCORE AND SEVERITY
# ============================================================

with tab_score:

    # Empty Plotly figure create karna.
    fig = go.Figure()

    # Isolation Forest ka normalized raw anomaly score graph par add karna.
    fig.add_trace(
        go.Scatter(
            x=t,
            y=proba,
            name="Raw anomaly score",
            mode="lines",
            line=dict(color=AMBER, width=1),
            opacity=0.6
        )
    )

    # Moving average ke baad wali smoothed score line add karna.
    fig.add_trace(
        go.Scatter(
            x=t,
            y=score,
            name="Smoothed score",
            mode="lines",
            line=dict(color=GREEN, width=2.6)
        )
    )

    # Threshold ko graph par horizontal dashed line se show karna.
    fig.add_hline(
        y=thr,
        line=dict(color=RED, dash="dash"),
        annotation_text=f"threshold {thr:.2f}",
        annotation_position="top left"
    )

    # Detected anomaly periods par red shading add karna.
    add_shading(fig, t, segs)

    # Agar anomaly detect hui hai toh uske starting point par vertical line.
    if first_t is not None:

        fig.add_vline(
            x=first_t,
            line=dict(color=RED, width=2)
        )

    # Y-axis ko 0 se 1.02 tak set karna.
    fig.update_yaxes(
        range=[0, 1.02],
        title_text="anomaly score (0 to 1)"
    )

    # X-axis ko timestamp ke liye set karna.
    fig.update_xaxes(
        title_text="time (s)"
    )

    # Score graph ko format karke dashboard par show karna.
    st.plotly_chart(
        tidy(fig, 380),
        **STRETCH
    )

    # Neeche severity chart aur explanation ke liye two columns.
    a, b = st.columns([1.3, 1])

    # LEFT: SEVERITY TIMELINE.
    with a, card():

        st.markdown("**Severity over time**")

        # Har timestamp ke liye severity color ka bar create karna.
        s2 = go.Figure(
            go.Bar(
                x=t,
                y=np.ones(len(t)),
                width=dt,
                marker=dict(
                    color=[SEV_COLOR[s] for s in sev],
                    line_width=0
                ),
                hovertext=sev,
                hoverinfo="text+x"
            )
        )

        # Severity chart ka layout.
        s2.update_layout(
            height=140,
            margin=dict(l=10, r=10, t=5, b=30),
            yaxis=dict(visible=False),
            bargap=0,
            xaxis_title="time (s)"
        )

        # Severity chart display karna.
        st.plotly_chart(s2, **STRETCH)

    # RIGHT: SEVERITY EXPLANATION.
    with b, card():

        st.markdown("**How severity is decided**")

        # User ko batana ki severity recent peak score se decide hoti hai.
        st.write(
            f"After a row is flagged, the recent peak of the score decides: "
            f"**Low** (below {SEV_CUT_MEDIUM}), "
            f"**Medium** ({SEV_CUT_MEDIUM} to {SEV_CUT_CRITICAL}), "
            f"**Critical** ({SEV_CUT_CRITICAL}+)."
        )

    # Raw anomaly score aur smoothed score ka difference explain karna.
    st.info(
        "**Score** = Isolation Forest ke decision_function score ka sigmoid-scaled version (0–1), "
        "jise smoothing window mein average kiya gaya hai. Ye probability nahi hai."
    )


# ============================================================
# TAB 4: ACCURACY
# ============================================================

with tab_acc:

    # Check karna ki actual labels available hain ya nahi.
    if y_true is None:

        # Actual labels nahi hain toh accuracy calculate nahi kar sakte.
        st.info(
            "This file has no `is_anomaly` column, so there is nothing "
            "to compare the predictions with. Upload a labelled flight "
            "to see precision, recall, F1 and delay."
        )

    else:

        # Current mode ke final predictions ki performance calculate karna.
        m = prf(y_true, flags)

        # Step 21 mein Isolation Forest ke direct predictions se raw_flags
        # pehle hi ban chuke hain; yahan unhi ka metric calculate karna.

        # Raw model predictions ki performance calculate karna.
        m_raw = prf(y_true, raw_flags)

        # Four metrics display karne ke liye columns.
        c = st.columns(4)

        # Precision, Recall, F1 aur Accuracy ki values show karna.
        for col, (label, val) in zip(
            c,
            [
                ("Precision", m["precision"]),
                ("Recall", m["recall"]),
                ("F1 score", m["f1"]),
                ("Accuracy", m["accuracy"])
            ]
        ):

            # Har metric ko bordered card mein show karna.
            with col, card():

                # Metric value ko three decimal places mein display karna.
                st.metric(
                    label,
                    f"{val:.3f}"
                )

        # Precision aur recall ka meaning user ko explain karna.
        st.caption(
            "Precision: of the rows we flagged, how many were truly anomalous. "
            "Recall: of the truly anomalous rows, how many we flagged. "
            "These compare our flags with the `is_anomaly` column of THIS file, "
            "so they change from flight to flight."
        )

        # Confusion matrix aur comparison table ke liye two columns.
        a, b = st.columns([1, 1.2])

        # LEFT: CONFUSION MATRIX.
        with a, card():

            st.markdown("**Confusion matrix**")

            # Confusion matrix ka 2D array create karna.
            # First row = Actual Normal.
            # Second row = Actual Anomaly.
            z = [
                [m["tn"], m["fp"]],
                [m["fn"], m["tp"]]
            ]

            # Plotly Heatmap se confusion matrix visualize karna.
            hm = go.Figure(
                go.Heatmap(
                    z=z,
                    x=["pred normal", "pred anomaly"],
                    y=["true normal", "true anomaly"],

                    # Har cell ke andar actual count display karna.
                    text=[
                        [f"{v:,}" for v in r]
                        for r in z
                    ],

                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False
                )
            )

            # Confusion matrix ka layout.
            hm.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis=dict(autorange="reversed")
            )

            # Heatmap display karna.
            st.plotly_chart(hm, **STRETCH)

        # RIGHT: RAW AUR CURRENT MODE COMPARISON.
        with b, card():

            st.markdown("**Raw model vs the current mode**")

            # Raw aur current mode ke metrics ki comparison DataFrame banana.
            cmp = pd.DataFrame([

                dict(
                    version="Raw Isolation Forest (row by row)",
                    precision=m_raw["precision"],
                    recall=m_raw["recall"],
                    f1=m_raw["f1"],
                    false_alarms=m_raw["fp"],
                    missed=m_raw["fn"]
                ),

                dict(
                    version=f"Current mode: {mode}",
                    precision=m["precision"],
                    recall=m["recall"],
                    f1=m["f1"],
                    false_alarms=m["fp"],
                    missed=m["fn"]
                )

            ]).round(3)

            # Comparison table display karna.
            st.dataframe(
                cmp,
                hide_index=True,
                **STRETCH
            )

            # Smart mode ke benefit ko explain karna.
            st.caption(
                "Smooth + latch usually helps because a real fault is "
                "a lasting change, not a one-second blip."
            )

        # Agar actual fault timestamp available hai toh detection delay show karna.
        if fault_t is not None:

            st.success(
                f"True fault began at {fault_t:,.1f} s; "
                f"first flag at {fmt_s(first_t)}; "
                f"detection delay "
                f"{('missed' if delay is None else fmt_s(delay))} "
                f"(negative = flagged early)."
            )


# ============================================================
# TAB 5: DATA AND EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

with tab_eda:

    # Data quality aur sensor statistics ke liye two columns.
    a, b = st.columns(2)

    # LEFT: MISSING VALUES ANALYSIS.
    with a, card():

        st.markdown("**Data quality**")

        # Har sensor column mein missing values count karna.
        miss = df[FEATURES].isna().sum()

        # Total missing sensor values display karna.
        st.metric(
            "Missing cells in sensor columns",
            f"{int(miss.sum()):,}"
        )

        # Agar missing values hain toh unki details show karna.
        if miss.sum():

            # Sirf un columns ko display karna jahan missing values hain.
            st.dataframe(
                miss[miss > 0].rename("missing").to_frame(),
                **STRETCH
            )

        # Agar missing values nahi hain.
        else:

            st.write(
                "No missing values. "
                "(The model also has a saved preprocessing pipeline (if included during training) that fills gaps.)"
            )

    # RIGHT: DESCRIPTIVE STATISTICS.
    with b, card():

        st.markdown("**Sensor summary**")

        # Sensor features ke mean, standard deviation, minimum aur maximum nikalna.
        # describe() statistics calculate karta hai.
        # .T table ko transpose karta hai.
        # Sirf required four statistics display karna.
        st.dataframe(
            df[FEATURES].describe().T[
                ["mean", "std", "min", "max"]
            ].round(2),
            **STRETCH
        )

    # Histogram aur correlation graph ke liye two columns.
    c1, c2 = st.columns(2)

    # LEFT: NORMAL VS FLAGGED DISTRIBUTION.
    with c1, card():

        st.markdown("**Distribution: normal vs flagged**")

        # User ko dropdown se sensor select karne dena.
        sensor = st.selectbox(
            "Sensor",
            FEATURES,
            key="dist_sensor"
        )

        # Selected sensor ke values ko numeric format mein convert karna.
        yv = pd.to_numeric(
            df[sensor],
            errors="coerce"
        )

        # 1st aur 99th percentile calculate karna.
        # Isse extreme values ki wajah se graph distort nahi hoga.
        lo, hi = np.nanpercentile(
            yv,
            [1, 99]
        )

        # Empty Plotly figure create karna.
        hist = go.Figure()

        # Normal rows ka histogram add karna.
        hist.add_trace(
            go.Histogram(
                x=yv[flags == 0],
                name="Normal",
                marker_color=BLUE,
                opacity=0.65
            )
        )

        # Anomaly flagged rows ka histogram add karna.
        hist.add_trace(
            go.Histogram(
                x=yv[flags == 1],
                name="Flagged",
                marker_color=RED,
                opacity=0.65
            )
        )

        # Dono histograms ko overlay mode mein display karna.
        hist.update_layout(
            barmode="overlay",
            height=300,
            margin=dict(l=10, r=10, t=10, b=30),
            xaxis_range=[lo, hi]
        )

        # Histogram display karna.
        st.plotly_chart(hist, **STRETCH)

        st.caption(
            "The view is cut to the 1st-99th percentile "
            "so extreme values do not squash the chart."
        )

    # RIGHT: CORRELATION HEATMAP.
    with c2, card():

        st.markdown("**Sensor correlation**")

        # Sabhi sensor features ke beech correlation calculate karna.
        corr = df[FEATURES].corr()

        # Correlation matrix ko heatmap mein convert karna.
        ch = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.columns,

                # Correlation ki fixed range -1 se +1.
                zmin=-1,
                zmax=1,

                colorscale="RdBu",
                reversescale=True
            )
        )

        # Heatmap ka layout set karna.
        ch.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(autorange="reversed")
        )

        # Correlation heatmap display karna.
        st.plotly_chart(ch, **STRETCH)


# ============================================================
# TAB 6: MODEL INFORMATION
# ============================================================

with tab_model:

    # Check karna ki saved object ek Pipeline hai ya direct classifier.
    # Agar Pipeline hai toh uska last estimator extract karna.
    # Otherwise model ko directly classifier maan lena.
    clf = (
        model.steps[-1][1]
        if hasattr(model, "steps")
        else model
    )

    # Model details aur feature importance graph ke liye columns.
    a, b = st.columns([1, 1.3])

    # LEFT: MODEL CARD.
    with a, card():

        st.markdown("**Model card**")

        # Isolation Forest ki important settings show karna.
        st.write(f"- **Type:** {type(clf).__name__}")
        st.write(f"- **Trees:** {getattr(clf, 'n_estimators', 'not available')}")
        st.write(f"- **Contamination:** {getattr(clf, 'contamination', 'not available')}")

        # Pipeline hai toh saved preprocessing bhi model ke saath load hoti hai.
        st.write(
            f"- **Pipeline:** {'Yes' if hasattr(model, 'steps') else 'No'}"
        )

        # Model ko kitne sensor features diye ja rahe hain.
        st.write(
            f"- **Input:** {len(FEATURES)} sensor columns, one row at a time"
        )

        # Isolation Forest ka original output explain karna.
        st.write("- **Predict output:** 1 = Normal, -1 = Anomaly")
        st.write("- **Score:** decision_function; lower values mean more unusual")

    # RIGHT: FEATURE IMPORTANCE GRAPH.
    with b, card():

        # Isolation Forest se feature importance extract karna.
        imp = getattr(
            clf,
            "feature_importances_",
            None
        )

        # Check karna ki feature importance available hai
        # aur features ki count ke equal hai.
        if imp is not None and len(imp) == len(FEATURES):

            st.markdown("**Which sensors matter most to the model**")

            # Feature importance ko ascending order mein sort karna.
            order = np.argsort(imp)

            # Horizontal feature importance bar graph create karna.
            fi = go.Figure(
                go.Bar(
                    x=np.array(imp)[order],
                    y=np.array(FEATURES)[order],
                    orientation="h",
                    marker=dict(color=VIOLET)
                )
            )

            # Graph ka size aur axis title set karna.
            fi.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis_title="feature importance"
            )

            # Feature importance graph display karna.
            st.plotly_chart(fi, **STRETCH)

        else:
            st.info(
                "Isolation Forest does not provide Random-Forest-style "
                "feature_importances_. This chart is not available for this model."
            )

    # ========================================================
    # MODEL: DECISION PIPELINE
    # ========================================================

    st.markdown("#### Decision pipeline")

    # Five pipeline steps ke liye five columns create karna.
    steps = st.columns(5)

    # Har step ka title aur short explanation.
    for col, (title, text) in zip(
        steps,
        [
            ("1 · Read", "CSV, sorted by time"),
            ("2 · Predict", "Isolation Forest predicts normal (1) or anomaly (-1)"),
            ("3 · Smooth", "average over the smoothing window"),
            ("4 · Persist", "score must stay above the threshold"),
            ("5 · Latch", "flag stays ON, like the labels")
        ]
    ):

        # Har step ko alag bordered card mein display karna.
        with col, card():

            # Step ka title show karna.
            st.markdown(f"**{title}**")

            # Step ka short explanation show karna.
            st.caption(text)

    # Model ki limitations aur future improvements explain karna.
    st.warning(
        "Limits to mention: Isolation Forest is unsupervised and scores unusual rows; "
        "it does not understand flight-fault labels by itself. It sees one row at a time, "
        "so raw predictions can flicker; smooth + latch can reduce this. "
        "The displayed 0–1 score is a scaled Isolation Forest decision score, not a probability. "
        "Its scaling factor is a display choice and should be validated on labelled flights."
    )


# ============================================================
# TAB 7: PREDICTIONS AND CSV DOWNLOAD
# ============================================================

with tab_out:

    # ========================================================
    # STEP 1: OFFICIAL PREDICTION DATAFRAME
    # ========================================================

    # Problem statement ke required format mein DataFrame banana.
    # Ismein sirf timestamp, anomaly aur score columns honge.
    official = pd.DataFrame({

        # Original flight timestamps.
        TIME: df[TIME],

        # Model ke final anomaly flags (0 or 1).
        "anomaly": flags,

        # Smoothed anomaly score ko 6 decimal places tak round karna.
        "score": np.round(score, 6)
    })


    # ========================================================
    # STEP 2: FULL PREDICTION DATAFRAME
    # ========================================================

    # Original flight dataset ki copy banana.
    # Original DataFrame ko directly modify nahi karna.
    full = df.copy()

    # Full dataset mein anomaly predictions add karna.
    full["anomaly"] = flags

    # Smoothed anomaly scores add karna.
    full["score"] = np.round(score, 6)

    # Har row ki severity add karna.
    full["severity"] = sev


    # ========================================================
    # STEP 3: DOWNLOAD FILE NAME PREPARE KARNA
    # ========================================================

    # Original file name se extension remove karna.
    stem = Path(name).stem

    # User ko batana ki official CSV mein exactly three columns hain.
    st.write(
        "The official file has exactly the columns the problem statement asks for: "
        "**timestamp, anomaly, score**."
    )


    # ========================================================
    # STEP 4: DOWNLOAD BUTTONS CREATE KARNA
    # ========================================================

    # Dono download buttons ke liye two columns.
    d1, d2 = st.columns(2)

    # OFFICIAL CSV DOWNLOAD.
    d1.download_button(

        # Button ka text.
        "⬇️ Download predictions CSV (timestamp, anomaly, score)",

        # DataFrame ko CSV text mein convert karna.
        # index=False se extra Pandas index include nahi hoga.
        # UTF-8 encoding se downloadable bytes milenge.
        official.to_csv(index=False).encode("utf-8"),

        # Download hone wali file ka naam.
        file_name=f"{stem}_predictions.csv",

        # Browser ko batana ki file CSV format mein hai.
        mime="text/csv",

        # Streamlit button ki unique key.
        key="dl_official",

        # Button ko available width dena.
        **STRETCH
    )


    # FULL CSV DOWNLOAD.
    d2.download_button(

        # Button ka text.
        "⬇️ Download full CSV (all columns + severity)",

        # Full DataFrame ko CSV mein convert aur encode karna.
        full.to_csv(index=False).encode("utf-8"),

        # Download file ka naam.
        file_name=f"{stem}_full.csv",

        # CSV file format.
        mime="text/csv",

        # Button ki unique key.
        key="dl_full",

        # Button ko available width dena.
        **STRETCH
    )


    # ========================================================
    # STEP 5: SIRF ANOMALOUS ROWS SHOW KARNA
    # ========================================================

    # Checkbox create karna.
    # User isko select karke sirf flagged rows dekh sakta hai.
    only_flagged = st.checkbox(
        "Show only flagged rows",
        value=False,
        key="only_flagged"
    )

    # Agar checkbox selected hai toh anomaly == 1 wali rows select karna.
    # Otherwise complete DataFrame show karna.
    shown = (
        full[full["anomaly"] == 1]
        if only_flagged
        else full
    )


    # ========================================================
    # STEP 6: FINAL PREDICTION TABLE DISPLAY KARNA
    # ========================================================

    # Predictions aur sensor data ko interactive table mein display karna.
    st.dataframe(

        # Display hone wala DataFrame.
        shown,

        # Extra index column hide karna.
        hide_index=True,

        # Table ki height set karna.
        height=380,

        # Score column ko progress bar ke form mein show karna.
        column_config={
            "score": st.column_config.ProgressColumn(
                "score",
                min_value=0.0,
                max_value=1.0,
                format="%.2f"
            )
        },

        # Table ko available width mein display karna.
        **STRETCH
    )

# ============================================================
# END OF PROJECT AGAMOTTO STREAMLIT APPLICATION
# ============================================================
