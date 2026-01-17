import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from groq import Groq
import os
from datetime import datetime

# --- PAGE SETUP ---
st.set_page_config(
    page_title="AI-NIDS | Cybersecurity Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "### AI-Based Network Intrusion Detection System\nPowered by Machine Learning & Generative AI"
    }
)

# --- CUSTOM CSS STYLING ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600;700&family=Roboto+Mono:wght@400;500;700&display=swap');
    
    /* Global Styles */
    * {
        margin: 0;
        padding: 0;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a40 50%, #0f1029 100%);
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 1.5px;
        color: #e2e8f0;
    }
    
    h1 {
        background: linear-gradient(135deg, #00f5ff 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem !important;
        text-align: center;
        margin-bottom: 0.5rem !important;
        text-shadow: 0 0 30px rgba(0, 245, 255, 0.3);
        letter-spacing: 2px;
    }
    
    h2 {
        color: #00f5ff;
        font-size: 1.8rem !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
        border-bottom: 2px solid rgba(0, 245, 255, 0.3);
        padding-bottom: 0.5rem;
    }
    
    h3 {
        color: #a855f7;
        font-size: 1.3rem !important;
        margin-top: 1.2rem !important;
    }
    
    /* Banner Section */
    .banner {
        background: linear-gradient(135deg, rgba(0, 245, 255, 0.1) 0%, rgba(168, 85, 247, 0.1) 100%);
        border: 2px solid rgba(0, 245, 255, 0.4);
        border-radius: 24px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        backdrop-filter: blur(15px);
        box-shadow: 0 12px 40px rgba(0, 245, 255, 0.15),
                    inset 0 1px 0 rgba(255, 255, 255, 0.1);
        text-align: center;
        transition: all 0.4s ease;
    }
    
    .banner:hover {
        box-shadow: 0 16px 50px rgba(0, 245, 255, 0.25),
                    inset 0 1px 0 rgba(255, 255, 255, 0.15);
        transform: translateY(-2px);
    }
    
    .banner-subtitle {
        color: #cbd5e1;
        font-size: 1.15rem;
        font-weight: 300;
        margin-top: 0.8rem;
        letter-spacing: 0.5px;
    }
    
    .banner-badge {
        display: inline-block;
        background: linear-gradient(135deg, #00f5ff 0%, #a855f7 100%);
        color: #0f0f23;
        padding: 0.5rem 1.4rem;
        border-radius: 24px;
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 1rem;
        box-shadow: 0 6px 20px rgba(0, 245, 255, 0.4);
        letter-spacing: 0.8px;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a1f 0%, #1a1a40 50%, #0f0f23 100%);
        border-right: 2px solid rgba(0, 245, 255, 0.2);
    }
    
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #00f5ff !important;
        font-size: 1.2rem !important;
        margin-top: 1.5rem !important;
        padding-bottom: 0.8rem;
        border-bottom: 2px solid rgba(0, 245, 255, 0.3);
    }
    
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 1rem;
    }
    
    /* Cards and Containers */
    .glass-card {
        background: linear-gradient(135deg, rgba(26, 31, 58, 0.7) 0%, rgba(30, 25, 60, 0.6) 100%);
        border: 1px solid rgba(0, 245, 255, 0.25);
        border-radius: 18px;
        padding: 1.8rem;
        backdrop-filter: blur(15px);
        box-shadow: 0 10px 35px rgba(0, 0, 0, 0.4),
                    inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: all 0.35s cubic-bezier(0.34, 1.56, 0.64, 1);
    }
    
    .glass-card:hover {
        border-color: rgba(0, 245, 255, 0.5);
        box-shadow: 0 16px 45px rgba(0, 245, 255, 0.25),
                    inset 0 1px 0 rgba(255, 255, 255, 0.12);
        transform: translateY(-4px);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00f5ff 0%, #a855f7 100%) !important;
        color: #0f0f23 !important;
        font-weight: 700 !important;
        font-family: 'Orbitron', sans-serif !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.8rem 1.8rem !important;
        transition: all 0.35s ease !important;
        box-shadow: 0 6px 20px rgba(0, 245, 255, 0.35) !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-size: 0.95rem !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 10px 30px rgba(0, 245, 255, 0.55) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(0.98) !important;
    }
    
    /* Status Messages */
    .stSuccess {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(34, 197, 94, 0.08) 100%) !important;
        border-left: 5px solid #22c55e !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        color: #86efac !important;
        box-shadow: 0 4px 15px rgba(34, 197, 94, 0.1) !important;
    }
    
    .stError {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(239, 68, 68, 0.08) 100%) !important;
        border-left: 5px solid #ef4444 !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        color: #fca5a5 !important;
        box-shadow: 0 4px 15px rgba(239, 68, 68, 0.1) !important;
    }
    
    .stInfo {
        background: linear-gradient(135deg, rgba(0, 245, 255, 0.15) 0%, rgba(0, 245, 255, 0.08) 100%) !important;
        border-left: 5px solid #00f5ff !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        color: #7dd3fc !important;
        box-shadow: 0 4px 15px rgba(0, 245, 255, 0.1) !important;
    }
    
    .stWarning {
        background: linear-gradient(135deg, rgba(251, 191, 36, 0.15) 0%, rgba(251, 191, 36, 0.08) 100%) !important;
        border-left: 5px solid #fbbf24 !important;
        border-radius: 12px !important;
        padding: 1.2rem !important;
        color: #fde047 !important;
        box-shadow: 0 4px 15px rgba(251, 191, 36, 0.1) !important;
    }
    
    /* DataFrames */
    .stDataFrame {
        border: 1px solid rgba(0, 245, 255, 0.2) !important;
        border-radius: 14px !important;
        overflow: hidden;
    }
    
    [data-testid="dataframe"] {
        font-family: 'Roboto Mono', monospace;
        font-size: 0.9rem;
    }
    
    /* Input Fields */
    .stTextInput > div > div > input,
    .stPassword > div > div > input {
        background: rgba(26, 31, 58, 0.8) !important;
        border: 1.5px solid rgba(0, 245, 255, 0.3) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        padding: 0.8rem !important;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stPassword > div > div > input:focus {
        border-color: #00f5ff !important;
        box-shadow: 0 0 0 3px rgba(0, 245, 255, 0.2) !important;
    }
    
    /* Tabs */
    [role="tablist"] {
        border-bottom: 2px solid rgba(0, 245, 255, 0.2);
    }
    
    [aria-selected="true"] {
        color: #00f5ff !important;
        border-bottom: 3px solid #00f5ff !important;
    }
    
    /* Animations */
    @keyframes pulse-red {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.85; box-shadow: 0 0 25px rgba(239, 68, 68, 0.5); }
    }
    
    @keyframes pulse-green {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.85; box-shadow: 0 0 25px rgba(34, 197, 94, 0.4); }
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 8px rgba(0, 245, 255, 0.5); }
        50% { box-shadow: 0 0 20px rgba(0, 245, 255, 0.8); }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-5px); }
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        color: #00f5ff !important;
        font-family: 'Orbitron', sans-serif;
    }
    
    [data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
        font-weight: 600;
    }
    
    /* Captions */
    .stCaption {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        font-weight: 500;
    }
    
    /* Divider */
    hr {
        border-color: rgba(0, 245, 255, 0.2) !important;
        margin: 2rem 0 !important;
        border-width: 1px;
    }
    
    /* Status indicators */
    .threat-safe {
        animation: pulse-green 2s infinite;
    }
    
    .threat-detected {
        animation: pulse-red 2s infinite;
    }
    
    /* Floating elements */
    .float-element {
        animation: float 3s ease-in-out infinite;
    }
    
    /* Custom text colors */
    .text-cyan {
        color: #00f5ff;
    }
    
    .text-purple {
        color: #a855f7;
    }
    
    .text-green {
        color: #22c55e;
    }
    
    .text-red {
        color: #ef4444;
    }
    
    .text-muted {
        color: #94a3b8;
    }
</style>
""", unsafe_allow_html=True)

# --- HEADER BANNER ---
st.markdown("""
<div class="banner">
    <h1>🛡️ AI-NIDS</h1>
    <p class="banner-subtitle">Network Intrusion Detection System powered by Machine Learning & Generative AI</p>
    <div style="margin-top: 1.2rem; display: flex; gap: 1rem; justify-content: center; flex-wrap: wrap;">
        <span class="banner-badge">🤖 ML Powered</span>
        <span class="banner-badge">🧠 AI Analyst</span>
        <span class="banner-badge">⚡ Real-Time</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- CONFIGURATION ---
DATA_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

# --- SIDEBAR: SETTINGS ---
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1.5rem 0; margin-bottom: 1rem;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">⚙️</div>
        <h3 style="margin: 0;">Configuration</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🔐 API Configuration")
    groq_api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_****")
    st.caption("[Get a free API key →](https://console.groq.com/keys)")
    
    st.markdown("---")
    
    st.markdown("### 🤖 Model Training")

@st.cache_data
def load_data(filepath):
    try:
        df = pd.read_csv(filepath, nrows=15000)
        df.columns = df.columns.str.strip()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        return df
    except FileNotFoundError:
        return None

def train_model(df):
    features = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 
                'Total Length of Fwd Packets', 'Fwd Packet Length Max', 
                'Flow IAT Mean', 'Flow IAT Std', 'Flow Packets/s']
    target = 'Label'
    
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        st.error(f"Missing columns in CSV: {missing_cols}")
        return None, 0, [], None, None

    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    
    score = accuracy_score(y_test, clf.predict(X_test))
    return clf, score, features, X_test, y_test

# --- APP LOGIC ---
df = load_data(DATA_FILE)

if df is None:
    st.error(f"❌ Error: File '{DATA_FILE}' not found. Please upload it to the Files tab.")
    st.stop()

# Display dataset info in sidebar
with st.sidebar:
    st.success(f"✅ **Dataset Loaded**\n\n📊 **{len(df):,}** rows loaded")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Features", len(df.columns))
    with col2:
        st.metric("Rows", f"{len(df):,}")
    
    st.markdown("---")
    
    st.markdown("### 🚀 Training Controls")
    if st.button("🎯 Train Model Now", use_container_width=True, key="train_btn"):
        with st.spinner("🔄 Training model... This may take a moment."):
            clf, accuracy, feature_names, X_test, y_test = train_model(df)
            if clf:
                st.session_state['model'] = clf
                st.session_state['features'] = feature_names
                st.session_state['X_test'] = X_test 
                st.session_state['y_test'] = y_test
                st.session_state['accuracy'] = accuracy
                st.success(f"✅ **Training Complete!**\n\n🎯 Accuracy: **{accuracy:.2%}**")
    
    st.markdown("---")
    st.markdown("### 📈 Quick Stats")
    if 'model' in st.session_state:
        st.metric("Model Accuracy", f"{st.session_state['accuracy']:.2%}")
        st.metric("Test Samples", len(st.session_state['X_test']))
    else:
        st.info("⏳ Train model to see statistics")

st.markdown("---")
st.markdown("## 🔍 Threat Analysis Dashboard")

if 'model' in st.session_state:
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🎯 Packet Analysis", "📊 Model Info", "⚡ Quick Guide"])
    
    with tab1:
        col1, col2 = st.columns([1.2, 1], gap="large")
        
        with col1:
            st.markdown("""
            <div class="glass-card">
                <div style="font-size: 1.5rem; font-weight: 700; color: #00f5ff; margin-bottom: 1rem;">
                    📡 Network Traffic Simulator
                </div>
                <p style="color: #cbd5e1; margin-bottom: 1.5rem;">
                    Analyze real network packets from the test dataset to detect threats in real-time.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.info("💡 Click the button below to capture a random packet and analyze it with our AI model")
            
            if st.button("🎲 Capture Random Packet", use_container_width=True, key="capture_btn"):
                random_idx = np.random.randint(0, len(st.session_state['X_test']))
                packet_data = st.session_state['X_test'].iloc[random_idx]
                actual_label = st.session_state['y_test'].iloc[random_idx]
                
                st.session_state['current_packet'] = packet_data
                st.session_state['actual_label'] = actual_label
                st.session_state['capture_time'] = datetime.now()
            
            if 'current_packet' in st.session_state:
                st.markdown("#### 📦 Packet Details")
                packet = st.session_state['current_packet']
                
                # Create a nice formatted display
                packet_df = packet.to_frame().reset_index()
                packet_df.columns = ['Feature', 'Value']
                
                st.dataframe(packet_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### 🚨 Detection Result")
            
            if 'current_packet' in st.session_state:
                packet = st.session_state['current_packet']
                prediction = st.session_state['model'].predict([packet])[0]
                actual = st.session_state['actual_label']
                
                # Determine correctness
                is_correct = prediction == actual
                
                if prediction == "BENIGN":
                    st.markdown(f"""
                    <div class="glass-card threat-safe" style="text-align: center; border: 2px solid #22c55e;">
                        <div style="font-size: 3.5rem; margin-bottom: 1rem;">✅</div>
                        <div style="font-size: 1.6rem; font-weight: 800; color: #86efac; font-family: 'Orbitron', sans-serif; letter-spacing: 1px;">
                            SAFE
                        </div>
                        <div style="color: #7dd3fc; margin-top: 0.8rem; font-size: 0.95rem;">
                            <strong>Classification:</strong> BENIGN TRAFFIC
                        </div>
                        <div style="color: #94a3b8; margin-top: 0.5rem; font-size: 0.85rem;">
                            ✓ No threats detected
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="glass-card threat-detected" style="text-align: center; border: 2px solid #ef4444;">
                        <div style="font-size: 3.5rem; margin-bottom: 1rem;">🚨</div>
                        <div style="font-size: 1.6rem; font-weight: 800; color: #fca5a5; font-family: 'Orbitron', sans-serif; letter-spacing: 1px;">
                            ATTACK
                        </div>
                        <div style="color: #fde047; margin-top: 0.8rem; font-size: 0.95rem; font-weight: 600;">
                            <strong>Type:</strong> {prediction}
                        </div>
                        <div style="color: #94a3b8; margin-top: 0.5rem; font-size: 0.85rem;">
                            ⚠️ Immediate action recommended
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Verification section
                st.markdown("### ✓ Verification")
                vcol1, vcol2 = st.columns(2)
                with vcol1:
                    st.metric("Predicted Label", prediction, delta="")
                with vcol2:
                    st.metric("Ground Truth", actual, delta="")
                
                if is_correct:
                    st.success("✅ Model prediction is **CORRECT**")
                else:
                    st.warning(f"⚠️ Model prediction is **INCORRECT** (predicted {prediction}, actual {actual})")
                
                st.markdown("---")
                
                st.markdown("### 🤖 AI Analyst Explanation")
                st.caption("Powered by Groq AI · Llama 3.3 (70B)")
                
                if st.button("✨ Generate Analysis", use_container_width=True, key="explain_btn"):
                    if not groq_api_key:
                        st.warning("⚠️ Please enter your Groq API Key in the sidebar to enable AI explanations")
                    else:
                        try:
                            client = Groq(api_key=groq_api_key)
                            
                            prompt = f"""You are a cybersecurity expert analyst. A network packet was classified as: {prediction}.

PACKET METRICS:
{packet.to_string()}

GROUND TRUTH: {actual}
MODEL PREDICTION: {prediction}

Please provide a brief, technical explanation:
1. Why these specific metrics indicate {prediction}
2. Key suspicious or normal indicators
3. Recommended security action (if applicable)

Keep it concise and suitable for a student learning cybersecurity."""

                            with st.spinner("🔍 Analyzing packet with AI..."):
                                completion = client.chat.completions.create(
                                    model="llama-3.3-70b-versatile",
                                    messages=[
                                        {"role": "user", "content": prompt}
                                    ],
                                    temperature=0.6,
                                )
                                
                                analysis = completion.choices[0].message.content
                                
                                st.markdown(f"""
                                <div class="glass-card" style="border: 2px solid #a855f7; margin-top: 1.5rem;">
                                    <div style="color: #a855f7; font-weight: 700; margin-bottom: 1rem; font-size: 1.1rem;">
                                        🧠 AI Analysis Report
                                    </div>
                                    <div style="color: #e2e8f0; line-height: 1.6; font-size: 0.95rem;">
                                        {analysis}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                                
                        except Exception as e:
                            st.error(f"❌ API Error: {str(e)}")
                            st.caption("Make sure your Groq API key is valid and has available quota")
            else:
                st.markdown("""
                <div class="glass-card" style="text-align: center; padding: 2.5rem; border: 2px dashed rgba(0, 245, 255, 0.3);">
                    <div style="font-size: 2rem; margin-bottom: 1rem;">📭</div>
                    <div style="color: #94a3b8; font-size: 1rem;">
                        No packet captured yet
                    </div>
                    <div style="color: #64748b; font-size: 0.9rem; margin-top: 0.5rem;">
                        Click "Capture Random Packet" to analyze a network sample
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("### 📊 Model Information")
        
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric("Algorithm", "Random Forest")
        with info_col2:
            st.metric("Features Used", len(st.session_state['features']))
        with info_col3:
            st.metric("Accuracy", f"{st.session_state['accuracy']:.2%}")
        
        st.markdown("---")
        st.markdown("### 🔧 Feature Set")
        features_df = pd.DataFrame({
            'Feature Name': st.session_state['features'],
            'Index': range(1, len(st.session_state['features']) + 1)
        })
        st.dataframe(features_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.markdown("### 📈 Dataset Statistics")
        stat_col1, stat_col2 = st.columns(2)
        with stat_col1:
            st.metric("Training Samples", f"{int(len(st.session_state['X_test']) * 0.7 / 0.3):,}")
        with stat_col2:
            st.metric("Test Samples", f"{len(st.session_state['X_test']):,}")
    
    with tab3:
        st.markdown("### ⚡ Quick Start Guide")
        
        guide_steps = [
            ("1️⃣", "**Configure API Key**", "Enter your Groq API key in the sidebar settings to enable AI explanations"),
            ("2️⃣", "**Train Model**", "Click 'Train Model Now' to train the Random Forest classifier on the dataset"),
            ("3️⃣", "**Capture Packet**", "Click 'Capture Random Packet' to select a real network sample from the test data"),
            ("4️⃣", "**Review Results**", "See the model's prediction (BENIGN or ATTACK) and ground truth label"),
            ("5️⃣", "**Get Explanation**", "Click 'Generate Analysis' to get AI-powered insights into the prediction"),
        ]
        
        for step, title, desc in guide_steps:
            st.markdown(f"""
            <div class="glass-card" style="margin-bottom: 1rem;">
                <div style="font-size: 1.3rem; font-weight: 700; color: #00f5ff; margin-bottom: 0.5rem;">
                    {step} {title}
                </div>
                <div style="color: #cbd5e1; font-size: 0.95rem;">
                    {desc}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 📚 About This Project")
        st.markdown("""
        **AI-NIDS** demonstrates the integration of:
        - 🤖 **Machine Learning** (Random Forest) for pattern detection
        - 🧠 **Generative AI** (Groq/Llama) for explainability
        - 🛡️ **Cybersecurity** principles for threat detection
        
        **Dataset:** CIC-IDS2017 (DDoS attacks)
        """)

else:
    st.markdown("""
    <div class="glass-card" style="text-align: center; padding: 3rem; border: 2px dashed rgba(0, 245, 255, 0.3);">
        <div style="font-size: 2.5rem; margin-bottom: 1rem;">⏳</div>
        <h2 style="color: #00f5ff; margin-bottom: 1rem;">Model Not Trained Yet</h2>
        <div style="color: #cbd5e1; font-size: 1.1rem; margin-bottom: 2rem;">
            Train the AI model first to start analyzing network packets
        </div>
        <div style="background: rgba(0, 245, 255, 0.1); border-left: 4px solid #00f5ff; padding: 1.5rem; border-radius: 8px; text-align: left; color: #7dd3fc;">
            <strong>📍 Next Step:</strong><br/>
            Open the sidebar and click <strong>"🎯 Train Model Now"</strong> button to begin!
        </div>
    </div>
    """, unsafe_allow_html=True)