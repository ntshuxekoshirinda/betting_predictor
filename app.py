import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configure page layout
st.set_page_config(
    page_title="EV & CLV Analytics Engine",
    page_icon="⚽",
    layout="wide"
)

API_BASE_URL = st.sidebar.text_input(
    "FastAPI Base URL", 
    value="https://betting-predictor-1bbf.onrender.com"
)

st.title("⚽ Expected Value & CLV Performance Engine")
st.markdown("Track market beat percentages, yield, and log performance from your prediction engine.")

# Sidebar Controls
st.sidebar.header("Navigation & Actions")

@st.cache_data(ttl=30)
def fetch_performance_metrics():
    try:
        response = requests.get(f"{API_BASE_URL}/clv/performance", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error connecting to backend: {e}")
    return None

metrics = fetch_performance_metrics()

# --- TOP METRIC CARDS ---
col1, col2, col3, col4 = st.columns(4)

if metrics:
    total_bets = metrics.get("total_resolved_bets", 0)
    avg_clv = metrics.get("avg_clv_beat_percentage", 0.0)
    total_staked = metrics.get("total_staked", 0.0)
    
    col1.metric("Resolved Bets", f"{total_bets}")
    col2.metric("Avg CLV Beat", f"{avg_clv:+.2f}%", delta_color="normal" if avg_clv >= 0 else "inverse")
    col3.metric("Total Staked", f"${total_staked:,.2f}")
    col4.metric("Engine Status", "Online🟢")
else:
    col1.metric("Resolved Bets", "N/A")
    col2.metric("Avg CLV Beat", "N/A")
    col3.metric("Total Staked", "N/A")
    col4.metric("Engine Status", "Offline 🔴")

st.divider()

# --- TABS FOR WORKFLOWS ---
tab_predict, tab_analytics, tab_log = st.tabs(["🎯 Live Odds & Predict", "📊 CLV Analytics", "📝 Log New Bet"])

# TAB 1: PREDICT ENGINE
with tab_predict:
    st.subheader("Run Match EV Predictor")
    with st.form("predict_form"):
        f_col1, f_col2 = st.columns(2)
        home_team = f_col1.text_input("Home Team", "Arsenal")
        away_team = f_col2.text_input("Away Team", "Chelsea")
        
        o_col1, o_col2, o_col3 = st.columns(3)
        home_odds = o_col1.number_input("Home Odds", min_value=1.01, value=2.10, step=0.05)
        draw_odds = o_col2.number_input("Draw Odds", min_value=1.01, value=3.40, step=0.05)
        away_odds = o_col3.number_input("Away Odds", min_value=1.01, value=3.80, step=0.05)
        
        bankroll = st.number_input("Bankroll ($)", value=1000.0, step=50.0)
        kelly_frac = st.slider("Kelly Fraction", 0.1, 1.0, 0.25)
        
        submitted = st.form_submit_button("Calculate Value & Stakes")
        
    if submitted:
        payload = {
            "home_team": home_team,
            "away_team": away_team,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds,
            "bankroll": bankroll,
            "kelly_fraction": kelly_frac
        }
        res = requests.post(f"{API_BASE_URL}/predict", json=payload)
        if res.status_code == 200:
            data = res.json()
            st.success("Prediction calculated!")
            
            res_df = pd.DataFrame([
                {"Selection": "Home", **data["home"]},
                {"Selection": "Draw", **data["draw"]},
                {"Selection": "Away", **data["away"]},
            ])
            st.dataframe(res_df, use_container_width=True)
        else:
            st.error("Failed to fetch prediction from engine.")

# TAB 2: ANALYTICS VISUALIZATION
with tab_analytics:
    st.subheader("CLV & Yield Progression")
    
    # Sample mock visualizer for distribution (Replace with actual endpoint DataFrame if available)
    sample_data = pd.DataFrame({
        "Bet #": list(range(1, 11)),
        "CLV Beat %": [5.2, -1.5, 7.69, 3.1, 2.4, -0.8, 6.5, 4.2, 1.1, 8.0],
        "Cumulative Staked": [25, 50, 90.54, 120, 150, 175, 210, 240, 260, 300]
    })
    
    fig_clv = px.bar(
        sample_data, 
        x="Bet #", 
        y="CLV Beat %", 
        color="CLV Beat %",
        color_continuous_scale="RdYlGn",
        title="Beat Closing Line (BCL %) per Bet"
    )
    st.plotly_chart(fig_clv, use_container_width=True)

# TAB 3: LOG BETS
with tab_log:
    st.subheader("Log Bet Snapshot to Database")
    with st.form("log_bet_form"):
        l_col1, l_col2 = st.columns(2)
        fixture = l_col1.text_input("Fixture", "Arsenal vs Chelsea")
        selection = l_col2.selectbox("Selection", ["home", "draw", "away"])
        
        p_col1, p_col2 = st.columns(2)
        placed_odds = p_col1.number_input("Placed Odds", value=2.10)
        model_prob = p_col2.number_input("Model Probability", value=0.523)
        
        e_col1, e_col2 = st.columns(2)
        model_ev = e_col1.number_input("Model EV", value=0.098)
        recommended_stake = e_col2.number_input("Recommended Stake ($)", value=24.50)
        
        log_submitted = st.form_submit_button("Submit to Database")
        
    if log_submitted:
        log_payload = {
            "fixture": fixture,
            "home_team": fixture.split(" vs ")[0] if " vs " in fixture else "Home",
            "away_team": fixture.split(" vs ")[1] if " vs " in fixture else "Away",
            "bet_selection": selection,
            "placed_odds": placed_odds,
            "model_prob": model_prob,
            "model_ev": model_ev,
            "recommended_stake": recommended_stake
        }
        log_res = requests.post(f"{API_BASE_URL}/clv/log-bet", json=log_payload)
        if log_res.status_code in [200, 201]:
            st.success(f"Log stored! Snapshot ID: {log_res.json().get('snapshot_id')}")
            st.cache_data.clear()
        else:
            st.error("Failed to log bet to PostgreSQL.")