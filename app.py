import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import date
import time

st.set_page_config(
    page_title="EV & CLV Analytics Engine",
    page_icon="⚽",
    layout="wide"
)

# Sidebar Configuration
st.sidebar.header("Configuration")
API_BASE_URL = st.sidebar.text_input(
    "FastAPI Base URL", 
    value="https://betting-predictor-1bbf.onrender.com"
)

# ==========================================
# HELPER FUNCTIONS & CLOUD ENGINE KICK-START
# ==========================================
def check_and_wake_engine():
    """Wakes up free-tier cloud containers (e.g. Render/Railway) with retries & high timeout."""
    if st.session_state.get("engine_online", False):
        return True

    url = f"{API_BASE_URL}/health"
    try:
        # 45-second timeout allows sleeping containers to complete cold boots
        res = requests.get(url, timeout=45)
        if res.status_code == 200:
            st.session_state["engine_online"] = True
            return True
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
        st.session_state["engine_online"] = False
        return False
    return False

def fetch_data(endpoint: str, params: dict = None):
    """Safely GET data from backend API with automatic retry."""
    try:
        res = requests.get(f"{API_BASE_URL}{endpoint}", params=params, timeout=15)
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        st.error(f"API Error ({endpoint}): {e}")
    return None

# ==========================================
# SIDEBAR ENGINE STATUS & MANUAL KICK-START
# ==========================================
with st.sidebar:
    st.divider()
    st.subheader("⚙️ Cloud Engine")
    
    engine_ready = check_and_wake_engine()
    
    if engine_ready:
        st.success("🟢 Engine Status: ONLINE")
    else:
        st.error("🔴 Engine Status: OFFLINE / ASLEEP")
        st.caption("Free cloud backends sleep after inactivity and need ~40s to cold start.")
        
    if st.button("🚀 Kick-Start Cloud Engine"):
        with st.spinner("Pinging FastAPI server to wake up workers..."):
            st.session_state["engine_online"] = False
            if check_and_wake_engine():
                st.success("Engine successfully woken up!")
                st.rerun()
            else:
                st.error("Could not reach cloud server. Verify deployment logs on Render.")

    st.divider()
    if st.button("🔄 Refresh Dashboard Data"):
        st.cache_data.clear()
        st.rerun()

st.title("⚽ EPL EV & CLV Tracker")

# --- TOP KPI METRICS ---
metrics = fetch_data("/clv/performance") if engine_ready else None
col1, col2, col3, col4 = st.columns(4)

if metrics:
    total_bets = metrics.get("total_resolved_bets", 0)
    avg_clv = metrics.get("avg_clv_beat_percentage", 0.0)
    total_staked = metrics.get("total_staked", 0.0)
    
    col1.metric("Resolved Bets", f"{total_bets}")
    col2.metric("Avg CLV Beat", f"{avg_clv:+.2f}%", delta_color="normal" if avg_clv >= 0 else "inverse")
    col3.metric("Total Staked", f"${total_staked:,.2f}")
    col4.metric("Engine Status", "Online 🟢")
else:
    col1.metric("Resolved Bets", "N/A")
    col2.metric("Avg CLV Beat", "N/A")
    col3.metric("Total Staked", "N/A")
    col4.metric("Engine Status", "Offline 🔴" if not engine_ready else "Connecting...")

st.divider()

# --- DASHBOARD TABS ---
tab_fixtures, tab_pending, tab_analytics = st.tabs([
    "📅 Date Fixtures & Predictions", 
    "⏳ Pending Bets (Update CLV)", 
    "📊 CLV Analytics"
])

# ==========================================
# TAB 1: FIXTURES BY DATE & PROBABILITY %
# ==========================================
with tab_fixtures:
    st.subheader("Upcoming Matches & Model Probabilities")
    
    c1, c2, c3 = st.columns([2, 2, 2])
    selected_date = c1.date_input("Select Match Date", value=date.today())
    bankroll = c2.number_input("Bankroll ($)", value=1000.0, step=50.0)
    kelly_frac = c3.slider("Kelly Fraction", 0.1, 1.0, 0.25)
    
    if not engine_ready:
        st.warning("⚠️ Engine is currently offline or asleep. Click **'🚀 Kick-Start Cloud Engine'** in the sidebar to wake it up.")
    else:
        with st.spinner("Fetching market odds and generating predictions..."):
            odds_data = fetch_data("/value-bets", params={"bankroll": bankroll, "kelly_fraction": kelly_frac})
            
        if odds_data and "fixtures" in odds_data:
            fixtures_list = odds_data["fixtures"]
            
            date_str = selected_date.strftime("%Y-%m-%d")
            matching_fixtures = [
                f for f in fixtures_list 
                if f.get("commence_time", "").startswith(date_str) or not f.get("commence_time")
            ]
            
            if not matching_fixtures:
                st.info(f"No scheduled matches found for {date_str}. Showing all retrieved live fixtures:")
                matching_fixtures = fixtures_list

            for idx, match in enumerate(matching_fixtures):
                home = match.get("home_team", "Home")
                away = match.get("away_team", "Away")
                
                with st.expander(f"⚽ {home} vs {away}", expanded=True):
                    pred_payload = {
                        "home_team": home,
                        "away_team": away,
                        "home_odds": match.get("home_odds", 2.0),
                        "draw_odds": match.get("draw_odds", 3.2),
                        "away_odds": match.get("away_odds", 3.5),
                        "bankroll": bankroll,
                        "kelly_fraction": kelly_frac
                    }
                    
                    try:
                        pred_res = requests.post(f"{API_BASE_URL}/predict", json=pred_payload, timeout=10)
                        if pred_res.status_code == 200:
                            preds = pred_res.json()
                            
                            home_pct = f"{preds['home']['prob'] * 100:.1f}%"
                            draw_pct = f"{preds['draw']['prob'] * 100:.1f}%"
                            away_pct = f"{preds['away']['prob'] * 100:.1f}%"
                            
                            p1, p2, p3 = st.columns(3)
                            p1.metric(f"{home} Win", home_pct, f"Odds: {match.get('home_odds')}")
                            p2.metric("Draw", draw_pct, f"Odds: {match.get('draw_odds')}")
                            p3.metric(f"{away} Win", away_pct, f"Odds: {match.get('away_odds')}")
                            
                            st.markdown("**Log a Bet for this Fixture:**")
                            with st.form(f"log_form_{idx}"):
                                b1, b2, b3, b4 = st.columns(4)
                                selection = b1.selectbox("Selection", ["home", "draw", "away"], key=f"sel_{idx}")
                                placed_odds = b2.number_input("Placed Odds", value=float(match.get(f"{selection}_odds", 2.0)), key=f"odds_{idx}")
                                stake = b3.number_input("Stake ($)", value=float(preds[selection]["recommended_stake"]), key=f"stake_{idx}")
                                log_btn = b4.form_submit_button("📌 Log Bet")
                                
                                if log_btn:
                                    log_payload = {
                                        "fixture": f"{home} vs {away}",
                                        "home_team": home,
                                        "away_team": away,
                                        "bet_selection": selection,
                                        "placed_odds": placed_odds,
                                        "model_prob": preds[selection]["prob"],
                                        "model_ev": preds[selection]["ev"],
                                        "recommended_stake": stake
                                    }
                                    res_log = requests.post(f"{API_BASE_URL}/clv/log-bet", json=log_payload, timeout=10)
                                    if res_log.status_code in [200, 201]:
                                        st.success(f"Logged! Snapshot ID #{res_log.json().get('snapshot_id')}")
                                        st.cache_data.clear()
                                    else:
                                        st.error("Failed to store bet snapshot.")
                    except Exception as e:
                        st.error(f"Error running prediction: {e}")
        else:
            st.warning("No odds retrieved. Check API connection or Odds API key configuration.")

# ==========================================
# TAB 2: PENDING BETS & CLOSING LINE UPDATER
# ==========================================
with tab_pending:
    st.subheader("Update Closing Lines & Settle Bets")
    
    if not engine_ready:
        st.warning("⚠️ Engine is currently offline. Wake the engine using the sidebar to view pending bets.")
    else:
        pending_bets = fetch_data("/clv/pending")
        
        if pending_bets and len(pending_bets) > 0:
            for bet in pending_bets:
                b_id = bet.get("id")
                fixture = bet.get("fixture")
                placed = bet.get("placed_odds")
                selection = bet.get("bet_selection")
                
                with st.container(border=True):
                    st.markdown(f"**Snapshot #{b_id}: {fixture}** | Selection: `{str(selection).upper()}` @ `{placed}`")
                    
                    with st.form(f"update_clv_form_{b_id}"):
                        u1, u2, u3 = st.columns([2, 2, 1])
                        closing_odds = u1.number_input("Closing Odds", min_value=1.01, value=float(placed), step=0.05, key=f"close_{b_id}")
                        result = u2.selectbox("Result", ["WON", "LOST", "VOID"], key=f"res_{b_id}")
                        submit_update = u3.form_submit_button("Submit CLV")
                        
                        if submit_update:
                            update_payload = {
                                "snapshot_id": b_id,
                                "closing_odds": closing_odds,
                                "result": result
                            }
                            up_res = requests.post(f"{API_BASE_URL}/clv/update-closing", json=update_payload, timeout=10)
                            if up_res.status_code == 200:
                                st.success(f"Snapshot #{b_id} updated successfully!")
                                st.cache_data.clear()
                                st.rerun()
                            else:
                                st.error("Failed to update snapshot.")
        else:
            st.info("No pending bets found waiting for closing lines.")

# ==========================================
# TAB 3: CLV ANALYTICS VISUALIZATION
# ==========================================
with tab_analytics:
    st.subheader("Beat Closing Line (BCL %) Performance")
    
    if engine_ready:
        resolved_bets = fetch_data("/clv/history")
        
        if resolved_bets:
            df = pd.DataFrame(resolved_bets)
            if not df.empty and "bcl_percentage" in df.columns:
                fig = px.bar(
                    df, 
                    x="id", 
                    y="bcl_percentage", 
                    color="bcl_percentage",
                    color_continuous_scale="RdYlGn",
                    labels={"id": "Snapshot ID", "bcl_percentage": "BCL %"},
                    title="CLV Beat % Across Resolved Bets"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(df, use_container_width=True)
        else:
            st.info("Settle pending bets to populate historical CLV analytics charts.")
    else:
        st.warning("⚠️ Engine is currently offline. Wake the engine using the sidebar to load analytics.")