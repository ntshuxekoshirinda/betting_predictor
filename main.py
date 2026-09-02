import os
import requests
import pandas as pd
from datetime import date
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="EPL EV & CLV Performance Dashboard",
    page_icon="⚽",
    layout="wide"
)

API_BASE_URL = os.getenv("API_BASE_URL", "https://betting-predictor-1bbf.onrender.com")

# ==========================================
# HELPER FUNCTIONS & CLOUD ENGINE PING
# ==========================================
def check_and_wake_engine():
    """Handles cloud instance cold starts with extended timeout and retries."""
    if st.session_state.get("engine_online", False):
        return True

    url = f"{API_BASE_URL}/health"
    try:
        # 45s timeout gives sleeping free-tier cloud containers time to spin up
        response = requests.get(url, timeout=45)
        if response.status_code == 200:
            st.session_state["engine_online"] = True
            return True
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
        st.session_state["engine_online"] = False
        return False
    return False

def fetch_data(endpoint: str, params: dict = None):
    """Safely GET data from backend API."""
    try:
        res = requests.get(f"{API_BASE_URL}{endpoint}", params=params, timeout=15)
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        st.error(f"Error fetching from {endpoint}: {str(e)}")
    return None

def post_data(endpoint: str, payload: dict):
    """Safely POST data to backend API."""
    try:
        res = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=15)
        if res.status_code in (200, 201):
            return res.json()
        else:
            st.error(f"Backend returned status code {res.status_code}: {res.text}")
    except Exception as e:
        st.error(f"Failed to post to {endpoint}: {str(e)}")
    return None

# ==========================================
# SIDEBAR: SYSTEM STATUS & KICK-START
# ==========================================
with st.sidebar:
    st.title("⚙️ Engine Control")
    
    engine_ready = check_and_wake_engine()
    
    if engine_ready:
        st.success("🟢 Engine Status: ONLINE")
    else:
        st.error("🔴 Engine Status: OFFLINE / ASLEEP")
        st.caption("Cloud backends sleep after inactivity and need ~40s to cold start.")
        
        if st.button("🚀 Kick-Start Cloud Engine"):
            with st.spinner("Pinging FastAPI server to spin up workers..."):
                if check_and_wake_engine():
                    st.success("Engine is now online!")
                    st.rerun()
                else:
                    st.error("Engine failed to wake up. Check cloud backend logs.")

    st.divider()
    st.markdown("### 📊 Model Info")
    st.caption("Engine: **Dixon-Coles Poisson v1.0**")
    st.caption("Database: **Neon PostgreSQL**")

# Main Title Header
st.title("⚽ EPL Expected Value & CLV Performance Hub")

# Create App Tabs
tab_fixtures, tab_manual, tab_pending, tab_history = st.tabs([
    "📅 Upcoming Fixtures", 
    "⚡ Manual Predictor", 
    "⏳ Pending Bets & CLV", 
    "📈 Resolved Bets & Analytics"
])

# ==========================================
# TAB 1: UPCOMING FIXTURES BY DATE
# ==========================================
with tab_fixtures:
    st.subheader("Upcoming Matches & Model Probabilities")
    
    c1, c2, c3 = st.columns([2, 2, 2])
    selected_date = c1.date_input("Select Match Date", value=date(2026, 9, 5))
    bankroll = c2.number_input("Bankroll ($)", value=1000.0, step=50.0, key="t1_bankroll")
    kelly_frac = c3.slider("Kelly Fraction", 0.1, 1.0, 0.25, key="t1_kelly")
    
    if not engine_ready:
        st.warning("⚠️ Engine is currently offline. Click 'Kick-Start Cloud Engine' in the sidebar to wake it up.")
    else:
        with st.spinner("Fetching market odds..."):
            odds_data = fetch_data("/value-bets", params={"bankroll": bankroll, "kelly_fraction": kelly_frac})
            
        fixtures_list = odds_data.get("fixtures", []) if odds_data else []
        selected_str = selected_date.strftime("%Y-%m-%d")
        
        # Robust Date Filter
        matching_fixtures = [
            f for f in fixtures_list 
            if not f.get("commence_time") or selected_str in f.get("commence_time", "")[:10]
        ]
        
        # Fallback if no exact date matches
        if not matching_fixtures and fixtures_list:
            st.info(f"No exact matches on {selected_str}. Showing all {len(fixtures_list)} retrieved fixtures:")
            matching_fixtures = fixtures_list
        elif not matching_fixtures:
            st.info("No live fixtures returned from Odds API. Use the **Manual Predictor** tab to evaluate any matchup.")

        for idx, match in enumerate(matching_fixtures):
            home = match.get("home_team", "Home")
            away = match.get("away_team", "Away")
            match_time = match.get("commence_time", "Upcoming")
            
            with st.expander(f"⚽ {home} vs {away} ({match_time[:10] if match_time else 'Matchday'})", expanded=True):
                pred_payload = {
                    "home_team": home,
                    "away_team": away,
                    "home_odds": float(match.get("home_odds", 2.0)),
                    "draw_odds": float(match.get("draw_odds", 3.2)),
                    "away_odds": float(match.get("away_odds", 3.5)),
                    "bankroll": bankroll,
                    "kelly_fraction": kelly_frac
                }
                
                preds = post_data("/predict", pred_payload)
                if preds:
                    p1, p2, p3 = st.columns(3)
                    
                    p1.metric(f"{home} Win", preds['home']['prob_percentage'], f"Stake: ${preds['home']['recommended_stake']}")
                    if preds['home']['ev'] > 0:
                        p1.success(f"Positive EV: +{preds['home']['ev']*100:.1f}%")
                        
                    p2.metric("Draw", preds['draw']['prob_percentage'], f"Stake: ${preds['draw']['recommended_stake']}")
                    if preds['draw']['ev'] > 0:
                        p2.success(f"Positive EV: +{preds['draw']['ev']*100:.1f}%")

                    p3.metric(f"{away} Win", preds['away']['prob_percentage'], f"Stake: ${preds['away']['recommended_stake']}")
                    if preds['away']['ev'] > 0:
                        p3.success(f"Positive EV: +{preds['away']['ev']*100:.1f}%")

# ==========================================
# TAB 2: MANUAL MATCH PREDICTOR & BET LOGGING
# ==========================================
with tab_manual:
    st.subheader("Manual Odds Evaluator & Bet Tracker")
    
    with st.form("manual_prediction_form"):
        mc1, mc2 = st.columns(2)
        m_home = mc1.text_input("Home Team", "Arsenal")
        m_away = mc2.text_input("Away Team", "Chelsea")
        
        oc1, oc2, oc3 = st.columns(3)
        m_h_odds = oc1.number_input("Home Odds", value=2.10, step=0.05)
        m_d_odds = oc2.number_input("Draw Odds", value=3.40, step=0.05)
        m_a_odds = oc3.number_input("Away Odds", value=3.80, step=0.05)
        
        bc1, bc2 = st.columns(2)
        m_bankroll = bc1.number_input("Bankroll ($)", value=1000.0, step=50.0, key="man_bankroll")
        m_kelly = bc2.slider("Kelly Fraction", 0.1, 1.0, 0.25, key="man_kelly")
        
        submit_btn = st.form_submit_button("Calculate EV & Bet Recommendations")
        
    if submit_btn:
        payload = {
            "home_team": m_home,
            "away_team": m_away,
            "home_odds": m_h_odds,
            "draw_odds": m_d_odds,
            "away_odds": m_a_odds,
            "bankroll": m_bankroll,
            "kelly_fraction": m_kelly
        }
        
        res = post_data("/predict", payload)
        if res:
            st.session_state["last_manual_pred"] = res
            st.session_state["last_manual_teams"] = (m_home, m_away)
            
    if "last_manual_pred" in st.session_state:
        res = st.session_state["last_manual_pred"]
        home_t, away_t = st.session_state["last_manual_teams"]
        
        st.divider()
        st.markdown(f"### Results for **{res['fixture']}**")
        
        col_h, col_d, col_a = st.columns(3)
        
        outcomes = [("home", home_t, col_h), ("draw", "Draw", col_d), ("away", away_t, col_a)]
        
        for key, label, col in outcomes:
            data = res[key]
            with col:
                st.metric(f"Selection: {label}", f"{data['prob_percentage']}", f"EV: {data['ev']*100:.1f}%")
                st.write(f"**Implied Odds Prob:** {data['implied_prob']*100:.1f}%")
                st.write(f"**Recommended Stake:** ${data['recommended_stake']}")
                
                # Direct Log Bet to Neon DB Button
                if data['recommended_stake'] > 0:
                    if st.button(f"📌 Log {label} Bet to Neon DB", key=f"log_{key}"):
                        log_payload = {
                            "fixture": res['fixture'],
                            "home_team": home_t,
                            "away_team": away_t,
                            "bet_selection": key,
                            "placed_odds": data['odds'],
                            "model_prob": data['prob'],
                            "model_ev": data['ev'],
                            "recommended_stake": data['recommended_stake']
                        }
                        log_res = post_data("/clv/log-bet", log_payload)
                        if log_res:
                            st.success(f"Log recorded in database! (Snapshot #{log_res['snapshot_id']})")

# ==========================================
# TAB 3: PENDING BETS & SETTLEMENT
# ==========================================
with tab_pending:
    st.subheader("Pending Bets Waiting for Closing Odds")
    
    if st.button("🔄 Refresh Pending Bets"):
        st.rerun()
        
    pending_bets = fetch_data("/clv/pending")
    
    if not pending_bets:
        st.info("No pending bets in database.")
    else:
        df_pending = pd.DataFrame(pending_bets)
        st.dataframe(df_pending[['id', 'fixture', 'bet_selection', 'placed_odds', 'model_ev', 'recommended_stake', 'status']], use_container_width=True)
        
        st.divider()
        st.markdown("### Settle Bet & Record Closing Line Value (CLV)")
        
        with st.form("settle_clv_form"):
            pending_ids = [b['id'] for b in pending_bets]
            selected_id = st.selectbox("Select Bet ID to Settle", pending_ids)
            closing_odds = st.number_input("Closing Market Odds", value=2.00, step=0.05)
            match_result = st.selectbox("Bet Outcome", ["WON", "LOST", "VOID"])
            
            settle_btn = st.form_submit_button("Update CLV & Resolve Bet")
            
            if settle_btn:
                settle_payload = {
                    "snapshot_id": selected_id,
                    "closing_odds": closing_odds,
                    "result": match_result
                }
                update_res = post_data("/clv/update-closing", settle_payload)
                if update_res:
                    st.success(f"Bet #{selected_id} updated successfully! Beat Closing Line (BCL): {update_res['bcl_percentage']}%")
                    st.rerun()

# ==========================================
# TAB 4: RESOLVED BETS & HISTORICAL ANALYTICS
# ==========================================
with tab_history:
    st.subheader("Historical CLV Performance & Beat-Closing-Line (BCL %)")
    
    perf = fetch_data("/clv/performance")
    if perf:
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Total Settled Bets", perf.get('total_resolved_bets', 0))
        kpi2.metric("Avg Beat Closing Line %", f"{perf.get('avg_clv_beat_percentage', 0.0):.2f}%")
        kpi3.metric("Total Staked", f"${perf.get('total_staked', 0.0):,.2f}")
        
    st.divider()
    history_data = fetch_data("/clv/history")
    
    if not history_data:
        st.info("No resolved historical bets found in database.")
    else:
        df_hist = pd.DataFrame(history_data)
        st.dataframe(
            df_hist[['id', 'fixture', 'bet_selection', 'placed_odds', 'closing_odds', 'bcl_percentage', 'result']], 
            use_container_width=True
        )