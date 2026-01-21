import streamlit as st
import pandas as pd
import pickle

# Page Config

st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="centered"
)


# Custom CSS

st.markdown("""
<style>
body {
    background-color: #0f172a;
}


.title {
    text-align: center;
    font-size: 52px;
    font-weight: 800;
    color: white;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #475569;
    margin-bottom: 30px;
}

.section {
    font-size: 26px;
    font-weight: 700;
    margin-top: 35px;
    color: white;
}

.stButton > button {
    width: 100%;
    padding: 14px;
    font-size: 22px;
    border-radius: 12px;
    background: linear-gradient(to right, #2563eb, #1d4ed8);
    color: white;
}

.result {
    font-size: 26px;
    font-weight: 700;
    margin-top: 15px;
}

.progress-text {
    font-size: 20px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# Load Model

pipe = pickle.load(open('pipe.pkl', 'rb'))

teams = [
    'Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings',
    'Rajasthan Royals', 'Delhi Capitals'
]

cities = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]

# Center Container Start

st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Title
st.markdown('<div class="title">🏏 IPL Win Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">'
    'Predict real-time winning probability of IPL matches using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

# About Section

st.write(
    """
    This application predicts the **win probability of an IPL match** based on
    live match conditions such as score, overs, wickets, teams, and venue.
    
    The prediction is powered by a trained **machine learning model**
    built using historical IPL match data.
    """
)

# Input Section
st.markdown('<div class="section">🎯 Match Details</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    battingteam = st.selectbox("Batting Team", sorted(teams))
with col2:
    bowlingteam = st.selectbox("Bowling Team", sorted(teams))

city = st.selectbox("Match City", sorted(cities))

col3, col4 = st.columns(2)
with col3:
    target = st.number_input("Target Score", min_value=0)
with col4:
    score = st.number_input("Current Score", min_value=0)

col5, col6 = st.columns(2)
with col5:
    overs = st.number_input("Overs Completed", min_value=0.0, max_value=20.0, step=0.1)
with col6:
    wickets_fallen = st.number_input("Wickets Fallen", min_value=0, max_value=10)


# Predict Button
predict = st.button("🔮 Predict Win Probability")

# Prediction Logic

if predict:
    if overs == 0 or score > target:
        st.error("Please enter valid match details.")
    else:
        runs_left = target - score
        balls_left = 120 - int(overs * 6)
        wickets_left = 10 - wickets_fallen

        cur_run_rate = score / overs
        req_run_rate = (runs_left * 6) / balls_left

        input_df = pd.DataFrame({
            'batting_team': [battingteam],
            'bowling_team': [bowlingteam],
            'city': [city],
            'runs_left': [runs_left],
            'balls_left': [balls_left],
            'wickets': [wickets_left],
            'total_runs_x': [target],
            'cur_run_rate': [cur_run_rate],
            'req_run_rate': [req_run_rate]
        })

        result = pipe.predict_proba(input_df)

        win_prob = result[0][1]
        loss_prob = result[0][0]

        st.markdown('<div class="section">📊 Prediction Result</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="result">🏏 {battingteam}</div>', unsafe_allow_html=True)
        st.progress(win_prob)
        st.markdown(f'<div class="progress-text">{round(win_prob*100,2)}% chance to win</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="result">🎯 {bowlingteam}</div>', unsafe_allow_html=True)
        st.progress(loss_prob)
        st.markdown(f'<div class="progress-text">{round(loss_prob*100,2)}% chance to win</div>', unsafe_allow_html=True)

# End Container
st.markdown('</div>', unsafe_allow_html=True)
