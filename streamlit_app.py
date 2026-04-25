import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from predictor import MoviePredictor
import joblib
import os

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="CinePredict AI - Movie Success Forecasting",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM STYLING ---
st.markdown("""
    <style>
    /* Modern SaaS Cyber Interface - Ultra-High Polish */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Inter:wght@300;400;700&display=swap');

    .stApp {
        background-color: #030408;
        color: #f0f2f6;
    }
    
    .main {
        background: radial-gradient(circle at top right, #0a0b14, #030408);
    }
    
    /* Neon Highlight Accents */
    :root {
        --accent: #2563eb;
        --glow: rgba(37, 99, 235, 0.4);
    }

    /* Sidebar - Glassmorphism */
    [data-testid="stSidebar"] {
        background-color: rgba(10, 11, 20, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(15px);
    }
    [data-testid="stSidebar"] h3 {
        color: var(--accent) !important;
        font-weight: 800;
        text-transform: uppercase;
        font-size: 0.9rem;
        letter-spacing: 2px;
    }

    /* Modern Cards (Metrics) */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        transition: transform 0.3s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border: 1px solid var(--accent);
        box-shadow: 0 0 20px var(--glow);
    }
    [data-testid="stMetricValue"] {
        color: var(--accent) !important;
        font-size: 2.5rem !important;
        font-weight: 800 !important;
    }

    /* Modern Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
        padding: 0;
        gap: 30px;
    }
    .stTabs [data-baseweb="tab"] {
        color: rgba(255,255,255,0.5) !important;
        font-size: 1.1rem;
        font-weight: 500;
        padding-bottom: 12px;
        border-bottom: 2px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
    }

    /* Buttons & Inputs */
    .stButton>button {
        background: linear-gradient(90deg, #2563eb, #1d4ed8) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 24px !important;
        font-weight: 700 !important;
        width: 100%;
        box-shadow: 0 4px 15px var(--glow);
    }
    
    /* Typography Overhaul */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -1px;
    }
    .stMarkdown p {
        color: rgba(255,255,255,0.7) !important;
    }
    
    /* Floating Import Hub Style */
    .stExpander {
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 15px !important;
        background: rgba(255,255,255,0.01) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA & MODELS ---
@st.cache_resource
def load_assets():
    if not os.path.exists('xgboost_reg_model.joblib'):
        return None
    return MoviePredictor()

predictor = load_assets()

# --- SIDEBAR ---
st.sidebar.title("🎬 CinePredict SaaS")
st.sidebar.markdown("---")

st.sidebar.write("### 🏠 Navigation")
st.sidebar.info("Operational hub for movie performance forecasting and strategic modeling.")

# Relocate uploader based on state
df_raw = None
uploaded_file = None

# Sidebar holds the uploader if a file already exists (for swapping)
if 'dataset_uploaded' in st.session_state and st.session_state.dataset_uploaded:
    uploaded_file = st.sidebar.file_uploader("📂 Swap Dataset", type=['csv', 'xlsx', 'xls'])

# Metadata Stats (if data exists)
st.sidebar.markdown("---")
st.sidebar.write("### 📊 Dataset Analytics")

# --- DEVELOPER INFO ---
st.sidebar.markdown("---")
st.sidebar.write("### 👨‍💻 Developer")
st.sidebar.markdown(f"""
**Name:** joshuamuthan-coder  
**Email:** [joshuamuthan@gmail.com](mailto:joshuamuthan@gmail.com)
""")

# --- DATA LOADING (Top Level) ---
st.title("🚀 CinePredict AI")
st.markdown("##### Strategic Performance Forecasting System")

# Primary Data Entry - Move out of tabs to prevent 403 collisions
uploaded_file = st.file_uploader("📂 Initialize System: Upload Historical Movie Dataset", type=['csv', 'xlsx', 'xls'])

df_raw = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df_raw = pd.read_csv(uploaded_file)
        else:
            df_raw = pd.read_excel(uploaded_file)
        if 'release_date' in df_raw.columns:
            df_raw['release_date'] = pd.to_datetime(df_raw['release_date'])
        st.success(f"📈 Analytics Engine Synchronized: **{uploaded_file.name}**")
    except Exception as e:
        st.error(f"❌ Initialization Error: {e}")

# --- DASHBOARD (Only visible if data exists) ---
if df_raw is not None:
    # Sidebar Metrics
    st.sidebar.metric("Database Size", f"{len(df_raw)} Movies")
    if 'run_days' in df_raw.columns:
        st.sidebar.metric("Avg Run (Global)", f"{int(df_raw['run_days'].mean())} Days")

    tab1, tab2, tab3 = st.tabs(["📊 Market Analysis", "🔮 Success Predictor", "🏢 Theater Strategy"])

    # --- TAB 1: ANALYTICS ---
    with tab1:
        # Time Range & Location Filter
        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            if 'release_date' in df_raw.columns:
                min_date = df_raw['release_date'].min().to_pydatetime()
                max_date = df_raw['release_date'].max().to_pydatetime()
                start_time, end_time = st.slider("Timeline Filter", min_value=min_date, max_value=max_date, value=(min_date, max_date))
                df_filtered = df_raw[(df_raw['release_date'] >= start_time) & (df_raw['release_date'] <= end_time)].copy()
            else:
                df_filtered = df_raw.copy()
        
        with col_f2:
            if 'city' in df_raw.columns:
                cities = ['All'] + sorted(list(df_raw['city'].unique()))
                sel_place = st.selectbox("Filter by Place/City", cities)
                if sel_place != 'All':
                    df_filtered = df_filtered[df_filtered['city'] == sel_place]

        # --- TREND SUMMARY BOX ---
        if 'genre' in df_filtered.columns and 'run_days' in df_filtered.columns:
            top_genre = df_filtered.groupby('genre')['run_days'].mean().idxmax()
            st.info(f"🔍 **Spotlight Insight:** In the selected window, **{top_genre}** films are the current market leaders in longevity.")

        st.markdown("### 📊 Market Intelligence Overview")
        # Main Time Series Line Chart - Safety handle columns
        if 'release_date' in df_filtered.columns and 'run_days' in df_filtered.columns:
            df_time = df_filtered.set_index('release_date').resample('M')['run_days'].mean().reset_index()
            fig_time = px.line(df_time, x='release_date', y='run_days', markers=True,
                              title="Average Movie Run Duration (Monthly Trend)",
                              labels={'release_date': 'Release Month', 'run_days': 'Average Days in Theater'},
                              template="plotly_dark")
            fig_time.update_traces(line=dict(color='#2563eb', width=4), marker=dict(size=10, color='#2563eb'))
            fig_time.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                font=dict(family="Inter")
            )
            st.plotly_chart(fig_time, use_container_width=True)
        else:
            st.warning("Trend chart requires 'release_date' and 'run_days' columns.")

        st.markdown("---")
        
        cola, colb = st.columns(2)
        with cola:
            st.markdown("### 🥧 Genre Market Share")
            if 'genre' in df_filtered.columns:
                genre_dist = df_filtered['genre'].value_counts().reset_index()
                genre_dist.columns = ['Genre', 'Count']
                fig_pie = px.pie(genre_dist, values='Count', names='Genre', hole=0.6,
                                title="Release Volume by Genre",
                                color_discrete_sequence=px.colors.qualitative.Electric,
                                template="plotly_dark")
                fig_pie.update_traces(textinfo='percent+label', marker=dict(line=dict(color='#000', width=2)))
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("Upload data with 'genre' column for market share.")
        
        with colb:
            st.markdown("### 💰 Budget Trend over Timeline")
            if 'release_date' in df_filtered.columns and 'production_budget' in df_filtered.columns:
                df_budget = df_filtered.groupby(df_filtered['release_date'].dt.year)['production_budget'].mean().reset_index()
                fig_budget = px.bar(df_budget, x='release_date', y='production_budget',
                                   title="Average Budget per Year",
                                   labels={'release_date': 'Year', 'production_budget': 'Avg Budget (Cr)'},
                                   template="plotly_dark")
                fig_budget.update_traces(marker_color='#2563eb', opacity=0.8)
                st.plotly_chart(fig_budget, use_container_width=True)
            else:
                st.info("Budget chart requires 'release_date' and 'production_budget'.")

            st.markdown("---")
            st.markdown("### 🗓️ Seasonal Success Heatmap")
            st.write("This map identifies the high-performance 'Golden Windows' where specific genres correlate with maximum theatrical run-days.")
            
            if 'release_date' in df_filtered.columns and 'genre' in df_filtered.columns and 'run_days' in df_filtered.columns:
                df_heatmap = df_filtered.copy()
                df_heatmap['Month'] = df_heatmap['release_date'].dt.strftime('%b')
                # Order months
                month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                
                heatmap_data = df_heatmap.pivot_table(
                    index='genre', 
                    columns='Month', 
                    values='run_days', 
                    aggfunc='mean'
                ).reindex(columns=month_order)
                
                fig_heat = px.imshow(heatmap_data, 
                                    labels=dict(x="Release Month", y="Genre", color="Avg Run Days"),
                                    color_continuous_scale='Cividis',
                                    title="Success Density: Month vs Genre",
                                    template="plotly_dark")
                fig_heat.update_xaxes(side="top")
                st.plotly_chart(fig_heat, use_container_width=True)
            else:
                st.info("Additional date and genre details needed for heatmap visualization.")

            st.markdown("---")
            st.markdown("### 📋 Historical Records Library (Table)")
        st.write("Browse the complete dataset below. Every row contributes to the time-series model.")
        
        # Enhanced Table View - Only select columns that exist to prevent errors
        cols_to_show = [c for cols in [['movie_name', 'release_date', 'genre', 'production_budget', 'run_days', 'occupancy_rate']] for c in cols if c in df_filtered.columns]
        
        display_df = df_filtered[cols_to_show]
        if 'release_date' in display_df.columns:
            display_df = display_df.sort_values('release_date', ascending=False)

        st.dataframe(
            display_df,
            column_config={
                "release_date": st.column_config.DateColumn("Release Date"),
                "production_budget": st.column_config.NumberColumn("Budget (Cr)", format="₹%d Cr"),
                "run_days": st.column_config.ProgressColumn("Run Days", min_value=0, max_value=100),
                "occupancy_rate": st.column_config.NumberColumn("Occupancy (%)", format="%d%%")
            },
            use_container_width=True,
            hide_index=True
        )
    # --- TAB 2: PREDICTION ENGINE ---
    with tab2:
        st.header("Forecasting New Movie Performance")
        
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                genre = st.selectbox("Genre", ['Action', 'Comedy', 'Thriller', 'Family', 'Love', 'Horror', 'Sci-fi'])
                city = st.selectbox("Preferred City for Release", ['Chennai', 'Coimbatore', 'Salem', 'Ooty'])
                season = st.selectbox("Release Season", ['Summer', 'Winter', 'Festival', 'Monsoon'])
            with c2:
                star_pop = st.slider("Star Cast Popularity", 1.0, 10.0, 7.0)
                dir_success = st.slider("Director Success Rate", 1.0, 10.0, 7.0)
                budget = st.number_input("Production Budget (Crores)", 5, 500, 50)
            with c3:
                trailer_views = st.number_input("Trailer Views (Millions)", 1, 1000, 10)
                sentiment = st.slider("Audience Sentiment Score", 0.0, 1.0, 0.7)
                is_holiday = st.checkbox("Is Holiday Release?", value=True)
                
            submit = st.form_submit_button("Launch Analysis")
            
        if submit:
            if predictor:
                movie_params = {
                    'genre': genre,
                    'city': city,
                    'season': season,
                    'star_cast_popularity': star_pop,
                    'director_success_rate': dir_success,
                    'production_budget': budget,
                    'trailer_views': trailer_views,
                    'sentiment_score': sentiment,
                    'is_holiday_season': 1 if is_holiday else 0,
                    'occupancy_rate': 60 # Predicted base occupancy
                }
                
                res = predictor.predict(movie_params)
            
            st.markdown("---")
            st.markdown("### 🎯 Success Probability Forecast")
            
            # Create a horizontal bar chart for probabilities
            prob_data = {
                'Milestone': ['30-Day Run', '50-Day Run', '100-Day Run'],
                'Probability': [float(res['prob_30_days'].replace('%', '')), 
                               float(res['prob_50_days'].replace('%', '')), 
                               float(res['prob_100_days'].replace('%', ''))]
            }
            fig_prob = px.bar(prob_data, x='Probability', y='Milestone', orientation='h',
                             range_x=[0, 100], color='Probability',
                             color_continuous_scale='Electric',
                             text_auto=True, title="Probability of Reaching Milestones",
                             template="plotly_dark")
            fig_prob.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_prob, use_container_width=True)
            
            st.info(f"**💡 Strategic Rationale:** {res['top_reasons']}")
        else:
            st.error("Predictor not initialized. Please ensure models are trained.")

    # --- TAB 3: THEATER STRATEGY ---
    with tab3:
        st.header("Theater-Side Optimization")
        st.write("Determine the best movie type to screen based on location and timing.")
        
        col_a, col_b = st.columns(2)
        with col_a:
            sel_city = st.selectbox("Select Theater Location", ['Chennai', 'Coimbatore', 'Salem', 'Ooty'])
            sel_season = st.selectbox("Select Time Period", ['Summer', 'Winter', 'Festival', 'Monsoon'])
            
        if st.button("✨ Generate Strategic Recommendations"):
            if predictor:
                recs = predictor.recommend_for_theater(sel_city, sel_season)
                
                st.markdown(f"### 🏆 Top Performing Genres for {sel_city}")
                st.write(f"Based on historical data for the **{sel_season}** season:")
                
                # Display as a grid of cards
                cols = st.columns(3)
                for i, r in enumerate(recs[:3]):
                    with cols[i]:
                        st.markdown(f"""
                        <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 15px; border-left: 5px solid #2563eb; margin-bottom: 20px;">
                            <h4 style="margin:0; color:#2563eb;">Rank {i+1}: {r['genre']}</h4>
                            <p style="font-size: 24px; font-weight: bold; margin: 10px 0;">~{int(r['score'])} Days</p>
                            <p style="font-size: 12px; color: #888;">Expected Theatrical Longevity</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.progress(float(min(1.0, r['score']/100)))
            else:
                st.error("Predictor not initialized.")
    
st.sidebar.markdown("---")
st.sidebar.image("https://img.icons8.com/color/96/000000/movie-projector.png", width=100)
