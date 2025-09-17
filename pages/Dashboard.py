import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
from datetime import datetime
from utils.ai_model import get_sentiment,get_summary
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="Feedback Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- Helper Functions & Styling ---

def create_wordcloud(text, colormap='viridis'):
    """Generates a WordCloud with a programmatically created oval shape."""
    if not text or not text.strip():
        return None
    
    x, y = np.ogrid[:600, :600]
    mask = (x - 300) ** 2 + (y - 300) ** 2 > 280 ** 2
    mask = 255 * mask.astype(int)
    
    wc = WordCloud(
        mask=mask,
        background_color="rgba(255, 255, 255, 0)",
        mode="RGBA",
        colormap=colormap,
        min_font_size=10
    ).generate(text)
    return wc.to_array()

# --- Model Functions ---

# def get_sentiment(comment):
#     """Simulates sentiment analysis based on keywords."""
#     comment_lower = comment.lower()
#     positive_words = ["excellent", "good", "love", "amazing", "great", "ok", "useful", "straightforward"]
#     negative_words = ["bad", "disappointed", "issue", "obsolete", "disaster", "complex", "confusing", "behind schedule", "joke"]
#
#     if any(word in comment_lower for word in positive_words):
#         return ('POSITIVE', 0.95)
#     elif any(word in comment_lower for word in negative_words):
#         return ('NEGATIVE', 0.88)
#     else:
#         return ('NEUTRAL', 0.6)

# def get_summary(comment):
#     """Generates an interpretive summary based on keywords."""
#     comment_lower = comment.lower()
#     topic_keywords = {
#         "payment": "The user's feedback is related to the online fee and payment services.",
#         "fee": "The user is commenting on the structure and transparency of fees.",
#         "policy": "This comment pertains to the proposed tax policy and its potential impact.",
#         "login": "The user is providing feedback on the platform's login and access process.",
#         "infrastructure": "The feedback addresses the public infrastructure project's timeline and effects.",
#         "e-filing": "The user is commenting on the functionality of the annual e-filing status checker.",
#         "maintenance": "This is a factual report regarding a scheduled system maintenance window.",
#         "regulations": "The user's feedback is about the enforcement and clarity of environmental regulations."
#     }
#     for key, summary_template in topic_keywords.items():
#         if key in comment_lower:
#             return summary_template
#     return "The user provides general feedback on the platform's usability."

# --- Data Loading and Analysis ---
@st.cache_data(show_spinner="Analyzing public comments...")
def load_and_process_data():
    """Generates a sample DataFrame and then analyzes it."""
    data = {
        'timestamp': [
            (datetime(2025, 9, 16, 18, 40, 32)), (datetime(2025, 9, 15, 18, 38, 33)),
            (datetime(2025, 9, 14, 18, 36, 2)), (datetime(2025, 9, 13, 18, 35, 39)),
            (datetime(2025, 9, 12, 18, 22, 5)), (datetime(2025, 9, 11, 18, 21, 36)),
            (datetime(2025, 9, 10, 17, 52, 5)), (datetime(2025, 9, 9, 0, 15, 3)),
            (datetime(2025, 9, 8, 23, 48, 8)), (datetime(2025, 9, 7, 23, 40, 0)),
        ],
        'topic': [
            'Proposed Tax Policy', 'Online Fee and Payment Services', 'Proposed Tax Policy',
            'Public Infrastructure Project', 'Online Fee and Payment Services', 'Check Annual E-filing Status',
            'Proposed Tax Policy', 'Environmental Regulations', 'System Maintenance', 'Login Process',
        ],
        'comment_text': [
            'The new tax policy is a good step forward, but the documentation is a bit sparse.',
            'The payment portal is excellent and very fast. A huge improvement on the old system!',
            'The infrastructure project seems to be behind schedule, causing significant traffic issues.',
            'The online fee structure is a bit of a disaster. It is not transparent and the final costs are confusing.',
            'I find the annual e-filing status checker to be very useful and straightforward. Great work.',
            'The fee and payment system is far too complex and needs a complete redesign for better usability.',
            'Its very obsolete. The entire process feels outdated compared to private sector equivalents.',
            'The proposed tax policy changes are excellent and will benefit small businesses immensely.',
            'The environmental regulations are a bad joke; they lack any real enforcement measures.',
            'The system was down for scheduled maintenance from 2 PM to 3 PM.',
        ]
    }
    df = pd.DataFrame(data)
    
    sentiments = [get_sentiment(comment) for comment in df['comment_text']]
    df['sentiment_label'] = [s[0] for s in sentiments]
    df['Summary'] = df['comment_text'].apply(get_summary)
    df.rename(columns={'comment_text': 'Comment'}, inplace=True)
    return df

# --- Main Application ---
st.title("E-Consultation Feedback Dashboard")

df_comments = load_and_process_data()
sentiment_colors = {'POSITIVE': '#4ade80', 'NEGATIVE': '#f77171', 'NEUTRAL': '#60a5fa'}

# --- GLOBAL DATE FILTER (MOVED TO THE TOP) ---
st.markdown("### Filter Dashboard by Date")
min_date = df_comments['timestamp'].min().date()
max_date = df_comments['timestamp'].max().date()

date_range = st.date_input(
    "Select a date range to filter all comments and analytics",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
    format="YYYY-MM-DD",
    label_visibility="collapsed"
)

# --- Apply the filter to create a new dataframe that the whole app will use ---
if len(date_range) == 2:
    start_date, end_date = date_range
    mask = (df_comments['timestamp'].dt.date >= start_date) & (df_comments['timestamp'].dt.date <= end_date)
    filtered_df = df_comments.loc[mask]
else:
    filtered_df = df_comments.copy()

st.markdown("---")


# --- Interactive Detailed Comments View (NOW USES filtered_df) ---
st.subheader("Detailed Comments")

# NOTE: If the filtered dataframe is empty, show a message
if filtered_df.empty:
    st.warning("No comments found in the selected date range.")
else:
    positive_df = filtered_df[filtered_df['sentiment_label'] == 'POSITIVE']
    negative_df = filtered_df[filtered_df['sentiment_label'] == 'NEGATIVE']
    neutral_df = filtered_df[filtered_df['sentiment_label'] == 'NEUTRAL']
    sorted_comments = pd.concat([positive_df, negative_df, neutral_df]).reset_index(drop=True)

    st.markdown("##### Select a comment to analyze:")
    selected_index = st.selectbox(
        "Select a comment to analyze:",
        options=sorted_comments.index,
        format_func=lambda x: f"{sorted_comments.iloc[x]['topic']} - {sorted_comments.iloc[x]['Comment'][:60]}...",
        label_visibility="collapsed"
    )

    if selected_index is not None:
        selected_comment = sorted_comments.iloc[selected_index]
        st.markdown("### Selected Comment Details")
        with st.container(border=True):
            st.markdown(f"**Topic:** `{selected_comment['topic']}`")
            st.markdown(f"**Sentiment:** `{selected_comment['sentiment_label']}`")
            st.markdown("**Full Comment:**")
            st.info(selected_comment['Comment'])
            st.markdown("**Automated Summary:**")
            st.success(selected_comment['Summary'])

    st.markdown("---")

    # --- Display the full, colored dataframe (NOW USES sorted_comments from filtered data) ---
    st.markdown("##### All Comments in Selected Date Range")
    def highlight_sentiment(row):
        color = sentiment_colors.get(row['sentiment_label'], '#FFFFFF')
        return [f'background-color: {color}20'] * len(row)

    st.dataframe(
        sorted_comments[['timestamp', 'topic', 'sentiment_label', 'Comment']].style.apply(highlight_sentiment, axis=1),
        use_container_width=True,
        hide_index=True
    )

st.markdown("---")

# --- Aggregate Word Clouds Section (NOW USES filtered_df) ---
st.subheader("Common Themes in Feedback")
pos_tab, neg_tab, neu_tab = st.tabs(["Positive Themes", "Negative Themes", "Neutral Themes"])

with pos_tab:
    text = " ".join(filtered_df[filtered_df['sentiment_label'] == 'POSITIVE']['Comment'])
    wc_image = create_wordcloud(text, colormap='Greens')
    if wc_image is not None:
        st.image(wc_image)
    else:
        st.info("No positive comments to generate a word cloud in this date range.")

with neg_tab:
    text = " ".join(filtered_df[filtered_df['sentiment_label'] == 'NEGATIVE']['Comment'])
    wc_image = create_wordcloud(text, colormap='Reds')
    if wc_image is not None:
        st.image(wc_image)
    else:
        st.info("No negative comments to generate a word cloud in this date range.")

with neu_tab:
    text = " ".join(filtered_df[filtered_df['sentiment_label'] == 'NEUTRAL']['Comment'])
    wc_image = create_wordcloud(text, colormap='Blues')
    if wc_image is not None:
        st.image(wc_image)
    else:
        st.info("No neutral comments to generate a word cloud in this date range.")

st.markdown("---")

# --- Dynamic Overall Analysis Section (already uses filtered_df) ---
# --- Dynamic Overall Analysis Section ---
st.subheader("Overall Analysis")

col1, col2 = st.columns([1, 1])

# --- PIE CHART (No changes needed here) ---
with col1:
    st.markdown("#### Sentiment Distribution")
    # Ensure there's data to plot to avoid errors
    if not filtered_df.empty:
        sentiment_counts = filtered_df['sentiment_label'].value_counts()
        fig_pie = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            color=sentiment_counts.index,
            color_discrete_map=sentiment_colors,
            hole=0.5,
            template='plotly_dark'
        )
        fig_pie.update_layout(showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No data to display in pie chart for the selected range.")


# --- LINE CHART (Updated with Weekly/Monthly/Yearly toggle) ---
with col2:
    st.markdown("#### Sentiment Over Time")
    
    # Add a radio button to choose the time aggregation
    time_agg = st.radio(
        "View trend by:",
        ("Daily", "Weekly", "Monthly", "Yearly"),
        horizontal=True,
    )

    df_trend = filtered_df.copy()

    # Convert timestamp to period for weekly, monthly, or yearly aggregation
    if not df_trend.empty:
        if time_agg == 'Yearly':
            df_trend['time_period'] = df_trend['timestamp'].dt.to_period('Y').astype(str)
        elif time_agg == 'Monthly':
            df_trend['time_period'] = df_trend['timestamp'].dt.to_period('M').astype(str)
        elif time_agg == 'Weekly':
            # Group by the start of the week
            df_trend['time_period'] = df_trend['timestamp'].dt.to_period('W').apply(lambda r: r.start_time).dt.date.astype(str)
        else: # Daily
            df_trend['time_period'] = df_trend['timestamp'].dt.date.astype(str)

        # Group data by the chosen time period
        sentiment_over_time = df_trend.groupby(['time_period', 'sentiment_label']).size().reset_index(name='count')
        
        # Create the line chart
        fig_trend = px.line(
            sentiment_over_time,
            x='time_period', 
            y='count', 
            color='sentiment_label',
            markers=True, 
            color_discrete_map=sentiment_colors,
            template='plotly_dark',
            labels={"time_period": f"Trend ({time_agg})"} # Dynamically update axis label
        )
        # Sort x-axis to ensure correct chronological order
        fig_trend.update_xaxes(categoryorder='category ascending')
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("No data to display in trend chart for the selected range.")