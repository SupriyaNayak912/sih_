import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
from utils.ai_model import get_sentiment



from transformers import pipeline

# Load a lightweight instruction-tuned LLM
@st.cache_resource
def load_llm():
    # switched from flan-t5-large → flan-t5-base (lighter)
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=-1  ,# force CPU, avoids GPU issues
         revision = "main"
    )

@st.cache_resource
def load_graph_llm():
    # Use smaller instruction-tuned model just for graph analysis
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-small",   # or "flan-t5-base" if you want stronger output
        device=-1,
        revision="main"
    )


# ----------------------
# Sentiment Color Mapping
# ----------------------
SENTIMENT_COLORS = {
    "positive": {"background": "#4ade80", "border": "#166534"},  # green
    "negative": {"background": "#f87171", "border": "#7f1d1d"},  # red
    "neutral": {"background": "#60a5fa", "border": "#1e3a8a"}    # blue
}

# ----------------------
# Graph Builder
# ----------------------
def build_graph(df: pd.DataFrame) -> Network:
    """
    Build an interactive PyVis graph from comments DataFrame.
    """
    G = nx.Graph()

    # Add topic nodes
    for topic in df['topic'].dropna().unique():
        G.add_node(
            topic,
            label=topic,
            shape="box",
            color={"background": "#facc15", "border": "#b45309"},  # yellow
            title=f"<b>Topic:</b> {topic}",
            type="topic"
        )

    # Add comment nodes
    for idx, row in df.iterrows():
        topic = str(row.get("topic", "General"))
        comment = str(row.get("comment_text", ""))
        sentiment, _ = get_sentiment(comment)
        sentiment = sentiment.lower()
        color = SENTIMENT_COLORS.get(sentiment, {"background": "#d1d5db", "border": "#374151"})

        comment_node = f"c{idx}"
        title = (
            f"<b>Full Comment:</b> {comment}<br>"
            f"<b>Sentiment:</b> {sentiment.capitalize()}"
        )

        G.add_node(
            comment_node,
            shape="dot",
            color=color,
            # label=topic,
            title=f"Comment: {comment}",
            sentiment=sentiment,
            type="comment"
        )

        if pd.notna(row.get("topic")):
            G.add_edge(row['topic'], comment_node)

    # Convert to PyVis
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="#000000")
    net.from_nx(G)
    net.force_atlas_2based()

    return net, G

# ----------------------
# Basic Graph Insights
# ----------------------
def basic_graph_analysis(G: nx.Graph) -> str:
    """
    Generate quick statistical insights from the graph.
    """
    topics = [n for n, d in G.nodes(data=True) if d.get("type") == "topic"]
    comments = [n for n, d in G.nodes(data=True) if d.get("type") == "comment"]

    insights = []

    # Basic stats
    insights.append(f"📌 Total Topics: **{len(topics)}**")
    insights.append(f"💬 Total Comments: **{len(comments)}**")

    # Sentiment counts
    sentiments = [d.get("sentiment") for n, d in G.nodes(data=True) if d.get("type") == "comment"]
    sentiment_counts = pd.Series(sentiments).value_counts().to_dict()
    insights.append("📊 **Sentiment Distribution:**")
    for s, count in sentiment_counts.items():
        insights.append(f"- {s.capitalize()}: {count}")

    # Most discussed topic
    topic_degrees = {t: G.degree(t) for t in topics}
    if topic_degrees:
        top_topic = max(topic_degrees, key=topic_degrees.get)
        insights.append(f"\n 🔥 Most discussed topic: **{top_topic}** with {topic_degrees[top_topic]} comments")

    # Actionable insight
    if sentiment_counts.get("negative", 0) > sentiment_counts.get("positive", 0):
        insights.append("⚠️ More negative than positive feedback → Action required!")
    else:
        insights.append("✅ More positive than negative feedback → Overall good sentiment.")

    return "\n".join(insights)


# ----------------------
# LLM-Based Graph Insights
# ----------------------
# ----------------------
# Rule-Based Graph Insights (no LLM)
# ----------------------
def heuristic_graph_analysis(G: nx.Graph, df: pd.DataFrame) -> str:
    """Generate rule-based policy recommendations from graph data (no LLM)."""

    topics = [n for n, d in G.nodes(data=True) if d.get("type") == "topic"]
    recommendations = []

    for topic in topics:
        connected = [n for n in G.neighbors(topic) if G.nodes[n].get("type") == "comment"]
        sentiments = [G.nodes[n].get("sentiment") for n in connected]
        sentiment_counts = pd.Series(sentiments).value_counts().to_dict()
        pos = sentiment_counts.get("positive", 0)
        neg = sentiment_counts.get("negative", 0)
        neu = sentiment_counts.get("neutral", 0)

        # Rule-based action
        if neg > pos:
            action = "🔧 Improve policy execution or address recurring complaints."
        elif pos > neg:
            action = "🌟 Highlight successes and consider scaling up this policy."
        elif neu > 0:
            action = "📢 Provide clearer communication and awareness to citizens."
        else:
            action = "ℹ️ Monitor this topic further for sentiment trends."

        # Sample comments
        sample_comments = df[df["topic"] == topic]["comment_text"].head(2).tolist()

        recommendations.append(
            f"### {topic}\n"
            f"- Total Comments: {len(connected)}\n"
            f"- Sentiment → Positive: {pos}, Negative: {neg}, Neutral: {neu}\n"
            f"- Example Comments: {sample_comments}\n"
            f"- Suggested Next Step: {action}\n"
        )

    overall_tip = (
        "### Overall Policy Tip\n"
        "- Focus improvements where negative feedback outweighs positives.\n"
        "- Scale up successful policies with strong positive feedback.\n"
        "- Use awareness campaigns where neutrality dominates.\n"
    )

    return "\n".join(recommendations) + "\n\n" + overall_tip

# ----------------------
# Streamlit Page
# ----------------------
st.set_page_config(page_title="🕸️ Graph Insights on Public Comments", layout="wide")
st.title("🕸️ Graph Insights on Public Comments")

file_path = "data/comments.csv"

try:
    df = pd.read_csv(file_path)

    # Ensure expected columns exist
    if not {"topic", "comment_text"}.issubset(df.columns):
        st.error("CSV must have at least `topic` and `comment_text` columns.")
    else:
        # Build Graph
        net, G = build_graph(df)

        # Render Graph
        st.subheader("Interactive Graph")
        net.save_graph("graph.html")
        with open("graph.html", "r", encoding="utf-8") as f:
            st.components.v1.html(f.read(), height=650, scrolling=True)

        # Basic Insights
        st.subheader("📑 Actionable Insights (Basic)")
        st.markdown(basic_graph_analysis(G))

        # LLM-Powered Insights
        st.subheader("🤖 AI-Powered Recommendations")
        st.markdown(heuristic_graph_analysis(G, df))

except Exception as e:
    st.error(f"Error loading comments data: {e}")