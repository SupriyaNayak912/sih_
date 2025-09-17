import networkx as nx
from pyvis.network import Network
import pandas as pd
from utils.ai_model import get_sentiment

# Color mapping for graph nodes
SENTIMENT_COLORS = {
    "POSITIVE": {"background": "#4ade80", "border": "#166534"},  # green
    "NEGATIVE": {"background": "#f87171", "border": "#7f1d1d"},  # red
    "NEUTRAL": {"background": "#60a5fa", "border": "#1e3a8a"}    # blue
}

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
        comment = str(row.get("comment_text", ""))
        sentiment = get_sentiment(comment).lower()  # ensure lowercase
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
            title=title,
            sentiment=sentiment,
            type="comment"
        )
        # Link comment to topic
        if pd.notna(row.get("topic")):
            G.add_edge(row['topic'], comment_node)

    # Convert to PyVis
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="#000000")
    net.from_nx(G)
    net.force_atlas_2based()

    return net