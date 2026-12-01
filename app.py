# Task 11: TED Talks Recommendation System Dashboard

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import html


# ---------------------------------------------------------
# Activity 1: Set Up Streamlit Application
# ---------------------------------------------------------

st.set_page_config(
    page_title="TED Talks | Discover",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------------------------------------------------
# Dashboard Styling
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #17212b;
    --muted: #718096;
    --gold: #718cf4;
    --gold-dark: #7457c8;
    --line: #e8ebef;
    --surface: #ffffff;
    --page: #f5f7fa;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--page);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}

[data-testid="stToolbar"] { right: 1rem; }

.block-container {
    max-width: 1450px;
    padding: 1.05rem 2rem 1.2rem 2rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.35px;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}

div[data-testid="stHorizontalBlock"] {
    gap: 0.85rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 13px;
    box-shadow: 0 4px 16px rgba(25, 39, 52, 0.035);
    padding: 0.8rem 0.9rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    gap: 0.45rem;
}

.stSelectbox [data-baseweb="select"] > div {
    background: #fbfcfd;
    border: 1px solid #e3e7ec;
    border-radius: 8px;
    min-height: 38px;
}

.stSlider [data-testid="stSlider"] {
    padding-top: 0;
}

.stRadio > div {
    gap: 0.35rem;
}

.stRadio label {
    font-size: 0.84rem !important;
}

.stButton > button {
    width: 100%;
    min-height: 40px;
    background: linear-gradient(110deg, #718cf4, #e58bb5);
    color: #18212b !important;
    border: 1px solid #718cf4;
    border-radius: 8px;
    font-weight: 700;
    transition: all .18s ease;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #617de6, #d875a4);
    border-color: #c49629;
    color: #111827 !important;
    box-shadow: 0 4px 12px rgba(113,140,244,.22);
}

hr {
    border-color: var(--line);
    margin: 0.45rem 0;
}

[data-testid="stCaptionContainer"] p {
    color: var(--muted);
    font-size: 0.72rem;
}

div[data-testid="stAlert"] {
    border-radius: 9px;
}

.metric-card {
    height: 88px;
    box-sizing: border-box;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 13px 15px;
    box-shadow: 0 4px 16px rgba(25,39,52,.035);
    position: relative;
    overflow: hidden;
}
.metric-card:before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: #e58bb5;
}
.metric-label {
    color: #788494;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.metric-value {
    color: #17212b;
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    line-height: 1.25;
    font-weight: 800;
    margin-top: 5px;
}
.metric-foot {
    color: #9aa3ad;
    font-size: 10px;
    margin-top: 1px;
}
.brand-kicker {
    color: var(--gold-dark);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.hero-title {
    color: #17212b;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -0.8px;
}
.hero-subtitle {
    color: #788494;
    font-size: 12px;
    margin-top: 4px;
}
.panel-title {
    color: #253342;
    font-family: 'Manrope', sans-serif;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: .15px;
}
.panel-subtitle {
    color: #96a0ab;
    font-size: 10px;
    margin-top: 2px;
}
.chart-card {
    height: 174px;
    box-sizing: border-box;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 4px 16px rgba(25,39,52,.035);
    overflow: hidden;
}
.bar-wrap {
    height: 103px;
    display: flex;
    align-items: end;
    justify-content: space-around;
    gap: 15px;
    padding: 7px 12px 0;
    border-bottom: 1px solid #edf0f3;
    background: repeating-linear-gradient(
        to top,
        transparent 0,
        transparent 24px,
        #f0f2f5 25px,
        transparent 26px
    );
}
.bar-item {
    height: 100%;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: end;
    align-items: center;
    gap: 4px;
}
.bar {
    width: min(34px, 70%);
    min-height: 4px;
    border-radius: 5px 5px 0 0;
    background: linear-gradient(180deg, #82a4ff, #657fe5);
}
.bar-label {
    color: #778392;
    font-size: 9px;
}
.donut-layout {
    display: flex;
    align-items: center;
    justify-content: space-around;
    height: 115px;
    gap: 12px;
}
.donut {
    width: 105px;
    height: 105px;
    border-radius: 50%;
    position: relative;
    flex: 0 0 auto;
}
.donut:after {
    content: "";
    position: absolute;
    width: 43px;
    height: 43px;
    background: white;
    border-radius: 50%;
    top: 31px;
    left: 31px;
}
.legend {
    display: flex;
    flex-direction: column;
    gap: 5px;
}
.legend-row {
    display: flex;
    align-items: center;
    gap: 6px;
    color: #687586;
    font-size: 10px;
    white-space: nowrap;
}
.legend-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}
.interaction-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 8px;
}
.interaction-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    border-bottom: 1px solid #f0f2f4;
    padding-bottom: 6px;
}
.interaction-title {
    color: #354252;
    font-size: 10px;
    line-height: 1.25;
    max-width: 78%;
}
.interaction-rating {
    color: #7457c8;
    font-size: 10px;
    font-weight: 700;
    white-space: nowrap;
}
.control-heading {
    color: #263544;
    font-family: 'Manrope', sans-serif;
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 2px;
}
.control-note {
    color: #8792a0;
    font-size: 10px;
    margin-bottom: 5px;
}
.recommendation-card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 11px;
    padding: 13px 15px;
    margin: 7px 0;
}
.recommendation-title {
    color: #263544;
    font-family: 'Manrope', sans-serif;
    font-size: 14px;
    font-weight: 800;
}
.recommendation-meta {
    color: #8792a0;
    font-size: 10px;
    margin-top: 4px;
}
.score-pill {
    background: #f2edff;
    color: #7457c8;
    border-radius: 20px;
    padding: 4px 8px;
    font-size: 10px;
    font-weight: 700;
}
@media (max-width: 900px) {
    .block-container { padding: 1rem 1rem; }
    .hero-title { font-size: 22px; }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Activity 2: Load Project Datasets
# ---------------------------------------------------------

@st.cache_data
def load_datasets():
    talks = pd.read_csv("data/processed/ted_talks_cleaned.csv")
    interactions = pd.read_csv("data/interaction/user_interactions.csv")

    talks["talk_id"] = pd.to_numeric(talks["talk_id"], errors="coerce")
    interactions["talk_id"] = pd.to_numeric(interactions["talk_id"], errors="coerce")
    interactions["rating"] = pd.to_numeric(interactions["rating"], errors="coerce")

    talks = talks.dropna(subset=["talk_id", "title", "combined_text"]).copy()
    interactions = interactions.dropna(subset=["user_id", "talk_id", "rating"]).copy()

    talks["talk_id"] = talks["talk_id"].astype(int)
    interactions["talk_id"] = interactions["talk_id"].astype(int)
    interactions["user_id"] = interactions["user_id"].astype(str).str.strip()
    interactions["rating"] = interactions["rating"].clip(1, 5)

    return talks, interactions


df, user_interactions = load_datasets()


# ---------------------------------------------------------
# Activity 3: Build TF-IDF Content Model
# ---------------------------------------------------------

@st.cache_resource
def build_content_model(text_data):
    vectorizer = TfidfVectorizer(max_features=10000)
    matrix = vectorizer.fit_transform(text_data)
    return matrix


tfidf_matrix = build_content_model(
    tuple(df["combined_text"].fillna("").astype(str))
)


# ---------------------------------------------------------
# Activity 4: Content-Based Recommendation
# ---------------------------------------------------------

def content_recommendations(talk_id):
    """Return talks similar to the selected talk using TF-IDF similarity."""
    talk_id = int(talk_id)
    matching_indices = df.index[df["talk_id"] == talk_id].tolist()
    if not matching_indices:
        return pd.Series(dtype=float)

    talk_index = matching_indices[0]
    similarity_scores = cosine_similarity(tfidf_matrix[talk_index], tfidf_matrix).flatten()
    scores = pd.Series(similarity_scores, index=df["talk_id"].astype(int).to_numpy())
    scores = scores[~scores.index.duplicated(keep="first")]
    return scores.drop(index=talk_id, errors="ignore").sort_values(ascending=False)


# ---------------------------------------------------------
# Activity 5: Collaborative Filtering Recommendation
# ---------------------------------------------------------

def collaborative_recommendations(user_id, interactions):
    """Recommend from saved preferences, with sparse-data fallbacks."""
    if interactions.empty:
        return pd.Series(dtype=float)

    data = interactions.copy()
    data["user_id"] = data["user_id"].astype(str).str.strip()
    data["talk_id"] = pd.to_numeric(data["talk_id"], errors="coerce")
    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data = data.dropna(subset=["user_id", "talk_id", "rating"])
    data["talk_id"] = data["talk_id"].astype(int)
    selected_user = str(user_id).strip()

    matrix = data.pivot_table(
        index="user_id", columns="talk_id", values="rating", aggfunc="last"
    )
    if selected_user not in matrix.index:
        return pd.Series(dtype=float)

    selected_ratings = matrix.loc[selected_user].dropna()
    if selected_ratings.empty:
        return pd.Series(dtype=float)

    rated_ids = set(selected_ratings.index.astype(int))

    # First choice: user-based collaborative filtering.
    similarities = {}
    for other_user in matrix.index:
        if other_user == selected_user:
            continue
        other_ratings = matrix.loc[other_user].dropna()
        common = selected_ratings.index.intersection(other_ratings.index)
        if len(common) < 1:
            continue

        a = selected_ratings.loc[common].to_numpy(dtype=float)
        b = other_ratings.loc[common].to_numpy(dtype=float)
        # Center ratings to compare preference patterns rather than rating generosity.
        a = a - a.mean()
        b = b - b.mean()
        denom = float((a @ a) ** 0.5 * (b @ b) ** 0.5)
        if denom > 0:
            similarity = float((a @ b) / denom)
            if similarity > 0:
                similarities[other_user] = similarity * len(common) / (len(common) + 1)

    predictions = {}
    for other_user, similarity in similarities.items():
        for talk_id, rating_value in matrix.loc[other_user].dropna().items():
            if int(talk_id) not in rated_ids:
                predictions.setdefault(int(talk_id), []).append((float(rating_value), similarity))

    if predictions:
        scores = {
            talk_id: sum(rating * sim for rating, sim in values) / sum(sim for _, sim in values)
            for talk_id, values in predictions.items()
            if sum(sim for _, sim in values) > 0
        }
        if scores:
            return pd.Series(scores, dtype=float).sort_values(ascending=False)

    # Second choice: item-based collaborative filtering. This works when users
    # have rated different talks but the interaction matrix still has item links.
    item_matrix = matrix.fillna(0).T
    item_similarity = cosine_similarity(item_matrix)
    item_scores = {}
    item_ids = item_matrix.index.astype(int).tolist()
    item_position = {talk_id: pos for pos, talk_id in enumerate(item_ids)}

    for candidate_id in item_ids:
        if candidate_id in rated_ids:
            continue
        candidate_pos = item_position[candidate_id]
        weighted_total = 0.0
        similarity_total = 0.0
        for rated_id, rating_value in selected_ratings.items():
            rated_pos = item_position.get(int(rated_id))
            if rated_pos is None:
                continue
            similarity = float(item_similarity[candidate_pos, rated_pos])
            if similarity > 0:
                # Ratings above 3 indicate positive preference; lower ratings
                # reduce the contribution of similar items.
                preference_weight = float(rating_value) - 3.0
                weighted_total += similarity * preference_weight
                similarity_total += similarity
        if similarity_total > 0:
            item_scores[candidate_id] = 3.0 + weighted_total / similarity_total

    if item_scores:
        return pd.Series(item_scores, dtype=float).sort_values(ascending=False)

    # Final fallback for a very small dataset: rank unseen talks by similarity
    # to this user's own positively rated TED Talks, using the saved profile.
    # This keeps User Preferences useful until more collaborative interactions exist.
    fallback_scores = content_profile_recommendations(selected_user, data)
    if not fallback_scores.empty:
        return fallback_scores

    return pd.Series(dtype=float)


# ---------------------------------------------------------
# Activity 6: Personalized Hybrid Recommendation (50:50)
# ---------------------------------------------------------

def content_profile_recommendations(user_id, interactions):
    """Build a content profile from the user's previously saved ratings."""
    user_rows = interactions[interactions["user_id"].astype(str).str.strip() == str(user_id).strip()]
    if user_rows.empty:
        return pd.Series(dtype=float)

    # Prefer talks the user liked (rating >= 3). If none exist, use all rated talks.
    liked_rows = user_rows[user_rows["rating"] >= 3]
    if liked_rows.empty:
        liked_rows = user_rows

    talk_positions = {int(talk_id): pos for pos, talk_id in enumerate(df["talk_id"].tolist())}
    rated_ids = liked_rows["talk_id"].astype(int).tolist()
    valid_rows = [(talk_id, talk_positions[talk_id], float(rating))
                  for talk_id, rating in zip(rated_ids, liked_rows["rating"])
                  if talk_id in talk_positions]
    if not valid_rows:
        return pd.Series(dtype=float)

    positions = [item[1] for item in valid_rows]
    weights = [item[2] for item in valid_rows]
    similarity_matrix = cosine_similarity(tfidf_matrix[positions], tfidf_matrix)
    weighted_scores = (similarity_matrix * pd.Series(weights).to_numpy()[:, None]).sum(axis=0)
    weighted_scores = weighted_scores / sum(weights)

    scores = pd.Series(weighted_scores, index=df["talk_id"].astype(int).to_numpy())
    scores = scores[~scores.index.duplicated(keep="first")]
    already_rated = set(user_rows["talk_id"].astype(int))
    return scores.drop(index=list(already_rated), errors="ignore").sort_values(ascending=False)


def hybrid_recommendations(user_id, interactions):
    """Combine the user's saved content profile and collaborative scores 50:50."""
    content_scores = content_profile_recommendations(user_id, interactions)
    collaborative_scores = collaborative_recommendations(user_id, interactions)

    if content_scores.empty and collaborative_scores.empty:
        return pd.Series(dtype=float)

    if not content_scores.empty:
        cmin, cmax = float(content_scores.min()), float(content_scores.max())
        content_norm = ((content_scores - cmin) / (cmax - cmin)
                        if cmax > cmin else content_scores.clip(0, 1))
    else:
        content_norm = pd.Series(dtype=float)

    if not collaborative_scores.empty:
        collaborative_norm = (collaborative_scores.clip(1, 5) - 1) / 4
    else:
        collaborative_norm = pd.Series(dtype=float)

    candidates = content_norm.index.union(collaborative_norm.index)
    combined = pd.DataFrame(index=candidates)
    combined["content_score"] = content_norm.reindex(candidates)
    combined["collaborative_score"] = collaborative_norm.reindex(candidates)
    combined["hybrid_score"] = combined[["content_score", "collaborative_score"]].mean(axis=1, skipna=True)

    rated_ids = interactions.loc[
        interactions["user_id"].astype(str).str.strip() == str(user_id).strip(), "talk_id"
    ].astype(int).tolist()
    combined = combined.drop(index=rated_ids, errors="ignore")
    return combined["hybrid_score"].dropna().sort_values(ascending=False)


# ---------------------------------------------------------
# Dashboard Header
# ---------------------------------------------------------

header_left, header_right = st.columns([4, 1])

with header_left:
    st.html("""
    <div class="brand-kicker">PERSONALIZED DISCOVERY PLATFORM</div>
    <div class="hero-title">Ideas worth discovering.</div>
    <div class="hero-subtitle">
        Explore inspiring TED Talks, understand your interests,
        and discover what to watch next.
    </div>
    """)

with header_right:
    st.html("""
    <div style="text-align:right;padding-top:8px;">
        <div style="font-size:27px;">🎤</div>
        <div style="font-size:10px;font-weight:800;letter-spacing:1.5px;color:#7457c8;">
            TED TALKS
        </div>
    </div>
    """)

st.html("<div style='height:10px'></div>")


# ---------------------------------------------------------
# Dashboard Summary Cards
# ---------------------------------------------------------

total_talks = len(df)
total_users = user_interactions["user_id"].nunique()
total_ratings = len(user_interactions)
average_rating = user_interactions["rating"].mean()

metric_columns = st.columns(4)

metrics = [
    ("TALKS IN LIBRARY", f"{total_talks:,}", "Explore the TED collection"),
    ("USER PROFILES", f"{total_users}", "Available sample profiles"),
    ("USER RATINGS", f"{total_ratings}", "Recorded project interactions"),
    ("AVERAGE RATING", f"{average_rating:.2f}/5", "Across recorded ratings"),
]

for column, (label, value, foot) in zip(metric_columns, metrics):
    with column:
        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-foot">{foot}</div>
        </div>
        """)


# ---------------------------------------------------------
# Dashboard Analytics: Three Equal-Height Panels
# ---------------------------------------------------------

st.html("<div style='height:3px'></div>")

chart_col, distribution_col, interaction_col = st.columns([1.05, 1.05, 1])

with chart_col:
    counts = user_interactions.groupby("user_id").size()
    max_count = max(int(counts.max()), 1)

    bars_html = ""
    for user_id, count in counts.items():
        bar_height = max(8, int((count / max_count) * 72))
        bars_html += f"""
        <div class="bar-item">
            <div style="font-size:9px;color:#6d7886;">{int(count)}</div>
            <div class="bar" style="height:{bar_height}px;"></div>
            <div class="bar-label">{html.escape(str(user_id))}</div>
        </div>
        """

    st.html(f"""
    <div class="chart-card">
        <div class="panel-title">Ratings by user</div>
        <div class="panel-subtitle">Number of ratings in the interaction dataset</div>
        <div class="bar-wrap">{bars_html}</div>
    </div>
    """)


with distribution_col:
    rating_counts = (
        user_interactions["rating"].value_counts().sort_index()
    )

    palette = {
        1: "#9B8CE8",
        2: "#E58BB5",
        3: "#75C9C2",
        4: "#7195F5",
        5: "#5269C9"
    }

    total = max(int(rating_counts.sum()), 1)
    start = 0
    gradient_parts = []
    legend_html = ""

    for rating_value in range(1, 6):
        count = int(rating_counts.get(rating_value, 0))
        percentage = (count / total) * 100
        end = start + percentage

        if count > 0:
            gradient_parts.append(
                f"{palette[rating_value]} {start:.2f}% {end:.2f}%"
            )

        legend_html += f"""
        <div class="legend-row">
            <span class="legend-dot" style="background:{palette[rating_value]}"></span>
            <span>{rating_value} stars</span>
            <strong style="color:#394656;margin-left:auto;">{count}</strong>
        </div>
        """
        start = end

    gradient = ", ".join(gradient_parts) if gradient_parts else "#e5e7eb 0% 100%"

    st.html(f"""
    <div class="chart-card">
        <div class="panel-title">Rating distribution</div>
        <div class="panel-subtitle">Breakdown of recorded user ratings</div>
        <div class="donut-layout">
            <div class="donut" style="background:conic-gradient({gradient});"></div>
            <div class="legend">{legend_html}</div>
        </div>
    </div>
    """)


with interaction_col:
    display_rows = user_interactions.tail(3).iloc[::-1]
    interaction_html = ""

    for _, item in display_rows.iterrows():
        matching_talk = df[df["talk_id"] == item["talk_id"]]
        title = (
            str(matching_talk.iloc[0]["title"])
            if not matching_talk.empty else f"Talk ID {item['talk_id']}"
        )

        interaction_html += f"""
        <div class="interaction-row">
            <div class="interaction-title">
                <strong>{html.escape(title)}</strong><br>
                <span style="color:#98a1ab;font-size:9px;">
                    {html.escape(str(item['user_id']))}
                </span>
            </div>
            <div class="interaction-rating">{item['rating']}/5 ★</div>
        </div>
        """

    st.html(f"""
    <div class="chart-card">
        <div class="panel-title">Recorded interactions</div>
        <div class="panel-subtitle">Examples from the project rating data</div>
        <div class="interaction-list">{interaction_html}</div>
    </div>
    """)


def save_rating_to_csv(user_id, talk_id, rating_value):
    """Save a rating only after the user explicitly submits it."""
    interaction_path = "data/interaction/user_interactions.csv"
    saved_data = pd.read_csv(interaction_path)
    saved_data["user_id"] = saved_data["user_id"].astype(str).str.strip()
    saved_data["talk_id"] = pd.to_numeric(saved_data["talk_id"], errors="coerce")
    saved_data["rating"] = pd.to_numeric(saved_data["rating"], errors="coerce")
    saved_data = saved_data.dropna(subset=["user_id", "talk_id", "rating"]).copy()
    saved_data["talk_id"] = saved_data["talk_id"].astype(int)

    user_id = str(user_id).strip()
    talk_id = int(talk_id)
    rating_value = int(rating_value)

    matching = (saved_data["user_id"] == user_id) & (saved_data["talk_id"] == talk_id)
    if matching.any():
        saved_data.loc[matching, "rating"] = rating_value
    else:
        saved_data = pd.concat(
            [saved_data, pd.DataFrame([{"user_id": user_id, "talk_id": talk_id, "rating": rating_value}])],
            ignore_index=True
        )

    saved_data.to_csv(interaction_path, index=False)


# ---------------------------------------------------------
# Recommendation Controls
# ---------------------------------------------------------

st.html("""
<div style="margin-top:3px;margin-bottom:2px;">
    <div class="brand-kicker">YOUR NEXT DISCOVERY</div>
    <div class="panel-title" style="font-size:16px;">Find your next TED Talk</div>
</div>
""")

talk_col, user_col, method_col = st.columns([1.25, 1, 1])

with talk_col:
    with st.container(border=True):
        st.html('<div class="control-heading">🎯 Choose a TED Talk</div>')
        st.markdown('<div class="control-note">Choose a starting talk for Content-Based recommendations.</div>', unsafe_allow_html=True)

        talk_titles = df["title"].dropna().astype(str).tolist()
        selected_talk = st.selectbox(
            "TED Talk", talk_titles, index=None,
            placeholder="Search or select a talk", label_visibility="collapsed"
        )

with user_col:
    with st.container(border=True):
        st.html('<div class="control-heading">👤 Your profile</div>')
        st.markdown('<div class="control-note">Enter your name to load your saved preferences or start a new profile.</div>', unsafe_allow_html=True)

        entered_user_name = st.text_input(
            "Your name", placeholder="Enter your name", label_visibility="collapsed",
            key="entered_user_name"
        ).strip()

        # Match names without case sensitivity, while retaining the original CSV user ID.
        existing_user_ids = user_interactions["user_id"].dropna().astype(str).str.strip().unique().tolist()
        existing_user_lookup = {name.casefold(): name for name in existing_user_ids}
        matched_existing_user = existing_user_lookup.get(entered_user_name.casefold()) if entered_user_name else None

        if matched_existing_user:
            selected_user = matched_existing_user
            is_new_user = False
            user_rating_count = int(
                (user_interactions["user_id"].astype(str).str.strip() == selected_user).sum()
            )
            profile_message = f"Welcome back! {user_rating_count} saved rating(s) found. Your previous preferences will be used."
        elif entered_user_name:
            selected_user = entered_user_name
            is_new_user = True
            user_rating_count = 0
            profile_message = "New profile. Rate two different TED Talks to build your preferences."
        else:
            selected_user = ""
            is_new_user = True
            user_rating_count = 0
            profile_message = "Enter your name to continue."

        with st.expander("Profile details", expanded=False):
            if selected_user and not is_new_user:
                st.success(profile_message)
            elif selected_user:
                st.info(profile_message)
            else:
                st.caption(profile_message)

with method_col:
    with st.container(border=True):
        st.html('<div class="control-heading">✨ Recommendation mode</div>')
        st.markdown('<div class="control-note">Choose how talks are recommended.</div>', unsafe_allow_html=True)

        recommendation_type = st.radio(
            "Recommendation method", ["Hybrid", "Content-Based", "User Preferences"],
            index=0, label_visibility="collapsed"
        )
        generate = st.button("Discover recommendations", use_container_width=True)

# Rating is an explicit action. Opening/reloading the browser never changes saved ratings.
with st.expander("⭐ Rate or update a TED Talk preference", expanded=bool(selected_user and is_new_user)):
    if 'selected_user' not in locals() or not selected_user:
        st.info("Enter your name in the profile section first.")
    else:
        st.caption("Your rating is saved only when you press the button below. Existing ratings are not changed automatically.")
        rating_value = st.slider("Your rating", min_value=1, max_value=5, value=5, key="explicit_rating")
        save_rating = st.button("Save this rating", key="save_user_rating")
        if save_rating:
            if selected_talk is None:
                st.warning("Please select the TED Talk you want to rate.")
            elif not selected_user.strip():
                st.warning("Please enter your name to create or open your profile.")
            else:
                selected_talk_row = df[df["title"].astype(str) == selected_talk].iloc[0]
                save_rating_to_csv(selected_user, int(selected_talk_row["talk_id"]), rating_value)
                load_datasets.clear()
                st.session_state.pop("explicit_rating", None)
                st.success("Your rating has been saved.")
                st.rerun()


# ---------------------------------------------------------
# Activity 7: Generate and Display Recommendations
# ---------------------------------------------------------

if generate:
    if not selected_user:
        st.warning("Please enter your name in the profile section.")
    else:
        # Reload the CSV so recommendations always use the latest persistent ratings.
        load_datasets.clear()
        df, user_interactions = load_datasets()
        user_rows = user_interactions[
            user_interactions["user_id"].astype(str).str.strip() == str(selected_user).strip()
        ]

        if recommendation_type == "Content-Based":
            if selected_talk is None:
                st.warning("Please select a TED Talk for Content-Based recommendations.")
                st.stop()
            selected_row = df[df["title"].astype(str) == selected_talk]
            if selected_row.empty:
                st.warning("The selected TED Talk could not be found.")
                st.stop()
            selected_talk_id = int(selected_row.iloc[0]["talk_id"])
            final_scores = content_recommendations(selected_talk_id).head(5)

        else:
            if user_rows["talk_id"].nunique() < 2:
                st.info("Please rate at least two different TED Talks to build your preferences before using Hybrid or User Preferences.")
                st.stop()

            if recommendation_type == "User Preferences":
                final_scores = collaborative_recommendations(selected_user, user_interactions).head(5)
            else:
                final_scores = hybrid_recommendations(selected_user, user_interactions).head(5)

        st.markdown("---")
        st.markdown("### Recommended for you")

        if final_scores.empty:
            st.info(
                "No unseen recommendations could be generated from the ratings currently saved for this profile. "
                "Please rate two different TED Talks, then try again."
            )
        else:
            for recommended_id, score in final_scores.items():
                result = df[df["talk_id"] == int(recommended_id)]
                if result.empty:
                    continue

                talk = result.iloc[0]
                description = str(talk.get("description_clean", ""))
                topics = str(talk.get("topics_clean", ""))
                if len(description) > 230:
                    description = description[:230].rsplit(" ", 1)[0] + "..."

                st.html(f"""
                <div class="recommendation-card">
                    <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
                        <div class="recommendation-title">{html.escape(str(talk['title']))}</div>
                        <div class="score-pill">Score {float(score):.3f}</div>
                    </div>
                    <div class="recommendation-meta">{html.escape(topics[:180])}</div>
                    <div style="font-size:11px;color:#657181;line-height:1.5;margin-top:8px;">
                        {html.escape(description)}
                    </div>
                </div>
                """)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.markdown("""
<div style="text-align:center;color:#a0a8b1;font-size:9px;padding:10px 0 0;">
    TED TALKS RECOMMENDATION SYSTEM · CONTENT-BASED + COLLABORATIVE FILTERING
</div>
""", unsafe_allow_html=True)
