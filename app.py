
import streamlit as st
import pandas as pd
import joblib
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)

# ==========================================
# SESSION STATE
# ==========================================

if "show_dashboard" not in st.session_state:
    st.session_state.show_dashboard = False

# ==========================================
# TED TALKS WELCOME PAGE
# ==========================================


# ==========================================
# EXACT TED TALKS WELCOME PAGE
# ==========================================

# ==========================================
# CENTERED TED TALKS WELCOME PAGE
# ==========================================

if not st.session_state.show_dashboard:

    st.markdown("""
    <style>
    .stApp {
        background: #080D1A;
    }

    .block-container {
        padding-top: 3rem;
        padding-bottom: 1rem;
    }

    div.stButton {
        display: flex;
        justify-content: center;
        margin-top: -95px;
        margin-bottom: 55px;
        position: relative;
        z-index: 10;
    }

    div.stButton > button {
        width: 200px;
        height: 48px;
        background: #E31828;
        color: white;
        border: 2px solid #FF7777;
        border-radius: 35px;
        font-size: 18px;
        font-weight: bold;
        box-shadow: 0 0 20px #E3182880;
    }

    div.stButton > button:hover {
        background: #B51227;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 3, 1])

    with center:
        st.image("welcome.png", use_container_width=True)

        if st.button("Let's Go →"):
            st.session_state.show_dashboard = True
            st.rerun()

    st.stop()


# ==========================================
# EXISTING DASHBOARD STARTS HERE
# KEEP YOUR ORIGINAL CODE BELOW
# ==========================================

# ==========================================
# YOUR ORIGINAL DASHBOARD BELOW
# KEEP ALL EXISTING CODE
# ==========================================

# ==========================================
# YOUR EXISTING DASHBOARD STARTS BELOW
# ==========================================

# ---------- DASHBOARD DESIGN ----------

st.markdown("""
<style>
.stApp {
    background-color: #080D1A;
    color: white;
}

.block-container {
    padding-top: 2rem;
}

div[data-testid="stMetric"] {
    background: #202D40;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    width: 100%;
    min-height: 65px;
    background: #202D40;
    color: white;
    border: 1px solid #455268;
    border-radius: 12px;
    font-size: 16px;
}

div.stButton > button:hover {
    background: #D91F35;
    color: white;
    border-color: #D91F35;
}
</style>
""", unsafe_allow_html=True)

st.markdown("# 🎤 TED Talks Dashboard")
st.markdown("### Welcome! Discover ideas worth spreading.")
st.write("Explore inspiring talks and discover recommendations powered by Machine Learning.")

st.markdown("---")

st.subheader("Explore Your TED Talks")


# ---------- DASHBOARD BUTTONS ----------

if "dashboard_option" not in st.session_state:
    st.session_state.dashboard_option = ""

col1, col2 = st.columns(2)

with col1:
    if st.button("📚 Explore Talks"):
        st.session_state.dashboard_option = "Explore Talks"

    if st.button("✨ Get Recommendations"):
        st.session_state.dashboard_option = "Get Recommendations"

    if st.button("❤️ My Interests"):
        st.session_state.dashboard_option = "My Interests"

with col2:
    if st.button("🕘 Watch History"):
        st.session_state.dashboard_option = "Watch History"

    if st.button("🔍 Search Talks"):
        st.session_state.dashboard_option = "Search Talks"

    if st.button("ℹ️ About Project"):
        st.session_state.dashboard_option = "About Project"


st.markdown("---")
st.subheader("Recommendation Methods")

m1, m2, m3 = st.columns(3)

with m1:
    st.info("**Content-Based Filtering**")

with m2:
    st.info("**Collaborative Filtering**")

with m3:
    st.info("**Hybrid Recommendations**")

st.markdown("---")
st.caption("Powered by Machine Learning | TED Talks Recommendation System")

# ---------- END DASHBOARD DESIGN ----------

# =====================================================
# 2. HOME PAGE
# =====================================================

st.title("🎤 TED Talks Recommendation System")

st.subheader("Discover Talks That Match Your Interests")

st.write(
    """
    Welcome to the TED Talks Recommendation System!

    This application helps users discover interesting TED Talks
    using Machine Learning and recommendation techniques.

    Explore talks and find recommendations based on content
    and user preferences.
    """
)

st.info("Use the options below to explore TED Talks and recommendations.")

# =====================================================
# 3. LOAD CLEANED TED TALKS DATASET
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/ted_talks_cleaned.csv")

df = load_data()

st.success(f"Successfully loaded {len(df)} TED Talks!")

# =====================================================
# 4. TED TALK SELECTION
# =====================================================

st.header("🔎 Explore TED Talks")

available_titles = df["title"].dropna().unique().tolist()

selected_talk = st.selectbox(
    "Search and select a TED Talk:",
    available_titles
)

st.write("### Selected TED Talk")
st.write(selected_talk)

# =====================================================
# 5. DISPLAY SELECTED TALK DETAILS
# =====================================================

talk_details = df[df["title"] == selected_talk].iloc[0]

st.subheader("📖 About This Talk")
st.write(talk_details["description"])

# =====================================================
# 6. USER INTEREST SELECTION
# =====================================================

st.header("🎯 Select Your Interests")

all_topics = (
    df["topics"]
    .dropna()
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
)

available_interests = sorted(
    [topic for topic in all_topics.unique() if topic]
)

selected_interests = st.multiselect(
    "Choose your preferred topics:",
    available_interests
)

if selected_interests:
    st.write(
        "Your selected interests:",
        ", ".join(selected_interests)
    )

# =====================================================
# 7. RECOMMENDATIONS BASED ON SELECTED INTERESTS
# =====================================================

st.header("🎯 Talks Based on Your Interests")

if selected_interests:

    interest_recommendations = df[
        df["topics"].fillna("").apply(
            lambda topics: any(
                interest.lower() in topics.lower()
                for interest in selected_interests
            )
        )
    ]

    if not interest_recommendations.empty:

        st.write("### Recommended TED Talks")

        for _, talk in interest_recommendations.head(5).iterrows():

            st.subheader(talk["title"])
            st.write(talk["description"])
            st.divider()

    else:
        st.info("No talks found for the selected interests.")

else:
    st.info("Please select your interests to get recommendations.")

# =====================================================
# 8. RECOMMENDATION METHOD SELECTION
# =====================================================

st.header("⚙️ Recommendation Preferences")

recommendation_method = st.radio(
    "Choose your recommendation method:",
    [
        "Content-Based",
        "Collaborative Filtering",
        "Hybrid Recommendation"
    ]
)

st.write("Selected method:", recommendation_method)

# =====================================================
# 9. LOAD RECOMMENDATION MODELS
# =====================================================

@st.cache_resource
def load_models():

    content_similarity = joblib.load(
        "models/content_similarity_matrix.pkl"
    )

    user_item_matrix = joblib.load(
        "models/user_item_matrix.pkl"
    )

    user_similarity_matrix = joblib.load(
        "models/user_similarity_matrix.pkl"
    )

    return (
        content_similarity,
        user_item_matrix,
        user_similarity_matrix
    )


content_similarity, user_item_matrix, user_similarity_matrix = load_models()

st.success("Recommendation models loaded successfully!")

# =====================================================
# 10. CONTENT-BASED RECOMMENDATION FUNCTION
# =====================================================

def recommend_content(selected_title, top_n=5):

    if selected_title not in df["title"].values:
        return pd.DataFrame()

    talk_index = df[df["title"] == selected_title].index[0]

    similarity_scores = list(
        enumerate(content_similarity[talk_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != talk_index
    ]

    top_talks = similarity_scores[:top_n]

    recommendations = df.iloc[
        [item[0] for item in top_talks]
    ][["talk_id", "title", "topics", "description"]].copy()

    recommendations["score"] = [
        item[1] for item in top_talks
    ]

    return recommendations.reset_index(drop=True)

# =====================================================
# 11. CONTENT-BASED RECOMMENDATIONS
# =====================================================

if recommendation_method == "Content-Based":

    if st.button("Get Recommendations", key="content_button"):

        recommendations = recommend_content(selected_talk)

        if not recommendations.empty:

            st.subheader("Recommended TED Talks")

            for _, talk in recommendations.iterrows():

                st.markdown(f"### {talk['title']}")
                st.write(talk["description"])
                st.write(f"Topics: {talk['topics']}")
                st.write(f"Similarity Score: {talk['score']:.4f}")
                st.divider()

        else:
            st.info("No recommendations found.")

# =====================================================
# 12. COLLABORATIVE FILTERING FUNCTION
# =====================================================

def recommend_for_user(user_id, top_n=5):

    if user_id not in user_item_matrix.index:
        return pd.DataFrame()

    similar_users = user_similarity_matrix[user_id].drop(user_id)

    other_users_ratings = user_item_matrix.loc[similar_users.index]

    weighted_scores = other_users_ratings.T.dot(similar_users)

    total_weights = other_users_ratings.T.dot(
        similar_users.abs()
    )

    scores = weighted_scores / total_weights.replace(
        0, float("nan")
    )

    rated_talks = user_item_matrix.loc[user_id]
    rated_talks = rated_talks[rated_talks > 0].index

    scores = scores.drop(
        index=rated_talks,
        errors="ignore"
    )

    recommendations = scores.dropna().sort_values(
        ascending=False
    ).head(top_n)

    result = recommendations.rename("score").reset_index()

    result.columns = ["talk_id", "score"]

    result = result.merge(
        df[
            ["talk_id", "title", "topics", "description"]
        ].drop_duplicates("talk_id"),
        on="talk_id",
        how="left"
    )

    return result[
        ["talk_id", "title", "topics", "description", "score"]
    ]

# =====================================================
# 13. COLLABORATIVE FILTERING RECOMMENDATIONS
# =====================================================

if recommendation_method == "Collaborative Filtering":

    selected_user_id = st.selectbox(
        "Select User ID:",
        ["Select a User"] + user_item_matrix.index.tolist(),
        key="collab_user"
    )

    if selected_user_id == "Select a User":
        st.warning("Please select a valid User ID.")

    if st.button(
        "Get Recommendations",
        key="collab_button"
    ):

        if selected_user_id == "Select a User":

            st.warning("Please select a valid User ID.")

        else:

            recommendations = recommend_for_user(
                selected_user_id
            )

            if not recommendations.empty:

                st.subheader("Recommended TED Talks for You")

                for _, talk in recommendations.iterrows():

                    st.markdown(f"### {talk['title']}")
                    st.write(talk["description"])
                    st.write(f"Topics: {talk['topics']}")
                    st.write(
                        f"Recommendation Score: {talk['score']:.4f}"
                    )
                    st.divider()

            else:
                st.info("No recommendations available for this user.")

# =====================================================
# 14. HYBRID RECOMMENDATION FUNCTION
# =====================================================

def recommend_hybrid(user_id, selected_title, top_n=5):

    if user_id not in user_item_matrix.index:
        return pd.DataFrame()

    content_results = recommend_content(
        selected_title,
        top_n=10
    )

    collab_results = recommend_for_user(
        user_id,
        top_n=10
    )

    if content_results.empty and collab_results.empty:
        return pd.DataFrame()

    content_scores = content_results[
        ["talk_id", "score"]
    ].rename(
        columns={"score": "content_score"}
    )

    collab_scores = collab_results[
        ["talk_id", "score"]
    ].rename(
        columns={"score": "collab_score"}
    )

    hybrid_results = pd.merge(
        content_scores,
        collab_scores,
        on="talk_id",
        how="outer"
    )

    hybrid_results[
        ["content_score", "collab_score"]
    ] = hybrid_results[
        ["content_score", "collab_score"]
    ].fillna(0)

    hybrid_results["hybrid_score"] = (
        0.6 * hybrid_results["content_score"]
        + 0.4 * hybrid_results["collab_score"]
    )

    hybrid_results = hybrid_results.merge(
        df[
            ["talk_id", "title", "topics", "description"]
        ].drop_duplicates("talk_id"),
        on="talk_id",
        how="left"
    )

    return hybrid_results.sort_values(
        "hybrid_score",
        ascending=False
    ).head(top_n).reset_index(drop=True)

# =====================================================
# 15. HYBRID RECOMMENDATIONS
# =====================================================

if recommendation_method == "Hybrid Recommendation":

    selected_user_id = st.selectbox(
        "Select User ID for Hybrid Recommendations:",
        ["Select a User"] + user_item_matrix.index.tolist(),
        key="hybrid_user"
    )

    if selected_user_id == "Select a User":
        st.warning("Please select a valid User ID.")

    if st.button(
        "Get Hybrid Recommendations",
        key="hybrid_button"
    ):

        if selected_user_id == "Select a User":

            st.warning("Please select a valid User ID.")

        else:

            recommendations = recommend_hybrid(
                selected_user_id,
                selected_talk
            )

            if not recommendations.empty:

                st.subheader("Hybrid TED Talk Recommendations")

                for _, talk in recommendations.iterrows():

                    st.markdown(f"### {talk['title']}")
                    st.write(talk["description"])
                    st.write(f"Topics: {talk['topics']}")
                    st.write(
                        f"Hybrid Score: {talk['hybrid_score']:.4f}"
                    )
                    st.divider()

            else:
                st.info("No hybrid recommendations available.")

# =====================================================
# 16. TED TALK STAR RATING
# =====================================================

st.header("⭐ Rate This TED Talk")

rating_user_id = st.selectbox(
    "Select your User ID:",
    [1, 2, 3, 4, 5],
    key="rating_user_id"
)

rating_value = st.feedback(
    "stars",
    key="ted_talk_rating"
)

if rating_value is not None:

    user_rating = rating_value + 1

    st.write(f"Your rating: {user_rating}/5")

    if st.button(
        "Submit Rating",
        key="submit_ted_rating"
    ):

        interaction_file = "data/interaction/user_interactions.csv"

        os.makedirs(
            os.path.dirname(interaction_file),
            exist_ok=True
        )

        new_rating = pd.DataFrame([{
            "user_id": rating_user_id,
            "talk_id": int(
                df.loc[
                    df["title"] == selected_talk,
                    "talk_id"
                ].iloc[0]
            ),
            "rating": user_rating,
            "like_dislike": (
                "like" if user_rating >= 3 else "dislike"
            ),
            "interaction_type": "rating"
        }])

        new_rating.to_csv(
            interaction_file,
            mode="a",
            header=not os.path.exists(interaction_file),
            index=False
        )

        st.success("Your rating has been saved successfully!")
