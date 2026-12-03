
import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------
# 1. PAGE SETTINGS
# ------------------------------------------------

st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)


# ------------------------------------------------
# MODERN UI DESIGN - CUSTOM CSS
# ------------------------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #f5f7ff, #eef2ff);
    color: #172554;
}

/* Main content width and spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Main title */
h1 {
    color: #172554 !important;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
}

/* Section headings */
h2, h3 {
    color: #1e3a8a !important;
    font-weight: 700 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172554, #1e40af);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Input fields */
.stTextInput input,
.stSelectbox,
.stMultiSelect,
.stNumberInput input {
    border-radius: 10px !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 700;
    transition: 0.3s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(37, 99, 235, 0.25);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dbeafe;
    box-shadow: 0 4px 15px rgba(0,0,0,0.05);
}

/* Expandable recommendation cards */
div[data-testid="stExpander"] {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 12px;
    margin-bottom: 12px;
}

/* Forms */
div[data-testid="stForm"] {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #dbeafe;
}

/* Slider */
.stSlider {
    padding-top: 10px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* Success and warning messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


st.title("🎤 TED Talks Recommendation System")

st.write(
    "Discover TED Talks based on your interests, "
    "ratings and preferences."
)


# ------------------------------------------------
# 2. DATASET FILENAMES
# ------------------------------------------------

TALKS_FILE = "/content/cleaned_ted_talks.csv"
INTERACTIONS_FILE = "/content/07_user_interaction_data.csv"


# ------------------------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------------------------

def clean_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip().strip('"').strip("'")


def normalize_title(value):

    value = clean_text(value).lower()

    value = re.sub(r"[^a-z0-9]+", " ", value)

    return " ".join(value.split())


def normalize_id(value):

    value = clean_text(value)

    if value.endswith(".0"):
        value = value[:-2]

    return value


# ------------------------------------------------
# 4. LOAD DATASETS AND BUILD MODELS
# ------------------------------------------------

@st.cache_data
def load_data():

    # Load CSV files
    talks = pd.read_csv(TALKS_FILE, encoding="utf-8-sig")

    interactions = pd.read_csv(
        INTERACTIONS_FILE,
        encoding="utf-8-sig"
    )

    # Clean column names
    talks.columns = (
        talks.columns.str.strip().str.lower()
        .str.replace('"', '', regex=False)
    )

    interactions.columns = (
        interactions.columns.str.strip().str.lower()
        .str.replace('"', '', regex=False)
    )

    # Find title column
    title_col = None

    for col in ["title", "talk_title"]:

        if col in talks.columns:
            title_col = col
            break

    if title_col is None:
        raise ValueError("TED Talk title column is missing.")

    if "user_id" not in interactions.columns:
        raise ValueError("user_id column is missing.")

    if "rating" not in interactions.columns:
        raise ValueError("rating column is missing.")

    # Find ID columns
    id_col = None

    for col in ["ted_talk_id", "talk_id", "id"]:

        if col in talks.columns:
            id_col = col
            break

    interaction_id_col = None

    for col in ["ted_talk_id", "talk_id", "id"]:

        if col in interactions.columns:
            interaction_id_col = col
            break

    # Clean text values
    for col in talks.select_dtypes(include="object").columns:
        talks[col] = talks[col].apply(clean_text)

    for col in interactions.select_dtypes(include="object").columns:
        interactions[col] = interactions[col].apply(clean_text)

    # Prepare talk titles
    talks["title_clean"] = talks[title_col].apply(normalize_title)

    talks = talks[talks["title_clean"] != ""].copy()

    if talks.empty:
        raise ValueError("No valid TED Talks found.")

    # Create unique talk keys
    if id_col:

        talks["talk_key"] = talks[id_col].apply(normalize_id)

        missing_id = talks["talk_key"] == ""

        talks.loc[missing_id, "talk_key"] = (
            "TITLE_" + talks.loc[missing_id, "title_clean"]
        )

    else:

        talks["talk_key"] = "TITLE_" + talks["title_clean"]

    talks = talks.drop_duplicates(
        subset=["talk_key"],
        keep="first"
    ).copy()

    # Prepare matching dictionaries
    valid_ids = set(talks["talk_key"])

    title_map = {}

    for _, row in talks.iterrows():

        title = row["title_clean"]

        if title not in title_map:
            title_map[title] = row["talk_key"]

        else:
            title_map[title] = None

    # Match interactions
    def match_talk(row):

        if interaction_id_col:

            talk_id = normalize_id(row[interaction_id_col])

            if talk_id in valid_ids:
                return talk_id

        if "talk_title" in interactions.columns:

            title = normalize_title(row["talk_title"])

            if title in title_map:
                return title_map[title]

        return None

    interactions["talk_key"] = interactions.apply(
        match_talk,
        axis=1
    )

    interactions = interactions[
        interactions["talk_key"].notna()
    ].copy()

    interactions["user_id"] = (
        interactions["user_id"].apply(clean_text)
    )

    interactions = interactions[
        interactions["user_id"] != ""
    ].copy()

    # Clean ratings
    interactions["rating"] = pd.to_numeric(
        interactions["rating"],
        errors="coerce"
    )

    interactions.loc[
        ~interactions["rating"].between(1, 5),
        "rating"
    ] = np.nan

    interactions = interactions.drop_duplicates(
        subset=["user_id", "talk_key"],
        keep="last"
    )

    # Prepare text for content-based model
    text_columns = []

    for col in [title_col, "tags", "description", "transcript"]:

        if col in talks.columns and col not in text_columns:
            text_columns.append(col)

    talks["content"] = (
        talks[text_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

    if talks["content"].str.strip().eq("").all():
        raise ValueError("No text available for recommendations.")

    # Create TF-IDF model
    try:

        tfidf = TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )

        content_matrix = tfidf.fit_transform(talks["content"])

    except ValueError:

        tfidf = TfidfVectorizer(max_features=5000)

        content_matrix = tfidf.fit_transform(talks["content"])

    # Create user-rating matrix
    rating_matrix = interactions.pivot_table(
        index="user_id",
        columns="talk_key",
        values="rating",
        aggfunc="mean"
    )

    rating_matrix_filled = rating_matrix.fillna(0)

    # Calculate user similarity
    if (
        rating_matrix_filled.shape[0] > 0
        and rating_matrix_filled.shape[1] > 0
    ):

        user_similarity = pd.DataFrame(
            cosine_similarity(rating_matrix_filled),
            index=rating_matrix.index,
            columns=rating_matrix.index
        )

    else:

        user_similarity = pd.DataFrame()

    # Store talk positions
    talk_positions = {
        key: position
        for position, key in enumerate(talks["talk_key"])
    }

    return (
        talks,
        interactions,
        content_matrix,
        rating_matrix,
        rating_matrix_filled,
        user_similarity,
        talk_positions,
        title_col
    )


# ------------------------------------------------
# 5. LOAD MODELS
# ------------------------------------------------

try:

    (
        talks,
        interactions,
        content_matrix,
        rating_matrix,
        rating_matrix_filled,
        user_similarity,
        talk_positions,
        title_col
    ) = load_data()

except Exception as error:

    st.error("Application loading error: " + str(error))
    st.stop()


# ------------------------------------------------
# 6. CONTENT-BASED RECOMMENDATION
# ------------------------------------------------

def content_recommend(seed_keys, excluded_keys):

    valid_seeds = [
        key for key in seed_keys
        if key in talk_positions
    ]

    if not valid_seeds:
        return {}

    positions = [
        talk_positions[key]
        for key in valid_seeds
    ]

    similarities = cosine_similarity(
        content_matrix[positions],
        content_matrix
    )

    scores = similarities.mean(axis=0).ravel()

    results = {}

    for position, score in enumerate(scores):

        key = talks.iloc[position]["talk_key"]

        if key not in excluded_keys:
            results[key] = float(score)

    return results


# ------------------------------------------------
# 7. COLLABORATIVE RECOMMENDATION
# ------------------------------------------------

def collaborative_recommend(user_id, user_ratings, excluded_keys):

    if rating_matrix_filled.empty:
        return {}

    if user_id != "Guest" and user_id in rating_matrix.index:

        target_ratings = (
            rating_matrix.loc[user_id]
            .reindex(rating_matrix.columns)
            .fillna(0)
            .copy()
        )

    else:

        target_ratings = pd.Series(
            0.0,
            index=rating_matrix.columns
        )

    # Add ratings given by the current user
    for key, rating in user_ratings.items():

        if key in target_ratings.index:
            target_ratings[key] = rating

    # Calculate similarity with other users
    similarities = cosine_similarity(
        target_ratings.to_numpy().reshape(1, -1),
        rating_matrix_filled.to_numpy()
    )[0]

    # Do not recommend using the same user's similarity
    if user_id in rating_matrix.index:

        position = rating_matrix.index.get_loc(user_id)

        similarities[position] = 0

    results = {}

    for key in talks["talk_key"]:

        if key in excluded_keys:
            continue

        if key not in rating_matrix_filled.columns:
            continue

        item_ratings = rating_matrix_filled[key].to_numpy()

        rated_mask = item_ratings > 0

        valid_mask = (similarities > 0) & rated_mask

        if not np.any(valid_mask):
            continue

        weighted_sum = np.sum(
            similarities[valid_mask] * item_ratings[valid_mask]
        )

        similarity_sum = np.sum(similarities[valid_mask])

        if similarity_sum > 0:

            predicted_rating = weighted_sum / similarity_sum

            results[key] = float(predicted_rating / 5)

    return results


# ------------------------------------------------
# 8. HYBRID RECOMMENDATION
# ------------------------------------------------

def hybrid_recommend(content_scores, collaborative_scores, weight):

    all_keys = set(content_scores) | set(collaborative_scores)

    results = []

    for key in all_keys:

        content_score = content_scores.get(key, 0)

        collaborative_score = collaborative_scores.get(key, 0)

        final_score = (
            weight * content_score
            + (1 - weight) * collaborative_score
        )

        results.append({
            "talk_key": key,
            "score": final_score
        })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df

    return result_df.sort_values(
        "score",
        ascending=False
    )


# ------------------------------------------------
# 9. USER SELECTION
# ------------------------------------------------

st.sidebar.header("User Preferences")

users = sorted(interactions["user_id"].unique().tolist())

selected_user = st.sidebar.selectbox(
    "Select User",
    ["Guest"] + users
)


# ------------------------------------------------
# 10. HOME PAGE
# ------------------------------------------------

st.header("Welcome!")

col1, col2, col3 = st.columns(3)

col1.metric("Total TED Talks", len(talks))
col2.metric("Total Users", len(users))
col3.metric("Total Interactions", len(interactions))


# ------------------------------------------------
# 11. SEARCH AND SELECT TALKS
# ------------------------------------------------

st.header("Search TED Talks")

search_text = st.text_input("Enter TED Talk title")

if search_text:

    filtered_talks = talks[
        talks[title_col].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
    ]

else:

    filtered_talks = talks

selected_interests = []

if filtered_talks.empty:

    st.warning("No TED Talks found.")

else:

    selected_interests = st.multiselect(
        "Select your interests",
        options=filtered_talks["talk_key"].tolist(),
        format_func=lambda key: talks.loc[
            talks["talk_key"] == key, title_col
        ].iloc[0]
    )


# ------------------------------------------------
# 12. RATE TALKS
# ------------------------------------------------

st.header("Rate TED Talks")

with st.form("rating_form"):

    rating_talk = st.selectbox(
        "Select a TED Talk",
        talks["talk_key"].tolist(),
        format_func=lambda key: talks.loc[
            talks["talk_key"] == key, title_col
        ].iloc[0]
    )

    rating_value = st.slider(
        "Your rating",
        1, 5, 4
    )

    submit_rating = st.form_submit_button("Save Rating")

    if submit_rating:

        st.session_state["ratings"] = st.session_state.get(
            "ratings", {}
        )

        st.session_state["ratings"][rating_talk] = rating_value

        st.success("Rating saved successfully!")


# ------------------------------------------------
# 13. DISPLAY RATINGS
# ------------------------------------------------

saved_ratings = st.session_state.get("ratings", {})

if saved_ratings:

    st.subheader("Your Saved Ratings")

    rating_table = pd.DataFrame([
        {
            "TED Talk": talks.loc[
                talks["talk_key"] == key, title_col
            ].iloc[0],
            "Rating": value
        }
        for key, value in saved_ratings.items()
    ])

    st.dataframe(rating_table, use_container_width=True)


# ------------------------------------------------
# 14. RECOMMENDATION SETTINGS
# ------------------------------------------------

st.markdown("---")

st.header("Get Recommendations")

method = st.selectbox(
    "Choose Recommendation Method",
    ["Hybrid", "Content-Based", "Collaborative"]
)

weight = 0.5

if method == "Hybrid":

    weight = st.slider(
        "Content-Based Weight",
        0.0, 1.0, 0.5, 0.1
    )

top_n = st.slider(
    "Number of Recommendations",
    1, 10, 5
)


# ------------------------------------------------
# 15. GENERATE RECOMMENDATIONS
# ------------------------------------------------

if st.button("Generate Recommendations"):

    user_ratings = dict(saved_ratings)

    # Include existing ratings for the selected user
    if selected_user != "Guest":

        previous_ratings = interactions[
            interactions["user_id"] == selected_user
        ]

        for _, row in previous_ratings.iterrows():

            if pd.notna(row["rating"]):
                user_ratings[row["talk_key"]] = row["rating"]

    # Build interest list
    seed_keys = list(selected_interests)

    for key, rating in user_ratings.items():

        if rating >= 4:
            seed_keys.append(key)

    # Exclude previously interacted talks
    excluded_keys = set(user_ratings.keys())

    if selected_user != "Guest":

        previous_talks = interactions[
            interactions["user_id"] == selected_user
        ]["talk_key"].tolist()

        excluded_keys.update(previous_talks)

    # Generate recommendation scores
    content_scores = content_recommend(
        seed_keys,
        excluded_keys
    )

    collaborative_scores = collaborative_recommend(
        selected_user,
        user_ratings,
        excluded_keys
    )

    # Choose recommendation method
    if method == "Content-Based":

        results = pd.DataFrame([
            {"talk_key": key, "score": score}
            for key, score in content_scores.items()
        ])

    elif method == "Collaborative":

        results = pd.DataFrame([
            {"talk_key": key, "score": score}
            for key, score in collaborative_scores.items()
        ])

    else:

        results = hybrid_recommend(
            content_scores,
            collaborative_scores,
            weight
        )

    # Remove previously interacted talks
    if not results.empty:

        results = results[
            ~results["talk_key"].isin(excluded_keys)
        ]

        results = results.sort_values(
            "score",
            ascending=False
        ).head(top_n)

    # Display results
    st.subheader("Recommended TED Talks")

    if results.empty:

        st.warning(
            "No recommendations found. Select interests "
            "or provide ratings. Collaborative filtering "
            "also requires similar users with overlapping ratings."
        )

    else:

        for rank, (_, row) in enumerate(results.iterrows(), 1):

            key = row["talk_key"]

            talk = talks[
                talks["talk_key"] == key
            ].iloc[0]

            with st.expander(
                f"{rank}. {talk[title_col]}"
            ):

                for col in [
                    "speaker",
                    "author",
                    "tags",
                    "description",
                    "duration",
                    "views",
                    "url",
                    "link"
                ]:

                    if col in talks.columns:

                        value = talk[col]

                        if pd.notna(value) and str(value).strip():

                            st.write(
                                f"**{col.title()}:** {value}"
                            )

                st.write(
                    f"**Recommendation Score:** {row['score']:.3f}"
                )

        st.success(
            f"{len(results)} recommendations generated!"
        )


# ------------------------------------------------
# 16. FOOTER
# ------------------------------------------------

st.markdown("---")

st.caption(
    "TED Talks Recommendation System | "
    "Content-Based + Collaborative + Hybrid Filtering"
)
