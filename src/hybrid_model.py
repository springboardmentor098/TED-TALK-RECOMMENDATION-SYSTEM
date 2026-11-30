
# ==========================================
# TED TALKS RECOMMENDATION SYSTEM
# Task 5 + Task 8 + Task 9 Model Integration
# ==========================================

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. LOAD DATASETS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TALKS_PATH = BASE_DIR / "data" / "processed" / "ted_talks_cleaned.csv"

INTERACTIONS_PATH = (
    BASE_DIR / "data" / "interaction" / "user_interactions.csv"
)

df = pd.read_csv(TALKS_PATH)
interactions = pd.read_csv(INTERACTIONS_PATH)

# Find TED Talk ID column
if "talk_id" in df.columns:
    ID_COLUMN = "talk_id"
elif "id" in df.columns:
    ID_COLUMN = "id"
else:
    raise ValueError("TED Talk ID column not found.")

if "title" not in df.columns:
    raise ValueError("TED Talk title column not found.")

# Standardize TED Talk IDs
df = df.copy()
df["talk_id"] = df[ID_COLUMN].astype(str)

interactions["talk_id"] = interactions["talk_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)

if "rating" not in interactions.columns:
    raise ValueError("Rating column not found in interactions.")

# Remove invalid interaction records
interactions["rating"] = pd.to_numeric(
    interactions["rating"], errors="coerce"
)
interactions = interactions.dropna(
    subset=["user_id", "talk_id", "rating"]
)

# Dataset used by the recommendation models
talks = df.drop_duplicates(
    subset=["talk_id"]
).reset_index(drop=True)


# ==========================================
# 2. TASK 5 - CONTENT-BASED MODEL
# ==========================================

# Reuse combined_text if already available.
# Otherwise, construct it from existing text columns.

if "combined_text" not in df.columns:

    text_columns = [
        col for col in [
            "title",
            "description",
            "transcript",
            "topics",
            "tags",
            "title_clean",
            "description_clean",
            "transcript_clean",
            "topics_clean",
            "cleaned_transcript"
        ]
        if col in df.columns
    ]

    df["combined_text"] = (
        df[text_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )

df["combined_text"] = (
    df["combined_text"].fillna("").astype(str)
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = vectorizer.fit_transform(
    df["combined_text"]
)

cosine_sim = cosine_similarity(tfidf_matrix)


# ==========================================
# 3. TASK 5 - RECOMMENDATION FUNCTION
# ==========================================

def recommend_talks(title, top_n=5):

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    matches = df[
        df["title"].astype(str).str.lower()
        == str(title).strip().lower()
    ]

    if matches.empty:
        raise ValueError(
            "TED Talk title not found in dataset."
        )

    idx = matches.index[0]

    similarity_scores = list(
        enumerate(cosine_sim[idx])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != idx
    ]

    top_talks = similarity_scores[:top_n]

    recommendations = pd.DataFrame([
        {
            "TED Talk Title": df.iloc[i]["title"],
            "Similarity Score": round(float(score), 4)
        }
        for i, score in top_talks
    ])

    return recommendations


# ==========================================
# 4. TASK 8 - USER-ITEM MATRIX
# ==========================================

user_item_matrix = interactions.pivot_table(
    index="user_id",
    columns="talk_id",
    values="rating",
    aggfunc="mean"
)

user_item_filled = user_item_matrix.fillna(0)

similarity_array = cosine_similarity(
    user_item_filled
)

user_similarity = pd.DataFrame(
    similarity_array,
    index=user_item_filled.index,
    columns=user_item_filled.index
)


# ==========================================
# 5. TASK 9 - CONTENT SCORES
# ==========================================

def content_scores(user_id):

    user_id = str(user_id)

    if user_id not in user_item_matrix.index:
        raise ValueError(
            f"Invalid User ID: {user_id}"
        )

    user_ratings = user_item_matrix.loc[user_id].dropna()

    scores = np.zeros(len(df))

    for talk_id, rating in user_ratings.items():

        matching_rows = df.index[
            df["talk_id"] == str(talk_id)
        ]

        if len(matching_rows) == 0:
            continue

        talk_index = matching_rows[0]

        scores += (
            (float(rating) / 5.0)
            * cosine_sim[talk_index]
        )

    if len(user_ratings) > 0:
        scores = scores / len(user_ratings)

    result = pd.DataFrame({
        "talk_id": df["talk_id"],
        "score": scores
    })

    return result.groupby("talk_id")["score"].max()


# ==========================================
# 6. TASK 8 - COLLABORATIVE SCORES
# ==========================================

def collaborative_scores(user_id):

    user_id = str(user_id)

    if user_id not in user_item_matrix.index:
        raise ValueError(
            f"Invalid User ID: {user_id}"
        )

    similar_users = (
        user_similarity[user_id]
        .drop(user_id)
        .sort_values(ascending=False)
    )

    scores = {}

    for talk_id in talks["talk_id"]:

        if talk_id not in user_item_matrix.columns:
            continue

        ratings = user_item_matrix[talk_id].dropna()

        common_users = [
            user for user in ratings.index
            if user in similar_users.index
            and similar_users[user] > 0
        ]

        if not common_users:
            continue

        similarities = np.array([
            similar_users[user]
            for user in common_users
        ])

        user_ratings = np.array([
            ratings[user]
            for user in common_users
        ])

        predicted_rating = (
            np.dot(similarities, user_ratings)
            / similarities.sum()
        )

        scores[talk_id] = predicted_rating / 5.0

    return pd.Series(scores, dtype=float)


# ==========================================
# 7. TASK 9 - HYBRID RECOMMENDATION MODEL
# ==========================================

def hybrid_recommendations(
    user_id,
    top_n=5,
    content_weight=0.5,
    collaborative_weight=0.5
):

    user_id = str(user_id)

    if not np.isclose(
        content_weight + collaborative_weight, 1.0
    ):
        raise ValueError("Weights must sum to 1.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if user_id not in user_item_matrix.index:
        raise ValueError(f"Invalid User ID: {user_id}")

    content = content_scores(user_id)
    collaborative = collaborative_scores(user_id)

    combined = pd.DataFrame({
        "talk_id": talks["talk_id"]
    })

    combined["Content Score"] = (
        combined["talk_id"]
        .map(content)
        .fillna(0)
    )

    combined["Collaborative Score"] = (
        combined["talk_id"]
        .map(collaborative)
        .fillna(0)
    )

    combined["Hybrid Score"] = (
        content_weight * combined["Content Score"]
        + collaborative_weight
        * combined["Collaborative Score"]
    )

    # Exclude previously interacted talks
    previous_talks = interactions[
        interactions["user_id"] == user_id
    ]["talk_id"].unique()

    combined = combined[
        ~combined["talk_id"].isin(previous_talks)
    ]

    combined = combined.drop_duplicates(
        subset=["talk_id"]
    )

    combined = combined.merge(
        talks[["talk_id", "title"]],
        on="talk_id",
        how="left"
    )

    combined = combined.sort_values(
        by="Hybrid Score",
        ascending=False
    )

    return combined[
        [
            "talk_id",
            "title",
            "Content Score",
            "Collaborative Score",
            "Hybrid Score"
        ]
    ].head(top_n).reset_index(drop=True)


# ==========================================
# 8. AVAILABLE USER INFORMATION
# ==========================================

available_users = sorted(
    user_item_matrix.index.tolist()
)

available_talks = sorted(
    df["title"].dropna().unique().tolist()
)

print("TED Talks Recommendation Models Loaded!")
print("Total TED Talks:", len(df))
print("Total Users:", len(available_users))
print("Content-Based Model: Ready")
print("Collaborative Model: Ready")
print("Hybrid Model: Ready")
