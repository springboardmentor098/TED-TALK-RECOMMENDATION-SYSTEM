
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load datasets
ted_df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "ted_talks_cleaned.csv"
)

interactions_df = pd.read_csv(
    BASE_DIR / "data" / "interaction" / "user_interactions.csv"
)



# Prepare content features
content_df = ted_df[
    [
        "talk_id",
        "title",
        "title_clean",
        "description_clean",
        "topics_clean"
    ]
].copy()

# Handle missing values
content_features = [
    "title_clean",
    "description_clean",
    "topics_clean"
]

content_df[content_features] = (
    content_df[content_features].fillna("")
)

# Remove duplicate talk IDs
content_df = content_df.drop_duplicates(
    subset="talk_id"
).reset_index(drop=True)

# Combine text features
content_df["content_text"] = (
    content_df["title_clean"] + " " +
    content_df["description_clean"] + " " +
    content_df["topics_clean"]
)




# Convert text into TF-IDF vectors
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

content_vectors = tfidf.fit_transform(
    content_df["content_text"]
)

# Calculate cosine similarity
content_similarity = cosine_similarity(
    content_vectors
)

# Create similarity DataFrame
content_similarity_df = pd.DataFrame(
    content_similarity,
    index=content_df["talk_id"],
    columns=content_df["talk_id"]
)




# Create user-item rating matrix
user_item_matrix = interactions_df.pivot_table(
    index="user_id",
    columns="talk_id",
    values="rating"
)


display_matrix = user_item_matrix.fillna("-")



# Fill missing values with zero for similarity calculation
user_item_filled = user_item_matrix.fillna(0)

# Calculate cosine similarity between users
user_similarity = cosine_similarity(user_item_filled)

# Create similarity DataFrame
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)



# Content-Based Recommendation Function

def get_content_recommendations(user_id, top_n=5):

    # Check whether the user exists
    if user_id not in interactions_df["user_id"].unique():
        return pd.DataFrame()

    # Get talks liked by the user
    liked_talks = interactions_df[
        (interactions_df["user_id"] == user_id) &
        (interactions_df["rating"] >= 4)
    ]["talk_id"].tolist()

    # Check whether the user has liked any talks
    if not liked_talks:
        return pd.DataFrame()

    # Calculate average similarity with liked talks
    scores = content_similarity_df[liked_talks].mean(axis=1)

    # Exclude talks already rated by the user
    rated_talks = interactions_df[
        interactions_df["user_id"] == user_id
    ]["talk_id"].tolist()

    scores = scores.drop(index=rated_talks, errors="ignore")

    # Select top recommendations
    recommended_ids = scores.sort_values(
        ascending=False
    ).head(top_n).index

    # Get recommendation details
    recommendations = content_df[
        content_df["talk_id"].isin(recommended_ids)
    ][["talk_id", "title"]].copy()

    recommendations["similarity_score"] = recommendations[
        "talk_id"
    ].map(scores)

    recommendations = recommendations.sort_values(
        by="similarity_score",
        ascending=False
    ).reset_index(drop=True)

    return recommendations






# Collaborative Filtering Recommendation Function

def get_collaborative_recommendations(user_id, top_n=5):

    # Check whether the user exists
    if user_id not in user_item_matrix.index:
        return pd.DataFrame()

    # Get ratings of the selected user
    user_ratings = user_item_matrix.loc[user_id]

    # Find unrated talks
    unrated_talks = user_ratings[
        user_ratings.isna()
    ].index

    if len(unrated_talks) == 0:
        return pd.DataFrame()

    # Get similarities with other users
    similarities = user_similarity_df[user_id].drop(
        index=user_id
    )

    recommendations = []

    # Predict ratings for unrated talks
    for talk_id in unrated_talks:

        # Get ratings given by other users
        talk_ratings = user_item_matrix[talk_id].dropna()

        # Keep only users who rated this talk
        common_users = similarities.index.intersection(
            talk_ratings.index
        )

        if len(common_users) == 0:
            continue

        # Calculate weighted average rating
        weights = similarities[common_users]
        ratings = talk_ratings[common_users]

        if weights.sum() == 0:
            continue

        predicted_rating = np.dot(
            weights, ratings
        ) / weights.sum()

        recommendations.append({
            "talk_id": talk_id,
            "predicted_rating": predicted_rating
        })

    # Convert results into a DataFrame
    recommendations_df = pd.DataFrame(recommendations)

    if recommendations_df.empty:
        return recommendations_df

    # Sort by predicted rating
    recommendations_df = recommendations_df.sort_values(
        by="predicted_rating",
        ascending=False
    ).head(top_n)

    # Add talk titles
    recommendations_df = recommendations_df.merge(
        content_df[["talk_id", "title"]],
        on="talk_id",
        how="left"
    )

    return recommendations_df[
        ["talk_id", "title", "predicted_rating"]
    ].reset_index(drop=True)





# Hybrid Recommendation Function

def hybrid_recommend(user_id, top_n=5,
                     content_weight=0.5,
                     collaborative_weight=0.5):

    # Validate user
    if user_id not in interactions_df["user_id"].unique():
        return pd.DataFrame()

    # Validate weights
    if content_weight < 0 or collaborative_weight < 0:
        raise ValueError("Weights cannot be negative.")

    if content_weight + collaborative_weight == 0:
        raise ValueError("At least one weight must be positive.")

    # Get recommendations from both models
    content_recs = get_content_recommendations(
        user_id, top_n=len(content_df)
    )

    collaborative_recs = get_collaborative_recommendations(
        user_id, top_n=len(user_item_matrix.columns)
    )

    # Prepare content scores
    if not content_recs.empty:
        content_scores = content_recs[
            ["talk_id", "similarity_score"]
        ].copy()
    else:
        content_scores = pd.DataFrame(
            columns=["talk_id", "similarity_score"]
        )

    # Prepare collaborative scores
    if not collaborative_recs.empty:
        collaborative_scores = collaborative_recs[
            ["talk_id", "predicted_rating"]
        ].copy()

        # Normalize predicted ratings to 0-1
        collaborative_scores["collaborative_score"] = (
            collaborative_scores["predicted_rating"] - 1
        ) / 4

        collaborative_scores = collaborative_scores[
            ["talk_id", "collaborative_score"]
        ]
    else:
        collaborative_scores = pd.DataFrame(
            columns=["talk_id", "collaborative_score"]
        )

    # Combine both recommendation scores
    hybrid_scores = pd.merge(
        content_scores,
        collaborative_scores,
        on="talk_id",
        how="outer"
    )

    if hybrid_scores.empty:
        return pd.DataFrame()

    hybrid_scores = hybrid_scores.fillna(0)

    # Calculate weighted hybrid score
    total_weight = content_weight + collaborative_weight

    hybrid_scores["hybrid_score"] = (
        content_weight * hybrid_scores["similarity_score"] +
        collaborative_weight * hybrid_scores["collaborative_score"]
    ) / total_weight

    # Sort and select top recommendations
    hybrid_scores = hybrid_scores.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(top_n)

    # Add TED Talk titles
    hybrid_scores = hybrid_scores.merge(
        content_df[["talk_id", "title"]],
        on="talk_id",
        how="left"
    )

    return hybrid_scores[
        ["talk_id", "title", "hybrid_score"]
    ].reset_index(drop=True)



# Recommend Similar TED Talks

def recommend_similar_talks(talk_title, top_n=5):

    # Find the selected talk
    matching_talks = content_df[
        content_df["title"] == talk_title
    ]

    if matching_talks.empty:
        return pd.DataFrame()

    talk_id = matching_talks.iloc[0]["talk_id"]

    # Get similarity scores
    scores = content_similarity_df[talk_id].copy()

    # Exclude the selected talk
    scores = scores.drop(index=talk_id)

    # Select the most similar talks
    recommended_ids = scores.sort_values(
        ascending=False
    ).head(top_n).index

    # Get talk details
    recommendations = content_df[
        content_df["talk_id"].isin(recommended_ids)
    ][["talk_id", "title"]].copy()

    recommendations["similarity_score"] = (
        recommendations["talk_id"].map(scores)
    )

    return recommendations.sort_values(
        by="similarity_score",
        ascending=False
    ).reset_index(drop=True)



def refresh_interaction_data():
    global interactions_df
    global user_item_matrix, display_matrix
    global user_item_filled, user_similarity, user_similarity_df

    # Load the original interaction data
    original_data = pd.read_csv(
        BASE_DIR / "data" / "interaction" / "user_interactions.csv"
    )

    combined_data = original_data.copy()

    # Load ratings submitted through the Streamlit app
    ratings_file = BASE_DIR / "data" / "interaction" / "user_ratings.csv"

    if ratings_file.exists():
        submitted_ratings = pd.read_csv(ratings_file)

        # Match talk titles with their corresponding talk IDs
        title_mapping = ted_df[["talk_id", "title"]].drop_duplicates(
            subset=["title"]
        )

        submitted_ratings = submitted_ratings.merge(
            title_mapping,
            left_on="talk_title",
            right_on="title",
            how="left"
        )

        submitted_ratings = submitted_ratings.dropna(subset=["talk_id"])

        submitted_ratings["rating"] = pd.to_numeric(
            submitted_ratings["rating"], errors="coerce"
        )

        submitted_ratings = submitted_ratings.dropna(subset=["rating"])

        # Keep only the columns needed by the recommendation model
        submitted_ratings = submitted_ratings[
            ["user_id", "talk_id", "title", "rating"]
        ]

        # Original interactions first, submitted ratings afterwards
        combined_data = pd.concat(
            [combined_data, submitted_ratings],
            ignore_index=True
        )

    # Keep the latest rating for each user-talk combination
    combined_data = combined_data.drop_duplicates(
        subset=["user_id", "talk_id"],
        keep="last"
    )

    interactions_df = combined_data

    # Rebuild the user-item matrix
    user_item_matrix = interactions_df.pivot_table(
        index="user_id",
        columns="talk_id",
        values="rating"
    )

    display_matrix = user_item_matrix.fillna("-")
    user_item_filled = user_item_matrix.fillna(0)

    # Recalculate user similarity
    user_similarity = cosine_similarity(user_item_filled)

    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )
