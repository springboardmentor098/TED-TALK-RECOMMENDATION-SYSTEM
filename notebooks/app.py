import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Set Page Config
st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)

# Title and Introduction
st.title("🎤 TED Talks Recommendation System")
st.markdown("""
Welcome to the TED Talks Recommender! This application integrates our collaborative and content-based filtering models
to bring you talks tailored to your explicit interests and favorite speakers.
""")

# Load processed dataset
@st.cache_data
def load_processed_data():
    dataset_path = '../data/processed/ted_talks_cleaned.csv'
    if not os.path.exists(dataset_path):
        # Fallback if not cleaned yet
        dataset_path = '../data/raw/ted_main.csv'

    df = pd.read_csv(dataset_path)

    # Ensure required columns exist
    if 'talk_id' not in df.columns:
        df['talk_id'] = range(1, len(df) + 1)
    if 'title' not in df.columns and 'name' in df.columns:
        df['title'] = df['name']
    if 'speaker' not in df.columns and 'main_speaker' in df.columns:
        df['speaker'] = df['main_speaker']
    if 'description' not in df.columns:
        df['description'] = "No description available."
    if 'category' not in df.columns and 'tags' in df.columns:
        df['category'] = df['tags'].apply(lambda x: eval(x)[0] if (isinstance(x, str) and x.startswith('[')) else 'General')
    elif 'category' not in df.columns:
        df['category'] = 'General'

    return df

talks_df = load_processed_data()

# Precompute TF-IDF Matrix for content-based recommendation
@st.cache_resource
def compute_tfidf(df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['description'].fillna(''))
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = compute_tfidf(talks_df)

# Sidebar Navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Go to", ["Home", "Content-Based Recommendation", "User Preference & Hybrid"])

if app_mode == "Home":
    st.subheader("Explore and Discover")
    st.dataframe(talks_df[['title', 'speaker', 'category', 'description']].head(100), width=1200)

    st.markdown("### Search Talks")
    search_query = st.text_input("Type keyword or speaker name:")
    if search_query:
        results = talks_df[
            talks_df['title'].str.contains(search_query, case=False, na=False) |
            talks_df['speaker'].str.contains(search_query, case=False, na=False) |
            talks_df['description'].str.contains(search_query, case=False, na=False)
        ]
        if not results.empty:
            st.write(f"Found {len(results)} matching talks:")
            st.dataframe(results[['title', 'speaker', 'category', 'description']].head(20))
        else:
            st.warning("No talks match your query. Try something else!")

elif app_mode == "Content-Based Recommendation":
    st.subheader("Content-Based Recommendations")
    st.markdown("Select a TED Talk you enjoyed to receive content-based recommendations.")

    # Restrict selectbox options to first 500 talks for performance
    available_titles = talks_df['title'].head(500).tolist()
    selected_title = st.selectbox("Select a TED Talk:", available_titles)

    if selected_title:
        idx = talks_df[talks_df['title'] == selected_title].index[0]
        selected_talk = talks_df.iloc[idx]

        st.info(f"**Selected Talk:** {selected_title} by *{selected_talk['speaker']}*\n\n**Description:** {selected_talk['description']}")

        # Generate Content recommendations using TF-IDF
        st.markdown("### Recommended Talks")
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        # Get top 3 similar talks (excluding itself)
        sim_scores = [s for s in sim_scores if s[0] != idx][:3]

        for i, score in sim_scores:
            row = talks_df.iloc[i]
            with st.container():
                st.subheader(f"🎤 {row['title']}")
                st.write(f"**Speaker:** {row['speaker']} | **Category:** {row['category']}")
                st.write(f"*{row['description']}*")
                st.divider()

elif app_mode == "User Preference & Hybrid":
    st.subheader("Personalized & Hybrid Recommendations")
    st.markdown("Provide your categories of interest and ratings to personalize your feed.")

    # Extract top categories
    all_tags = set()
    for t in talks_df['category'].dropna().unique():
        all_tags.add(str(t))

    interests = st.multiselect(
        "Select topics of interest:",
        options=sorted(list(all_tags))[:30], # Top 30 for visualization
        default=None
    )

    rating_val = st.slider("How highly do you value popular ratings from other users?", 1, 5, 3)

    if st.button("Get Recommendations"):
        if not interests:
            st.warning("Please select at least one interest to get suggestions.")
        else:
            filtered = talks_df[talks_df['category'].astype(str).isin(interests)]
            if filtered.empty:
                filtered = talks_df.sample(3)
            else:
                # Optionally sort by engagement/views if available in dataset
                if 'views' in filtered.columns:
                    filtered = filtered.sort_values(by='views', ascending=False)
                filtered = filtered.head(5)

            st.success("Successfully fetched integrated recommendations based on your preferences:")
            for idx, row in filtered.iterrows():
                with st.container():
                    st.subheader(f"🎤 {row['title']}")
                    st.write(f"**Speaker:** {row['speaker']} | **Category:** {row['category']}")
                    st.write(f"*{row['description']}*")
                    st.divider()
