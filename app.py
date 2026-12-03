import textwrap
import ast
import streamlit as st

import pandas as pd
from pathlib import Path
from datetime import datetime

from recommendation import (
    ted_df,
    get_content_recommendations,
    get_collaborative_recommendations,
    hybrid_recommend,
    recommend_similar_talks,
    refresh_interaction_data
)

# Ratings storage
BASE_DIR = Path(__file__).resolve().parent

RATINGS_FILE = (
    BASE_DIR / "data" / "interaction" / "user_ratings.csv"
)


def save_user_rating(user_id, talk_title, rating):

    # Create a new rating record
    new_rating = pd.DataFrame([{
        "user_id": user_id,
        "talk_title": talk_title,
        "rating": rating,
        "timestamp": datetime.now()
    }])

    # Append to existing file or create a new one
    if RATINGS_FILE.exists():

        new_rating.to_csv(
            RATINGS_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        new_rating.to_csv(
            RATINGS_FILE,
            index=False
        )

# Page configuration
st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)


# TED-inspired custom styling
st.markdown(textwrap.dedent("""
<style>

    /* Main application background */
    .stApp {
        background-color: #FFFFFF;
        color: #111111;
    }

    /* Hide default Streamlit header and toolbar */



/* Main content width and spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* TED Red progress bars */
div[data-testid="stProgress"] div[role="progressbar"] > div {
    background-color: #E62B1E !important;
}
    /* Headings */
    h1, h2, h3 {
        color: #111111 !important;
        font-family: Arial, sans-serif;
    }

    /* Primary buttons */
    div.stButton > button[kind="primary"] {
        background-color: #E62B1E;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #C92318;
        color: #FFFFFF;
        border: none;
    }

    /* Input fields */
    div[data-baseweb="input"] {
        border-radius: 8px;
    }

    /* Subtle dividers */
    hr {
        border-color: #E5E7EB;
    }

    /* TED red accent */
    .ted-red {
        color: #E62B1E;
    }

    /* Recommendation cards */
    .recommendation-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 15px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .recommendation-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }

</style>
"""), unsafe_allow_html=True)


# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["Home", "Recommendations"]
)

# Home page

# Home page
if page == "Home":

     # Top navigation bar
    st.html("""
    <div style="
        display:flex;
        justify-content:space-between;
        align-items:center;
        padding:15px 0 22px 0;
        border-bottom:1px solid #E5E7EB;
    ">
        <div style="font-size:28px;font-weight:800;">
            <span style="color:#E62B1E;">TED</span><span style="color:#111111;">Recs</span>
        </div>

        <div style="font-size:14px;">
            <a href="#explore" style="color:#111111;text-decoration:none;margin-right:22px;">Explore</a>
            <a href="#how-it-works" style="color:#111111;text-decoration:none;margin-right:22px;">How It Works</a>
            <a href="https://github.com/springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM"
               target="_blank"
               style="background:#111111;color:white;padding:10px 16px;border-radius:7px;text-decoration:none;">
               GitHub ↗
            </a>
        </div>
    </div>
    """)

    # Hero section
    st.html("""
    <div id="explore" style="padding:65px 0 35px 0;">

        <div style="
            color:#E62B1E;
            font-size:13px;
            font-weight:700;
            letter-spacing:2px;
            margin-bottom:18px;">
            YOUR PERSONAL TED TALK DISCOVERY ENGINE
        </div>

        <h1 style="
            font-size:58px;
            font-weight:800;
            line-height:1.1;
            color:#111111;
            margin:0 0 18px 0;">
            Ideas worth<br>
            <span style="color:#E62B1E;">discovering.</span>
        </h1>

        <p style="
            color:#666666;
            font-size:18px;
            max-width:650px;
            line-height:1.7;">
            Discover your next favorite TED Talk.
            Explore powerful ideas and get personalized
            recommendations powered by Machine Learning.
        </p>

    </div>
    """)

    # Home page TED Talk search
    st.subheader("Find your next big idea")

    talk_titles = sorted(
        ted_df["title"].dropna().unique().tolist()
    )

    selected_home_talk = st.selectbox(
        "Choose a TED Talk to explore",
        talk_titles,
        key="home_talk_search"
    )

    if st.button("Find Similar Talks", type="primary", key="home_find_similar"):

        with st.spinner("Finding talks you may enjoy..."):
            home_similar_results = recommend_similar_talks(
                selected_home_talk,
                top_n=6
            )

        
        st.subheader("Talks You May Also Like")

        if home_similar_results.empty:
            st.info("No similar talks were found. Try another TED Talk.")

        else:
            # Display recommendations in a 3-column card layout
            for start in range(0, len(home_similar_results), 3):

                card_columns = st.columns(3)

                current_talks = home_similar_results.iloc[start:start + 3]

                for column, (_, talk) in zip(card_columns, current_talks.iterrows()):

                    with column:
                        with st.container(border=True):

                            # 16:9 thumbnail placeholder
                            st.html("""
                                <div style="
                                    aspect-ratio:16/9;
                                    background:#F3F4F6;
                                    border-radius:8px;
                                    display:flex;
                                    align-items:center;
                                    justify-content:center;
                                    color:#E62B1E;
                                    font-size:18px;
                                    font-weight:700;">
                                    TED TALK
                                </div>
                            """)

                            st.markdown(f"**{talk['title']}**")

                            
                              # Get actual talk information
                            talk_details = ted_df[
                                ted_df["title"] == talk["title"]
                            ]

                            if not talk_details.empty:
                                details = talk_details.iloc[0]

                                st.caption(
                                    f"Speaker: {details['speaker_1']}"
                                )

                                 # Display clean topic tags
                                raw_topics = details["topics"]

                                if isinstance(raw_topics, str):
                                    try:
                                        parsed_topics = ast.literal_eval(raw_topics)

                                        if isinstance(parsed_topics, list):
                                            clean_topics = parsed_topics
                                        else:
                                            clean_topics = [raw_topics]

                                    except (ValueError, SyntaxError):
                                        clean_topics = [raw_topics]

                                elif isinstance(raw_topics, list):
                                        clean_topics = raw_topics

                                else:
                                        clean_topics = []

                                clean_topics = [
                                    str(topic).strip().capitalize()
                                    for topic in clean_topics
                                    if str(topic).strip()
                                ][:3]

                                if clean_topics:
                                    st.caption(" · ".join(clean_topics))
                                else:
                                    st.caption("Topics not available")

                                 # Read Summary option
                                with st.popover("Read Summary"):
                                    description = details.get("description", "")

                                    if pd.notna(description) and str(description).strip():
                                        st.write(description)
                                    else:
                                        st.info("Description not available.")

                             # Display actual similarity score
                            score = float(talk["similarity_score"])

                            st.write(
                                f"Similarity Score: {score:.4f}"
)

                            st.progress(
                                max(0.0, min(score, 1.0))
                            )


                            


    # Browse TED Talks by topic
    st.divider()
    st.subheader("Explore ideas by topic")
    st.write("Choose an area you're curious about.")

    topics = [
        "Psychology",
        "Technology",
        "Leadership",
        "Creativity",
        "Science"
    ]

    topic_columns = st.columns(5)

    for i, topic in enumerate(topics):
        with topic_columns[i]:
            if st.button(topic, key=f"topic_{topic}"):
                st.session_state["selected_topic"] = topic

    # Display talks matching the selected topic
    if "selected_topic" in st.session_state:
        selected_topic = st.session_state["selected_topic"]

        topic_results = ted_df[
            ted_df["topics_clean"].str.contains(
                selected_topic.lower(),
                case=False,
                na=False,
                regex=False
            )
        ]

        st.subheader(f"TED Talks about {selected_topic}")

        if topic_results.empty:
            st.info("No talks found for this topic.")
        else:
            st.write(f"{len(topic_results)} matching talks found.")

            
               # Display topic results in 3-column cards
            for start in range(0, min(len(topic_results), 6), 3):

                card_columns = st.columns(3)

                current_talks = topic_results.iloc[start:start + 3]

                for column, (_, talk) in zip(
                    card_columns,
                    current_talks.iterrows()
                ):

                    with column:
                        with st.container(border=True):

                            # Editorial TED-style banner
                            st.html("""
                                <div style="
                                    aspect-ratio: 16/9;
                                    background: #141414;
                                    border-radius: 8px;
                                    border-bottom: 4px solid #E62B1E;
                                    display: flex;
                                    flex-direction: column;
                                    align-items: center;
                                    justify-content: center;
                                    color: white;
                                ">
                                    <div style="
                                        font-size: 12px;
                                        letter-spacing: 3px;
                                        color: #E62B1E;
                                        font-weight: 700;
                                        margin-bottom: 10px;
                                    ">
                                        IDEAS WORTH SHARING
                                    </div>
                                    <div style="
                                        font-size: 25px;
                                        font-weight: 800;
                                    ">
                                        TED
                                    </div>
                                    <div style="
                                        margin-top: 12px;
                                        font-size: 11px;
                                        color: #D1D5DB;
                                    ">
                                        ▶ TED Talk
                                    </div>
                                </div>
                            """)

                            st.markdown(f"**{talk['title']}**")

                            st.caption(
                                f"Speaker: {talk['speaker_1']}"
                            )

                            st.caption(
                                f"Category: {selected_topic}"
                            )

     # How It Works section
    st.divider()

    st.subheader("How It Works")
    st.write(
        "Discover ideas you'll love through a simple recommendation process."
    )

    step_columns = st.columns(3)

    steps = [
        (
            "01",
            "Choose a TED Talk",
            "Select a talk that matches your interests or curiosity."
        ),
        (
            "02",
            "Discover Similar Ideas",
            "Our content-based model finds talks with related topics and descriptions."
        ),
        (
            "03",
            "Get Personalized Recommendations",
            "The hybrid model combines content similarity and user interaction patterns."
        )
    ]

    for column, step in zip(step_columns, steps):
        with column:
            with st.container(border=True):
                st.caption(f"STEP {step[0]}")
                st.markdown(f"**{step[1]}**")
                st.write(step[2])

     # Under the Hood section
    st.divider()

    with st.expander("🔍 Under the Hood — How TEDRecs Works"):

        st.markdown("### Powered by Machine Learning")

        st.write(
            "TEDRecs uses a hybrid recommendation approach "
            "to help users discover talks based on content similarity "
            "and user interaction patterns."
        )

        st.markdown("#### Technologies Used")

        tech_columns = st.columns(3)

        with tech_columns[0]:
            st.metric("TED Talks Dataset", "4,005")

        with tech_columns[1]:
            st.metric("Recommendation Model", "Hybrid")

        with tech_columns[2]:
            st.metric("Content Technique", "TF-IDF")

        st.markdown("#### How Recommendations Are Generated")

        st.write(
            "- **Content-Based Filtering:** Uses TF-IDF and cosine similarity "
            "to identify talks with related content."
        )

        st.write(
            "- **Collaborative Filtering:** Uses user interaction patterns "
            "to identify potentially relevant talks."
        )

        st.write(
            "- **Hybrid Recommendation:** Combines both approaches using "
            "a 50:50 weighting."
        )


# Recommendations page
elif page == "Recommendations":

    st.header("Find Your TED Talk Recommendations")

    st.write(
        "Select your user profile and recommendation method."
    )

    # TED Talk Search
    st.subheader("Explore TED Talks")

    search_query = st.text_input(
        "Search for a TED Talk",
        placeholder="Enter a TED Talk title..."
    )

    if search_query:

        search_results = ted_df[
            ted_df["title"].str.contains(
                search_query,
                case=False,
                na=False
            )
        ]

        if not search_results.empty:

            st.write(
                f"{len(search_results)} matching talks found."
            )

            selected_talk = st.selectbox(
                "Select a TED Talk",
                search_results["title"].tolist()
            )

            st.write("Selected Talk:", selected_talk)

            if st.button("Find Similar TED Talks"):

                similar_results = recommend_similar_talks(
                    selected_talk,
                    top_n=5
                )

                st.subheader("TED Talks You May Also Like")

                if similar_results.empty:
                    st.warning("No similar talks found.")

                else:
                    for index, talk in similar_results.iterrows():

                        st.write(
                            f"### {index + 1}. {talk['title']}"
                        )

                        st.write(
                            f"Similarity Score: "
                            f"{talk['similarity_score']:.4f}"
                        )

                        st.divider()
        else:
            st.warning("No matching TED Talks found.")
   
    
    # User selection
    user_id = st.selectbox(
        "Select User Profile",
        ["U001", "U002", "U003", "U004", "U005"]
    )

    # Recommendation method selection
    recommendation_method = st.selectbox(
        "Choose Recommendation Method",
        [
            "Hybrid Recommendation",
            "Content-Based Filtering",
            "Collaborative Filtering"
        ]
    )

    # Number of recommendations
    top_n = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    st.write("Selected User:", user_id)
    st.write("Selected Method:", recommendation_method)

     # Generate recommendations
    if st.button("Get Recommendations", type="primary"):
        refresh_interaction_data()

        with st.spinner("Finding the best TED Talks for you..."):

            if recommendation_method == "Hybrid Recommendation":

                results = hybrid_recommend(
                    user_id,
                    top_n=top_n
                )

            elif recommendation_method == "Content-Based Filtering":

                results = get_content_recommendations(
                    user_id,
                    top_n=top_n
                )

            else:

                results = get_collaborative_recommendations(
                    user_id,
                    top_n=top_n
                )

        # Display recommendations
        if results.empty:

            st.warning(
                "No recommendations are available for this user."
            )

        else:

            st.success(
                f"{len(results)} recommendations found!"
            )

            for index, talk in results.iterrows():

                with st.expander(f"{index + 1}. {talk['title']}"):

                    st.write(f"TED Talk ID: {talk['talk_id']}")

                    talk_details = ted_df[
                        ted_df["talk_id"] == talk["talk_id"]
                    ].iloc[0]

                    st.write("**Speaker:**", talk_details["speaker_1"])
                    st.write("**Description:**", talk_details["description"])
                    st.write("**Topics:**", talk_details["topics"])
                    st.write("**Views:**", talk_details["views"])
                    st.write("**Duration:**", talk_details["duration"])

                    if "hybrid_score" in results.columns:
                        st.write(
                            f"Hybrid Score: {talk['hybrid_score']:.4f}"
                        )

                    elif "similarity_score" in results.columns:
                        st.write(
                            f"Similarity Score: {talk['similarity_score']:.4f}"
                        )

                    elif "predicted_rating" in results.columns:
                        st.write(
                            f"Predicted Rating: {talk['predicted_rating']:.2f}/5"
                        )

                    st.divider()

    
    # User rating input
    st.divider()
    st.subheader("Rate a TED Talk")

    selected_rating_talk = st.selectbox(
        "Choose a TED Talk to rate",
        ted_df["title"].dropna().unique().tolist(),
        key="rating_talk"
    )

    user_rating = st.slider(
        "How much would you rate your interest?",
        min_value=1,
        max_value=5,
        value=3
    )

    st.write("Your selected rating:", user_rating, "/5")

    if st.button("Submit Rating", type="primary"):

        save_user_rating(
            user_id,
            selected_rating_talk,
            user_rating
        )

        st.success("Your rating has been submitted successfully!")

    # User rating history
    st.divider()
    st.subheader("Your Rating History")

    if RATINGS_FILE.exists():

        ratings_df = pd.read_csv(RATINGS_FILE)

        user_rating_history = ratings_df[
            ratings_df["user_id"] == user_id
        ]

        if not user_rating_history.empty:

            st.dataframe(
                user_rating_history,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("You have not submitted any ratings yet.")

    else:
        st.info("You have not submitted any ratings yet.")

