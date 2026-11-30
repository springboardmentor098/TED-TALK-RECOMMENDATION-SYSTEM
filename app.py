
import streamlit as st
import pandas as pd

from src.hybrid_model import (
    recommend_talks,
    hybrid_recommendations,
    available_users,
    available_talks
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)


# ==========================================
# 2. HOME PAGE
# ==========================================

st.title("🎤 TED Talks Recommendation System")

st.subheader("Discover Ideas Worth Spreading")

st.write(
    """
    Welcome to the TED Talks Recommendation System!

    This application helps users discover interesting
    TED Talks using Machine Learning.

    It combines Content-Based Filtering and
    Collaborative Filtering to provide personalized
    recommendations based on talk content and
    user preferences.
    """
)

st.success(
    "Explore TED Talks and discover new ideas!"
)

st.divider()


# ==========================================
# 3. RECOMMENDATION METHODS
# ==========================================

st.header("✨ Recommendation Methods")

col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        """
        📚 **Content-Based Filtering**

        Recommends TED Talks with similar
        content using TF-IDF and Cosine Similarity.
        """
    )

with col2:
    st.info(
        """
        👥 **Collaborative Filtering**

        Recommends talks using ratings
        from users with similar preferences.
        """
    )

with col3:
    st.info(
        """
        🤖 **Hybrid Recommendation**

        Combines content similarity and
        user preferences.
        """
    )

st.divider()


# ==========================================
# 4. TED TALK SEARCH
# ==========================================

st.header("🔍 Explore TED Talks")

if not available_talks:

    st.error("No TED Talks are available.")

    st.stop()

selected_talk = st.selectbox(
    "Search or select a TED Talk:",
    available_talks
)

st.write("Selected TED Talk:", selected_talk)


# ==========================================
# 5. USER PREFERENCES
# ==========================================

st.divider()

st.header("👤 User Preferences")

if available_users:

    selected_user = st.selectbox(
        "Select User ID:",
        available_users
    )

    st.write("Selected User:", selected_user)

else:

    selected_user = None

    st.warning(
        "No existing user interaction data found."
    )


# ==========================================
# 6. RECOMMENDATION TYPE
# ==========================================

st.divider()

st.header("🤖 Generate Recommendations")

recommendation_type = st.radio(
    "Choose Recommendation Method:",
    [
        "Content-Based",
        "Hybrid (User Preferences)"
    ],
    horizontal=True
)

top_n = st.slider(
    "Number of Recommendations:",
    min_value=1,
    max_value=10,
    value=5
)

generate = st.button(
    "🚀 Generate Recommendations",
    type="primary",
    use_container_width=True
)


# ==========================================
# 7. GENERATE RECOMMENDATIONS
# ==========================================

if generate:

    try:

        if recommendation_type == "Content-Based":

            results = recommend_talks(
                selected_talk,
                top_n=top_n
            )

            st.subheader(
                "📚 Similar TED Talks"
            )

            if results.empty:

                st.warning(
                    "No similar TED Talks found."
                )

            else:

                for i, row in results.iterrows():

                    with st.container(border=True):

                        st.markdown(
                            f"### {i + 1}. "
                            f"{row['TED Talk Title']}"
                        )

                        st.write(
                            "Similarity Score:",
                            round(
                                float(row["Similarity Score"]),
                                4
                            )
                        )

        else:

            if selected_user is None:

                st.warning(
                    "No user information available."
                )

                st.stop()

            results = hybrid_recommendations(
                user_id=selected_user,
                top_n=top_n,
                content_weight=0.5,
                collaborative_weight=0.5
            )

            st.subheader(
                "🤖 Personalized TED Talk Recommendations"
            )

            if results.empty:

                st.warning(
                    "No new recommendations available for this user."
                )

            else:

                for i, row in results.iterrows():

                    with st.container(border=True):

                        st.markdown(
                            f"### {i + 1}. {row['title']}"
                        )

                        st.write(
                            "Content Score:",
                            round(
                                float(row["Content Score"]),
                                4
                            )
                        )

                        st.write(
                            "Collaborative Score:",
                            round(
                                float(row["Collaborative Score"]),
                                4
                            )
                        )

                        st.write(
                            "Hybrid Score:",
                            round(
                                float(row["Hybrid Score"]),
                                4
                            )
                        )

        st.success(
            "Recommendation process completed!"
        )

    except ValueError as e:

        st.warning(str(e))

    except Exception as e:

        st.error(
            f"Something went wrong: {e}"
        )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "TED Talks Recommendation System | "
    "Python | Machine Learning | Streamlit"
)
