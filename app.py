"""Streamlit UI for the TED Talks Hybrid Recommendation System (Task 11 & Task 12) - futuristic theme."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src.recommender import (
    DEFAULT_CONTENT_WEIGHT,
    DEFAULT_N_NEIGHBORS,
    TedHybridRecommender,
    load_recommender,
    parse_tags,
)
from ui_theme import apply_chart_theme, inject_styles, plot_metrics, plot_orbit, plot_scores, plot_stacked, plot_topics, talk_card_html

st.set_page_config(page_title="TED Talks Recommendation System", page_icon="🎙️", layout="wide", initial_sidebar_state="collapsed")
apply_chart_theme()


@st.cache_resource(show_spinner="Loading TED Talks catalog and recommendation models...")
def get_recommender() -> TedHybridRecommender:
    return load_recommender()


def format_duration(seconds: float) -> str:
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "N/A"
    mins, secs = divmod(total, 60)
    return f"{mins}m {secs:02d}s"


def format_views(views: float) -> str:
    try:
        num = float(views)
    except (TypeError, ValueError):
        return "N/A"
    if num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    if num >= 1_000:
        return f"{num / 1_000:.0f}K"
    return f"{int(num):,}"


def queue_explore(title: str) -> None:
    st.session_state["pending_explore_talk"] = title
    st.rerun()


def render_talk_cards(df: pd.DataFrame, score_col: str, score_label: str) -> None:
    """Hover cards: description and tags fade in on hover, score meter always visible."""
    if df.empty:
        st.info("No talks matched this selection. Try another topic or profile.")
        return
    cards = st.columns(2, gap="medium")
    for rank, ((_, row), card) in enumerate(zip(df.iterrows(), cards * ((len(df) + 1) // 2)), start=1):
        speaker = str(row.get("main_speaker", "Unknown Speaker") or "Unknown Speaker")
        event = row.get("event", "") or "TED"
        url = str(row.get("url", "")).strip()
        with card:
            with st.container(border=True):
                st.markdown(
                    talk_card_html(
                        rank=rank, title=row["title"], speaker=speaker,
                        meta=f"{event} · {format_duration(row.get('duration', 0))} · {format_views(row.get('views', 0))} views",
                        tags=parse_tags(row.get("tags", ""))[:5], desc=str(row.get("description", "")).strip(),
                        score=pd.to_numeric(row.get(score_col, 0.0), errors="coerce"), score_label=score_label,
                        source=str(row.get("source", "") or ""), rating=row.get("predicted_rating"),
                    ),
                    unsafe_allow_html=True,
                )
                if url:
                    st.link_button("Watch on TED.com", url, use_container_width=True)
                if st.button("Explore similar", key=f"explore_related_{row.get('talk_id', rank)}", use_container_width=True):
                    queue_explore(str(row["title"]))


def score_chart_data(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    if df.empty or score_col not in df:
        return pd.DataFrame()
    chart = df[["title", score_col]].copy()
    chart[score_col] = pd.to_numeric(chart[score_col], errors="coerce")
    chart = chart.dropna(subset=[score_col])
    chart["title"] = chart["title"].astype(str).str.slice(0, 48)
    return chart.set_index("title")


def rank_search_matches(matches: pd.DataFrame, query: str) -> pd.DataFrame:
    """Put exact and title matches before popularity-ranked broad matches."""
    if matches.empty or not query.strip():
        return matches
    needle = query.casefold().strip()
    titles = matches["title"].fillna("").astype(str).str.casefold()
    speakers = matches["main_speaker"].fillna("").astype(str).str.casefold()
    matches = matches.copy()
    matches["_relevance"] = 4
    matches.loc[titles == needle, "_relevance"] = 0
    matches.loc[titles.str.startswith(needle), "_relevance"] = 1
    matches.loc[speakers.str.startswith(needle), "_relevance"] = 2
    matches.loc[titles.str.contains(needle, regex=False), "_relevance"] = 3
    return (
        matches.sort_values(["_relevance", "views"], ascending=[True, False], kind="stable")
        .drop(columns="_relevance")
        .reset_index(drop=True)
    )


def render_compact_shelf(title: str, talks: pd.DataFrame) -> None:
    st.markdown(f"##### {title}")
    if talks.empty:
        st.caption("No talks are available in this shelf yet.")
        return
    for _, talk in talks.head(3).iterrows():
        st.markdown(f"**{talk['title']}**")
        st.caption(f"{talk['main_speaker']} · {format_views(talk['views'])} views")
        if st.button("Explore", key=f"shelf_{title}_{talk['talk_id']}"):
            queue_explore(str(talk["title"]))


def get_tag_matches(rec: TedHybridRecommender, tags: set[str]) -> pd.DataFrame:
    selected = rec.talks_df["tags"].map(lambda value: bool({tag.casefold() for tag in parse_tags(value)} & tags))
    return rec.talks_df.loc[selected].sort_values("views", ascending=False)


def get_tag_shelf(rec: TedHybridRecommender, tags: set[str]) -> pd.DataFrame:
    return get_tag_matches(rec, tags).head(3)


def render_discover_view(rec: TedHybridRecommender, top_n: int) -> None:
    st.markdown(
        f"""
        <div class="ted-hero">
          <p class="eyebrow">TED TALK DISCOVERY</p>
          <h1>Ideas worth exploring.</h1>
          <p class="lede">Find a talk that moves you, then follow the ideas to your next watch.</p>
          <div class="hud"><span><b>{len(rec.talks_df):,}</b>talks</span><span><b>{len(rec.available_users)}</b>listener profiles</span><span><b>80/20</b>content + listener blend</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Find a talk")
    topic_filters = {
        "Technology": {"technology", "tech", "artificial intelligence", "computers"},
        "Creativity": {"creativity", "art", "design", "invention"},
        "Psychology": {"psychology", "brain", "mind", "behavior"},
        "Science": {"science", "biology", "physics", "medicine"},
    }
    st.markdown("#### Explore a topic")
    selected_topic = st.radio("Topic shortcuts", ["All topics", *topic_filters], horizontal=True, key="discover_topic", label_visibility="collapsed")
    st.caption("Choose a topic or search across talk titles, speakers, and descriptions.")
    search_query = st.text_input(
        "Search by title, speaker, topic, or keyword",
        placeholder="Try creativity, climate, Ken Robinson…",
        key="explorer_search",
        label_visibility="collapsed",
    )
    if selected_topic == "All topics":
        matches = rec.search_talks(search_query, limit=len(rec.talks_df))
    else:
        matches = get_tag_matches(rec, topic_filters[selected_topic])
        if search_query.strip():
            search_ids = set(rec.search_talks(search_query, limit=len(rec.talks_df))["talk_id"])
            matches = matches.loc[matches["talk_id"].isin(search_ids)]
    matches = rank_search_matches(matches, search_query).head(100)

    with st.expander("Enter an exact title instead"):
        manual_title = st.text_input("Talk title", placeholder="Paste the full TED Talk title", key="explorer_manual_title", label_visibility="collapsed")

    if matches.empty and not manual_title.strip():
        st.info("No talks found. Try a broader topic or check the spelling.")
        suggestions = rec.suggest_similar_titles(search_query, limit=4)
        if suggestions:
            st.caption("Possible title matches")
            st.write(" · ".join(f"**{title}**" for title in suggestions))
        return

    if manual_title.strip():
        selected_title = manual_title.strip()
    else:
        options = matches["title"].tolist()
        selected_title = st.selectbox(f"Choose from {len(options)} matching talks", options=options, key="explorer_selectbox")

    try:
        seed_row = rec.get_talk_details(selected_title)
        recs = rec.recommend_by_title(selected_title, top_n=top_n)
    except ValueError as err:
        st.warning(str(err))
        suggestions = rec.suggest_similar_titles(selected_title, limit=5)
        if suggestions:
            st.caption("Closest title matches: " + " · ".join(suggestions))
        return

    st.markdown("---")
    st.markdown('<p class="ted-kicker">YOUR SELECTED TALK</p>', unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader(seed_row["title"])
        st.caption(
            f"{seed_row['main_speaker']} · {seed_row['event']} · "
            f"{format_duration(seed_row['duration'])} · {format_views(seed_row['views'])} views"
        )
        if seed_row["description"]:
            st.write(seed_row["description"])
        if str(seed_row["url"]).strip():
            st.link_button("Watch this talk", str(seed_row["url"]))

    st.subheader("More talks like this")
    st.caption("Hover a card to read about the talk. Ranked by content similarity; scores are signals, not probabilities.")
    render_talk_cards(recs, score_col="similarity_score", score_label="Similarity")

    st.markdown("#### Similarity orbit")
    st.caption("Your talk is at the center. Closer talks are more similar; bigger bubbles have more views. Hover a bubble.")
    plot_orbit(str(seed_row["title"]), recs, "similarity_score")

    st.markdown("#### Similarity scores")
    chart_data = score_chart_data(recs, "similarity_score")
    if chart_data.empty:
        st.info("No similarity scores are available for this selection.")
    else:
        st.caption("Hover a bar for the full title and exact score. Longer bars are a closer text match.")
        plot_scores(chart_data, "similarity_score", "Cosine similarity")

    with st.expander("How are these talks selected?"):
        st.write(
            "The content model compares emphasized titles, descriptions, and tags, while retaining "
            "transcript context. Similarity scores help order this list; they are not a percentage "
            "chance that you will enjoy a talk."
        )

    st.markdown("---")
    st.subheader("The topic universe")
    st.caption("Bigger tiles have more talks; brighter tiles are watched more on average. Hover any tile.")
    plot_topics(rec.talks_df, parse_tags)

    st.markdown("---")
    st.subheader("A few ways to keep exploring")
    shelf_cols = st.columns(3, gap="medium")
    shelves = [
        ("Most watched", rec.get_popular_talks(top_n=3)),
        ("Technology & ideas", get_tag_shelf(rec, {"technology", "tech", "artificial intelligence", "computers"})),
        ("Creativity & the mind", get_tag_shelf(rec, {"creativity", "psychology", "brain", "mind", "art"})),
    ]
    for col, (name, talks) in zip(shelf_cols, shelves):
        with col:
            with st.container(border=True):
                render_compact_shelf(name, talks)


def render_personalized_view(rec: TedHybridRecommender, top_n: int) -> None:
    st.markdown('<p class="ted-kicker">YOUR FEED</p>', unsafe_allow_html=True)
    st.title("A feed shaped around you")
    st.write("Start with an example listener profile or build a temporary profile from your interests.")
    st.info("Practice listener histories are simulated. Your custom ratings stay in this browser session.")

    profile_mode = st.radio("How would you like to personalize?", ["Practice profile", "Build my own"], horizontal=True, key="profile_mode")
    mode_map = {"✨ Hybrid Blend": "hybrid", "📖 Similar Content": "content", "👥 Community Taste": "collaborative"}
    algo_choice = st.radio("Recommendation style", list(mode_map), horizontal=True, key="hybrid_algo_choice")
    mode = mode_map[algo_choice]
    content_weight = float(st.session_state.get("model_content_weight", DEFAULT_CONTENT_WEIGHT))
    cf_weight = round(1.0 - content_weight, 4)
    n_neighbors = int(st.session_state.get("model_neighbors", DEFAULT_N_NEIGHBORS))
    candidate_pool = str(st.session_state.get("model_candidate_pool", "all"))
    recs = pd.DataFrame()

    if profile_mode == "Practice profile":
        user_id = st.selectbox("Choose an example listener", options=rec.available_users, key="hybrid_user_select")
        with st.expander("Try a new profile ID"):
            manual_user = st.text_input("Profile ID", placeholder="For example, user_99", key="hybrid_user_text").strip()
        if manual_user:
            user_id = manual_user

        if user_id in rec.available_users:
            history = rec.get_user_history(user_id)
            group = history["simulated_interest_group"].iloc[0] if "simulated_interest_group" in history.columns else "Example listener"
            st.caption(f"Simulated profile · {group} · {int((history['rating'] >= 4).sum())} liked talks")
        else:
            st.warning(f"No history exists for `{user_id or '(empty)'}`. Showing popular talks as a cold-start fallback.")

        try:
            recs = rec.recommend_hybrid(
                user_id=user_id, top_n=top_n, content_weight=content_weight, cf_weight=cf_weight,
                n_neighbors=n_neighbors, candidate_pool=candidate_pool, mode=mode,
            )
        except ValueError as err:
            st.error(f"Could not create this feed: {err}")
            return
    else:
        if "custom_ratings" not in st.session_state:
            st.session_state.custom_ratings = {}
        selected_interests = st.multiselect(
            "Choose topics you enjoy", options=rec.popular_tags, key="custom_interests_select",
            placeholder="Pick topics such as technology, psychology, or design",
        )
        st.markdown("#### Add a few ratings (optional)")
        st.caption("Ratings are used for this session only. They are not written to the project data.")
        practice_ids = set(rec.user_item_matrix.columns)
        practice_talks = rec.talks_df.loc[rec.talks_df["talk_id"].isin(practice_ids)].sort_values("views", ascending=False)
        rating_query = st.text_input("Find a talk to rate", placeholder="Search title or speaker", key="rate_search")
        if rating_query.strip():
            found = rec.search_talks(rating_query, limit=len(rec.talks_df))
            practice_talks = found.loc[found["talk_id"].isin(practice_ids)]
        if practice_talks.empty:
            st.info("No practice-catalog talks match that search. Try another title or speaker.")
            return

        rate_col, rating_col, action_col = st.columns([3, 1, 1.2])
        with rate_col:
            talk_to_rate = st.selectbox("Practice-catalog talk", options=practice_talks["title"].tolist(), key="rate_talk_select", label_visibility="collapsed")
        with rating_col:
            star_rating = st.slider("Your rating", min_value=1, max_value=5, value=5, key="rate_slider")
        with action_col:
            if st.button("Add rating", use_container_width=True, key="add_rating_btn"):
                row = rec.get_talk_details(talk_to_rate)
                st.session_state.custom_ratings[row["talk_id"]] = star_rating
                st.success(f"Saved a session rating for “{row['title']}”.")
            if st.session_state.custom_ratings and st.button("Clear ratings", use_container_width=True, key="clear_ratings_btn"):
                st.session_state.custom_ratings = {}

        rated_rows = [
            (rec.talks_df.loc[rec.talks_df["talk_id"] == talk_id, "title"].iloc[0], rating)
            for talk_id, rating in st.session_state.custom_ratings.items()
            if talk_id in rec.talk_id_to_index
        ]
        if rated_rows:
            st.caption("Your ratings: " + " · ".join(f"{title} ({rating}/5)" for title, rating in rated_rows))

        if mode == "collaborative" and not st.session_state.custom_ratings:
            st.info("Rate at least one practice-catalog talk to use Community Taste.")
            return
        try:
            custom_weight = {"hybrid": content_weight, "content": 1.0, "collaborative": 0.0}[mode]
            recs = rec.recommend_for_custom_user(
                interests=selected_interests, custom_ratings=st.session_state.custom_ratings, top_n=top_n,
                content_weight=custom_weight, cf_weight=1.0 - custom_weight, n_neighbors=n_neighbors,
            )
            if mode == "collaborative":
                recs = recs.loc[recs["predicted_rating"].notna()]
        except ValueError as err:
            st.info(str(err))
            return

    st.markdown("---")
    st.subheader("Recommended next")
    if mode == "collaborative":
        st.caption("Based on the closest simulated listener rating patterns. Hover a card to read about the talk.")
    elif mode == "content":
        st.caption("Selected for topic and talk-content similarity. Hover a card to read about the talk.")
    else:
        st.caption(
            f"Blending topic relevance ({content_weight:.0%}) with simulated listener signals ({cf_weight:.0%}). "
            "Hover a card to read about the talk."
        )
    render_talk_cards(recs, score_col="hybrid_score", score_label="Relative score")
    if recs.empty:
        return
    st.caption("Scores are relative ranking signals, not probabilities or guaranteed ratings.")
    st.markdown("#### Why these recommendations ranked here")
    if {"cb_score_norm", "cf_score_norm"}.issubset(recs.columns):
        content_share = {"hybrid": content_weight, "content": 1.0, "collaborative": 0.0}[mode]
        contribution_chart = pd.DataFrame(
            {
                "Talk content": (pd.to_numeric(recs["cb_score_norm"], errors="coerce").fillna(0) * content_share).to_numpy(),
                "Simulated listener signal": (pd.to_numeric(recs["cf_score_norm"], errors="coerce").fillna(0) * (1.0 - content_share)).to_numpy(),
            },
            index=recs["title"].astype(str).str.slice(0, 48),
        )
        st.caption("Hover a bar to see how much each signal contributed. These are not probabilities.")
        plot_stacked(contribution_chart)
    else:
        st.caption("Fallback recommendations are ordered by normalized popularity.")
        plot_scores(score_chart_data(recs, "hybrid_score"), "hybrid_score", "Relative popularity score")


def render_evaluation_tab(rec: TedHybridRecommender) -> None:
    st.markdown('<p class="ted-kicker">MODEL LAB</p>', unsafe_allow_html=True)
    st.title("How the recommendations work")
    st.write("Compare recommendation styles, explore the selected model, and see what the evaluation can—and cannot—tell us.")

    eval_df = pd.DataFrame(
        [
            ("Collaborative Filtering (0.0 CB / 1.0 CF)", 0.3222, 0.3907, 0.3522, 0.3667, 0.9333),
            ("Hybrid Balanced (0.5 CB / 0.5 CF)", 0.3889, 0.4778, 0.4269, 0.3778, 0.9583),
            ("Hybrid Tuned (0.8 CB / 0.2 CF) [Selected]", 0.4667, 0.5954, 0.5187, 0.3500, 0.8917),
            ("Content-Based Only (1.0 CB / 0.0 CF)", 0.4444, 0.5704, 0.4952, 0.3500, 0.8917),
        ],
        columns=["Model", "Precision@5", "Recall@5", "F1@5", "Precision@10", "Recall@10"],
    )
    st.caption("Held-out evaluation · simulated ratings · 18 example profiles")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Precision @ 5", "0.467", help="Relevant items among the top five, averaged over held-out profiles.")
    metric_cols[1].metric("Recall @ 5", "0.595", help="Relevant items recovered in the top five.")
    metric_cols[2].metric("F1 @ 5", "0.519", help="Balance of precision and recall at five.")
    st.caption("Separate TED related-talk check: Precision@5 = 0.458. Evaluation sets measure different things.")

    metric_chart = eval_df[["Precision@5", "Recall@5", "F1@5"]].copy()
    metric_chart.index = ["Collaborative", "Balanced hybrid", "Tuned hybrid (80/20)", "Content only"]
    st.caption("Top-5 benchmark scores by model · hover a bar for exact values · higher is better")
    plot_metrics(metric_chart)

    st.markdown("---")
    st.subheader("Compare the three recommendation styles")
    st.caption("Community Taste uses simulated listener histories from 18 practice profiles, not live TED user data.")
    compare_user = st.selectbox("Example listener", options=get_recommender().available_users, key="lab_user_select")
    with st.expander("Advanced comparison controls"):
        blend_col, neighbor_col, pool_col = st.columns([1.2, 1, 1.4])
        with blend_col:
            content_weight = st.slider(
                "Hybrid content share", min_value=0.0, max_value=1.0, step=0.05, key="model_content_weight",
                value=float(st.session_state.get("model_content_weight", DEFAULT_CONTENT_WEIGHT)),
            )
        with neighbor_col:
            n_neighbors = st.slider(
                "Similar profiles", min_value=2, max_value=12, key="model_neighbors",
                value=int(st.session_state.get("model_neighbors", DEFAULT_N_NEIGHBORS)),
            )
        with pool_col:
            pool_label = st.radio("Candidate catalog", ["Full catalog", "Practice catalog"], horizontal=True, key="model_pool_label")
    candidate_pool = "all" if pool_label == "Full catalog" else "interaction_catalog"
    comparison_modes = [
        ("✨ Hybrid Blend", "hybrid", content_weight, 1.0 - content_weight),
        ("📖 Similar Content", "content", 1.0, 0.0),
        ("👥 Community Taste", "collaborative", 0.0, 1.0),
    ]
    for column, (label, mode, cb_weight, cf_weight) in zip(st.columns(3, gap="medium"), comparison_modes):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {label}")
                try:
                    results = rec.recommend_hybrid(
                        user_id=compare_user, top_n=5, content_weight=cb_weight, cf_weight=cf_weight,
                        n_neighbors=n_neighbors, candidate_pool=candidate_pool, mode=mode,
                    )
                except ValueError as err:
                    st.error(str(err))
                    continue
                if results.empty:
                    st.caption("No recommendations for this profile.")
                    continue
                for rank, (_, talk) in enumerate(results.iterrows(), start=1):
                    st.markdown(f"**{rank}. {talk['title']}**")
                    st.caption(str(talk["main_speaker"]))

    with st.expander("Evaluation details and limitations"):
        st.dataframe(eval_df, hide_index=True)
        st.markdown(
            """
            - The tuned hybrid uses **80% content and 20% collaborative filtering** with five neighbors.
            - These metrics use a held-out split of **simulated** interactions; they are not a guarantee of how real viewers will respond.
            - The practice interaction data covers only 100 of 2,550 talks. Content similarity can recommend beyond that small catalog.
            - Similarity and ranking scores shown in the feed are not calibrated probabilities.
            """
        )


def main() -> None:
    try:
        rec = get_recommender()
    except Exception as exc:  # pragma: no cover - surfaced cleanly in UI
        st.error(f"Failed to load TED Talks recommendation engine: {exc}")
        st.stop()

    pending_title = st.session_state.pop("pending_explore_talk", None)
    if pending_title:
        st.session_state["explorer_search"] = pending_title
        st.session_state["discover_topic"] = "All topics"
        st.session_state["primary_view_nav"] = "✨ Discover"

    inject_styles()
    with st.sidebar:
        st.markdown("## 🎙️ TED Recommender")
        st.caption("Discover a new idea to watch.")
        st.markdown("---")
        st.caption(f"**{len(rec.talks_df):,}** talks · **{len(rec.available_users)}** simulated profiles")
        st.caption("Recommended blend: **80% content · 20% listener signals**")
        with st.expander("Display settings"):
            st.slider("Talks to show", min_value=3, max_value=15, value=5, key="display_top_n")
        st.markdown("---")
        st.caption("Practice listener data is simulated; custom ratings are session-only.")

    top_n = int(st.session_state.get("display_top_n", 5))
    view = st.radio("Main navigation", ["✨ Discover", "🎯 For you", "🔬 Model lab"], horizontal=True, key="primary_view_nav", label_visibility="collapsed")
    if view == "✨ Discover":
        render_discover_view(rec, top_n=top_n)
    elif view == "🎯 For you":
        render_personalized_view(rec, top_n=top_n)
    else:
        render_evaluation_tab(rec)


if __name__ == "__main__":
    main()