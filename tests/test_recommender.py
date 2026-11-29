"""Unit and integration tests for src/recommender.py (Task 12)."""

from __future__ import annotations

import pytest

from src.recommender import load_recommender


@pytest.fixture(scope="module")
def recommender():
    return load_recommender()


def test_catalog_and_interactions_loaded(recommender):
    assert len(recommender.talks_df) == 2550
    assert len(recommender.available_users) == 18
    assert recommender.tfidf_matrix.shape == (2550, 20000)


def test_recommend_by_title_valid(recommender):
    recs = recommender.recommend_by_title("Do schools kill creativity?", top_n=5)
    assert len(recs) == 5
    assert "Do schools kill creativity?" not in set(recs["title"])
    assert recs["similarity_score"].is_monotonic_decreasing
    assert recs["talk_id"].is_unique


def test_talk_similarity_prioritizes_metadata_matches(recommender):
    titles = recommender.recommend_by_title("Simplicity sells", top_n=5)["title"].tolist()
    assert titles.index("Designing for simplicity") < titles.index("Nerdcore comedy")


@pytest.mark.parametrize("bad_title", ["", "   ", "NonExistent TED Talk XYZ 12345", "Do skools kill creativty?"])
def test_recommend_by_title_invalid_raises(recommender, bad_title):
    with pytest.raises(ValueError):
        recommender.recommend_by_title(bad_title, top_n=5)


@pytest.mark.parametrize("user_id", ["user_01", "user_02", "user_03", "user_12"])
@pytest.mark.parametrize("mode", ["hybrid", "content", "collaborative"])
def test_recommend_modes_for_multiple_users(recommender, user_id, mode):
    recs = recommender.recommend_hybrid(
        user_id=user_id,
        top_n=5,
        content_weight=0.7,
        cf_weight=0.3,
        candidate_pool="interaction_catalog",
        mode=mode,
    )
    assert len(recs) == 5
    assert recs["talk_id"].is_unique
    rated_ids = set(recommender.get_user_history(user_id)["talk_id"])
    assert not (set(recs["talk_id"]) & rated_ids)
    assert recs["hybrid_score"].is_monotonic_decreasing


def test_hybrid_full_catalog_mode(recommender):
    recs = recommender.recommend_hybrid(
        user_id="user_01",
        top_n=10,
        content_weight=0.7,
        cf_weight=0.3,
        candidate_pool="all",
        mode="hybrid",
    )
    assert len(recs) == 10
    assert recs["talk_id"].is_unique
    rated_ids = set(recommender.get_user_history("user_01")["talk_id"])
    assert not (set(recs["talk_id"]) & rated_ids)


def test_cold_start_unknown_user_fallbacks(recommender):
    pop_recs = recommender.recommend_hybrid(user_id="user_99", top_n=5)
    assert len(pop_recs) == 5
    assert (pop_recs["source"] == "Popularity Fallback").all()

    seed_recs = recommender.recommend_hybrid(
        user_id=None, top_n=4, fallback_title="Averting the climate crisis"
    )
    assert len(seed_recs) == 4
    assert (seed_recs["source"] == "Cold-Start Content Fallback").all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_n": 0},
        {"top_n": -3},
        {"content_weight": 0.8, "cf_weight": 0.5},
        {"content_weight": -0.2, "cf_weight": 1.2},
        {"mode": "unknown_mode"},
        {"candidate_pool": "unknown_pool"},
        {"mode": "collaborative", "n_neighbors": 0},
    ],
)
def test_invalid_arguments_raise_value_error(recommender, kwargs):
    with pytest.raises(ValueError):
        recommender.recommend_hybrid(user_id="user_01", **kwargs)


def test_custom_interests_and_ratings(recommender):
    seed_row = recommender.get_talk_details("Do schools kill creativity?")
    recs = recommender.recommend_for_custom_user(
        interests=["education", "creativity"],
        custom_ratings={seed_row["talk_id"]: 5},
        top_n=5,
    )
    assert len(recs) == 5
    assert seed_row["talk_id"] not in set(recs["talk_id"])
    assert recs["hybrid_score"].is_monotonic_decreasing

    with pytest.raises(ValueError):
        recommender.recommend_for_custom_user(interests=[], custom_ratings={}, top_n=5)


def test_search_talks(recommender):
    climate = recommender.search_talks("climate", limit=10)
    assert not climate.empty
    empty_match = recommender.search_talks("zzzz_no_match_xyz_999", limit=10)
    assert empty_match.empty
