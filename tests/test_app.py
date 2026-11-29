"""End-to-end Streamlit AppTest suite validating UI and model integration (Task 12)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.recommender import load_recommender

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_initial_load_has_no_errors():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert at.radio(key="primary_view_nav").value == "✨ Discover"
    assert any("TED TALK DISCOVERY" in m.value for m in at.markdown)


def test_talk_explorer_search_and_invalid_title_handling():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception

    # Valid search query
    at.text_input(key="explorer_search").set_value("climate").run()
    assert not at.exception
    assert "climate" in at.selectbox(key="explorer_selectbox").value.casefold()
    assert any("Similarity scores" in item.value for item in at.markdown)

    # Invalid exact manual title should render a friendly error message, not crash
    at.text_input(key="explorer_manual_title").set_value("This Talk Does Not Exist 999").run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_user_hybrid_modes_and_cold_start_user():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="primary_view_nav").set_value("🎯 For you").run()
    assert not at.exception

    # Switch existing user and recommendation mode
    at.selectbox(key="hybrid_user_select").set_value("user_02").run()
    assert not at.exception

    at.radio(key="hybrid_algo_choice").set_value("📖 Similar Content").run()
    assert not at.exception

    at.radio(key="hybrid_algo_choice").set_value("👥 Community Taste").run()
    assert not at.exception

    at.radio(key="hybrid_algo_choice").set_value("✨ Hybrid Blend").run()
    assert not at.exception
    assert any("Why these recommendations ranked here" in item.value for item in at.markdown)

    # Test unknown profile -> cold-start fallback without a crash.
    at.text_input(key="hybrid_user_text").set_value("user_99").run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_custom_interests_and_live_ratings():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="primary_view_nav").set_value("🎯 For you").run()
    at.radio(key="profile_mode").set_value("Build my own").run()

    at.multiselect(key="custom_interests_select").set_value(["technology", "science"]).run()
    assert not at.exception

    at.button(key="add_rating_btn").click().run()
    assert not at.exception
    assert len(at.success) >= 1


def test_model_lab_loads_comparison_and_qualified_metrics():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="primary_view_nav").set_value("🔬 Model lab").run()
    assert not at.exception
    assert len(at.metric) == 3


def test_topic_shortcuts_and_explore_similar_action():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="discover_topic").set_value("Technology").run()
    assert not at.exception

    at.radio(key="primary_view_nav").set_value("🎯 For you").run()
    rec = load_recommender()
    first_talk = rec.recommend_hybrid(user_id="user_01", top_n=5).iloc[0]
    at.button(key=f"explore_related_{first_talk['talk_id']}").click().run()

    assert not at.exception
    assert at.radio(key="primary_view_nav").value == "✨ Discover"
    assert at.radio(key="discover_topic").value == "All topics"
    assert at.text_input(key="explorer_search").value == first_talk["title"]
    assert at.selectbox(key="explorer_selectbox").value == first_talk["title"]
