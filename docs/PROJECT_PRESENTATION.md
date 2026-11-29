# Final Project Presentation & Demonstration Guide

## Slide Outline (Tasks 1–12)

### Slide 1 — Title & Problem Statement
- **Title:** TED Talks Hybrid Recommendation System
- **Problem:** With 2,550+ TED Talks spanning technology, science, design, education, and culture, viewers struggle to discover relevant talks beyond popular hits.
- **Goal:** Build an end-to-end recommendation engine combining talk content and user preferences, evaluated quantitatively and served via an interactive Streamlit web app.

### Slide 2 — Dataset & Exploratory Data Analysis (Tasks 1–3)
- **Source:** `ted_talks_merged.csv` — 2,550 talks, 18 columns (titles, descriptions, tags, transcripts, speakers, views, events).
- **Cleaning decisions:** Retained 86 talks with missing transcripts (cleaned to empty strings), deduplicated by URL, derived `talk_id`, preserved unweighted `combined_text`, and created metadata-weighted `recommendation_text` for recommendations.

### Slide 3 — Content-Based Filtering (Tasks 4–6)
- **Features compared:** Title only vs. Title+Tags vs. Title+Description+Tags vs. Full (`Title + Description + Transcript + Tags`).
- **Model:** `TfidfVectorizer` (`20,000` unigrams/bigrams, `min_df=2`, English stopwords) + cosine similarity over recommendation text with title, description, and tags emphasized.
- **Real-world sanity check:** `Precision@5 = 0.458` against TED's curated `related_talks` links.

### Slide 4 — User Interaction Data & Collaborative Filtering (Tasks 7–8)
- **Simulated Data (honestly scoped):** 18 users across 3 interest groups (`technology`, `science_health`, `education_society`) × 100 talks = 810 ratings (`1`–`5`).
- **User-Based CF:** Cosine similarity between user rating vectors; similarity-weighted predicted ratings excluding already-watched talks.

### Slide 5 — Weighted Hybrid Architecture (Task 9)
- **Design:** Normalize CB and CF scores to `[0, 1]`, merge by `talk_id`, remove duplicates, exclude watched talks, blend via `w_cb * cb + w_cf * cf`, and rank descending.
- **Cold-start handling:** Unseen users fall back to seed-talk content recommendations, interactive topic/star-rating profiles, or popular talks.

### Slide 6 — Evaluation & Optimization Results (Task 10)
- **Held-out split:** Stratified 75/25 per-user split (612 train / 198 test, zero leakage).
- **Key results (`n_neighbors=5`):**
  - Pure CF: `P@5 = 0.3222`, `R@5 = 0.3907`, `R@10 = 0.9333`
  - Balanced Hybrid (`0.5/0.5`): `P@5 = 0.3889`, `P@10 = 0.3778`, `R@10 = 0.9583`
  - **Selected Tuned Hybrid (`0.8 CB / 0.2 CF`):** `P@5 = 0.4667`, `R@5 = 0.5954`, `F1@5 = 0.5187`, `R@10 = 0.8917`
- **Why selected:** Best Top-5 F1 on the fixed held-out split and scales across all 2,550 talks.

### Slide 7 — Live Streamlit Application & Testing (Tasks 11–12)
- **UI features:** Three-view Discover, For You, and Model Lab navigation; ranked talk search, quick topic filters, clickable topic shelves and similar-talk actions, responsive cards, session-only interests and ratings, and similarity, score-contribution, and grouped benchmark charts.
- **Honest model context:** The default remains `80/20`; Community Taste uses simulated listener profiles, and visible relevance scores are ranking signals rather than probabilities.
- **Engineering & QA:** Compressed `joblib` caching cuts cold startup from ~31s to ~0.2s; 36 `pytest` + Streamlit `AppTest` tests pass cleanly.

### Slide 8 — Limitations & Future Roadmap
- **Current limitations:** Simulated user ratings, 55%–98.2% sparsity, bag-of-words TF-IDF ceiling.
- **Future improvements:** Lemmatization + transcript annotation stripping (`(Laughter)`), mean-centered CF / SVD matrix factorization, sentence-transformer embeddings, and real user clickstream logging.

---

## Live Demo Script (3–4 Minutes)

1. **Launch app:** `python -m streamlit run app.py` -> open `http://localhost:8501`.
2. **Discover:** Try a quick topic filter or search for `"climate"`; use an **Explore** action from a topic shelf or **Explore similar** from a recommendation to jump straight to that talk. Show its tags, TED link, and score explanation.
3. **For You:** Select a simulated practice profile and switch between **Hybrid Blend**, **Similar Content**, and **Community Taste**. Then choose **Build my own**, select interests, rate a practice-catalog talk, and show the session-personalized feed.
4. **Model Lab:** Compare all three ranking styles, explain that profile data is simulated, and open evaluation details to show the held-out results.
5. **Terminal:** Run `python -m pytest -v` (`36 passed`).
