"""Core recommendation engine combining Content-Based (TF-IDF) and Collaborative Filtering."""

from __future__ import annotations

import ast
import difflib
from pathlib import Path
from typing import Iterable, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_CONTENT_WEIGHT = 0.8
DEFAULT_CF_WEIGHT = 0.2
DEFAULT_N_NEIGHBORS = 5

DISPLAY_COLUMNS = [
    "talk_id",
    "title",
    "main_speaker",
    "speaker_occupation",
    "event",
    "duration",
    "views",
    "comments",
    "description",
    "tags",
    "url",
]

TFIDF_PARAMS = {
    "stop_words": "english",
    "max_features": 20000,
    "ngram_range": (1, 2),
    "min_df": 2,
}
TFIDF_FEATURE_VERSION = "metadata-weighted-v1"


def find_project_root(start_dir: Path | None = None) -> Path:
    """Locate the project root containing data/processed/ted_talks_cleaned.csv or raw CSV."""
    current = (start_dir or Path(__file__).resolve().parent).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "data" / "processed" / "ted_talks_cleaned.csv").exists() or (
            candidate / "data" / "raw" / "ted_talks_merged.csv"
        ).exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing data/processed/ted_talks_cleaned.csv."
    )


def min_max_normalize(values: Iterable[float]) -> np.ndarray:
    """Scale values to [0, 1]; return zeros when all entries are equal."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return arr
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val <= min_val:
        return np.zeros_like(arr)
    return (arr - min_val) / (max_val - min_val)


def parse_tags(raw_tags: object) -> list[str]:
    """Parse a serialized list of tags into clean strings."""
    if not isinstance(raw_tags, str) or not raw_tags.strip():
        return []
    try:
        parsed = ast.literal_eval(raw_tags)
        if isinstance(parsed, list):
            return [str(tag).strip() for tag in parsed if str(tag).strip()]
    except (ValueError, SyntaxError):
        pass
    return [part.strip(" '\"") for part in raw_tags.strip("[]").split(",") if part.strip(" '\"")]


class TedHybridRecommender:
    """Unified Content-Based, Collaborative Filtering, and Hybrid TED Talks recommender."""

    def __init__(
        self,
        talks_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        vectorizer: TfidfVectorizer,
        tfidf_matrix,
    ) -> None:
        self.talks_df = talks_df.reset_index(drop=True)
        self.interactions_df = interactions_df.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix

        self.title_to_index = {
            str(title).strip().casefold(): idx
            for idx, title in enumerate(self.talks_df["title"])
        }
        self.talk_id_to_index = {
            str(talk_id): idx for idx, talk_id in enumerate(self.talks_df["talk_id"])
        }
        self._talk_meta = self.talks_df[DISPLAY_COLUMNS].drop_duplicates("talk_id")

        self.user_item_matrix = (
            self.interactions_df.pivot(index="user_id", columns="talk_id", values="rating")
            .fillna(0.0)
        )
        self.user_similarity = pd.DataFrame(
            cosine_similarity(self.user_item_matrix),
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )
        self.cf_catalog_ids = list(self.user_item_matrix.columns)
        self.available_users = list(self.user_item_matrix.index)
        self.popular_tags = self._extract_top_tags(limit=40)

    def _extract_top_tags(self, limit: int = 40) -> list[str]:
        counts: dict[str, int] = {}
        for raw in self.talks_df["tags"]:
            for tag in parse_tags(raw):
                counts[tag] = counts.get(tag, 0) + 1
        sorted_tags = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [tag for tag, _ in sorted_tags[:limit]]

    @classmethod
    def from_project_dir(
        cls,
        project_dir: Path | None = None,
        save_artifacts: bool = True,
    ) -> "TedHybridRecommender":
        """Load dataset, interactions, and cached TF-IDF artifacts (or build if missing)."""
        root = find_project_root(project_dir)
        processed_path = root / "data" / "processed" / "ted_talks_cleaned.csv"
        interaction_path = root / "data" / "interaction" / "user_interactions.csv"
        artifact_path = root / "models" / "tfidf_artifacts.joblib"

        if not processed_path.exists():
            raise FileNotFoundError(f"Missing processed dataset: {processed_path}")
        if not interaction_path.exists():
            raise FileNotFoundError(f"Missing interaction dataset: {interaction_path}")

        artifacts = joblib.load(artifact_path) if artifact_path.exists() else None
        if artifacts is not None and artifacts.get("feature_version") == TFIDF_FEATURE_VERSION:
            talks_df = pd.read_csv(processed_path, usecols=DISPLAY_COLUMNS)
            vectorizer = artifacts["vectorizer"]
            tfidf_matrix = artifacts["tfidf_matrix"]
        else:
            talks_df = pd.read_csv(
                processed_path, usecols=[*DISPLAY_COLUMNS, "recommendation_text"]
            )
            talks_df["recommendation_text"] = (
                talks_df["recommendation_text"].fillna("").astype(str)
            )
            talks_df = talks_df.loc[
                talks_df["recommendation_text"].str.strip().ne("")
            ].reset_index(
                drop=True
            )
            vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
            tfidf_matrix = vectorizer.fit_transform(talks_df["recommendation_text"])
            if save_artifacts:
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "feature_version": TFIDF_FEATURE_VERSION,
                        "vectorizer": vectorizer,
                        "tfidf_matrix": tfidf_matrix,
                    },
                    artifact_path,
                    compress=3,
                )
            talks_df = talks_df[DISPLAY_COLUMNS].copy()

        for text_col in ["title", "main_speaker", "speaker_occupation", "event", "description", "tags", "url"]:
            talks_df[text_col] = talks_df[text_col].fillna("").astype(str)
        for num_col in ["duration", "views", "comments"]:
            talks_df[num_col] = pd.to_numeric(talks_df[num_col], errors="coerce").fillna(0)

        interactions_df = pd.read_csv(interaction_path)
        return cls(talks_df, interactions_df, vectorizer, tfidf_matrix)

    @staticmethod
    def _validate_top_n(top_n: int) -> None:
        if not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
            raise ValueError("top_n must be a positive integer.")

    @staticmethod
    def _validate_weights(content_weight: float, cf_weight: float) -> None:
        if content_weight < 0 or cf_weight < 0:
            raise ValueError("Model weights must be non-negative.")
        if not np.isclose(content_weight + cf_weight, 1.0):
            raise ValueError("content_weight and cf_weight must sum to 1.0.")

    def search_talks(self, query: str, limit: int = 25) -> pd.DataFrame:
        """Search talks by case-insensitive substring across title, speaker, tags, or description."""
        if not isinstance(query, str) or not query.strip():
            return self.talks_df.sort_values("views", ascending=False).head(limit).reset_index(drop=True)
        needle = query.strip().casefold()
        searchable = (
            self.talks_df["title"].str.casefold()
            + " "
            + self.talks_df["main_speaker"].str.casefold()
            + " "
            + self.talks_df["tags"].str.casefold()
            + " "
            + self.talks_df["description"].str.casefold()
        )
        matches = self.talks_df.loc[searchable.str.contains(needle, regex=False)]
        return matches.sort_values("views", ascending=False).head(limit).reset_index(drop=True)

    def suggest_similar_titles(self, title: str, limit: int = 5) -> list[str]:
        """Return close title matches for helpful error messages on misspelled titles."""
        if not isinstance(title, str) or not title.strip():
            return []
        titles = self.talks_df["title"].tolist()
        return difflib.get_close_matches(title.strip(), titles, n=limit, cutoff=0.4)

    def get_talk_details(self, title: str) -> pd.Series:
        """Return metadata row for an exact talk title (case-insensitive)."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Please provide a non-empty TED Talk title.")
        key = title.strip().casefold()
        if key not in self.title_to_index:
            suggestions = self.suggest_similar_titles(title)
            hint = f" Did you mean: {', '.join(suggestions[:3])}?" if suggestions else ""
            raise ValueError(f"TED Talk title not found: {title!r}.{hint}")
        return self.talks_df.iloc[self.title_to_index[key]]

    def get_popular_talks(self, top_n: int = 5, exclude_talk_ids: set[str] | None = None) -> pd.DataFrame:
        """Return top talks sorted by view count as a cold-start fallback."""
        self._validate_top_n(top_n)
        pool = self.talks_df
        if exclude_talk_ids:
            pool = pool.loc[~pool["talk_id"].isin(exclude_talk_ids)]
        result = pool.sort_values("views", ascending=False).head(int(top_n)).copy()
        result["cb_score_norm"] = 0.0
        result["cf_score_norm"] = 0.0
        result["predicted_rating"] = np.nan
        result["hybrid_score"] = min_max_normalize(result["views"])
        result["source"] = "Popularity Fallback"
        return result.reset_index(drop=True)

    def get_user_history(self, user_id: str) -> pd.DataFrame:
        """Return an existing user's interaction history joined with talk metadata."""
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id!r}.")
        history = self.interactions_df.loc[self.interactions_df["user_id"] == user_id].copy()
        history = history.merge(self._talk_meta, on="talk_id", how="left")
        return history.sort_values(["rating", "views"], ascending=[False, False]).reset_index(drop=True)

    def recommend_by_title(self, title: str, top_n: int = 5) -> pd.DataFrame:
        """Recommend textually similar TED Talks for a selected talk title (Task 5)."""
        self._validate_top_n(top_n)
        talk_row = self.get_talk_details(title)
        selected_idx = self.title_to_index[str(talk_row["title"]).strip().casefold()]
        scores = cosine_similarity(self.tfidf_matrix[selected_idx], self.tfidf_matrix).ravel()
        scores[selected_idx] = -1.0

        count = min(int(top_n), len(self.talks_df) - 1)
        best_indices = np.argsort(scores)[::-1][:count]
        result = self.talks_df.iloc[best_indices][DISPLAY_COLUMNS].copy()
        result["similarity_score"] = scores[best_indices]
        result["source"] = "Content-Based (Talk Similarity)"
        return result.reset_index(drop=True)

    def _score_content_from_profile(
        self,
        profile_vector: np.ndarray,
        rated_talk_ids: set[str],
        candidate_talk_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Score candidate talks against a dense TF-IDF user profile vector."""
        if candidate_talk_ids is None:
            cand_df = self.talks_df.loc[~self.talks_df["talk_id"].isin(rated_talk_ids), DISPLAY_COLUMNS].copy()
            cand_indices = cand_df.index.to_numpy()
        else:
            allowed = [
                tid
                for tid in candidate_talk_ids
                if tid in self.talk_id_to_index and tid not in rated_talk_ids
            ]
            if not allowed:
                return pd.DataFrame(columns=[*DISPLAY_COLUMNS, "cb_score_raw", "cb_score_norm"])
            cand_indices = np.array([self.talk_id_to_index[tid] for tid in allowed], dtype=int)
            cand_df = self.talks_df.iloc[cand_indices][DISPLAY_COLUMNS].copy()

        raw_scores = cosine_similarity(
            profile_vector.reshape(1, -1), self.tfidf_matrix[cand_indices]
        ).ravel()
        cand_df["cb_score_raw"] = raw_scores
        cand_df["cb_score_norm"] = min_max_normalize(raw_scores)
        return cand_df.sort_values("cb_score_raw", ascending=False).reset_index(drop=True)

    def recommend_content_for_user(
        self,
        user_id: str,
        top_n: int | None = None,
        candidate_talk_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Score unrated talks using a rating-weighted TF-IDF profile of an existing user."""
        if top_n is not None:
            self._validate_top_n(top_n)
        history = self.interactions_df.loc[self.interactions_df["user_id"] == user_id]
        if history.empty:
            raise ValueError(f"User {user_id!r} has no recorded interaction history.")

        rated_ids = set(history["talk_id"])
        liked = history.loc[history["rating"] >= 4]
        if liked.empty:
            liked = history

        valid_seeds = liked.loc[liked["talk_id"].isin(self.talk_id_to_index)]
        seed_indices = [self.talk_id_to_index[tid] for tid in valid_seeds["talk_id"]]
        seed_weights = np.clip(valid_seeds["rating"].to_numpy(dtype=float) - 2.5, 0.5, None)
        profile_vec = np.asarray(self.tfidf_matrix[seed_indices].T @ seed_weights).ravel()
        norm = float(np.linalg.norm(profile_vec))
        if norm > 0:
            profile_vec = profile_vec / norm

        scored = self._score_content_from_profile(profile_vec, rated_ids, candidate_talk_ids)
        if top_n is not None:
            return scored.head(int(top_n)).reset_index(drop=True)
        return scored

    def recommend_collaborative_for_user(
        self,
        user_id: str,
        top_n: int | None = None,
        n_neighbors: int = DEFAULT_N_NEIGHBORS,
    ) -> pd.DataFrame:
        """Predict ratings for unrated catalog talks via user-user cosine similarity (Task 8)."""
        if top_n is not None:
            self._validate_top_n(top_n)
        if not isinstance(n_neighbors, (int, np.integer)) or int(n_neighbors) < 1:
            raise ValueError("n_neighbors must be a positive integer.")
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id!r}.")

        user_ratings = self.user_item_matrix.loc[user_id]
        rated_ids = set(user_ratings[user_ratings > 0].index)
        neighbor_scores = (
            self.user_similarity.loc[user_id]
            .drop(index=user_id)
            .sort_values(ascending=False)
            .head(int(n_neighbors))
        )

        rows = []
        for talk_id in self.user_item_matrix.columns:
            if talk_id in rated_ids:
                continue
            nbr_ratings = self.user_item_matrix.loc[neighbor_scores.index, talk_id]
            has_rating = nbr_ratings > 0
            if not has_rating.any():
                continue
            weights = neighbor_scores.loc[has_rating.index[has_rating]]
            total_w = float(weights.sum())
            if total_w <= 0:
                continue
            predicted = float((nbr_ratings.loc[has_rating] * weights).sum() / total_w)
            rows.append(
                {
                    "talk_id": talk_id,
                    "predicted_rating": predicted,
                    "cf_score_norm": float(np.clip((predicted - 1.0) / 4.0, 0.0, 1.0)),
                }
            )

        if not rows:
            return pd.DataFrame(columns=[*DISPLAY_COLUMNS, "predicted_rating", "cf_score_norm"])

        result = pd.DataFrame(rows).merge(self._talk_meta, on="talk_id", how="left")
        result = result.sort_values("predicted_rating", ascending=False).reset_index(drop=True)
        if top_n is not None:
            return result.head(int(top_n)).reset_index(drop=True)
        return result[[*DISPLAY_COLUMNS, "predicted_rating", "cf_score_norm"]]

    def _build_custom_profile_and_cf(
        self,
        interests: list[str] | None,
        custom_ratings: Mapping[str, int | float] | None,
        n_neighbors: int,
    ) -> tuple[np.ndarray, pd.DataFrame, set[str]]:
        """Build a TF-IDF vector and optional CF scores from a custom user's interests/ratings."""
        rated_ids: set[str] = set()
        profile_vec = np.zeros(self.tfidf_matrix.shape[1], dtype=float)

        clean_ratings = {
            tid: float(r)
            for tid, r in (custom_ratings or {}).items()
            if tid in self.talk_id_to_index and 1.0 <= float(r) <= 5.0
        }
        if clean_ratings:
            rated_ids.update(clean_ratings.keys())
            pos_items = [(tid, r) for tid, r in clean_ratings.items() if r >= 3.5]
            if not pos_items:
                pos_items = list(clean_ratings.items())
            seed_indices = [self.talk_id_to_index[tid] for tid, _ in pos_items]
            seed_weights = np.array([max(r - 2.5, 0.5) for _, r in pos_items], dtype=float)
            rating_vec = np.asarray(self.tfidf_matrix[seed_indices].T @ seed_weights).ravel()
            r_norm = float(np.linalg.norm(rating_vec))
            if r_norm > 0:
                profile_vec += rating_vec / r_norm

        clean_interests = [str(item).strip() for item in (interests or []) if str(item).strip()]
        if clean_interests:
            interest_vec = self.vectorizer.transform([" ".join(clean_interests)]).toarray().ravel()
            i_norm = float(np.linalg.norm(interest_vec))
            if i_norm > 0:
                profile_vec += 0.8 * (interest_vec / i_norm)

        p_norm = float(np.linalg.norm(profile_vec))
        if p_norm > 0:
            profile_vec = profile_vec / p_norm

        # Compute dynamic CF predictions if any rated talk overlaps the 100-talk interaction matrix.
        cf_rows: list[dict] = []
        overlap_talks = [tid for tid in clean_ratings if tid in self.user_item_matrix.columns]
        if overlap_talks:
            custom_vector = pd.Series(0.0, index=self.user_item_matrix.columns)
            for tid in overlap_talks:
                custom_vector[tid] = clean_ratings[tid]
            sims = cosine_similarity(
                custom_vector.to_numpy().reshape(1, -1), self.user_item_matrix.to_numpy()
            ).ravel()
            nbr_series = pd.Series(sims, index=self.user_item_matrix.index).sort_values(
                ascending=False
            ).head(int(n_neighbors))
            if float(nbr_series.sum()) > 0:
                for tid in self.user_item_matrix.columns:
                    if tid in rated_ids:
                        continue
                    nbr_ratings = self.user_item_matrix.loc[nbr_series.index, tid]
                    has_rating = nbr_ratings > 0
                    if not has_rating.any():
                        continue
                    weights = nbr_series.loc[has_rating.index[has_rating]]
                    total_w = float(weights.sum())
                    if total_w <= 0:
                        continue
                    pred = float((nbr_ratings.loc[has_rating] * weights).sum() / total_w)
                    cf_rows.append(
                        {
                            "talk_id": tid,
                            "predicted_rating": pred,
                            "cf_score_norm": float(np.clip((pred - 1.0) / 4.0, 0.0, 1.0)),
                        }
                    )

        cf_df = (
            pd.DataFrame(cf_rows)
            if cf_rows
            else pd.DataFrame(columns=["talk_id", "predicted_rating", "cf_score_norm"])
        )
        return profile_vec, cf_df, rated_ids

    def recommend_for_custom_user(
        self,
        interests: list[str] | None = None,
        custom_ratings: Mapping[str, int | float] | None = None,
        top_n: int = 5,
        content_weight: float = DEFAULT_CONTENT_WEIGHT,
        cf_weight: float = DEFAULT_CF_WEIGHT,
        n_neighbors: int = DEFAULT_N_NEIGHBORS,
    ) -> pd.DataFrame:
        """Generate recommendations for a custom/new user from chosen interests and/or ratings."""
        self._validate_top_n(top_n)
        self._validate_weights(content_weight, cf_weight)

        profile_vec, cf_df, rated_ids = self._build_custom_profile_and_cf(
            interests=interests,
            custom_ratings=custom_ratings,
            n_neighbors=n_neighbors,
        )
        if not np.any(profile_vec):
            raise ValueError(
                "Please select at least one interest topic or rate at least one TED Talk."
            )

        cb_df = self._score_content_from_profile(profile_vec, rated_ids, candidate_talk_ids=None)
        if cf_df.empty:
            merged = cb_df.copy()
            merged["predicted_rating"] = np.nan
            merged["cf_score_norm"] = 0.0
            merged["hybrid_score"] = merged["cb_score_norm"]
            merged["source"] = "Custom Interests / Ratings (Content)"
        else:
            merged = pd.merge(
                cb_df, cf_df, on="talk_id", how="outer"
            ).drop_duplicates(subset=["talk_id"], keep="first")
            merged["cb_score_norm"] = merged["cb_score_norm"].fillna(0.0)
            merged["cf_score_norm"] = merged["cf_score_norm"].fillna(0.0)
            merged["hybrid_score"] = (
                content_weight * merged["cb_score_norm"] + cf_weight * merged["cf_score_norm"]
            )
            merged["source"] = np.where(
                merged["predicted_rating"].notna(),
                "Custom Hybrid (Ratings + Peers)",
                "Custom Interests / Ratings (Content)",
            )

        ranked = (
            merged.sort_values(["hybrid_score", "cb_score_norm"], ascending=[False, False])
            .head(int(top_n))
            .reset_index(drop=True)
        )
        return ranked

    def recommend_hybrid(
        self,
        user_id: str | None = None,
        top_n: int = 5,
        content_weight: float = DEFAULT_CONTENT_WEIGHT,
        cf_weight: float = DEFAULT_CF_WEIGHT,
        n_neighbors: int = DEFAULT_N_NEIGHBORS,
        candidate_pool: str = "all",
        mode: str = "hybrid",
        fallback_title: str | None = None,
    ) -> pd.DataFrame:
        """Generate deduplicated, ranked recommendations using hybrid, content, or CF mode."""
        self._validate_top_n(top_n)
        if mode not in {"hybrid", "content", "collaborative"}:
            raise ValueError("mode must be 'hybrid', 'content', or 'collaborative'.")
        if candidate_pool not in {"all", "interaction_catalog"}:
            raise ValueError("candidate_pool must be 'all' or 'interaction_catalog'.")

        if mode == "content":
            content_weight, cf_weight = 1.0, 0.0
        elif mode == "collaborative":
            content_weight, cf_weight = 0.0, 1.0
        else:
            self._validate_weights(content_weight, cf_weight)

        # Cold-start fallback when user_id is missing or unknown
        if not isinstance(user_id, str) or user_id.strip() not in self.user_item_matrix.index:
            if fallback_title:
                fb = self.recommend_by_title(fallback_title, top_n=int(top_n)).rename(
                    columns={"similarity_score": "cb_score_norm"}
                )
                fb["cf_score_norm"] = 0.0
                fb["predicted_rating"] = np.nan
                fb["hybrid_score"] = fb["cb_score_norm"]
                fb["source"] = "Cold-Start Content Fallback"
                return fb
            return self.get_popular_talks(top_n=int(top_n))

        clean_uid = user_id.strip()
        candidate_ids = self.cf_catalog_ids if candidate_pool == "interaction_catalog" else None
        rated_ids = set(
            self.interactions_df.loc[self.interactions_df["user_id"] == clean_uid, "talk_id"]
        )

        if mode == "content":
            cb_only = self.recommend_content_for_user(
                clean_uid, top_n=int(top_n), candidate_talk_ids=candidate_ids
            ).copy()
            cb_only["predicted_rating"] = np.nan
            cb_only["cf_score_norm"] = 0.0
            cb_only["hybrid_score"] = cb_only["cb_score_norm"]
            cb_only["source"] = "Content-Based Only"
            return cb_only.reset_index(drop=True)

        if mode == "collaborative":
            cf_only = self.recommend_collaborative_for_user(
                clean_uid, top_n=int(top_n), n_neighbors=int(n_neighbors)
            ).copy()
            cf_only["cb_score_norm"] = 0.0
            cf_only["hybrid_score"] = cf_only["cf_score_norm"]
            cf_only["source"] = "Collaborative Filtering Only"
            return cf_only.reset_index(drop=True)

        cb_df = self.recommend_content_for_user(
            clean_uid, top_n=None, candidate_talk_ids=candidate_ids
        )
        cf_df = self.recommend_collaborative_for_user(
            clean_uid, top_n=None, n_neighbors=int(n_neighbors)
        )

        merged = pd.merge(
            cb_df[[*DISPLAY_COLUMNS, "cb_score_raw", "cb_score_norm"]],
            cf_df[["talk_id", "predicted_rating", "cf_score_norm"]],
            on="talk_id",
            how="outer",
        ).drop_duplicates(subset=["talk_id"], keep="first")

        if merged["title"].isna().any():
            merged = merged.drop(columns=[c for c in DISPLAY_COLUMNS if c != "talk_id"]).merge(
                self._talk_meta, on="talk_id", how="left"
            )

        merged = merged.loc[~merged["talk_id"].isin(rated_ids)].copy()
        merged["cb_score_norm"] = merged["cb_score_norm"].fillna(0.0)
        merged["cf_score_norm"] = merged["cf_score_norm"].fillna(0.0)
        merged["hybrid_score"] = (
            content_weight * merged["cb_score_norm"] + cf_weight * merged["cf_score_norm"]
        )
        merged["source"] = np.where(
            merged["predicted_rating"].notna() & (merged["cb_score_norm"] > 0),
            "Both (CB + CF)",
            np.where(merged["predicted_rating"].notna(), "CF Only", "CB Only"),
        )

        ranked = (
            merged.sort_values(["hybrid_score", "cb_score_norm"], ascending=[False, False])
            .head(int(top_n))
            .reset_index(drop=True)
        )
        return ranked


def load_recommender(project_dir: Path | None = None) -> TedHybridRecommender:
    """Convenience loader for scripts, tests, and Streamlit."""
    return TedHybridRecommender.from_project_dir(project_dir=project_dir)
