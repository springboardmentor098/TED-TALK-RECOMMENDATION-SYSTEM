# ============================================================
# TED TALKS RECOMMENDATION SYSTEM
# Task 11 - Streamlit Application
# Hybrid Recommendation Model
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import hashlib
import secrets
import hmac
import json
import re
import html

from pathlib import Path
from datetime import datetime
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)


# ============================================================
# 1B. SIMPLE STYLING & SUBTLE ANIMATIONS
# ============================================================

def apply_custom_theme():
    """
    Professional TED-red theme with subtle animations.
    Uses translucent colours so it looks right in BOTH light and dark mode.
    """
    st.markdown(
        """
        <style>
            :root {
                --ted-red: #E62B1E;
                --ted-red-dark: #B81D13;
                --ted-coral: #FF7A59;
                --ted-teal: #0FA3B1;
                --ted-border: rgba(128, 128, 128, 0.28);
                --ted-soft: rgba(128, 128, 128, 0.07);
                --ted-shadow: 0 8px 22px rgba(230, 43, 30, 0.16);
            }

            /* ---------- Keyframes ---------- */
            @keyframes tedFadeUp {
                from { opacity: 0; transform: translateY(10px); }
                to   { opacity: 1; transform: translateY(0); }
            }
            @keyframes tedSlideIn {
                from { opacity: 0; transform: translateX(-12px); }
                to   { opacity: 1; transform: translateX(0); }
            }
            @keyframes tedGrow {
                from { width: 0; }
                to   { width: 64px; }
            }
            @keyframes tedShimmer {
                0%   { background-position: 0% 50%; }
                100% { background-position: 200% 50%; }
            }

            /* ---------- Layout ---------- */
            .block-container {
                padding-top: 2.2rem;
                padding-bottom: 2.5rem;
                max-width: 1180px;
            }

            /* ---------- Headings ---------- */
            h1 {
                font-weight: 800 !important;
                letter-spacing: -0.03em;
                background: linear-gradient(90deg, #E62B1E, #FF7A59, #E62B1E);
                background-size: 200% auto;
                -webkit-background-clip: text;
                background-clip: text;
                -webkit-text-fill-color: transparent;
                animation: tedShimmer 6s linear infinite, tedFadeUp 0.5s ease both;
            }
            h1::after {
                content: "";
                display: block;
                width: 64px;
                height: 4px;
                margin-top: 10px;
                border-radius: 4px;
                background: linear-gradient(90deg, var(--ted-red), var(--ted-teal));
                animation: tedGrow 0.8s ease both;
            }
            h2, h3 { letter-spacing: -0.02em; font-weight: 700; }

            /* ---------- Stat pills under the title ---------- */
            .ted-pills { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 12px; }
            .ted-pill {
                display: inline-block;
                padding: 4px 12px;
                font-size: 0.82rem;
                font-weight: 600;
                border-radius: 999px;
                border: 1px solid var(--ted-border);
                background: var(--ted-soft);
                animation: tedFadeUp 0.5s ease both;
            }
            .ted-pill.red   { color: var(--ted-red);  border-color: rgba(230,43,30,.45); background: rgba(230,43,30,.08); }
            .ted-pill.teal  { color: var(--ted-teal); border-color: rgba(15,163,177,.45); background: rgba(15,163,177,.08); }
            .ted-pill:nth-child(2) { animation-delay: 0.08s; }
            .ted-pill:nth-child(3) { animation-delay: 0.16s; }

            /* ---------- Sidebar ---------- */
            [data-testid="stSidebar"] {
                border-right: 1px solid var(--ted-border);
                background-image: linear-gradient(180deg, rgba(230,43,30,0.07), rgba(15,163,177,0.05));
            }
            [data-testid="stSidebar"] label[data-baseweb="radio"] {
                padding: 6px 10px;
                border-radius: 8px;
                transition: background-color 0.2s ease, transform 0.2s ease;
            }
            [data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
                background-color: rgba(230, 43, 30, 0.10);
                transform: translateX(3px);
            }

            /* ---------- Cards (bordered containers) ---------- */
            [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .talk-title) {
                animation: tedFadeUp 0.45s ease both;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                border: 1px solid var(--ted-border) !important;
                border-radius: 12px !important;
                background: var(--ted-soft);
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            }
            [data-testid="stVerticalBlockBorderWrapper"]:has(.talk-title):hover {
                transform: translateY(-3px);
                border-color: rgba(230, 43, 30, 0.55) !important;
                box-shadow: var(--ted-shadow);
            }
            .talk-title {
                display: flex;
                align-items: center;
                gap: 12px;
                font-size: 1.25rem;
                font-weight: 700;
                line-height: 1.3;
                margin-bottom: 6px;
            }
            .rank-badge {
                flex: 0 0 auto;
                width: 34px;
                height: 34px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                border-radius: 50%;
                color: #fff;
                font-size: 0.95rem;
                font-weight: 800;
                background: linear-gradient(135deg, var(--ted-red), var(--ted-coral));
                box-shadow: 0 3px 8px rgba(230, 43, 30, 0.35);
            }
            .score-pill {
                display: inline-block;
                margin: 2px 0 8px;
                padding: 3px 12px;
                font-size: 0.8rem;
                font-weight: 700;
                color: var(--ted-teal);
                border: 1px solid rgba(15,163,177,.5);
                background: rgba(15,163,177,.10);
                border-radius: 999px;
            }

            /* ---------- Buttons ---------- */
            .stButton > button,
            [data-testid="stFormSubmitButton"] > button,
            .stLinkButton > a {
                border-radius: 10px !important;
                font-weight: 600 !important;
                transition: transform 0.15s ease, box-shadow 0.2s ease,
                            background-color 0.2s ease, border-color 0.2s ease;
            }
            .stButton > button:hover,
            [data-testid="stFormSubmitButton"] > button:hover,
            .stLinkButton > a:hover {
                transform: translateY(-2px);
                border-color: var(--ted-red) !important;
                box-shadow: var(--ted-shadow);
            }
            .stButton > button:active,
            [data-testid="stFormSubmitButton"] > button:active {
                transform: translateY(0) scale(0.98);
            }
            .stButton > button[kind="primary"],
            [data-testid="stFormSubmitButton"] > button[kind="primary"] {
                background: linear-gradient(135deg, var(--ted-red), var(--ted-red-dark)) !important;
                border: none !important;
                color: #FFFFFF !important;
            }
            .stButton > button[kind="primary"]:hover,
            [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
                background: linear-gradient(135deg, #FF3B2C, var(--ted-red)) !important;
            }
            .stLinkButton > a {
                border: 1px solid var(--ted-teal) !important;
                color: var(--ted-teal) !important;
            }
            .stLinkButton > a:hover {
                background: rgba(15, 163, 177, 0.12) !important;
                border-color: var(--ted-teal) !important;
            }

            /* ---------- Inputs ---------- */
            [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
                border-radius: 10px !important;
                transition: box-shadow 0.2s ease, border-color 0.2s ease;
            }
            [data-baseweb="input"]:focus-within,
            [data-baseweb="select"] > div:focus-within {
                border-color: var(--ted-red) !important;
                box-shadow: 0 0 0 3px rgba(230, 43, 30, 0.18);
            }
            [data-baseweb="tag"] {
                background-color: rgba(230, 43, 30, 0.15) !important;
                border-radius: 999px !important;
            }
            div[role="slider"] { background-color: var(--ted-red) !important; }

            /* ---------- Alerts ---------- */
            [data-testid="stAlert"] {
                border-radius: 10px;
                border-left: 5px solid var(--ted-teal);
                animation: tedSlideIn 0.4s ease both;
            }

            /* ---------- Expanders, tables, misc ---------- */
            [data-testid="stExpander"] {
                border-radius: 10px !important;
                border: 1px solid var(--ted-border) !important;
                transition: border-color 0.2s ease;
            }
            [data-testid="stExpander"]:hover { border-color: rgba(230, 43, 30, 0.5) !important; }
            [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
            [data-testid="stCaptionContainer"] { opacity: 0.8; }
            hr { border-color: var(--ted-border); }
            h2, h3 {
                animation: tedFadeUp 0.4s ease both;
            }

            /* ---------- Accessibility ---------- */
            @media (prefers-reduced-motion: reduce) {
                *, *::before, *::after {
                    animation: none !important;
                    transition: none !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True
    )

apply_custom_theme()


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
INTERACTION_DIR = DATA_DIR / "interaction"

TALKS_PATH = PROCESSED_DIR / "ted_talks_cleaned.csv"
INTERACTIONS_PATH = INTERACTION_DIR / "user_interactions.csv"
ACCOUNTS_PATH = INTERACTION_DIR / "user_accounts.csv"
PROFILES_PATH = INTERACTION_DIR / "user_profiles.csv"

INTERACTION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. CONSTANTS
# ============================================================

INTEREST_OPTIONS = [
    "Technology",
    "Science",
    "Psychology",
    "Education",
    "Motivation",
    "Health",
    "Business",
    "Artificial Intelligence",
    "Innovation",
    "Environment",
    "Leadership",
    "Communication",
    "Creativity",
    "Personal Development",
    "Social Issues"
]

# These are the default weights.
# Replace them with the best weights obtained in Notebook 10
# if your evaluation selected a different configuration.
CONTENT_WEIGHT = 0.5
COLLABORATIVE_WEIGHT = 0.5

PASSWORD_ITERATIONS = 200000

ACCOUNT_COLUMNS = [
    "user_id", "username", "password_salt",
    "password_hash", "created_at"
]

PROFILE_COLUMNS = [
    "user_id", "interests", "selected_talk_id", "updated_at"
]

INTERACTION_COLUMNS = [
    "user_id", "talk_id", "rating",
    "liked", "disliked", "watched", "saved"
]


# ============================================================
# 4. INITIALIZE AND MIGRATE CSV FILES
# ============================================================

def initialize_csv_files():
    """Create the application CSV files if they do not exist."""

    if not ACCOUNTS_PATH.exists():
        pd.DataFrame(columns=ACCOUNT_COLUMNS).to_csv(
            ACCOUNTS_PATH, index=False
        )

    if not PROFILES_PATH.exists():
        pd.DataFrame(columns=PROFILE_COLUMNS).to_csv(
            PROFILES_PATH, index=False
        )

    if not INTERACTIONS_PATH.exists():
        pd.DataFrame(columns=INTERACTION_COLUMNS).to_csv(
            INTERACTIONS_PATH, index=False
        )

    # Migrate older profile files without deleting existing data.
    profiles = read_csv_safely(PROFILES_PATH, PROFILE_COLUMNS)
    for column in PROFILE_COLUMNS:
        if column not in profiles.columns:
            profiles[column] = ""
    profiles = profiles[PROFILE_COLUMNS]
    profiles.to_csv(PROFILES_PATH, index=False)

    # Add any newer interaction columns to an older interaction file.
    interactions = read_csv_safely(
        INTERACTIONS_PATH, INTERACTION_COLUMNS
    )
    for column in INTERACTION_COLUMNS:
        if column not in interactions.columns:
            if column in ["liked", "disliked", "watched", "saved"]:
                interactions[column] = False
            else:
                interactions[column] = ""
    interactions.to_csv(INTERACTIONS_PATH, index=False)


def read_csv_safely(path, columns):
    """Read a CSV safely, including a newly created empty CSV."""

    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame(columns=columns)


initialize_csv_files()


# ============================================================
# 5. PASSWORD HASHING
# ============================================================

def hash_password(password, salt=None):
    """Hash a password using PBKDF2 and a random salt."""

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PASSWORD_ITERATIONS
    ).hex()

    return salt, password_hash


def verify_password(password, salt, stored_hash):
    """Check whether an entered password matches the stored hash."""

    _, entered_hash = hash_password(password, salt)
    return hmac.compare_digest(entered_hash, stored_hash)


# ============================================================
# 6. LOAD SAVED MACHINE LEARNING MODELS
# ============================================================

@st.cache_resource
def load_models():
    """
    Load the saved models from Notebook 4 and Notebook 8.

    The saved talk catalog and cleaned dataset must have the same
    row order that was used when T001, T002, ... were created.
    """

    required_files = [
        MODEL_DIR / "tfidf_vectorizer.joblib",
        MODEL_DIR / "tfidf_matrix.joblib",
        MODEL_DIR / "user_item_matrix.joblib",
        MODEL_DIR / "user_similarity_df.joblib",
        MODEL_DIR / "talk_catalog.csv",
        TALKS_PATH
    ]

    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "The following required files are missing:\n"
            + "\n".join(missing_files)
        )

    vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.joblib"
    )

    tfidf_matrix = joblib.load(
        MODEL_DIR / "tfidf_matrix.joblib"
    )

    saved_user_item_matrix = joblib.load(
        MODEL_DIR / "user_item_matrix.joblib"
    )

    saved_user_similarity = joblib.load(
        MODEL_DIR / "user_similarity_df.joblib"
    )

    saved_catalog = pd.read_csv(
        MODEL_DIR / "talk_catalog.csv"
    ).reset_index(drop=True)

    cleaned_talks = pd.read_csv(
        TALKS_PATH
    ).reset_index(drop=True)

    if "talk_id" not in saved_catalog.columns:
        raise ValueError("talk_catalog.csv must contain a talk_id column.")

    if "title" not in saved_catalog.columns:
        raise ValueError("talk_catalog.csv must contain a title column.")

    number_of_talks = len(saved_catalog)

    if number_of_talks == 0:
        raise ValueError("The saved talk catalog is empty.")

    if len(cleaned_talks) != number_of_talks:
        raise ValueError(
            f"The cleaned dataset contains {len(cleaned_talks)} talks, but "
            f"talk_catalog.csv contains {number_of_talks}. Recreate "
            "models/talk_catalog.csv from every row in "
            "data/processed/ted_talks_cleaned.csv, preserving row order."
        )

    if tfidf_matrix.shape[0] < number_of_talks:
        raise ValueError(
            "The TF-IDF matrix does not contain enough talk records."
        )

    # Recreate IDs using the same row order used in Notebook 7/8.
    talk_details = cleaned_talks.copy()
    expected_ids = [
        f"T{i + 1:03d}" for i in range(number_of_talks)
    ]

    if saved_catalog["talk_id"].astype(str).tolist() != expected_ids:
        raise ValueError(
            "Talk IDs in talk_catalog.csv do not match the expected order."
        )

    if (
        saved_catalog["title"].astype(str).tolist()
        != talk_details["title"].astype(str).tolist()
    ):
        raise ValueError(
            "Talk titles in talk_catalog.csv do not match the cleaned dataset "
            "order. Recreate talk_catalog.csv from all cleaned talks in the "
            "same row order."
        )

    talk_catalog = saved_catalog.copy()

    # Add useful display columns if they are not already in the catalog.
    display_columns = [
        "main_speaker", "description", "event", "views", "url"
    ]

    for column in display_columns:
        if column in talk_details.columns and column not in talk_catalog.columns:
            talk_catalog[column] = talk_details[column].values

    # Keep only the rows represented in the saved talk catalog.
    tfidf_matrix = tfidf_matrix[:number_of_talks]

    expected_columns = saved_catalog["talk_id"].astype(str).tolist()
    actual_columns = saved_user_item_matrix.columns.astype(str).tolist()
    if actual_columns != expected_columns:
        raise ValueError(
            "The saved user_item_matrix does not contain all catalogue talk "
            "IDs in the correct order. Rerun Notebook 8 using the full "
            "talk_catalog.csv, then save the expanded user-item matrix."
        )

    return (
        vectorizer,
        tfidf_matrix,
        talk_catalog,
        saved_user_item_matrix,
        saved_user_similarity
    )


# Load the saved artifacts once.
try:
    (
        vectorizer,
        tfidf_matrix,
        talk_catalog,
        saved_user_item_matrix,
        saved_user_similarity
    ) = load_models()

except Exception as error:
    st.error("The recommendation models could not be loaded.")
    st.write(
        "Check that Notebook 4 saved a TF-IDF matrix for the full cleaned "
        "dataset, Notebook 7 created IDs for the full talk catalogue, and "
        "Notebook 8 saved the expanded user-item matrix. Confirm that all "
        "required files are present."
    )
    st.code(str(error))
    st.stop()


TALK_IDS = talk_catalog["talk_id"].astype(str).tolist()

TALK_ID_TO_INDEX = {
    talk_id: index
    for index, talk_id in enumerate(TALK_IDS)
}

@st.cache_resource
def build_search_index(_catalog):
    """Pre-compute lower-case title/speaker text and display labels once."""
    titles = _catalog["title"].astype(str).str.casefold().tolist()
    if "main_speaker" in _catalog.columns:
        speakers = _catalog["main_speaker"].fillna("").astype(str).str.casefold().tolist()
    else:
        speakers = [""] * len(_catalog)

    labels = {}
    raw_titles = _catalog["title"].astype(str).tolist()
    if "main_speaker" in _catalog.columns:
        raw_speakers = _catalog["main_speaker"].tolist()
    else:
        raw_speakers = [None] * len(_catalog)

    for talk_id, title, speaker in zip(TALK_IDS, raw_titles, raw_speakers):
        if pd.isna(speaker) or not str(speaker).strip():
            speaker = "Unknown speaker"
        labels[talk_id] = f"{title} \u2014 {speaker} ({talk_id})"

    return titles, speakers, labels


SEARCH_TITLES, SEARCH_SPEAKERS, TALK_LABELS = build_search_index(talk_catalog)


def search_talk_ids(query, limit=100):
    """Search TED Talks by title or speaker and return stable talk IDs."""
    query = str(query).strip().casefold()

    if not query:
        return TALK_IDS[:limit]

    matches = []
    for talk_id, title, speaker in zip(TALK_IDS, SEARCH_TITLES, SEARCH_SPEAKERS):
        if query in title or query in speaker:
            matches.append(talk_id)
            if len(matches) >= limit:
                break

    return matches


def format_talk_option(talk_id):
    """Display title, speaker, and ID to distinguish duplicate titles."""
    return TALK_LABELS.get(str(talk_id), str(talk_id))


# Load the best weights selected during Notebook 10, when available.
weights_path = MODEL_DIR / "best_hybrid_weights.csv"
if weights_path.exists():
    try:
        weights_df = pd.read_csv(weights_path)
        required_weight_columns = {"content_weight", "collaborative_weight"}
        if not required_weight_columns.issubset(weights_df.columns) or weights_df.empty:
            raise ValueError(
                "The file must contain content_weight and collaborative_weight."
            )

        loaded_content_weight = float(weights_df.iloc[0]["content_weight"])
        loaded_collaborative_weight = float(
            weights_df.iloc[0]["collaborative_weight"]
        )
        weights_sum = loaded_content_weight + loaded_collaborative_weight

        if (
            loaded_content_weight < 0
            or loaded_collaborative_weight < 0
            or not np.isclose(weights_sum, 1.0, atol=1e-6)
        ):
            raise ValueError("Hybrid weights must be non-negative and sum to 1.")

        CONTENT_WEIGHT = loaded_content_weight
        COLLABORATIVE_WEIGHT = loaded_collaborative_weight
    except Exception as weight_error:
        st.warning(
            "Could not load the evaluated hybrid weights. Using fallback "
            "weights of 0.50 content and 0.50 collaborative. "
            f"Details: {weight_error}"
        )


# ============================================================
# 7. LOAD USER DATA
# ============================================================

def load_accounts():
    accounts = read_csv_safely(ACCOUNTS_PATH, ACCOUNT_COLUMNS)

    for column in ACCOUNT_COLUMNS:
        if column not in accounts.columns:
            accounts[column] = ""

    return accounts[ACCOUNT_COLUMNS]


def load_profiles():
    profiles = read_csv_safely(PROFILES_PATH, PROFILE_COLUMNS)

    for column in PROFILE_COLUMNS:
        if column not in profiles.columns:
            profiles[column] = ""

    return profiles[PROFILE_COLUMNS]


def load_interactions():
    """
    Load current interactions each time instead of caching them.
    This ensures that newly submitted ratings are used immediately.
    """

    interactions = read_csv_safely(
        INTERACTIONS_PATH, INTERACTION_COLUMNS
    )

    for column in INTERACTION_COLUMNS:
        if column not in interactions.columns:
            if column in ["liked", "disliked", "watched", "saved"]:
                interactions[column] = False
            else:
                interactions[column] = ""

    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["talk_id"] = interactions["talk_id"].astype(str)
    interactions["rating"] = pd.to_numeric(
        interactions["rating"], errors="coerce"
    )

    interactions = interactions.dropna(
        subset=["user_id", "talk_id", "rating"]
    )

    interactions = interactions[
        interactions["talk_id"].isin(TALK_IDS)
    ].copy()

    # If duplicate user-talk rows exist, use the latest row.
    interactions = interactions.drop_duplicates(
        subset=["user_id", "talk_id"],
        keep="last"
    ).reset_index(drop=True)

    return interactions


# ============================================================
# 8. GENERATE UNIQUE USER IDs
# ============================================================

def generate_user_id():
    """
    Generate a new ID after checking account IDs, profile IDs,
    and historical interaction IDs.

    Existing simulated users U001-U030 are included, so a new
    account normally starts at U031 if those IDs are present.
    """

    accounts = load_accounts()
    profiles = load_profiles()
    interactions = load_interactions()

    existing_ids = set()

    for dataframe in [accounts, profiles, interactions]:
        if "user_id" in dataframe.columns:
            existing_ids.update(
                dataframe["user_id"].dropna().astype(str).tolist()
            )

    maximum_number = 0

    for user_id in existing_ids:
        match = re.fullmatch(r"U(\d+)", str(user_id))
        if match:
            maximum_number = max(
                maximum_number, int(match.group(1))
            )

    return f"U{maximum_number + 1:03d}"


# ============================================================
# 9. SAVE OR UPDATE USER PROFILE
# ============================================================

def save_user_profile(user_id, interests, selected_talk_id=None):
    """Save the user's interests and selected starting TED Talk."""

    if not interests:
        raise ValueError("Please select at least one interest.")

    if selected_talk_id and selected_talk_id not in TALK_IDS:
        raise ValueError("Please select a valid TED Talk.")

    profiles = load_profiles()

    new_profile = pd.DataFrame([{
        "user_id": user_id,
        "interests": json.dumps(interests),
        "selected_talk_id": selected_talk_id or "",
        "updated_at": datetime.now().isoformat(timespec="seconds")
    }])

    profiles = profiles[profiles["user_id"] != user_id]
    profiles = pd.concat(
        [profiles, new_profile],
        ignore_index=True
    )

    profiles.to_csv(PROFILES_PATH, index=False)


def get_user_profile(user_id):
    profiles = load_profiles()
    matched = profiles[profiles["user_id"] == user_id]

    if matched.empty:
        return {
            "interests": [],
            "selected_talk_id": ""
        }

    row = matched.iloc[-1]

    try:
        interests = json.loads(row["interests"])
        if not isinstance(interests, list):
            interests = []
    except (ValueError, TypeError, json.JSONDecodeError):
        interests = []

    selected_talk_id = str(row["selected_talk_id"]).strip()

    return {
        "interests": interests,
        "selected_talk_id": selected_talk_id
    }


def get_user_interests(user_id):
    return get_user_profile(user_id)["interests"]


# ============================================================
# 10. REGISTER NEW USER
# ============================================================

def register_user(username, password, interests, selected_talk_id):
    """
    Create an account and save preferences.

    IMPORTANT:
    Registration does not ask the user to rate a talk.
    The user can rate a talk later, after watching it.
    """

    username = username.strip()

    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")

    if len(username) > 30:
        raise ValueError("Username cannot exceed 30 characters.")

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", username):
        raise ValueError(
            "Use only letters, numbers, dots, hyphens or underscores."
        )

    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")

    if not interests:
        raise ValueError("Please select at least one interest.")

    if selected_talk_id not in TALK_IDS:
        raise ValueError("Please select a valid TED Talk.")

    accounts = load_accounts()

    if not accounts.empty:
        existing_usernames = (
            accounts["username"].astype(str).str.lower().tolist()
        )

        if username.lower() in existing_usernames:
            raise ValueError(
                "This username is already registered. Choose another."
            )

    user_id = generate_user_id()
    salt, password_hash = hash_password(password)

    new_account = pd.DataFrame([{
        "user_id": user_id,
        "username": username,
        "password_salt": salt,
        "password_hash": password_hash,
        "created_at": datetime.now().isoformat(timespec="seconds")
    }])

    accounts = pd.concat(
        [accounts, new_account],
        ignore_index=True
    )
    accounts.to_csv(ACCOUNTS_PATH, index=False)

    save_user_profile(
        user_id,
        interests,
        selected_talk_id
    )

    return user_id


# ============================================================
# 11. LOGIN EXISTING USER
# ============================================================

def authenticate_user(username, password):
    accounts = load_accounts()

    if accounts.empty:
        return None

    matched = accounts[
        accounts["username"].astype(str).str.lower()
        == username.strip().lower()
    ]

    if matched.empty:
        return None

    account = matched.iloc[0]

    if verify_password(
        password,
        account["password_salt"],
        account["password_hash"]
    ):
        return account["user_id"]

    return None


# ============================================================
# 12. SAVE OR UPDATE A TED TALK RATING
# ============================================================

def save_user_interaction(
    user_id,
    talk_id,
    rating,
    saved=False
):
    """
    Save a rating after the user has watched the talk.

    watched=True means the user confirms they watched it.
    The application cannot independently verify video playback.
    """

    if talk_id not in TALK_IDS:
        raise ValueError("Invalid TED Talk ID.")

    if rating not in [1, 2, 3, 4, 5]:
        raise ValueError("Rating must be between 1 and 5.")

    interactions = load_interactions()

    existing = (
        (interactions["user_id"] == user_id)
        & (interactions["talk_id"] == talk_id)
    )

    new_values = {
        "user_id": user_id,
        "talk_id": talk_id,
        "rating": int(rating),
        "liked": bool(rating >= 4),
        "disliked": bool(rating <= 2),
        "watched": True,
        "saved": bool(saved)
    }

    if existing.any():
        for column, value in new_values.items():
            interactions.loc[existing, column] = value
    else:
        interactions = pd.concat(
            [interactions, pd.DataFrame([new_values])],
            ignore_index=True
        )

    interactions.to_csv(INTERACTIONS_PATH, index=False)


# ============================================================
# 13. BUILD A USER PREFERENCE VECTOR
# ============================================================

def get_user_preference_vector(
    user_id,
    interactions=None,
    profiles=None
):
    """
    Combine:
    1. User-selected interests.
    2. The starting TED Talk selected in the profile.
    3. TED Talks the user has rated.

    The vector uses the same TF-IDF feature space as Notebook 4.
    """

    if interactions is None:
        interactions = load_interactions()

    if profiles is None:
        profiles = load_profiles()

    number_of_features = tfidf_matrix.shape[1]

    user_vector = csr_matrix(
        (1, number_of_features),
        dtype=float
    )

    profile_rows = profiles[profiles["user_id"] == user_id]

    selected_talk_id = ""

    if not profile_rows.empty:
        profile_row = profile_rows.iloc[-1]

        try:
            interests = json.loads(profile_row["interests"])
            if not isinstance(interests, list):
                interests = []
        except (ValueError, TypeError, json.JSONDecodeError):
            interests = []

        selected_talk_id = str(
            profile_row["selected_talk_id"]
        ).strip()

        if interests:
            interest_vector = vectorizer.transform(
                [" ".join(interests)]
            )
            user_vector = user_vector + interest_vector

    user_ratings = interactions[
        interactions["user_id"] == user_id
    ]

    rated_talk_ids = set(user_ratings["talk_id"].tolist())

    # Use the selected talk as an initial preference until it is rated.
    # Once rated, its rating contributes below instead.
    if (
        selected_talk_id in TALK_ID_TO_INDEX
        and selected_talk_id not in rated_talk_ids
    ):
        selected_index = TALK_ID_TO_INDEX[selected_talk_id]
        user_vector = (
            user_vector + 0.75 * tfidf_matrix[selected_index]
        )

    # Add previously rated TED Talks.
    for _, row in user_ratings.iterrows():
        talk_id = row["talk_id"]

        if talk_id not in TALK_ID_TO_INDEX:
            continue

        rating = float(row["rating"])
        talk_index = TALK_ID_TO_INDEX[talk_id]
        talk_vector = tfidf_matrix[talk_index]

        # Ratings 4-5 add positive preference.
        # Rating 3 adds no positive or negative preference.
        # Ratings 1-2 reduce preference for similar content.
        rating_weight = (rating - 3) / 2

        user_vector = (
            user_vector + talk_vector * rating_weight
        )

    return user_vector


# ============================================================
# 14. FIND USERS WITH SIMILAR PREFERENCES
# ============================================================

def build_all_user_vectors(interactions, profiles):
    """
    Build the preference vector of every user in one sparse operation.

    Same logic as get_user_preference_vector(), but computed for all users
    at once instead of looping over users and rating rows.
    """

    users = sorted(
        set(interactions["user_id"].tolist())
        | set(profiles["user_id"].tolist())
    )
    user_index = {user: i for i, user in enumerate(users)}
    n_users = len(users)
    n_talks = len(TALK_IDS)
    n_features = tfidf_matrix.shape[1]

    if n_users == 0:
        return users, csr_matrix((0, n_features), dtype=float)

    # Interest text and starting talk per user (latest profile row).
    interest_texts = [""] * n_users
    seed_by_user = {}

    latest_profiles = profiles.drop_duplicates(subset=["user_id"], keep="last")
    for row in latest_profiles.itertuples(index=False):
        try:
            interests = json.loads(row.interests)
            if not isinstance(interests, list):
                interests = []
        except (ValueError, TypeError, json.JSONDecodeError):
            interests = []

        position = user_index[row.user_id]
        interest_texts[position] = " ".join(str(i) for i in interests)
        seed_by_user[position] = str(row.selected_talk_id).strip()

    interest_matrix = vectorizer.transform(interest_texts)

    # Rating weights: (rating - 3) / 2, as in the single-user version.
    rows, cols, vals = [], [], []
    rated = set()

    for row in interactions.itertuples(index=False):
        talk_position = TALK_ID_TO_INDEX.get(row.talk_id)
        if talk_position is None:
            continue
        user_position = user_index[row.user_id]
        rows.append(user_position)
        cols.append(talk_position)
        vals.append((float(row.rating) - 3) / 2)
        rated.add((user_position, talk_position))

    # Unrated starting talk counts with weight 0.75.
    for user_position, seed_id in seed_by_user.items():
        talk_position = TALK_ID_TO_INDEX.get(seed_id)
        if talk_position is not None and (user_position, talk_position) not in rated:
            rows.append(user_position)
            cols.append(talk_position)
            vals.append(0.75)

    weights = csr_matrix(
        (vals, (rows, cols)), shape=(n_users, n_talks), dtype=float
    )

    return users, csr_matrix(interest_matrix + weights @ tfidf_matrix)


def find_similar_users(user_id, interactions=None, profiles=None, user_vectors=None):
    """
    Dynamically calculate similarity using current profiles
    and ratings, including ratings submitted during this session.
    """

    empty = pd.DataFrame(columns=["user_id", "similarity"])

    if user_vectors is None:
        if interactions is None:
            interactions = load_interactions()
        if profiles is None:
            profiles = load_profiles()
        user_vectors = build_all_user_vectors(interactions, profiles)

    users, matrix = user_vectors

    if user_id not in users:
        return empty

    target_position = users.index(user_id)
    target_vector = matrix[target_position]

    if target_vector.nnz == 0:
        return empty

    similarities = cosine_similarity(target_vector, matrix).ravel()
    non_empty = np.diff(matrix.indptr) > 0

    result = pd.DataFrame({
        "user_id": users,
        "similarity": similarities
    })
    keep = non_empty & (similarities > 0)
    keep[target_position] = False
    result = result[keep]

    if result.empty:
        return result

    return result.sort_values(
        by="similarity",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# 15. GENERATE HYBRID RECOMMENDATIONS
# ============================================================

def generate_hybrid_recommendations(user_id, top_n=5):
    """
    Hybrid recommendation:
    - Content score: similarity between user preference vector
      and each TED Talk's TF-IDF vector.
    - Collaborative score: weighted average of ratings from
      the 10 most similar users.
    - Hybrid score: weighted combination of both scores.

    If no neighbor has rated a talk, content score is used
    as a fallback for that talk.
    """

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    interactions = load_interactions()
    profiles = load_profiles()

    user_vectors = build_all_user_vectors(interactions, profiles)
    users, matrix = user_vectors

    similar_users = find_similar_users(
        user_id, interactions, profiles, user_vectors
    )

    if user_id in users and matrix[users.index(user_id)].nnz > 0:
        content_scores = cosine_similarity(
            matrix[users.index(user_id)],
            tfidf_matrix
        ).flatten()
    else:
        content_scores = np.zeros(len(TALK_IDS))

    content_scores = np.clip(content_scores, 0, 1)

    # Talks to exclude: already rated, and the starting talk.
    excluded = np.zeros(len(TALK_IDS), dtype=bool)
    rated_talks = interactions.loc[
        interactions["user_id"] == user_id, "talk_id"
    ].tolist()
    for talk_id in rated_talks:
        if talk_id in TALK_ID_TO_INDEX:
            excluded[TALK_ID_TO_INDEX[talk_id]] = True

    selected_talk_id = get_user_profile(user_id)["selected_talk_id"]
    if selected_talk_id in TALK_ID_TO_INDEX:
        excluded[TALK_ID_TO_INDEX[selected_talk_id]] = True

    # Collaborative scores from the 10 closest neighbours (vectorised).
    n_talks = len(TALK_IDS)
    weighted_sum = np.zeros(n_talks)
    similarity_sum = np.zeros(n_talks)

    if not similar_users.empty:
        neighbours = similar_users.head(10)
        neighbour_index = {
            u: i for i, u in enumerate(neighbours["user_id"].tolist())
        }
        neighbour_sims = neighbours["similarity"].to_numpy(dtype=float)

        sub = interactions[interactions["user_id"].isin(neighbour_index)]
        if not sub.empty:
            rating_grid = np.full((len(neighbour_index), n_talks), np.nan)
            r_idx = sub["user_id"].map(neighbour_index).to_numpy()
            t_idx = sub["talk_id"].map(TALK_ID_TO_INDEX).to_numpy()
            rating_grid[r_idx, t_idx] = sub["rating"].to_numpy(dtype=float)

            has_rating = ~np.isnan(rating_grid)
            weighted_sum = (
                np.where(has_rating, rating_grid, 0.0) * neighbour_sims[:, None]
            ).sum(axis=0)
            similarity_sum = (
                has_rating * neighbour_sims[:, None]
            ).sum(axis=0)

    has_collab = similarity_sum > 0
    predicted_rating = np.full(n_talks, np.nan)
    predicted_rating[has_collab] = (
        weighted_sum[has_collab] / similarity_sum[has_collab]
    )
    collaborative_score = predicted_rating / 5.0

    hybrid_score = np.where(
        has_collab,
        CONTENT_WEIGHT * content_scores
        + COLLABORATIVE_WEIGHT * np.nan_to_num(collaborative_score),
        content_scores
    )

    recommendation_df = pd.DataFrame({
        "talk_id": TALK_IDS,
        "content_score": content_scores,
        "predicted_rating": predicted_rating,
        "collaborative_score": collaborative_score,
        "hybrid_score": hybrid_score
    })
    recommendation_df = recommendation_df[~excluded]

    if recommendation_df.empty:
        return recommendation_df, similar_users

    recommendation_df = recommendation_df.sort_values(
        by="hybrid_score",
        ascending=False
    ).head(top_n)

    recommendation_df = recommendation_df.merge(
        talk_catalog,
        on="talk_id",
        how="left"
    )

    return recommendation_df.reset_index(drop=True), similar_users


def _file_stamp(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_recommendations(user_id, top_n, profiles_stamp, interactions_stamp):
    return generate_hybrid_recommendations(user_id, top_n=top_n)


def get_recommendations_cached(user_id, top_n=5):
    """
    Reuse results until the profile or rating files change, so typing in a
    search box or switching pages does not recompute everything.
    """
    return _cached_recommendations(
        user_id,
        top_n,
        _file_stamp(PROFILES_PATH),
        _file_stamp(INTERACTIONS_PATH)
    )


# ============================================================
# 16. DISPLAY TED TALKS WITH WATCH LINKS AND RATING FORMS
# ============================================================

def display_talks_with_rating(recommendations, user_id):
    """
    Display each recommended talk with:
    - Title and speaker.
    - Description.
    - Watch link.
    - Rating form below the watch link.

    The user is asked to rate only after watching the talk.
    """

    if recommendations.empty:
        st.warning(
            "No recommendations are available yet. "
            "Try selecting more interests or a different starting talk."
        )
        return

    st.subheader("TED Talks Selected for You")
    st.write(
        "Open a talk using its watch link. After watching it, "
        "return to this page and submit your rating below that talk."
    )

    for rank, (_, talk) in enumerate(
        recommendations.iterrows(),
        start=1
    ):
        talk_id = str(talk["talk_id"])

        with st.container(border=True):
            st.markdown(
                f'<div class="talk-title"><span class="rank-badge">{rank}</span>'
                f'<span>{html.escape(str(talk["title"]))}</span></div>',
                unsafe_allow_html=True
            )

            speaker = talk.get("main_speaker", "Unknown")
            if pd.notna(speaker) and str(speaker).strip():
                st.write(f"**Speaker:** {speaker}")

            description = talk.get("description", "")
            if pd.notna(description) and str(description).strip():
                st.write(description)

            event = talk.get("event", "")
            if pd.notna(event) and str(event).strip():
                st.caption(f"Event: {event}")

            if "hybrid_score" in talk and pd.notna(talk["hybrid_score"]):
                st.markdown(
                    f'<span class="score-pill">Match score: '
                    f'{float(talk["hybrid_score"]):.0%}</span>',
                    unsafe_allow_html=True
                )

            url = talk.get("url", "")

            if (
                pd.notna(url)
                and str(url).strip().startswith(("https://", "http://"))
            ):
                st.link_button(
                    "▶ Watch TED Talk",
                    str(url).strip()
                )
            else:
                st.info("A watch link is not available for this talk.")

            st.markdown("**After watching this TED Talk, rate it here:**")

            with st.form(
                key=f"rating_form_{user_id}_{talk_id}"
            ):
                rating = st.slider(
                    "Your rating",
                    min_value=1,
                    max_value=5,
                    value=4,
                    help="1 = Not useful, 5 = Excellent"
                )

                saved = st.checkbox(
                    "Save this TED Talk to my saved list"
                )

                submitted = st.form_submit_button(
                    "Submit Rating",
                    type="primary"
                )

            if submitted:
                try:
                    save_user_interaction(
                        user_id,
                        talk_id,
                        rating,
                        saved
                    )

                    st.session_state.flash_message = (
                        f"Your rating for '{talk['title']}' was saved."
                    )
                    st.rerun()

                except Exception as error:
                    st.error(f"Could not save your rating: {error}")


# ============================================================
# 17. DISPLAY HYBRID RECOMMENDATIONS
# ============================================================

def display_recommendations(recommendations):
    if recommendations.empty:
        st.warning(
            "No recommendations are available yet. "
            "Rate some TED Talks or update your interests."
        )
        return

    for rank, (_, talk) in enumerate(
        recommendations.iterrows(),
        start=1
    ):
        with st.container(border=True):
            st.markdown(
                f'<div class="talk-title"><span class="rank-badge">{rank}</span>'
                f'<span>{html.escape(str(talk["title"]))}</span></div>',
                unsafe_allow_html=True
            )

            speaker = talk.get("main_speaker", "Unknown")
            if pd.notna(speaker) and str(speaker).strip():
                st.write(f"**Speaker:** {speaker}")

            description = talk.get("description", "")
            if pd.notna(description) and str(description).strip():
                st.write(description)

            st.markdown(
                f'<span class="score-pill">Hybrid score: '
                f'{float(talk["hybrid_score"]):.3f}</span>',
                unsafe_allow_html=True
            )

            url = talk.get("url", "")
            if (
                pd.notna(url)
                and str(url).strip().startswith(("https://", "http://"))
            ):
                st.link_button("▶ Watch TED Talk", str(url).strip())


# ============================================================
# 18. SESSION STATE
# ============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "username" not in st.session_state:
    st.session_state.username = None

if "page" not in st.session_state:
    st.session_state.page = "Discover TED Talks"

if "show_discover_results" not in st.session_state:
    st.session_state.show_discover_results = False

if "flash_message" not in st.session_state:
    st.session_state.flash_message = None


# ============================================================
# 19. APPLICATION HEADER
# ============================================================

st.title("TED Talks Recommendation System")
st.markdown(
    f"""
    <div class="ted-pills">
        <span class="ted-pill red">🎤 {len(talk_catalog):,} TED Talks</span>
      
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    """
    Discover talks matched to your interests and feedback. Recommendations
    combine talk-content similarity with preferences from similar users.
    """
)

if st.session_state.flash_message:
    st.success(st.session_state.flash_message)
    st.session_state.flash_message = None

st.divider()


# ============================================================
# 20. REGISTRATION AND LOGIN PAGE
# ============================================================

if not st.session_state.logged_in:

    st.subheader("Welcome!")

    account_choice = st.radio(
        "Choose an option",
        ["New User Registration", "Existing User Login"],
        horizontal=True
    )

    # --------------------------------------------------------
    # NEW USER REGISTRATION
    # --------------------------------------------------------

    if account_choice == "New User Registration":

        st.subheader("Create Your Account")

        st.info(
            "Register Below"
        )

        username = st.text_input(
            "Choose a username",
            max_chars=30,
            key="reg_username"
        )

        password = st.text_input(
            "Create a password",
            type="password",
            key="reg_password"
        )

        confirm_password = st.text_input(
            "Confirm password",
            type="password",
            key="reg_confirm_password"
        )

        st.markdown("### Select Your Interests")

        selected_interests = st.multiselect(
            "What topics interest you?",
            INTEREST_OPTIONS,
            placeholder="Choose one or more interests",
            key="reg_interests"
        )

        registration_search = st.text_input(
            "Search TED Talks by title or speaker",
            placeholder="Start typing a talk title or speaker name",
            key="registration_talk_search"
        )
        registration_talk_ids = search_talk_ids(registration_search)
        if not registration_talk_ids:
            st.warning("No TED Talks match that search. Try another title or speaker.")

        st.markdown("### Choose a Starting TED Talk")

        selected_talk_id = st.selectbox(
            "Select a starting TED Talk",
            options=registration_talk_ids,
            format_func=format_talk_option,
            disabled=not registration_talk_ids,
            key="registration_selected_talk_id"
        )

        register_button = st.button(
            "Register and Find TED Talks",
            type="primary"
        )

        if register_button:

            if password != confirm_password:
                st.error("Passwords do not match.")

            else:
                try:
                    if not selected_talk_id or selected_talk_id not in TALK_IDS:
                        raise ValueError(
                            "Please search for and select a valid TED Talk."
                        )

                    new_user_id = register_user(
                        username,
                        password,
                        selected_interests,
                        selected_talk_id
                    )

                    st.session_state.logged_in = True
                    st.session_state.user_id = new_user_id
                    st.session_state.username = username.strip()
                    st.session_state.page = "Discover TED Talks"
                    st.session_state.show_discover_results = True

                    st.session_state.flash_message = (
                        f"Registration successful! Your User ID is {new_user_id}. "
                        "You can now explore the TED Talks below."
                    )
                    st.rerun()

                except ValueError as error:
                    st.error(str(error))

                except Exception as error:
                    st.error("Unable to complete registration.")
                    st.code(str(error))

    # --------------------------------------------------------
    # EXISTING USER LOGIN
    # --------------------------------------------------------

    else:

        st.subheader("Login to Your Account")

        with st.form("login_form"):

            login_username = st.text_input("Username")

            login_password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Login",
                type="primary"
            )

        if login_button:

            user_id = authenticate_user(
                login_username,
                login_password
            )

            if user_id:
                st.session_state.logged_in = True
                st.session_state.user_id = user_id
                st.session_state.username = login_username.strip()
                st.session_state.page = "Discover TED Talks"

                profile = get_user_profile(user_id)
                st.session_state.show_discover_results = bool(
                    profile["interests"] or profile["selected_talk_id"]
                )

                st.session_state.flash_message = "Login successful!"
                st.rerun()

            else:
                st.error(
                    "Invalid username or password. Please check your details."
                )


# ============================================================
# 21. LOGGED-IN USER DASHBOARD
# ============================================================

else:

    current_user = st.session_state.user_id
    username = st.session_state.username

    st.success(
        f"Welcome, {username}! Your User ID: {current_user}"
    )

    pages = [
        "Discover TED Talks",
        "My Recommendations",
        "My Profile"
    ]

    if st.session_state.page not in pages:
        st.session_state.page = "Discover TED Talks"

    page = st.sidebar.radio(
        "Navigation",
        pages,
        key="page"
    )

    def logout_user():
        # Runs as a callback BEFORE the sidebar radio is created on the next
        # run, so it is allowed to reset st.session_state.page.
        st.session_state.logged_in = False
        st.session_state.user_id = None
        st.session_state.username = None
        st.session_state.show_discover_results = False
        st.session_state.page = "Discover TED Talks"

    st.sidebar.button("Logout", on_click=logout_user)

    # --------------------------------------------------------
    # DISCOVER TED TALKS
    # --------------------------------------------------------

    if page == "Discover TED Talks":

        st.header("Discover TED Talks")

        st.write(
            "Choose your interests and a TED Talk that you would like "
            "to use as a starting point. The system will find related talks."
        )

        current_profile = get_user_profile(current_user)
        current_interests = current_profile["interests"]
        current_seed_id = current_profile["selected_talk_id"]

        if current_seed_id not in TALK_ID_TO_INDEX:
            current_seed_id = TALK_IDS[0]

        default_interest_values = [
            item for item in current_interests
            if item in INTEREST_OPTIONS
        ]

        discovery_search = st.text_input(
            "Search TED Talks by title or speaker",
            placeholder="Start typing a talk title or speaker name",
            key="discover_talk_search"
        )
        discovery_talk_ids = search_talk_ids(discovery_search)
        if not discovery_search and current_seed_id not in discovery_talk_ids:
            discovery_talk_ids = [current_seed_id] + discovery_talk_ids
        if not discovery_talk_ids:
            st.warning("No TED Talks match that search. Try another title or speaker.")

        with st.form("discover_preferences_form"):

            updated_interests = st.multiselect(
                "Select or update your interests",
                INTEREST_OPTIONS,
                default=default_interest_values
            )

            selected_discovery_id = st.selectbox(
                "Choose a TED Talk as your starting point",
                options=discovery_talk_ids,
                format_func=format_talk_option,
                disabled=not discovery_talk_ids,
                key="discover_selected_talk_id"
            )

            find_talks_button = st.form_submit_button(
                "Find TED Talks",
                type="primary"
            )

        if find_talks_button:

            try:
                if not updated_interests:
                    raise ValueError(
                        "Please select at least one interest."
                    )

                if not selected_discovery_id or selected_discovery_id not in TALK_IDS:
                    raise ValueError(
                        "Please search for and select a valid TED Talk."
                    )

                save_user_profile(
                    current_user,
                    updated_interests,
                    selected_discovery_id
                )

                st.session_state.show_discover_results = True
                st.session_state.flash_message = (
                    "Your preferences have been updated."
                )
                st.rerun()

            except ValueError as error:
                st.error(str(error))

        if st.session_state.show_discover_results:

            st.divider()

            with st.spinner("Finding TED Talks based on your preferences..."):
                discover_recommendations, discover_similar_users = (
                    get_recommendations_cached(
                        current_user,
                        top_n=5
                    )
                )

            display_talks_with_rating(
                discover_recommendations,
                current_user
            )

            with st.expander("How are these talks selected?"):
                st.write(
                    "The content-based part compares your selected interests "
                    "and starting TED Talk with the text of other talks. "
                    "The collaborative part uses ratings from users with "
                    "similar preferences. The two scores are combined into "
                    "a hybrid score."
                )

    # --------------------------------------------------------
    # MY RECOMMENDATIONS
    # --------------------------------------------------------

    elif page == "My Recommendations":

        st.header("Your Personalized Recommendations")

        st.write(
            """
            These recommendations use your interests and previous ratings,
            together with the preferences of users who are similar to you.
            Talks you have already rated are excluded.
            """
        )

        top_n = st.selectbox(
            "Number of recommendations",
            [3, 5, 10],
            index=1
        )

        if st.button(
            "Generate My Recommendations",
            type="primary"
        ):

            with st.spinner(
                "Finding similar users and generating recommendations..."
            ):
                recommendations, similar_users = (
                    get_recommendations_cached(
                        current_user,
                        top_n=top_n
                    )
                )

            st.subheader("Your Recommended TED Talks")
            display_recommendations(recommendations)

            st.divider()

            with st.expander("View users with similar preferences"):
                if similar_users.empty:
                    st.info(
                        "No users with sufficiently similar preferences "
                        "were found yet. Your content-based preferences "
                        "are still used."
                    )
                else:
                    st.dataframe(
                        similar_users.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

    # --------------------------------------------------------
    # MY PROFILE
    # --------------------------------------------------------

    elif page == "My Profile":

        st.header("My Profile")

        st.write(f"**Username:** {username}")
        st.write(f"**User ID:** {current_user}")

        profile = get_user_profile(current_user)

        st.subheader("My Interests")

        if profile["interests"]:
            st.write(", ".join(profile["interests"]))
        else:
            st.info("You have not selected any interests yet.")

        st.subheader("My Starting TED Talk")

        seed_id = profile["selected_talk_id"]

        if seed_id in TALK_ID_TO_INDEX:
            seed_title = talk_catalog.loc[
                talk_catalog["talk_id"] == seed_id,
                "title"
            ].iloc[0]
            st.write(seed_title)
        else:
            st.write("No starting TED Talk selected.")

        st.divider()

        st.subheader("My Previous TED Talk Ratings")

        interactions = load_interactions()

        user_history = interactions[
            interactions["user_id"] == current_user
        ].merge(
            talk_catalog,
            on="talk_id",
            how="left"
        )

        if user_history.empty:
            st.info(
                "You have not rated any TED Talks yet. "
                "Visit Discover TED Talks, watch a talk and submit a rating."
            )
        else:
            history_columns = [
                column for column in [
                    "talk_id", "title", "rating",
                    "liked", "disliked", "watched", "saved"
                ]
                if column in user_history.columns
            ]

            history_display = user_history[history_columns].sort_values(
                by="rating",
                ascending=False
            )

            st.dataframe(
                history_display,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Saved TED Talks")

        if not user_history.empty and "saved" in user_history.columns:
            saved_values = (
                user_history["saved"]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )
            saved_talks = user_history[saved_values]

            if saved_talks.empty:
                st.info("You have not saved any TED Talks yet.")
            else:
                for _, saved_talk in saved_talks.iterrows():
                    st.write(
                        f"- **{saved_talk['title']}** "
                        f"({saved_talk['talk_id']})"
                    )


# ============================================================
# 22. FOOTER
# ============================================================

st.divider()

st.caption(
    "TED Talks Recommendation System"

)
