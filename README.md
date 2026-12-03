# TEDRecs – Personalized TED Talks Recommendation System

## 1. Project Overview

TEDRecs is a personalized TED Talks recommendation system developed using Python and Machine Learning.

The system helps users discover TED Talks based on their interests, selected talks, and ratings. It combines content-based filtering and collaborative filtering to generate relevant recommendations through a hybrid recommendation approach.

## 2. Project Objectives

- Help users discover interesting TED Talks.
- Recommend talks based on content similarity.
- Provide personalized recommendations using user ratings.
- Combine multiple recommendation techniques through a hybrid model.
- Develop an interactive web application using Streamlit.

## 3. Key Features

- **TED Talk Search:** Search and select TED Talks.
- **Similar Talk Recommendations:** Discover talks with similar content.
- **Topic-Based Discovery:** Explore talks by topics such as Psychology, Technology, Leadership, Creativity, and Science.
- **Content-Based Filtering:** Recommend talks based on content similarity.
- **Collaborative Filtering:** Generate recommendations using user interaction patterns.
- **Hybrid Recommendations:** Combine content-based and collaborative scores.
- **User Ratings:** Submit ratings and view rating history.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- TF-IDF Vectorization
- Cosine Similarity
- Machine Learning Recommendation Techniques

## 5. Recommendation Methodology

### Content-Based Filtering

TF-IDF vectorization converts TED Talk text into numerical feature vectors. Cosine similarity measures how similar the talks are and helps recommend related content.

### Collaborative Filtering

A user-item interaction matrix is created using user ratings. User similarity is calculated using cosine similarity to identify patterns in user preferences and predict ratings for unseen talks.

### Hybrid Recommendation

The hybrid model combines content-based and collaborative recommendation scores using equal weights:

- Content-based weight: 50%
- Collaborative weight: 50%

This approach combines content similarity with user preference patterns.

## 6. Dataset

The project uses a TED Talks dataset containing approximately 4,005 talks.

The project also includes interaction data for recommendation model development and a separate file for ratings submitted through the application.

## 7. Project Structure

```text
ted-talks-recommender/
│
├── app.py
├── recommendation.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── processed/
│   │   └── ted_talks_cleaned.csv
│   │
│   └── interaction/
│       ├── user_interactions.csv
│       └── user_ratings.csv
│
└── screenshots/
    ├── 01_home.png
    ├── 02_similar_talks.png
    ├── 03_topic_discovery.png
    ├── 04_recommendations.png
    └── 05_rating_history.png
```

## 8. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM.git
```

### Step 2: Navigate to the project directory

```bash
cd TED-TALK-RECOMMENDATION-SYSTEM
```

### Step 3: Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 9. Application Screenshots

The `screenshots` folder contains visual demonstrations of the application, including the home page, similar talk recommendations, topic discovery, recommendation results, and rating history.

## 10. Conclusion

TEDRecs demonstrates how machine learning recommendation techniques can be combined to improve content discovery and personalization. The application provides an interactive platform for exploring TED Talks and receiving recommendations based on content similarity and user preferences.
