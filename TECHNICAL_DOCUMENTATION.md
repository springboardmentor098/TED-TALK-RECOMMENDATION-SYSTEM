# Technical Documentation
## Personalized TED Talks Recommendation System Using Machine Learning

### 1. Introduction

The Personalized TED Talks Recommendation System is a machine learning application developed to recommend relevant TED Talks based on talk content and user preferences.

The system uses Natural Language Processing and recommendation algorithms to generate personalized suggestions through an interactive Streamlit dashboard.

### 2. Dataset Description

The project uses the TED Ultimate Dataset collected from Kaggle.

- Total TED Talks: 4,005
- Raw dataset: `data/raw/ted_talks.csv`
- Processed dataset: `data/processed/ted_talks_cleaned.csv`
- Interaction dataset: `data/interaction/user_interactions.csv`

The dataset contains information such as talk titles, descriptions, topics, and transcripts.

### 3. Data Preprocessing

The dataset is prepared for recommendation by:

- Handling missing values.
- Checking duplicate records.
- Cleaning text data.
- Combining relevant text fields.
- Preparing textual features for model development.

### 4. Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) is used to convert textual information into numerical feature vectors.

The feature extraction process helps identify important words in TED Talk content.

The TF-IDF matrix contains 4,005 TED Talk records and 10,000 features.

### 5. Recommendation Models

#### 5.1 Content-Based Recommendation

The content-based recommendation model uses TF-IDF vectors and cosine similarity.

Cosine similarity measures how similar two TED Talks are based on their textual features.

The system recommends talks with higher similarity scores to the selected talk.

#### 5.2 User-Based Collaborative Filtering

The collaborative filtering model uses user ratings to identify similarities between users.

A user-item interaction matrix is created from the ratings.

User similarity is calculated to predict ratings for talks that users have not rated and generate recommendations.

#### 5.3 Hybrid Recommendation

The hybrid recommendation model combines content-based and collaborative filtering scores.

The combined scores are used to rank TED Talks and generate personalized recommendations.

### 6. User Interaction System

The application allows users to enter a username and rate TED Talks.

- Existing users can continue with their saved ratings.
- New users can create a profile.
- User ratings are stored in `data/interaction/user_interactions.csv`.
- Ratings are used to generate personalized recommendations.

### 7. Streamlit Application

The project uses Streamlit to provide an interactive dashboard.

The dashboard supports:

- TED Talk search.
- Content-Based recommendations.
- User Preferences recommendations.
- Hybrid recommendations.
- User rating functionality.
- Personalized recommendation display.

### 8. Testing and Validation

The application was tested for:

- Existing and new user functionality.
- Recommendation generation using all three approaches.
- Search functionality.
- Empty and invalid username handling.
- User rating storage.
- Integration between Streamlit and recommendation models.

### 9. Application Execution

Activate the project's virtual environment and install the required packages.

Run the application using:

```powershell
streamlit run app.py
```

The Streamlit dashboard opens at the local URL displayed in the terminal.

### 10. Conclusion

The project successfully combines content-based filtering, user-based collaborative filtering, and hybrid recommendation techniques to recommend TED Talks.

The Streamlit dashboard provides an interactive interface for users to explore talks, submit ratings, and receive personalized recommendations.
