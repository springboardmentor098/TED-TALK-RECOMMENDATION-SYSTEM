# TED-TALK-RECOMMENDATION-SYSTEM

## 1. Project Overview
The TED Talks Recommendation System is a recommendation application that helps users discover relevant TED Talks based on their interests and preferences.

The project combines Content-Based Filtering and Collaborative Filtering using a Hybrid Recommendation Model.

## 2. Project Objectives
- Explore and preprocess TED Talks datasets.
- Implement TF-IDF vectorization.
- Build a content-based recommendation model.
- Build a collaborative filtering model.
- Develop a hybrid recommendation model.
- Evaluate recommendation performance.
- Build an interactive Streamlit application.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Collaborative Filtering
- Streamlit
- Git and GitHub

## 4. Recommendation Techniques

### Content-Based Filtering
Recommends TED Talks based on similarities in their content.

### Collaborative Filtering
Recommends TED Talks based on user interactions and preferences.

### Hybrid Recommendation
Combines content-based and collaborative filtering scores to generate recommendations.

## 5. Project Structure
- app.py – Main Streamlit application
- src/ – Recommendation model implementation
- data/ – Raw, processed and interaction datasets
- notebooks/ – Project development notebooks
- reports/ – Task observation reports
- Task12_Screenshots/ – Final testing screenshots
- requirements.txt – Required Python packages

## 6. Installation

Clone the repository:

    git clone YOUR_GITHUB_REPOSITORY_URL

Navigate into the project:

    cd TED-Talks

Install dependencies:

    pip install -r requirements.txt

## 7. Run the Application

    python -m streamlit run app.py

Open the local URL displayed in the terminal.

## 8. Project Outcome
An interactive TED Talks recommendation system that provides recommendations using content-based, collaborative and hybrid filtering approaches.
