# Personalized TED Talks Recommendation System Using Machine Learning

A machine learning-based web application that recommends TED Talks according to users' interests, preferences, and previous interactions. The system combines Content-Based Filtering and Collaborative Filtering through a Hybrid Recommendation approach.

<p align="center">
  <a href="https://personalized-ted-talk-recommender.streamlit.app/">
    <strong>🚀 Try the Live Application</strong>
  </a>
</p>

## 1. Project Overview

The **Personalized TED Talks Recommendation System** is a machine learning-based application developed to help users discover TED Talks that match their interests.

The system combines:

- **Content-Based Filtering** – recommends talks based on their textual content.
- **Collaborative Filtering** – recommends talks using preferences and interactions from similar users.
- **Hybrid Recommendation** – combines both approaches to generate personalized recommendations.

Users can register, log in, search for TED Talks, select talks, provide ratings, like or dislike talks, save talks, and receive personalized recommendations.

The application is developed using Python, Scikit-learn, and Streamlit.

## 2. Problem Statement

TED provides a large collection of informative and educational talks covering various topics. However, users may find it difficult to discover talks that match their interests because of the large amount of available content.

Traditional browsing and searching methods do not always provide personalized recommendations based on individual preferences.

Therefore, this project aims to develop a personalized TED Talks recommendation system that analyzes talk information and user interactions to recommend relevant TED Talks.

## 3. Project Objectives

- Develop a personalized TED Talks recommendation system.
- Explore and preprocess the TED Talks dataset.
- Extract meaningful features from TED Talk information.
- Apply TF-IDF vectorization to convert textual information into numerical features.
- Implement Content-Based Filtering.
- Implement Collaborative Filtering using user-item interactions.
- Develop a Hybrid Recommendation System.
- Evaluate recommendation performance using appropriate evaluation metrics.
- Develop an interactive application using Streamlit.
- Store user information and interactions for personalized recommendations.

## 4. Live Application and Source Code

| Resource | Link |
|---|---|
| Live Streamlit Application | https://personalized-ted-talk-recommender.streamlit.app/ |
| GitHub Repository | https://github.com/vsambashivareddy2038/ted-talks-recommender |
| Development Branch | `samba-shiva-reddy` |

The application is deployed using **Streamlit Community Cloud**.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and recommendation algorithms |
| TF-IDF | Text feature extraction |
| Cosine Similarity | Measuring similarity between TED Talks and users |
| SciPy | Sparse matrix operations |
| Joblib | Saving and loading trained model files |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis visualizations |
| Streamlit | Web application development |
| Jupyter Notebook | Model development and experimentation |
| Git and GitHub | Version control and project management |

## 6. Dataset Description

The project uses two datasets:

### TED Talks Dataset

This dataset contains information about TED Talks, including:

- Title
- Description
- Tags
- Main Speaker
- Speaker Occupation
- Event
- Views
- URL

### TED Talks Transcripts Dataset

This dataset contains the transcripts of TED Talks.

The transcripts provide textual information that helps the recommendation system understand the content of each talk.

### Data Preprocessing

The datasets are explored, cleaned, and combined to create a processed dataset.

The cleaned dataset contains the following important columns:

- `title`
- `description`
- `tags`
- `main_speaker`
- `speaker_occupation`
- `event`
- `views`
- `url`
- `transcript`

The processed dataset contains **2,550 TED Talks**.

## 7. Project Workflow

The project follows these major stages:

1. Data Exploration
2. Exploratory Data Analysis and Data Quality Checking
3. Data Cleaning and Preprocessing
4. TF-IDF Vectorization
5. Content-Based Recommendation
6. Feature Selection and Evaluation
7. User Interaction Data Collection
8. Collaborative Filtering
9. Hybrid Recommendation System
10. Model Evaluation
11. Streamlit Application Development
12. Application Testing and Cloud Deployment

## 8. Recommendation Techniques

### 8.1 Content-Based Filtering

Content-Based Filtering recommends TED Talks that are similar to the talks selected or preferred by a user.

The system uses textual features such as:

- Talk title
- Description
- Tags
- Transcript

TF-IDF (Term Frequency-Inverse Document Frequency) converts the combined textual information into numerical feature vectors.

Cosine Similarity calculates the similarity between TED Talks. Talks with higher similarity scores are considered more relevant to the selected talk.

### 8.2 Collaborative Filtering

Collaborative Filtering recommends TED Talks based on the preferences and interactions of similar users.

The system uses interaction information such as:

- Ratings
- Likes
- Dislikes
- Watch history
- Saved or bookmarked talks

A User-Item Interaction Matrix is created, where:

- Rows represent users.
- Columns represent TED Talks.
- Values represent user ratings.
- Missing values represent talks that a user has not rated.

Cosine Similarity is used to calculate similarity between users. Recommendations are generated using the preferences of similar users.

### 8.3 Hybrid Recommendation System

The Hybrid Recommendation System combines Content-Based Filtering and Collaborative Filtering.

It uses both talk-content similarity and user-preference similarity to generate recommendations.

The general weighted combination is:

`Hybrid Score = (Content Weight × Content Score) + (Collaborative Weight × Collaborative Score)`

The weights are selected based on the model evaluation performed in Notebook 10.

If evaluated weights are available, the application loads them from:

`models/best_hybrid_weights.csv`

Otherwise, it uses fallback weights of 0.5 for Content-Based Filtering and 0.5 for Collaborative Filtering.

The application uses the Hybrid Recommendation approach as its primary recommendation method.

## 9. Model Evaluation

The recommendation models are evaluated using the following metrics:

### Precision@K

Precision@K measures the proportion of recommended items in the top K results that are relevant to the user.

`Precision@K = Relevant Recommended Items / Total Recommended Items`

### Recall@K

Recall@K measures the proportion of relevant items that are successfully recommended in the top K results.

`Recall@K = Relevant Recommended Items / Total Relevant Items`

### Feature Selection Experiment

During feature selection, different combinations of textual features were evaluated.

| Feature Combination | Precision@5 |
|---|---:|
| Title Only | 0.35 |
| Title + Tags | 0.64 |
| Title + Description + Tags | 0.64 |
| Title + Description + Transcript + Tags | 0.76 |

Based on this experiment, the combination of title, description, transcript, and tags was selected for the Content-Based Recommendation model.

**Note:** These are preliminary feature-selection experiment results. They should not be confused with the final evaluation results from Notebook 10.

The final model comparison and evaluation results are stored in the `reports/` directory.

## 10. Application Features

The Streamlit application provides the following features:

### User Registration

- New users can create accounts.
- Each registered user receives a unique User ID.
- Passwords are stored as hashes rather than plain text.

### User Login

- Existing registered users can log in.
- User information and previous interactions are used to personalize recommendations.

### TED Talk Search

- Search TED Talks by title.
- Search TED Talks by speaker name.
- Select a TED Talk from the available catalogue.

### User Interactions

Users can interact with TED Talks by:

- Giving ratings.
- Liking talks.
- Disliking talks.
- Saving or bookmarking talks.
- Recording watch history.

### Personalized Recommendations

- Recommendations are generated using the Hybrid Recommendation System.
- User preferences and previous interactions help personalize results.
- The system uses content information and collaborative preferences.

### User Profile

- View personal profile information.
- Access personalized recommendations.
- Manage interactions through the application.

### Session Management

- User login and logout.
- Session-based access to application features.

## 11. Project Folder Structure

The project follows this directory structure:

```text
ted-talks-recommender/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── interaction/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda_data_quality.ipynb
│   ├── 03_data_cleaning_preprocessing.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 06_feature_selection_evaluation.ipynb
│   ├── 07_user_interaction_data.ipynb
│   ├── 08_collaborative_filtering.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   └── 10_model_evaluation.ipynb
│
├── models/
│   ├── tfidf_vectorizer.joblib
│   ├── tfidf_matrix.joblib
│   ├── talk_catalog.csv
│   ├── user_item_matrix.joblib
│   ├── user_similarity_df.joblib
│   └── best_hybrid_weights.csv
│
├── reports/
│
├── screenshots/
│
└── docs/
    ├── PROJECT_DOCUMENTATION.md
    └── TESTING_REPORT.md
```

**Note:** This is a representative project structure. The exact files in the directories may vary depending on the completed project stages. User account data is generated by the application and is excluded from Git tracking.

## 12. Installation and Setup

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/vsambashivareddy2038/ted-talks-recommender.git
```

### Step 2: Navigate to the Project Folder

```bash
cd ted-talks-recommender
```

Switch to the project branch if required:

```bash
git switch samba-shiva-reddy
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## 13. Requirements

The application uses the following Python dependencies:

```text
streamlit==1.67.0
pandas==3.0.6
numpy==2.5.3
scikit-learn==1.9.1
scipy==1.18.1
joblib==1.6.0
```

These dependencies are maintained in `requirements.txt`.

The deployment was configured with Python 3.14 on Streamlit Community Cloud.

## 14. Running the Application

Before running the application, make sure that:

- The required processed TED Talks dataset is available.
- All required model files are present in the `models/` directory.
- The saved model files correspond to the current cleaned dataset and talk catalogue.

Run the following command:

```bash
streamlit run app.py
```

After execution, Streamlit will provide a local URL.

Open the URL in your web browser to access the application.

Usually, the local address is:

```text
http://localhost:8501
```

## 15. Testing

The application was tested locally and after deployment on Streamlit Community Cloud.

The following application scenarios were checked:

| Test Case | Expected Result |
|---|---|
| New user registration | Account created successfully |
| Existing username registration | Error message displayed |
| Valid login credentials | Login successful |
| Invalid login credentials | Login rejected |
| Search by talk title | Matching talks displayed |
| Search by speaker name | Matching talks displayed |
| Invalid talk search | No-results message displayed |
| Submit a rating | Rating updated |
| Like or dislike a talk | Interaction updated |
| Save a talk | Bookmark status updated |
| Request recommendations | Personalized recommendations displayed |
| Open user profile | Profile information displayed |
| Logout | User session ends |

The application was also checked for integration with the saved machine learning models.

A detailed testing report is available in:

`docs/TESTING_REPORT.md`

## 16. Limitations

- The collaborative-filtering component currently uses simulated interaction data for the first 50 TED Talks.
- The initial interaction dataset contains 30 simulated users.
- The remaining talks can be recommended through Content-Based Filtering, but they do not have historical collaborative ratings.
- Simulated interaction data may not represent actual user preferences.
- Evaluation results based on simulated interactions are preliminary and may differ from real-world performance.
- CSV-based storage is suitable for an academic prototype but is not designed for large-scale production use.
- Recommendation quality depends on the dataset and available user interactions.
- The application currently uses local CSV-based user-profile storage. Streamlit Community Cloud does not guarantee persistence of files written to the app's local filesystem. User accounts and feedback may therefore be lost after an application restart or redeployment.

## 17. Future Enhancements

The project can be improved further through:

- Collecting real user interaction data.
- Increasing the number of users and interactions.
- Improving collaborative-filtering techniques.
- Using advanced text embeddings and transformer-based models.
- Adding user feedback to improve recommendations.
- Using a persistent database such as PostgreSQL or MongoDB instead of CSV files.
- Improving authentication and data security.
- Adding recommendation explanations.
- Developing a mobile-friendly interface.
- Implementing reliable persistent storage for the cloud application.

## 18. Deployment

The application is deployed using **Streamlit Community Cloud**.

### Live Application

**https://personalized-ted-talk-recommender.streamlit.app/**

### Deployment Configuration

| Configuration | Value |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| GitHub Repository | `vsambashivareddy2038/ted-talks-recommender` |
| Branch | `samba-shiva-reddy` |
| Main Application File | `app.py` |
| Python Version | 3.14 |

### Deployment Steps

1. Push the project source code to GitHub.
2. Sign in to Streamlit Community Cloud using GitHub.
3. Create a new application.
4. Select the project repository.
5. Select the `samba-shiva-reddy` branch.
6. Set `app.py` as the main application file.
7. Configure the Python version and required dependencies.
8. Deploy the application.
9. Test the deployed application.

The application is publicly accessible through the live URL provided above.

**Important:** User profile CSV files are excluded from Git tracking. The cloud application's local filesystem is not guaranteed to provide permanent storage. A persistent database should be integrated before using the application for long-term user accounts and interaction history.

## 19. Conclusion

The Personalized TED Talks Recommendation System demonstrates how machine learning can be used to provide personalized content recommendations.

The project combines Content-Based Filtering and Collaborative Filtering through a Hybrid Recommendation approach.

TF-IDF vectorization and Cosine Similarity are used to analyze talk content and user similarities. The recommendation models are evaluated using Precision@K and Recall@K.

A Streamlit application provides an interactive interface where users can register, log in, search for TED Talks, provide feedback, and receive personalized recommendations.

The application has been successfully deployed on Streamlit Community Cloud, making the recommendation system accessible through a public web link.

This project provides practical experience in data preprocessing, exploratory data analysis, feature extraction, recommendation algorithms, model evaluation, application development, testing, and cloud deployment.

## 20. Author

**Project:** Personalized TED Talks Recommendation System Using Machine Learning

**Domain:** Machine Learning and Recommendation Systems

**Programming Language:** Python

**Framework:** Streamlit

**GitHub Repository:**  
https://github.com/vsambashivareddy2038/ted-talks-recommender

**Live Application:**  
https://personalized-ted-talk-recommender.streamlit.app/

---

**Note:** This project was developed for academic and learning purposes. The recommendation system uses simulated interaction data for initial experimentation and evaluation.
