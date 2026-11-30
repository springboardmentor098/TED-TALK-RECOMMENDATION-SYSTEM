# Personalized TED Talks Recommendation System Using Machine Learning

## Project Documentation

## 1. Introduction

The Personalized TED Talks Recommendation System is a machine learning-based application designed to recommend TED Talks according to users' interests, preferences, and previous interactions.

TED Talks cover a wide range of subjects, including technology, science, education, psychology, business, health, and personal development. Due to the large number of available talks, users may find it difficult to identify content that matches their interests.

This project addresses this problem by developing a personalized recommendation system using Content-Based Filtering, Collaborative Filtering, and Hybrid Recommendation techniques.

The application is developed using Python and Streamlit. Users can register, log in, search for TED Talks, provide ratings, like or dislike talks, save talks, and receive personalized recommendations.

The application has been successfully deployed using Streamlit Community Cloud and is publicly accessible through a web browser.

**Live Application:** https://personalized-ted-talk-recommender.streamlit.app/

## 2. Problem Statement

Traditional content discovery systems often depend on manual searching or general popularity. These approaches may not provide recommendations that match individual user preferences.

The objective of this project is to develop a recommendation system that analyzes TED Talk content and user interactions to identify and recommend relevant talks.

## 3. Project Objectives

- Develop a personalized TED Talks recommendation system.
- Explore and analyze TED Talks datasets.
- Clean and preprocess textual data.
- Extract useful information from TED Talk titles, descriptions, tags, and transcripts.
- Apply TF-IDF vectorization.
- Implement Content-Based Filtering.
- Generate simulated user interaction data for collaborative-filtering experiments.
- Implement Collaborative Filtering using a User-Item Interaction Matrix.
- Combine both approaches using a Hybrid Recommendation System.
- Evaluate recommendation performance.
- Develop an interactive Streamlit application.
- Store user information and interactions.
- Deploy the application using Streamlit Community Cloud.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms |
| TF-IDF | Text feature extraction |
| Cosine Similarity | Similarity measurement |
| SciPy | Sparse matrix operations |
| Joblib | Saving and loading model files |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Streamlit | Web application development |
| Jupyter Notebook | Model development |
| Git and GitHub | Version control and project management |
| Streamlit Community Cloud | Application deployment |

## 5. Dataset Description

The project uses two datasets:

### 5.1 TED Talks Dataset

Contains information about individual TED Talks, including:

- Title
- Description
- Tags
- Main speaker
- Speaker occupation
- Event
- Views
- URL

### 5.2 TED Talks Transcripts Dataset

Contains the transcripts of TED Talks. Transcript information helps the recommendation system understand the topics discussed in each talk.

### 5.3 Processed Dataset

After cleaning and preprocessing, the project uses a dataset containing **2,550 TED Talks**.

Important columns include:

- `title`
- `description`
- `tags`
- `main_speaker`
- `speaker_occupation`
- `event`
- `views`
- `url`
- `transcript`

## 6. System Architecture

The system consists of the following major components:

1. Data collection and preprocessing.
2. Text feature extraction.
3. Content-based recommendation.
4. User interaction processing.
5. Collaborative filtering.
6. Hybrid recommendation.
7. Model evaluation.
8. Streamlit application.
9. User account and interaction storage.

### 6.1 System Workflow

```text
        TED Talks Dataset
                |
                v
        Data Exploration
                |
                v
     Data Cleaning and Processing
                |
                v
          TF-IDF Vectorization
                |
                v
      Content-Based Recommendation
                |
                |
     User Interaction Data
                |
                v
      User-Item Interaction Matrix
                |
                v
       Collaborative Filtering
                |
                v
      Hybrid Recommendation Model
                |
                v
          Model Evaluation
                |
                v
        Saved Model Artifacts
                |
                v
         Streamlit Application
                |
                v
        Personalized Recommendations
```

### 6.2 Application Workflow

```text
             User
               |
               v
       Open Streamlit App
               |
               v
       Registration / Login
               |
               v
        User Authentication
               |
               v
       TED Talks Application
               |
       +-------+--------+
       |       |        |
       v       v        v
     Search  Feedback  Bookmarks
       |       |        |
       +-------+--------+
               |
               v
       Recommendation Model
               |
               v
     Personalized Recommendations
               |
               v
          User Profile
               |
               v
             Logout
```

## 7. Methodology

The project is divided into the following development stages.

### 7.1 Data Exploration

The original datasets are loaded and analyzed using Pandas.

The following aspects are examined:

- Dataset dimensions.
- Column information.
- Missing values.
- Duplicate records.
- Data types.
- Distribution of views.
- Talk categories and tags.

### 7.2 Data Cleaning and Preprocessing

The datasets are cleaned to improve data quality.

Activities include:

- Handling missing values.
- Removing duplicate records where appropriate.
- Cleaning textual information.
- Preparing TED Talk transcripts.
- Combining relevant textual features.
- Saving the processed dataset.

The final processed dataset contains 2,550 TED Talks.

### 7.3 TF-IDF Vectorization

TF-IDF stands for Term Frequency-Inverse Document Frequency.

It converts textual information into numerical representations that can be processed by machine learning algorithms.

The project uses the following textual features:

- Title
- Description
- Tags
- Transcript

TF-IDF helps identify important terms within TED Talks while reducing the influence of commonly occurring words.

### 7.4 Content-Based Filtering

Content-Based Filtering recommends talks similar to a selected talk or a user's interests.

The system calculates cosine similarity between TF-IDF vectors.

Cosine similarity is calculated as:

\[
\text{Cosine Similarity} =
\frac{A \cdot B}{\|A\| \times \|B\|}
\]

Where:

- A represents the feature vector of the first talk.
- B represents the feature vector of the second talk.
- The result measures the similarity between the vectors.

Talks with higher similarity scores are considered more relevant to the selected talk.

### 7.5 User Interaction Data

User interaction data is required for collaborative filtering.

Since real user interaction data was not initially available, simulated interactions were generated for experimentation.

The initial simulation contains:

- 30 users.
- 50 talks with simulated interactions.
- Ratings from 1 to 5.
- Like and dislike information.
- Watch history.
- Saved or bookmarked information.

The interaction data is stored in:

`data/interaction/user_interactions.csv`

The complete TED Talk catalogue contains 2,550 talks. The remaining 2,500 talks do not have simulated historical ratings.

### 7.6 User-Item Interaction Matrix

A User-Item Interaction Matrix is created using the interaction dataset.

- Rows represent users.
- Columns represent TED Talks.
- Values represent ratings.
- Missing values indicate that a user has not rated a talk.

The expanded matrix has 30 rows and 2,550 columns.

### 7.7 Collaborative Filtering

Collaborative Filtering identifies users with similar preferences.

The project calculates user similarity using cosine similarity on the User-Item Interaction Matrix.

Recommendations are generated based on ratings and preferences of similar users.

Because simulated ratings are available for only the first 50 talks, collaborative filtering has limited historical information.

### 7.8 Hybrid Recommendation System

The Hybrid Recommendation System combines Content-Based Filtering and Collaborative Filtering.

The general formula is:

`Hybrid Score = (Content Weight × Content Score) + (Collaborative Weight × Collaborative Score)`

The weights are selected using model evaluation results from Notebook 10.

The application loads the selected weights from:

`models/best_hybrid_weights.csv`

If the file is unavailable or invalid, the application uses fallback weights of 0.5 and 0.5, provided that this fallback is configured in the application.

The hybrid approach uses both talk-content information and user-preference information to generate recommendations.

## 8. Model Evaluation

The recommendation system is evaluated using recommendation metrics.

### 8.1 Precision@K

Precision@K measures the proportion of recommended items in the top K results that are relevant.

\[
\text{Precision@K} =
\frac{\text{Relevant Recommended Items}}
{\text{Total Recommended Items}}
\]

### 8.2 Recall@K

Recall@K measures the proportion of relevant items successfully included in the top K recommendations.

\[
\text{Recall@K} =
\frac{\text{Relevant Recommended Items}}
{\text{Total Relevant Items}}
\]

### 8.3 Feature Selection Experiment

Different combinations of textual features were evaluated.

| Feature Combination | Precision@5 |
|---|---:|
| Title Only | 0.35 |
| Title + Tags | 0.64 |
| Title + Description + Tags | 0.64 |
| Title + Description + Transcript + Tags | 0.76 |

The combination of title, description, transcript, and tags achieved the highest Precision@5 in this preliminary feature-selection experiment.

These results should be distinguished from the final evaluation results generated in Notebook 10.

## 9. Streamlit Application

The Streamlit application provides an interface for users to interact with the recommendation system.

### 9.1 User Registration

- New users can create accounts by providing the required registration information and interests.
- Each registered user receives a unique User ID.
- Passwords are stored using password hashing rather than plain-text storage.

### 9.2 User Login

Existing users can log in using their registered credentials.

### 9.3 TED Talk Search

Users can search for TED Talks using available search functionality, including talk titles and speaker information.

### 9.4 User Interactions

Users can:

- Rate talks.
- Like talks.
- Dislike talks.
- Record watch history.
- Save or bookmark talks.

### 9.5 Personalized Recommendations

The application uses the Hybrid Recommendation System to generate recommendations based on available talk information and user interactions.

### 9.6 User Profile and Session Management

The application provides user profile functionality and session-based access to the available features.

Users can log out when they finish using the application.

### 9.7 Data Storage

The academic prototype uses CSV files for storing user and interaction information.

Password storage uses password hashing rather than storing plain-text passwords.

User account and interaction data are excluded from Git tracking where configured through `.gitignore`.

**Cloud storage limitation:** The deployed application uses local CSV-based storage. Streamlit Community Cloud does not guarantee permanent persistence of files written to the application's local filesystem. User accounts and interactions may be lost after a restart or redeployment. A persistent database or external storage solution is required for long-term data retention.

## 10. Project Structure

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
├── reports/
├── screenshots/
│
└── docs/
    ├── PROJECT_DOCUMENTATION.md
    └── TESTING_REPORT.md
```

The above structure is representative. Exact files may vary depending on the completed project stages.

## 11. Installation and Execution

The project can be run locally using Python and Streamlit.

### Step 1: Clone the repository

```bash
git clone https://github.com/vsambashivareddy2038/ted-talks-recommender.git
```

### Step 2: Navigate to the project directory

```bash
cd ted-talks-recommender
```

Switch to the development branch if required:

```bash
git switch samba-shiva-reddy
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

All required datasets and saved model files must be available at the paths expected by the application.

## 12. Requirements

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

The deployed application was configured with Python 3.14 on Streamlit Community Cloud.

## 13. Deployment

The application has been successfully deployed using **Streamlit Community Cloud**.

### 13.1 Live Application

**Deployment URL:**

https://personalized-ted-talk-recommender.streamlit.app/

The application can be accessed through a web browser without running it locally.

### 13.2 Deployment Configuration

| Configuration | Value |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| GitHub Repository | `vsambashivareddy2038/ted-talks-recommender` |
| Deployment Branch | `samba-shiva-reddy` |
| Main Application File | `app.py` |
| Python Version | 3.14 |
| Dependency File | `requirements.txt` |

### 13.3 Deployment Procedure

The following steps were used to deploy the application:

1. The project source code was maintained in the GitHub repository.
2. The `requirements.txt` file was configured with the required dependencies.
3. Streamlit Community Cloud was opened and connected with GitHub.
4. A new application was created.
5. The project repository was selected.
6. The `samba-shiva-reddy` branch was selected.
7. The main application file was set to `app.py`.
8. Python 3.14 was selected in Advanced Settings.
9. The application was deployed.
10. The generated public URL was opened to verify that the application loaded.

### 13.4 Deployment Verification

After deployment, the application was opened through its public URL.

The registration interface loaded successfully, and the user confirmed that the application's features were working.

Further application test details are maintained in `docs/TESTING_REPORT.md`.

### 13.5 Cloud Storage Consideration

The application currently uses CSV-based local storage for user-related data.

Streamlit Community Cloud's local filesystem is not guaranteed to retain changes permanently. Therefore, user profiles and interactions may not survive application restarts or redeployments.

For a production-ready application, persistent storage such as PostgreSQL or another suitable database should be integrated.

## 14. Limitations

- Collaborative filtering currently uses simulated ratings from 30 users for the first 50 talks.
- The remaining talks do not have historical collaborative ratings.
- Simulated data may not accurately represent real user preferences.
- Evaluation results based on simulated interactions are preliminary.
- CSV storage is not suitable for large-scale concurrent users.
- The system's performance depends on dataset quality and available interactions.
- Recommendations may be less personalized for users with limited interaction history.
- The deployed application does not currently provide guaranteed persistent storage for user accounts and interactions.

## 15. Future Enhancements

Possible future improvements include:

- Collecting real user interaction data.
- Increasing the number of users and interactions.
- Improving collaborative filtering.
- Incorporating transformer-based text embeddings.
- Adding recommendation explanations.
- Using a persistent database instead of CSV files.
- Improving authentication and data security.
- Adding more advanced user preference controls.
- Implementing persistent cloud storage.
- Improving application scalability and performance.

## 16. Conclusion

The Personalized TED Talks Recommendation System demonstrates the application of machine learning techniques to personalized content discovery.

The project combines Content-Based Filtering and Collaborative Filtering through a Hybrid Recommendation approach.

TF-IDF vectorization and cosine similarity are used to analyze textual information and user preferences.

The Streamlit application provides an interactive interface for registration, login, TED Talk discovery, user interactions, and personalized recommendations.

The application has been successfully deployed on Streamlit Community Cloud, making the recommendation system accessible through a public web link.

The project provides practical experience in data preprocessing, exploratory data analysis, feature extraction, recommendation algorithms, model evaluation, application development, testing, and cloud deployment.

## 17. Project Information

**Project Title:** Personalized TED Talks Recommendation System Using Machine Learning

**Domain:** Machine Learning and Recommendation Systems

**Programming Language:** Python

**Application Framework:** Streamlit

**Hosting Platform:** Streamlit Community Cloud

**GitHub Repository:**  
https://github.com/vsambashivareddy2038/ted-talks-recommender

**Development Branch:** `samba-shiva-reddy`

**Live Application:**  
https://personalized-ted-talk-recommender.streamlit.app/

**Project Status:** Successfully deployed academic prototype.

---

**Note:** This project was developed for academic and learning purposes. The recommendation system uses simulated interaction data for initial experimentation and evaluation.