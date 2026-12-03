# 🎤 AI Personalized TED Talks Recommendation System

An AI-powered TED Talks Recommendation System that helps users discover talks based on their content, interests, and rating preferences.

The project combines **Natural Language Processing (NLP), TF-IDF Vectorization, Cosine Similarity, Content-Based Filtering, Collaborative Filtering, and Hybrid Recommendation** to generate personalized TED Talk suggestions.

The system also includes an interactive Streamlit application through which users can explore talks, provide ratings, select interests, and receive recommendations.

---

## 📌 Project Overview

TED provides thousands of talks covering technology, science, education, business, creativity, health, and many other subjects. Finding relevant talks among such a large collection can be challenging.

This project develops a personalized recommendation system that analyzes TED Talk content and user interaction patterns to suggest relevant talks.

The recommendation system follows three approaches:

1. **Content-Based Filtering:** Recommends talks based on textual similarities between their titles, topics, descriptions, and transcripts.
2. **Collaborative Filtering:** Recommends talks based on similarities between users' rating patterns.
3. **Hybrid Recommendation:** Combines both approaches using weighted scores to generate recommendations.

An interactive Streamlit application provides a user-friendly interface for exploring TED Talks and receiving personalized recommendations.

## 🎯 Project Objectives

- Collect and explore the TED Talks dataset.
- Perform exploratory data analysis and data quality assessment.
- Clean and preprocess textual information.
- Convert talk content into numerical representations using TF-IDF.
- Calculate similarity between TED Talks using cosine similarity.
- Develop a reusable Content-Based Recommendation Engine.
- Understand and prepare simulated user interaction data.
- Implement User-Based Collaborative Filtering.
- Develop a Hybrid Recommendation System.
- Evaluate recommendation approaches using Precision@5, Recall@5, and F1-score.
- Build an interactive Streamlit application.
- Provide personalized recommendations based on user interests and ratings.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook, Google Colab |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Natural Language Processing | NLTK |
| Feature Extraction | Scikit-learn, TF-IDF |
| Similarity Measurement | Cosine Similarity |
| Recommendation Algorithms | Content-Based, Collaborative, Hybrid Filtering |
| Model Evaluation | Precision@K, Recall@K, F1-score |
| Frontend / User Interface | Streamlit, Custom CSS |
| Application Tunneling | Pyngrok, ngrok |
| Dataset Storage | CSV Files |

---

## 📂 Dataset Description

The project uses a TED Talks dataset collected from Kaggle.

The working TED Talks dataset contains approximately **4,005 talk records**.

### TED Talks Dataset

| Column | Description |
|---|---|
| `talk_id` | Unique TED Talk identifier |
| `title` | TED Talk title |
| `speaker_1` | Primary speaker |
| `duration` | Talk duration |
| `topics` | Topics associated with the talk |
| `url` | Original TED Talk link |
| `description` | Short description of the talk |
| `transcript` | Full talk transcript |

### User Interaction Dataset

A simulated user interaction dataset was created for Collaborative Filtering experiments.

| Attribute | Description |
|---|---|
| Users | 20 simulated users |
| TED Talks | 50 selected talks |
| Interactions | 280 interaction records |
| Interactions per user | 14 |
| Rating Scale | 1–5 |
| User Information | User ID and interaction details |

The interaction data includes ratings and other recorded activities such as likes, watch status, and bookmarks.

**Dataset limitation:** User profiles and interaction records are simulated for learning and experimentation. They do not represent actual TED user activity.

---

## 📁 Project Structure

```text
TED-TALK-RECOMMENDATION-SYSTEM/
│
├── data/
│   ├── raw/
│   │   └── ted_talks.csv
│   │
│   ├── processed/
│   │   ├── ted_talks_eda.csv
│   │   ├── ted_talks_quality_checked.csv
│   │   └── ted_talks_cleaned.csv
│   │
│   └── interaction/
│       └── user_interactions.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_EDA_data_quality.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 06_feature_selection.ipynb
│   ├── 07_user_interaction_analysis.ipynb
│   ├── 08_collaborative_filtering.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   └── 10_model_evaluation.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
│
└── screenshots/
    └── application_screenshots/
```

*Note: The structure represents the intended organization of the project. Include only files that are actually present in your repository.*

---

# 🚀 Project Workflow and Tasks

## Task 1 — Environment Setup and TED Talks Dataset Collection

**Objective:** Prepare the development environment, collect the TED Talks dataset, and perform an initial inspection.

### Activities Performed

1. Set up the project using Python, VS Code, and Jupyter Notebook.
2. Prepared project directories for raw datasets, processed datasets, and notebooks.
3. Collected the TED Talks dataset from Kaggle.
4. Stored the original dataset in `data/raw/ted_talks.csv`.
5. Selected the required columns:
   - `talk_id`
   - `title`
   - `speaker_1`
   - `duration`
   - `topics`
   - `url`
   - `description`
   - `transcript`
6. Inspected dataset dimensions, column names, data types, missing values, duplicates, and identifiers.

**Notebook:** `01_data_exploration.ipynb`

**Outcome:** Successfully prepared the development environment and collected the TED Talks dataset for further analysis.

---

## Task 2 — Exploratory Data Analysis (EDA) and Data Quality Assessment

**Objective:** Understand the dataset structure, identify data quality problems, and explore the characteristics of TED Talk content.

### Activities Performed

1. **Dataset Overview**
   - Examined the number of rows and columns.
   - Inspected column names and data types.
   - Generated descriptive statistics.
   - Checked unique TED Talk identifiers.

2. **Missing Value Analysis**
   - Identified missing values in important columns.
   - Calculated missing-value counts and percentages.
   - Inspected empty titles, descriptions, topics, transcripts, and URLs.

3. **Duplicate Analysis**
   - Identified duplicate records.
   - Checked repeated talk identifiers.

4. **Text Analysis**
   - Analyzed description and transcript lengths.
   - Calculated word counts.
   - Identified empty or unusually short text records.
   - Visualized text-length distributions.

5. **Topic Analysis**
   - Identified frequently occurring TED Talk topics.
   - Explored topic distribution.
   - Visualized the most common topics.

6. **Additional Analysis**
   - Examined available attributes such as duration and views where applicable.

**Notebook:** `02_EDA_data_quality.ipynb`

**Output:**
- `ted_talks_eda.csv`
- `ted_talks_quality_checked.csv`

**Outcome:** Identified important data quality issues and understood the textual characteristics of the dataset before preprocessing.

---

## Task 3 — Data Cleaning and Text Preprocessing

**Objective:** Prepare clean and consistent text data for NLP processing and recommendation model development.

### Activities Performed

1. Loaded the original TED Talks dataset.
2. Examined missing and empty values.
3. Handled missing values according to their importance.
4. Identified duplicate records and repeated identifiers.
5. Cleaned textual information using:
   - Lowercasing.
   - Whitespace normalization.
   - Empty-value handling.
   - HTML and unnecessary text cleanup.
6. Created cleaned versions of relevant text columns.
7. Combined the following fields into a single text representation:
   - Title
   - Topics
   - Description
   - Transcript
8. Created a `combined_text` column.
9. Exported the processed dataset without modifying the original raw dataset.

**Notebook:** `03_data_cleaning.ipynb`

**Output:** `ted_talks_cleaned.csv`

**Outcome:** Prepared a cleaned TED Talks dataset suitable for TF-IDF vectorization and content-based recommendation.

---

## Task 4 — TF-IDF Vectorization and Cosine Similarity Analysis

**Objective:** Convert TED Talk text into numerical features and calculate textual similarity between talks.

### Activities Performed

1. Loaded the cleaned TED Talks dataset.
2. Reviewed the processed text fields.
3. Applied text preprocessing, including tokenization, stop-word removal, and stemming as implemented in the notebook.
4. Implemented Scikit-learn's `TfidfVectorizer`.
5. Converted the combined TED Talk text into numerical feature vectors.

### TF-IDF Matrix Result

**Matrix Shape: (4,005 × 10,000)**

- Rows represent TED Talks.
- Columns represent vocabulary features.
- Values represent TF-IDF weights.

### Cosine Similarity Analysis

1. Applied cosine similarity to compare TED Talk feature vectors.
2. Generated similarity scores between talks.
3. Ranked similar talks based on similarity scores.
4. Excluded the selected talk itself from recommendations because its similarity with itself is 1.0.

**Similarity Matrix Shape: (4,005 × 4,005)**

### Sample Recommendation Experiments

Tested recommendations using:

- Averting the climate crisis
- Black Men Ski
- How I swam the North Pole

The experiments showed that several recommendations were contextually related, while some results had mixed relevance.

### Limitations Identified

- Shared words can create misleading similarity.
- Talks with different vocabulary may receive lower similarity scores despite discussing related subjects.
- TF-IDF does not fully understand context or semantic meaning.
- Text similarity does not guarantee user satisfaction.
- User preferences are not included in this initial content-based model.

**Notebook:** `04_tfidf_vectorization.ipynb`

**Outcome:** Successfully generated numerical text representations and similarity scores for TED Talk recommendations.

---

## Task 5 — Content-Based TED Talks Recommendation Engine

**Objective:** Develop a reusable recommendation function that returns similar TED Talks based on a selected talk title.

### Activities Performed

1. Loaded the cleaned TED Talks dataset.
2. Prepared TF-IDF representations of the talk content.
3. Generated cosine similarity scores.
4. Developed a reusable function:

```python
recommend_talks(title, top_n=5)
```

5. Implemented title-based talk identification.
6. Retrieved similarity scores for the selected talk.
7. Excluded the selected talk from its own recommendations.
8. Sorted recommendations in descending similarity order.
9. Returned the top recommended talks in a Pandas DataFrame.
10. Handled invalid or unavailable talk titles.

### Important Implementation Principle

TF-IDF vectorization and cosine similarity preparation are performed once during system initialization. Subsequent recommendation requests reuse the prepared representations instead of recalculating them.

**Notebook:** `05_content_based_recommendation.ipynb`

**Outcome:** Developed a reusable Content-Based Recommendation Engine capable of generating similar TED Talks for different input titles.

---

## Task 6 — Feature Selection and Recommendation Quality Analysis

**Objective:** Experiment with different combinations of textual features to identify the most suitable representation for TED Talk recommendations.

### Experimental Setup

Five TED Talks were selected for comparison:

1. Letting go of God
2. Do schools kill creativity?
3. My wish: A global day of film
4. The birth of Wikipedia
5. Improvising on piano, aged 14

### Four Feature Experiments

**Experiment 1 — Title Only**

- Used only TED Talk titles.
- Recommendations were primarily influenced by overlapping title words.
- Some recommendations were relevant, but others shared individual words without discussing similar subjects.

**Observation:** Titles alone provide limited information.

**Experiment 2 — Title + Tags**

- Added topic information to the title.
- Improved topic-related recommendations.
- Produced more meaningful matches for subjects such as religion, films, and online collaboration.

**Observation:** Topic information improves recommendation relevance.

**Experiment 3 — Title + Description + Tags**

- Included descriptions to provide additional contextual information.
- Improved certain recommendations, particularly for education.
- Some unrelated recommendations remained due to additional vocabulary.

**Observation:** Descriptions provide context but may also introduce less useful terms.

**Experiment 4 — Title + Description + Transcript + Tags**

- Included the complete textual information available from the talk.
- Produced stronger contextual relationships in several examples.
- Improved recommendations for education, films, and music.
- Some irrelevant recommendations still appeared.

### Final Feature Selection

**Selected Approach: Experiment 4 — Title + Description + Transcript + Tags**

This feature combination was selected because it provides a richer textual representation by considering both the subject and the actual spoken content of TED Talks.

**Outcome:** Identified the preferred feature combination for further content-based recommendation development.

---

## Task 7 — Understanding User Preferences and Preparing Interaction Data

**Objective:** Understand user preferences and prepare interaction data for Collaborative Filtering.

### Activities Performed

1. Created a simulated user interaction dataset.
2. Included 20 users and 280 interaction records across 50 TED Talks.
3. Recorded 14 interactions for each user.
4. Included user ratings, likes, watch status, and bookmarks.
5. Generated a user-item rating matrix.

### User-Item Matrix Result

**Matrix Shape: 20 × 50**

- Rows represent users.
- Columns represent TED Talks.
- Values represent ratings.

### Matrix Density Analysis

Total possible user-talk combinations:

20 × 50 = 1,000

Recorded interactions: 280

Missing rating entries: 720

Matrix density:

28%

### Key Observations

- Every user has 14 recorded TED Talk interactions.
- User ratings differ according to simulated preferences.
- Some TED Talks received comparatively higher average ratings and interaction counts.
- Missing ratings indicate that users have not rated those talks.

**Outcome:** Successfully prepared user interaction data and generated the user-item matrix required for Collaborative Filtering.

**Limitation:** All user profiles and interactions are simulated.

---

## Task 8 — Collaborative Filtering Recommendation Model

**Objective:** Develop a User-Based Collaborative Filtering model that recommends TED Talks using similarities between users' rating patterns.

**Notebook:** `08_collaborative_filtering.ipynb`

### Activities Performed

**1. Load Interaction Dataset**

- Loaded the simulated user interaction dataset generated in Task 7.
- Used user IDs, TED Talk IDs, ratings, and interaction details.

**2. Create User-Item Matrix**

- Used Pandas `pivot()` to create the matrix.
- Represented users as rows and TED Talk IDs as columns.
- Generated a matrix containing 20 users and 50 TED Talks.

**3. Calculate User Similarity**

- Filled missing ratings with zero for the initial similarity calculation.
- Applied cosine similarity using Scikit-learn.
- Generated a user similarity matrix.

**Similarity Matrix Shape: 20 × 20**

**4. Identify Similar Users**

- Identified the five most similar users for a selected user.
- Example: U003 was identified as the most similar user to U001.
- Recorded similarity score: approximately 0.491711.

**5. Develop a Recommendation Function**

Created the reusable function:

```python
recommend_for_user(user_id, top_n=5)
```

The function:

- Identifies similar users.
- Finds TED Talks not previously rated by the target user.
- Calculates predicted ratings using similarity-weighted averages.
- Sorts recommendations by predicted rating.

**6. Test Recommendation Results**

Tested the recommendation model using:

- U001
- U006
- U011

Verified that:

- Valid users received recommendations.
- Previously rated talks were excluded.
- Recommendations were sorted by predicted rating.
- Invalid user IDs were handled using `ValueError`.

**7. Display TED Talk Titles**

Connected recommended TED Talk IDs with the original cleaned dataset.

Displayed:

- TED Talk ID
- TED Talk Title
- Predicted Rating

### Sample Recommendation Results

| User ID | Recommended TED Talk | Predicted Rating |
|---|---|---:|
| U001 | Will our kids be a different species? | 5.00 |
| U006 | Don't build your home, grow it! | 5.00 |
| U011 | Dog-friendly dog training | 5.00 |

### Key Observations

- Cosine similarity identifies users with similar rating patterns.
- Similarity-weighted ratings help predict ratings for unrated talks.
- Different users receive different recommendations.
- Previously rated talks are excluded.

**Outcome:** Successfully implemented and tested a basic User-Based Collaborative Filtering Recommendation Model.

---

## Task 9 — Hybrid TED Talks Recommendation System

**Objective:** Combine Content-Based Filtering and Collaborative Filtering to generate recommendations using both talk content and user preferences.

The previous tasks developed two independent recommendation approaches:

- Content-Based Filtering identifies talks with similar textual content.
- Collaborative Filtering identifies talks based on similar users' rating patterns.

Task 9 combines these approaches into a single Hybrid Recommendation System.

### Activities Performed

**1. Load Existing Recommendation Models**

- Reused the TF-IDF and cosine similarity representations developed in Tasks 4–6.
- Reused the user-item matrix and user similarity information developed in Tasks 7–8.
- Prepared both recommendation approaches for integration.

**2. Generate Content-Based Recommendations**

- Selected a user's preferred or highly rated TED Talks.
- Calculated content similarity scores.
- Identified other talks with similar textual content.
- Excluded already-rated talks.

**3. Generate Collaborative Recommendations**

- Used the selected user's rating information.
- Identified similar users using cosine similarity.
- Predicted ratings for talks that the target user had not rated.
- Converted predicted ratings into normalized recommendation scores.

**4. Combine Recommendation Scores**

Implemented a weighted score fusion approach.

The initial hybrid configuration gives equal importance to both recommendation approaches.

### Hybrid Recommendation Formula

```text
Hybrid Score =
    0.5 × Content Score
    +
    0.5 × Collaborative Score
```

The formula combines:

- Content similarity score.
- Collaborative predicted-rating score.

Both scores are normalized to support weighted combination.

**5. Remove Duplicate and Previously Rated Talks**

- Combined the talk identifiers returned by both models.
- Avoided duplicate recommendation entries.
- Excluded talks already rated or interacted with by the selected user.

**6. Rank Final Recommendations**

- Calculated the final hybrid score.
- Sorted recommendations in descending order.
- Returned the highest-ranked TED Talks.

**7. Test the Hybrid Recommendation Approach**

- Tested recommendation generation for different users.
- Compared Content-Based, Collaborative, and Hybrid recommendation outputs.
- Examined how combining content and user preferences changes the recommendation ranking.

### Key Observations

- Content-Based Filtering provides recommendations based on textual similarity.
- Collaborative Filtering provides recommendations based on user preference patterns.
- Hybrid Filtering combines both sources of information.
- The weighting factor controls the contribution of each recommendation approach.

**Notebook:** `09_hybrid_recommendation.ipynb`

**Outcome:** Developed the hybrid recommendation workflow by combining Content-Based and Collaborative Filtering using weighted score fusion.

---

## Task 10 — Recommendation Model Evaluation

**Objective:** Evaluate and compare Content-Based, Collaborative, and Hybrid Recommendation approaches using ranking-based evaluation metrics.

Task 10 focuses on evaluating recommendation quality rather than relying only on the generated recommendation lists.

### Models Evaluated

1. Content-Based Recommendation.
2. Collaborative Filtering Recommendation.
3. Hybrid Recommendation.

### Experimental Setup

- Used the prepared TED Talk interaction dataset.
- Evaluated recommendations using a held-out interaction approach.
- Hid a selected user interaction during recommendation generation.
- Compared generated recommendations against the held-out relevant talk.
- Examined multiple hybrid weighting configurations.

### Hybrid Weight Experiments

| Experiment | Content-Based Weight | Collaborative Weight |
|---|---:|---:|
| Experiment 1 | 25% | 75% |
| Experiment 2 | 50% | 50% |
| Experiment 3 | 75% | 25% |

The purpose of these experiments was to understand how different weighting combinations affect recommendation quality.

### Evaluation Metrics

**1. Precision@5**

Measures how many of the five recommended talks are relevant.

```text
Precision@5 =
Relevant Recommended Talks
--------------------------
Total Recommended Talks
```

**2. Recall@5**

Measures how many relevant talks are successfully retrieved within the top five recommendations.

```text
Recall@5 =
Relevant Recommended Talks
--------------------------
Total Relevant Talks
```

**3. F1-score**

Combines Precision and Recall into a single evaluation metric.

```text
F1-score =
2 × (Precision × Recall)
------------------------
   Precision + Recall
```

### Evaluation Process

1. Prepared the evaluation dataset.
2. Selected user interactions for testing.
3. Temporarily held out an interaction.
4. Generated recommendations using each model.
5. Compared the top-five recommendations against the held-out relevant talk.
6. Calculated Precision@5, Recall@5, and F1-score.
7. Compared the Content-Based, Collaborative, and Hybrid approaches.
8. Evaluated hybrid configurations using 25:75, 50:50, and 75:25 weighting.
9. Compared average F1-scores to identify the strongest experimental configuration.

### Model Selection Approach

The hybrid configuration with the highest average F1-score is considered the preferred configuration among the tested weighting combinations.

**Notebook:** `10_model_evaluation.ipynb`

**Outcome:** Established a systematic evaluation process to compare recommendation approaches and study the impact of different hybrid weights.

**Evaluation limitation:** The interaction dataset is simulated and relatively small. Results from this experiment should not be interpreted as proof of real-world recommendation performance. Numerical evaluation results should be reported from the actual executed notebook outputs.

---

## Task 11 — Streamlit Application Development and User Interaction

**Objective:** Develop an interactive web application that allows users to explore TED Talks, provide preferences, and receive personalized recommendations through a simple user interface.

The application integrates the recommendation approaches developed in previous tasks into a single interface.

### Application Technology

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Custom CSS
- Pyngrok and ngrok for exposing the application through a public URL from Google Colab

### Application Development Process

**1. Prepare Application Environment**

- Installed the required Python packages.
- Prepared the Streamlit application file as `app.py`.
- Prepared the required dataset files.
- Configured the application to load the TED Talks and user interaction datasets.

**2. Load and Process Datasets**

The application uses:

- `cleaned_ted_talks.csv`
- `07_user_interaction_data.csv`

The datasets are uploaded directly into Google Colab rather than being loaded from Google Drive.

The application performs:

- Column-name normalization.
- Text cleaning.
- Talk ID normalization.
- Title-based matching when necessary.
- Rating validation.
- User-item matrix preparation.
- TF-IDF model preparation.
- User similarity calculation.

**3. Develop the Home Page**

The home page introduces the TED Talks Recommendation System.

It displays important dataset information, including:

- Total TED Talks.
- Total Users.
- Total Interactions.

**4. Implement User Selection**

Users can select an existing user or use the Guest option.

The application uses the selected user information to retrieve previous interactions and generate recommendations.

**5. Implement TED Talk Search**

Users can search for TED Talks using their titles.

The application filters the available talks based on the entered search text.

**6. Implement Interest Selection**

Users can select TED Talks that match their interests.

These selected talks provide seed information for Content-Based recommendations.

**7. Implement Rating Functionality**

Users can:

- Select a TED Talk.
- Provide a rating from 1 to 5.
- Save their rating.
- View their saved ratings.

The current session-based implementation stores these ratings using Streamlit session state.

**8. Integrate Recommendation Methods**

The application provides three recommendation options:

| Recommendation Method | Working Principle |
|---|---|
| Content-Based | Uses similarity between TED Talk content |
| Collaborative | Uses similar users' rating patterns |
| Hybrid | Combines both recommendation scores |

**9. Configure Hybrid Recommendation**

Users can adjust the Content-Based weight when selecting Hybrid recommendations.

The remaining weight is assigned to Collaborative Filtering.

For example:

```text
Content-Based Weight = 0.5
Collaborative Weight = 0.5
```

**10. Generate Personalized Recommendations**

The application:

- Collects selected interests.
- Retrieves available user ratings.
- Identifies relevant seed talks.
- Generates recommendation scores.
- Excludes previously rated talks.
- Sorts recommendations by score.
- Displays the selected number of top recommendations.

**11. Display Recommendation Details**

Recommended talks are displayed with available information, such as:

- TED Talk Title.
- Speaker.
- Topics.
- Description.
- Duration.
- Views.
- Original TED Talk URL or link.
- Recommendation Score.

**12. Handle Errors and Missing Information**

The application includes checks for:

- Missing dataset columns.
- Invalid ratings.
- Unavailable TED Talk matches.
- Empty search results.
- Missing user information.
- Recommendation results that cannot be generated.

### Application Interface Sections

The application is organized around these main user activities:

1. **Home:** Dataset overview and application introduction.
2. **Search TED Talks:** Search and explore available talks.
3. **User Preferences:** Select interests and provide ratings.
4. **Recommendations:** Choose a recommendation method and generate results.

### Application Deployment Workflow

The application is prepared to run through Google Colab using Streamlit and ngrok.

The deployment workflow includes:

1. Install required packages.
2. Upload the datasets directly from the local computer.
3. Retrieve the ngrok authentication token from Google Colab Secrets using the secret name `NGROK_AUTH_TOKEN`.
4. Start the Streamlit application.
5. Check the application health endpoint.
6. Create an ngrok tunnel to expose port 8501.
7. Open the generated public application URL.

**Main Application File:** `app.py`

**Dependencies:** `requirements.txt`

**Outcome:** Developed the Streamlit application workflow to integrate TED Talk exploration, user preferences, rating input, and personalized recommendation methods into one interface.

**Implementation limitation:** The application uses session-based rating storage. These ratings are not automatically saved permanently to the original interaction CSV or a database. End-to-end deployment and runtime behavior should be confirmed using the actual Colab execution outputs.

---

# 📊 Overall Project Summary

The project was developed through eleven tasks, starting from dataset collection and ending with an interactive recommendation application.

| Task | Description | Main Outcome |
|---|---|---|
| 1 | Environment Setup and Dataset Collection | Prepared environment and collected TED dataset |
| 2 | EDA and Data Quality | Analyzed dataset structure and quality |
| 3 | Data Cleaning and Preprocessing | Created cleaned textual dataset |
| 4 | TF-IDF and Cosine Similarity | Generated text vectors and similarity matrix |
| 5 | Content-Based Recommendation | Developed reusable recommendation function |
| 6 | Feature Selection | Selected Title + Description + Transcript + Tags |
| 7 | User Interaction Analysis | Created simulated user-item matrix |
| 8 | Collaborative Filtering | Implemented user-based recommendations |
| 9 | Hybrid Recommendation | Combined content and collaborative scores |
| 10 | Model Evaluation | Compared models using ranking metrics |
| 11 | Streamlit Application | Developed interactive recommendation interface |

## 🔍 Recommendation System Architecture

```text
                  TED TALKS DATASET
                          |
                          v
                DATA CLEANING AND EDA
                          |
                          v
                 TEXT PREPROCESSING
                          |
                          v
                  TF-IDF VECTORIZATION
                          |
                          v
                  CONTENT-BASED MODEL
                          |
                          |
                          +-------------------+
                                              |
                                              v
                                      HYBRID MODEL
                                              ^
                                              |
                          +-------------------+
                          |
                          v
                 COLLABORATIVE FILTERING
                          ^
                          |
                 USER INTERACTION DATA
                          |
                          v
                   USER-ITEM MATRIX
                          |
                          v
                   USER SIMILARITY
                          |
                          v
                 PREDICTED RATINGS
                          |
                          v
                RECOMMENDATION EVALUATION
                          |
                          v
                  STREAMLIT APPLICATION
                          |
                          v
                 PERSONALIZED TED TALKS
```

## ⚙️ Environment Setup

### 1. Clone or Open the Repository

Open the project repository in Visual Studio Code.

### 2. Create a Python Environment

```bash
conda create -p venv python=3.11 -y
```

### 3. Activate the Environment

```bash
conda activate venv/
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
python -m jupyter notebook
```

Open the required notebook from the `notebooks/` directory.

### 6. Run the Streamlit Application

If the datasets and dependencies are available locally:

```bash
streamlit run app.py
```

The Google Colab deployment workflow uses direct CSV uploads and ngrok instead.

---

## 📦 Requirements

The project uses the following Python libraries:

```text
pandas
numpy
scikit-learn
nltk
matplotlib
seaborn
plotly
streamlit
pyngrok
requests
```

The exact package versions can be maintained in `requirements.txt`.

---





---

⭐ If you find this project interesting, consider giving the repository a star!
