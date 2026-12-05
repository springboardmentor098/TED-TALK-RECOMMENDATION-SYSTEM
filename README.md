# Personalized TED Talks Recommendation System Using Machine Learning

## 1. Project Overview

The **Personalized TED Talks Recommendation System Using Machine Learning** is a machine learning project developed to recommend relevant TED Talks based on their content and simulated user preferences.

The system uses Natural Language Processing (NLP) techniques and recommendation algorithms to identify similarities between TED Talks and suggest talks that users may find interesting.

The project progresses from dataset exploration and preprocessing to content-based filtering, collaborative filtering, hybrid recommendations, and model evaluation.

## 2. Project Objectives

The main objectives of this project are:

- To understand and analyze the TED Talks dataset.
- To clean and preprocess textual data.
- To convert text into numerical features using TF-IDF.
- To calculate similarity between TED Talks using cosine similarity.
- To develop a content-based recommendation system.
- To create simulated user interaction data.
- To implement collaborative filtering.
- To integrate content-based and collaborative filtering models.
- To evaluate recommendation performance using evaluation metrics.
- To identify the limitations and suitable configuration of the recommendation system.

## 3. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, cleaning and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | TF-IDF and cosine similarity |
| Joblib | Saving and loading model artifacts |
| Jupyter Notebook | Development and experimentation |
| VS Code | Project development environment |
| Git and GitHub | Version control and project storage |

## 4. Dataset Description

The project uses the `ted_talks_en.csv` dataset.

The original dataset contains:

- **4,005 TED Talks**
- **19 columns**

The dataset includes information such as:
- TED Talk titles
- Descriptions
- Tags and topics
- Transcripts
- Other talk-related information

The dataset was explored, cleaned and prepared before applying machine learning techniques.

## 5. Project Implementation – Tasks 1 to 10

### Task 1 – Project Setup and Dataset Understanding

**Objective:** Set up the project environment and understand the TED Talks dataset.

**Work performed:**
- Created the main project folder named `ted-talks-recommender`.
- Organized the project into separate folders for data, notebooks and models.
- Set up a Python virtual environment.
- Installed the required Python libraries.
- Loaded the TED Talks CSV dataset using Pandas.
- Examined the dataset dimensions, columns and data types.
- Checked the initial data structure and missing values.

**Result:** Successfully loaded and understood the original dataset containing 4,005 records and 19 columns.

### Task 2 – Exploratory Data Analysis (EDA)

**Objective:** Explore the dataset and understand its characteristics before preprocessing.

**Work performed:**
- Examined the number of rows and columns.
- Analyzed the data types of different columns.
- Checked missing values and duplicate records.
- Generated descriptive statistics.
- Explored text characteristics such as title and transcript lengths.
- Analyzed frequently occurring tags and topics.
- Created visualizations using Matplotlib and Seaborn.

**Result:** Completed the exploratory analysis and identified important dataset characteristics for the next stages.

### Task 3 – Data Cleaning and Text Preprocessing

**Objective:** Prepare the dataset for machine learning by cleaning textual and structured data.

**Work performed:**
- Loaded the original dataset without overwriting it.
- Checked missing values in important columns.
- Handled missing textual information appropriately.
- Checked duplicate rows and duplicate identifiers.
- Cleaned text by converting it into lowercase.
- Removed unnecessary punctuation and extra whitespace.
- Prepared cleaned title, topics, description and transcript fields.
- Created a cleaned dataset for further processing.

**Result:**
- Original dataset: 4,005 rows and 19 columns.
- Cleaned dataset: 4,005 rows and 20 columns.
- The cleaned dataset was saved separately for subsequent tasks.

### Task 4 – TF-IDF Vectorization and Similarity Analysis

**Objective:** Convert textual information into numerical features and measure similarity between TED Talks.

**Work performed:**
- Loaded the cleaned TED Talks dataset.
- Selected textual information for vectorization.
- Used TF-IDF (Term Frequency–Inverse Document Frequency) to convert text into numerical vectors.
- Generated a TF-IDF feature matrix.
- Applied cosine similarity to compare TED Talks.
- Examined similarity scores between selected talks.
- Manually reviewed selected recommendations.
- Recorded observations about the relevance of similar talks.

**Result:** Created numerical representations of TED Talk content and analyzed similarity between talks.

### Task 5 – Content-Based Recommendation Engine

**Objective:** Build a recommendation function that suggests talks similar to a selected TED Talk.

**Work performed:**
- Loaded the cleaned dataset and TF-IDF features.
- Used the cosine similarity matrix.
- Developed a reusable recommendation function named `recommend_talks()`.
- Accepted a TED Talk title as input.
- Retrieved similar talks based on similarity scores.
- Excluded the selected talk from its own recommendations.
- Added support for selecting the number of recommendations using `top_n`.
- Tested the function with different talk titles.
- Checked invalid title handling.

**Result:** Successfully developed and tested a content-based recommendation function that returns similar TED Talks.

### Task 6 – Feature Selection and Recommendation Quality Evaluation

**Objective:** Compare different text feature combinations and identify which combination produces more relevant recommendations.

**Work performed:**

Four feature experiments were conducted:

1. **Experiment 1 – Title Only:** Used only the title of each TED Talk.
2. **Experiment 2 – Title + Tags:** Combined the title and tags.
3. **Experiment 3 – Title + Description + Tags:** Used the title, description and tags.
4. **Experiment 4 – Title + Description + Transcript + Tags:** Combined all four text fields.

The experiments were compared using selected TED Talks:

- Averting the Climate Crisis
- The Best Stats You've Ever Seen
- Simplicity Sells
- Greening the Ghetto
- Do Schools Kill Creativity

The recommendations were manually reviewed to understand their relevance.

**Observation:** The Title + Description + Tags combination was preferred based on the manual review. Including the complete transcript did not always improve recommendation relevance.

**Result:** Selected Title + Description + Tags as the preferred feature combination based on the observations.

### Task 7 – User Interaction Data

**Objective:** Prepare user interaction information for collaborative filtering.

**Work performed:**
- Created a simulated user interaction dataset.
- Included user identifiers, TED Talk identifiers and ratings.
- Prepared interaction records for multiple users.
- Stored the interaction data in a CSV file.
- Used the interaction data as input for collaborative filtering.

**Result:** Created a simulated interaction dataset containing 15 interactions from 5 users involving 5 unique TED Talks.

**Note:** The interactions are simulated for project experimentation and are not actual user feedback.

### Task 8 – Collaborative Filtering

**Objective:** Develop a recommendation approach using similarities between users and their interactions.

**Work performed:**
- Loaded the simulated user interaction data.
- Created a user-item interaction matrix.
- Represented users and TED Talks in matrix form.
- Calculated user similarity.
- Generated recommendations based on similar users.
- Developed a reusable function named `recommend_for_user()`.
- Tested recommendations for different user IDs.
- Saved the user-item matrix and user similarity matrix as model artifacts.

**Result:** Implemented collaborative filtering using the simulated interaction dataset and generated user-based recommendations.

### Task 9 – Hybrid Recommendation Model

**Objective:** Combine content-based filtering and collaborative filtering to generate recommendations using both approaches.

**Work performed:**
- Loaded the content-based similarity model.
- Loaded the collaborative filtering model.
- Generated recommendations from both models for selected users.
- Normalized recommendation scores.
- Combined the scores using a weighted approach.
- Removed duplicate recommendations.
- Ranked the combined recommendations.
- Developed a hybrid recommendation function.
- Tested the hybrid model with Users 1 to 5.
- Compared content-based, collaborative and hybrid recommendations.

**Hybrid weighting configuration:**

- Content-Based Filtering: 60%
- Collaborative Filtering: 40%

The weighted approach combines content similarity and collaborative recommendation scores.

**Result:** Developed and tested the hybrid recommendation model using a 60:40 weighting configuration.

### Task 10 – Model Evaluation and Optimization

**Objective:** Evaluate the recommendation models, experiment with hybrid weights and identify their limitations.

**Work performed:**
- Loaded the recommendation models and interaction data.
- Divided interaction records into training and testing data.
- Compared content-based, collaborative filtering and hybrid models.
- Evaluated recommendations using Precision@5 and Recall@5.
- Tested different hybrid weight combinations:
  - 80:20
  - 60:40
  - 40:60
  - 20:80
- Compared the evaluation results.
- Identified model strengths and limitations.
- Selected a final implementation configuration.

**Evaluation Results:**

| Recommendation Model | Precision@5 | Recall@5 |
|---|---:|---:|
| Content-Based Filtering | 0.00 | 0.00 |
| Collaborative Filtering | 0.05 | 0.25 |
| Hybrid Recommendation (60:40) | 0.00 | 0.00 |

**Observations:**
- Collaborative filtering achieved the highest measured Precision@5 and Recall@5 in the current evaluation.
- All four tested hybrid weight combinations produced the same measured results on this small test dataset.
- The 60:40 hybrid configuration was retained as a balanced implementation choice, not because it achieved the highest evaluation scores.

**Result:** Completed model comparison, evaluation and hybrid weight experimentation.

## 6. Model Evaluation Metrics

### Precision@5

Precision@5 measures the proportion of relevant recommendations among the top five recommended TED Talks.

### Recall@5

Recall@5 measures the proportion of relevant talks retrieved among the top five recommendations compared with the relevant talks available in the test data.

Both metrics were used to compare the recommendation models.

## 7. Project Folder Structure

```text
ted-talks-recommender/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── interaction/
│
├── models/
│
├── notebooks/
│   ├── 02_eda_data_quality.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   ├── 10_model_evaluation.ipynb
│   └── report/
│
├── screenshots/
│
├── README.md
└── requirements.txt
```

*Note: This is a representative structure. The actual repository may contain additional notebooks, files and folders.*

## 8. Installation and Setup

### Step 1 – Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2 – Navigate to the Project Folder

```bash
cd ted-talks-recommender
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4 – Activate the Environment (Windows)

```bash
.venv\Scripts\Activate.ps1
```

### Step 5 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6 – Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in the `notebooks` folder to explore the implementation of each task.

## 9. Limitations

- User interactions are simulated rather than collected from real users.
- The interaction dataset contains only 15 records from 5 users.
- The small dataset limits the reliability and generalizability of evaluation results.
- Collaborative filtering may face cold-start problems for new users and unseen TED Talks.
- Sparse interaction data can affect recommendation quality.
- The current evaluation results should be treated as preliminary.

## 10. Conclusion

The project demonstrates the development of a personalized TED Talks recommendation system using machine learning and NLP techniques.

Across Tasks 1–10, the work progressed through dataset understanding, exploratory data analysis, data cleaning, TF-IDF vectorization, cosine similarity, content-based recommendations, feature selection, simulated user interactions, collaborative filtering, hybrid recommendations and model evaluation.

The completed implementation demonstrates how different recommendation techniques can be combined to suggest TED Talks based on their content and simulated user preferences.

## Author

**Vaishnavi Ganji**

B.Tech – Computer Science and Engineering

**Project:** Personalized TED Talks Recommendation System Using Machine Learning

## Task 11: Streamlit Application

The TED Talks Recommendation System is developed using Streamlit.

**Features:**
- TED Talk search and selection.
- Interest-based recommendations.
- Content-Based, Collaborative Filtering and Hybrid recommendations.
- Star rating and rating storage.

**Run the Application:**

```bash
pip install -r requirements.txt
python -m streamlit run app.py
The TED Talks Recommendation System is developed using Streamlit.
## Task 12 – Testing, Documentation and Final Deployment

### Objective
To validate the complete TED Talks Recommendation System, test its functionality, prepare project documentation, and deploy the application.

### Activities Completed
1. Tested the application with different user IDs.
2. Tested valid and invalid inputs.
3. Verified that recommendations are generated correctly.
4. Tested the integration of Streamlit with the recommendation models.
5. Fixed errors and improved application usability.
6. Tested Content-Based, Collaborative Filtering, and Hybrid recommendations.
7. Tested the TED Talk rating feature.

### Testing Results
- Content-Based Recommendation: Passed
- Collaborative Filtering: Passed
- Hybrid Recommendation: Passed
- Rating Feature: Passed

### Deployment
Deployment and final project demonstration are pending.

my project deployment link 
https://ted-talks-recommender-vaishnavi.streamlit.app?utm_source=chatgpt.com
