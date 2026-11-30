# Testing Report

## Personalized TED Talks Recommendation System Using Machine Learning

## 1. Introduction

Testing is an important stage in the development of the Personalized TED Talks Recommendation System.

The purpose of testing is to verify that the Streamlit application, recommendation models, user interactions, and data storage components work correctly.

The application was tested locally and deployed successfully on Streamlit Community Cloud. The major functionalities were checked to ensure that the application works as expected in the deployed environment.

This report describes the testing procedures, test cases, results, observations, and deployment verification.

## 2. Testing Objectives

The main objectives of testing are:

- Verify that the application starts successfully.
- Test user registration and login functionality.
- Validate user inputs.
- Verify TED Talk search functionality.
- Test user interaction features.
- Confirm that recommendations are generated correctly.
- Verify integration with saved machine learning models.
- Check application behaviour after cloud deployment.
- Identify and resolve application errors.
- Evaluate the overall usability and functionality of the application.

## 3. Testing Environment

| Component | Description |
|---|---|
| Programming Language | Python |
| Framework | Streamlit |
| Machine Learning Library | Scikit-learn |
| Data Processing | Pandas and NumPy |
| Model Storage | Joblib |
| Development Environment | Visual Studio Code / Jupyter Notebook |
| Operating System | Windows |
| Dataset Size | 2,550 TED Talks |
| User Interaction Dataset | 30 simulated users |
| Recommendation Approach | Hybrid Recommendation |
| Deployment Platform | Streamlit Community Cloud |
| Repository Hosting | GitHub |

## 4. Testing Methodology

The application was tested using the following approaches.

### 4.1 Functional Testing

Functional testing verifies whether individual application features work as expected.

The following functionalities were tested:

- User registration.
- User login and logout.
- TED Talk searching.
- Rating and liking talks.
- Disliking talks.
- Saving or bookmarking talks.
- Generating personalized recommendations.
- Viewing user profiles.

### 4.2 Input Validation Testing

Input validation testing checks how the application handles valid and invalid user inputs.

The application was tested with empty fields, incorrect credentials, duplicate usernames, and invalid searches.

### 4.3 Integration Testing

Integration testing verifies whether the Streamlit application correctly communicates with the saved machine learning models and datasets.

The TED Talk catalogue, TF-IDF vectorizer, TF-IDF matrix, user-item interaction matrix, user similarity matrix, and hybrid recommendation weights were checked.

### 4.4 Recommendation Testing

Recommendation testing verifies whether the Hybrid Recommendation System generates valid TED Talk recommendations using content-based and collaborative filtering techniques.

### 4.5 Usability Testing

Usability testing checks whether users can navigate the application, understand its features, and interact with the recommendation system without difficulty.

### 4.6 Deployment Testing

Deployment testing verifies whether the application works correctly after being published on Streamlit Community Cloud.

The public application URL was opened, and the deployed interface and major application functionalities were checked.

## 5. Functional Test Cases

The following functional test cases were executed successfully.

| Test ID | Test Scenario | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| TC01 | Open the application | Home page loads successfully | Home page loaded successfully | Passed |
| TC02 | Register a new user | Account is created | New user account created successfully | Passed |
| TC03 | Register with existing username | Duplicate registration rejected | Duplicate username was rejected | Passed |
| TC04 | Login with valid credentials | User logs in successfully | User logged in successfully | Passed |
| TC05 | Login with incorrect password | Login rejected | Invalid login was rejected | Passed |
| TC06 | Logout from account | Session ends successfully | User logged out successfully | Passed |
| TC07 | Search by TED Talk title | Matching talks displayed | Matching TED Talks displayed | Passed |
| TC08 | Search by speaker name | Matching talks displayed | Matching TED Talks displayed | Passed |
| TC09 | Search for nonexistent talk | No-results message displayed | Appropriate no-results message displayed | Passed |
| TC10 | Submit a rating | Rating is saved | Rating saved successfully | Passed |
| TC11 | Like or dislike a talk | Interaction is saved | User interaction saved successfully | Passed |
| TC12 | Save a TED Talk | Talk is bookmarked | TED Talk bookmarked successfully | Passed |
| TC13 | Request recommendations | Recommendations are displayed | Personalized recommendations generated successfully | Passed |
| TC14 | Open user profile | User information is displayed | User profile displayed successfully | Passed |

## 6. Input Validation Testing

Input validation test cases were executed to verify that the application handles incorrect and incomplete inputs appropriately.

| Test ID | Input | Expected Behaviour | Actual Result | Status |
|---|---|---|---|---|
| IV01 | Empty username | Validation message displayed | Empty username handled correctly | Passed |
| IV02 | Empty password | Validation message displayed | Empty password handled correctly | Passed |
| IV03 | Existing username | Duplicate account rejected | Duplicate account registration rejected | Passed |
| IV04 | Incorrect login credentials | Login rejected | Incorrect credentials rejected | Passed |
| IV05 | Invalid TED Talk search | No-results message displayed | No-results message displayed correctly | Passed |
| IV06 | Rating outside the allowed range | Invalid rating rejected | Invalid rating handled correctly | Passed |

## 7. Machine Learning Model Integration Testing

The application uses saved model artifacts generated through the project notebooks.

The following components were checked to verify successful integration.

| Component | Expected Result | Actual Result | Status |
|---|---|---|---|
| TED Talk catalogue | 2,550 talks loaded | All 2,550 TED Talks loaded successfully | Passed |
| TF-IDF vectorizer | Loaded successfully | TF-IDF vectorizer loaded successfully | Passed |
| TF-IDF matrix | 2,550 talk representations | All 2,550 talk representations available | Passed |
| User-item matrix | 30 × 2,550 | Matrix loaded with the expected dimensions | Passed |
| User similarity matrix | 30 × 30 | User similarity matrix loaded successfully | Passed |
| Best hybrid weights | Loaded or fallback applied | Hybrid weights handled successfully | Passed |
| Cleaned TED Talks dataset | Loaded successfully | Cleaned dataset loaded successfully | Passed |

The application successfully integrated the saved machine learning models and datasets.

## 8. Recommendation Testing

Recommendation testing was performed to verify the behaviour of the Hybrid Recommendation System.

The following checks were completed:

1. Selected a TED Talk from the application.
2. Generated recommendations using the hybrid recommendation approach.
3. Verified that recommended Talk IDs exist in the TED Talk catalogue.
4. Verified that the selected talk is not recommended to the same user.
5. Checked that multiple recommendations are displayed.
6. Submitted new user interactions.
7. Verified that subsequent recommendations use the available updated interaction information.

### Recommendation Testing Results

The recommendation system generated valid recommendations using content-based and collaborative filtering techniques.

The content-based recommendation component uses the complete catalogue of 2,550 TED Talks.

The collaborative filtering component uses the available simulated interactions from 30 users and the first 50 TED Talks.

The hybrid approach combines the available content-based and collaborative filtering information to generate recommendations.

### Recommendation Limitations

The project contains simulated interactions for 30 users and the first 50 TED Talks.

Therefore, collaborative filtering has limited historical interaction information.

Content-based filtering can use the complete catalogue of 2,550 TED Talks.

## 9. Performance and Usability Testing

The application was checked for usability and responsiveness.

The following areas were evaluated:

- Application loading.
- TED Talk search response.
- Recommendation generation.
- Navigation between application pages.
- Registration and login functionality.
- Display of error and success messages.
- Overall application layout.

### Performance Testing Results

| Test | Measurement | Result | Status |
|---|---|---|---|
| Application startup | Application loading | Application started successfully | Passed |
| TED Talk search | Search response | Search returned matching results successfully | Passed |
| Recommendation generation | Recommendation response | Recommendations generated successfully | Passed |
| User login | Login response | Login completed successfully | Passed |

The application performed the tested operations successfully without blocking errors.

## 10. Testing Results and Observations

The testing process confirmed that the major functionalities of the Personalized TED Talks Recommendation System work as expected.

The following observations were recorded:

- New users can register successfully.
- Existing users can log in using valid credentials.
- Invalid login credentials are rejected.
- Duplicate usernames are handled correctly.
- Users can search TED Talks using titles and speaker names.
- User ratings, likes, dislikes, and bookmarks are handled successfully.
- Personalized recommendations are generated using the hybrid recommendation approach.
- The complete TED Talk catalogue is loaded successfully.
- Saved machine learning models are integrated with the Streamlit application.
- User profile information is displayed correctly.
- Application navigation and the interface work as expected.
- The deployed application is accessible through its public Streamlit URL.

### Final Local Testing Summary

| Category | Total Test Cases | Passed | Failed | Not Tested |
|---|---:|---:|---:|---:|
| Functional Testing | 14 | 14 | 0 | 0 |
| Input Validation | 6 | 6 | 0 | 0 |
| Model Integration | 7 | 7 | 0 | 0 |
| **Total** | **27** | **27** | **0** | **0** |

**Overall Local Testing Result:** All 27 listed test cases passed successfully.

## 11. Errors Identified and Corrections

During application development, some usability and functionality issues were identified and addressed.

| Issue Identified | Correction Applied | Final Result |
|---|---|---|
| Logout navigation error | Updated logout and session handling | Logout works successfully |
| Slow TED Talk search | Improved the search and filtering implementation | Search works successfully |
| Model integration issues | Checked model paths and compatibility with the complete catalogue | Models load successfully |
| User input validation issues | Added appropriate input validation | Invalid inputs are handled correctly |

After applying the corrections, the affected functionalities were tested again and worked as expected.

No outstanding critical application errors were observed during the completed tests.

## 12. Deployment Testing

The application was successfully deployed using **Streamlit Community Cloud**.

### Deployment Details

| Component | Details |
|---|---|
| Deployment Platform | Streamlit Community Cloud |
| Source Code Repository | GitHub |
| Repository | `vsambashivareddy2038/ted-talks-recommender` |
| Deployment Branch | `samba-shiva-reddy` |
| Main Application File | `app.py` |
| Python Version | 3.14 |
| Deployment Status | Successfully Deployed |
| Application URL | https://personalized-ted-talk-recommender.streamlit.app/ |

### Deployment Test Cases

| Test ID | Test Scenario | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| DT01 | Open public application URL | Application opens successfully | Deployed application opened successfully | Passed |
| DT02 | Load application home page | Home page displays correctly | Home page displayed correctly | Passed |
| DT03 | Open registration interface | Registration interface is accessible | Registration interface displayed correctly | Passed |
| DT04 | Access application features | Major application features work correctly | Application functionality checked successfully | Passed |

The deployed application was opened successfully, and its major functionalities were confirmed to be working.

### Important Deployment Consideration: Data Persistence

The application uses CSV files for storing user information and interactions.

On Streamlit Community Cloud, files written to the application's local filesystem are not guaranteed to persist across restarts, redeployments, or instance replacement.

Therefore:

- User accounts and interactions stored in local CSV files may be lost after an application restart or redeployment.
- The current CSV-based implementation is suitable for an academic demonstration.
- A persistent external database, such as PostgreSQL or MongoDB, is recommended for long-term storage.

This limitation should be considered before using the application with real users.

## 13. Final Testing Summary

The project completed local functional testing, input validation, machine learning integration testing, recommendation testing, and deployment verification.

| Testing Category | Result |
|---|---|
| Functional Testing | Passed |
| Input Validation Testing | Passed |
| Model Integration Testing | Passed |
| Recommendation Testing | Passed |
| Performance and Usability Testing | Passed |
| Streamlit Cloud Deployment | Successful |
| Public Application Access | Verified |

The local test suite recorded 27 successful test cases, with no failed or untested cases.

The deployed application was also opened successfully, and its major functionalities were checked.

## 14. Conclusion

The testing of the Personalized TED Talks Recommendation System confirmed that its major functionalities work correctly.

Functional testing, input validation testing, machine learning model integration testing, recommendation testing, usability testing, and deployment verification were completed successfully.

The application supports user registration, authentication, TED Talk discovery, user interactions, and personalized recommendations using the Hybrid Recommendation System.

The application was successfully deployed on Streamlit Community Cloud and is accessible through its public URL.

The project is ready for academic demonstration based on the completed testing. For future production use, persistent database storage and additional real-world testing are recommended.

---

## 15. Project Information

**Project Title:** Personalized TED Talks Recommendation System Using Machine Learning

**Domain:** Machine Learning and Recommendation Systems

**Programming Language:** Python

**Application Framework:** Streamlit

**Deployment Platform:** Streamlit Community Cloud

**GitHub Repository:** https://github.com/vsambashivareddy2038/ted-talks-recommender

**Live Application:** https://personalized-ted-talk-recommender.streamlit.app/

**Project Status:** Successfully developed, tested, and deployed.

**Note:** This project was developed for academic and learning purposes. The collaborative-filtering component uses simulated interaction data for initial experimentation and evaluation.