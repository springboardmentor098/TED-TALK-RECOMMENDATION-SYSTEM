# Testing Report

## Personalized TED Talks Recommendation System Using Machine Learning

## 1. Introduction

Testing is an important stage in the development of the Personalized TED Talks Recommendation System.

The purpose of testing is to verify that the Streamlit application, recommendation models, user interactions, and data storage components work correctly.

The application was tested to ensure that its major functionalities operate as expected and that the machine learning models are properly integrated with the application.

This report describes the testing procedures, test cases, results, and observations obtained during the evaluation of the application.

## 2. Testing Objectives

The main objectives of testing are:

- Verify that the application starts successfully.
- Test user registration and login functionality.
- Validate user inputs.
- Verify TED Talk search functionality.
- Test user interaction features.
- Confirm that recommendations are generated correctly.
- Verify integration with saved machine learning models.
- Identify and resolve application errors.
- Check the overall usability and performance of the application.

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

## 4. Testing Methodology

The application was tested using the following approaches.

### 4.1 Functional Testing

Functional testing verifies whether individual application features work as expected.

The following functionalities were tested:

- User registration
- User login and logout
- TED Talk searching
- Rating and liking talks
- Saving or bookmarking talks
- Generating personalized recommendations
- Viewing user profiles

### 4.2 Input Validation Testing

Input validation testing checks how the application handles valid and invalid user inputs.

The application was tested with empty fields, incorrect credentials, duplicate usernames, and invalid searches.

### 4.3 Integration Testing

Integration testing verifies whether the Streamlit application correctly communicates with the saved machine learning models and datasets.

The TED Talk catalogue, TF-IDF vectorizer, TF-IDF matrix, user-item interaction matrix, user similarity matrix, and hybrid recommendation weights were checked.

### 4.4 Recommendation Testing

Recommendation testing verifies whether the Hybrid Recommendation System generates valid and relevant TED Talk recommendations using content-based and collaborative filtering techniques.

### 4.5 Usability Testing

Usability testing checks whether users can navigate the application, understand its features, and interact with the recommendation system without difficulty.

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

The following components were tested to verify successful integration.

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

The hybrid approach combines the available content-based and collaborative filtering information to generate personalized recommendations.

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
- The application navigation and interface work as expected.

### Final Testing Summary

| Category | Total Test Cases | Passed | Failed | Not Tested |
|---|---:|---:|---:|---:|
| Functional Testing | 14 | 14 | 0 | 0 |
| Input Validation | 6 | 6 | 0 | 0 |
| Model Integration | 7 | 7 | 0 | 0 |
| **Total** | **27** | **27** | **0** | **0** |

**Overall Testing Result:** All 27 listed test cases passed successfully.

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

Deployment testing is performed separately from local application testing.

The local application was tested successfully.

The following checks should be completed after deployment:

- Verify that the public application URL opens.
- Verify that the home page loads.
- Test registration and login.
- Test TED Talk searching.
- Test recommendation generation.
- Check application logs for errors.
- Verify how user data behaves after an application restart.

**Deployment Platform:** Streamlit Community Cloud (planned)

**Deployment URL:** To be added after successful deployment.

**Deployment Status:** Pending deployment verification.

## 13. Conclusion

The testing of the Personalized TED Talks Recommendation System confirmed that its major functionalities work correctly.

Functional testing, input validation testing, machine learning model integration testing, recommendation testing, and usability testing were performed successfully.

All 27 listed test cases passed, with no failed or untested cases remaining in the completed local testing.

The application successfully supports user registration, authentication, TED Talk discovery, user interactions, and personalized recommendations using the Hybrid Recommendation System.

The project is ready for final demonstration based on the completed local testing. Deployment verification will be completed separately after the application is published.

