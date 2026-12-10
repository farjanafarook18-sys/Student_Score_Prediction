# Student Exam Score Prediction

## 1. Project Overview

Student Exam Score Prediction is a machine learning project that predicts a student's exam score based on academic, demographic, and lifestyle-related information.

The project uses Python, Scikit-learn, and Streamlit to build a complete machine learning prediction system. Users can enter student information through a web interface and receive a predicted exam score.

- **Problem Type:** Regression
- **Target Variable:** `exam_score`
- **Best Model:** Gradient Boosting Regressor
- **Evaluation Metrics:** Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)

## 2. Dataset

This project uses the **Predicting Student Test Scores** dataset from Kaggle Playground Series S6E1.

**Dataset Source:**  
https://www.kaggle.com/competitions/playground-series-s6e1/data

The dataset is synthetic and contains student-related information, including age, study hours, class attendance, sleep habits, study methods, and exam difficulty.

The training dataset contains **630,000 rows and 13 columns**. The target variable is `exam_score`.

The `id` column is excluded from model training because it is an identifier rather than a meaningful prediction feature.

## 3. Features Used

The model uses the following 11 input features:

- Age
- Gender
- Course
- Study Hours
- Class Attendance
- Internet Access
- Sleep Hours
- Sleep Quality
- Study Method
- Facility Rating
- Exam Difficulty

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and its characteristics.

The analysis includes:

- Dataset shape and information
- Data types and missing value checking
- Duplicate row checking
- Statistical summary
- Exam score distribution
- Correlation between numerical features

The EDA script generates the following visualizations:

- `score_distribution.png`
- `correlation.png`

These visualizations are saved in the `reports/` directory.

## 5. Data Preprocessing

The following preprocessing steps were applied:

- Converted numeric columns to appropriate numeric data types.
- Checked for missing values and duplicate rows.
- Removed rows with missing target values.
- Used median imputation for missing numerical values.
- Used most frequent imputation for missing categorical values.
- Applied StandardScaler to numerical features.
- Applied One-Hot Encoding to categorical features.
- Excluded the `id` column from model training.

The dataset was divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training Set | 70% |
| Validation Set | 15% |
| Testing Set | 15% |

The test set was kept separate from model training and validation to prevent data leakage.

## 6. Machine Learning Models

Three regression models were trained and compared:

1. **Linear Regression** – Used as the baseline model.
2. **Random Forest Regressor** – Used as a stronger ensemble learning model.
3. **Gradient Boosting Regressor** – Used as another ensemble learning model.

The models were compared using validation RMSE and MAE. The model with the lowest validation RMSE was selected.

**Gradient Boosting Regressor** achieved the best validation performance and was selected as the final model.

The selected model was then evaluated on the separate test set.

## 7. Model Evaluation

The final model achieved the following results on the test set:

| Evaluation Metric | Result |
|---|---:|
| RMSE | 8.8296 |
| MAE | 7.0595 |

- **RMSE (Root Mean Squared Error):** Measures the square root of the average squared prediction errors. It gives more weight to larger errors.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted scores.

## 8. Streamlit Application

A Streamlit web application was developed to make the trained model accessible through a user-friendly interface.

Users can:

- Enter student information through input fields.
- Generate a predicted exam score.
- View the model's evaluation metrics.
- View an approximate prediction error range.
- Explore feature importance information.

The application loads the previously saved model from `models/best_model.joblib`. It does not retrain the model when the application starts.

## 9. Project Structure

```text
Student_Score_Prediction/
│
├── data/
│   └── raw/
│       ├── train.csv
│       └── sample_submission.csv
│
├── models/
│   └── best_model.joblib
│
├── reports/
│   ├── correlation.png
│   ├── score_distribution.png
│   └── model_comparison.csv
│
├── app.py
├── eda.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Student_Score_Prediction
```

### Step 2: Create a Virtual Environment

For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

### Step 3: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 5: Run the Application

```powershell
python -m streamlit run app.py
```

The Streamlit application will open in the browser.

## 11. Running the Analysis and Training Scripts

To generate the EDA visualizations:

```powershell
python eda.py
```

To run the data preprocessing and model training pipeline:

```powershell
python train.py
```

The training script saves the selected trained model as `models/best_model.joblib` and the model comparison results as `reports/model_comparison.csv`.

**Note:** Model training is not required every time the Streamlit application is launched. The application uses the saved trained model.

## 12. References

1. Kaggle. *Predicting Student Test Scores – Playground Series S6E1.* https://www.kaggle.com/competitions/playground-series-s6e1/data

2. Alalawi, K., Athauda, R., & Chiong, R. (2023). Contextualizing the current state of research on the use of machine learning for student performance prediction: A systematic literature review. *Engineering Reports, 5*(12), e12699.