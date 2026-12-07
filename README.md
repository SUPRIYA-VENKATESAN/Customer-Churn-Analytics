
# Customer Churn Analytics & Prediction System


LIVE DASHBOARD : https://customer-churn-analytics-oxxrbvcmz3mayicsrncmsq.streamlit.app/

## Project Overview
An end-to-end Customer Churn Analytics system that analyzes customer behavior, identifies churn patterns, and predicts customers who may leave a service provider.

## Technologies Used
- Python
- Pandas
- NumPy
- SQL (SQLite)
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit

## Dataset
- 7,043 customer records
- 21 original features
- Target variable: Churn

## Project Features
1. Data collection and preprocessing
2. Exploratory Data Analysis
3. Customer churn visualization
4. SQL database integration
5. Logistic Regression and Random Forest model comparison
6. Customer churn prediction
7. Interactive Streamlit dashboard
8. Customer filtering and CSV export

## Machine Learning Results

| Model | Accuracy | F1 Score | ROC AUC |
|---|---:|---:|---:|
| Logistic Regression | 73.81% | 61.36% | 84.13% |
| Random Forest | 75.09% | 59.79% | 83.15% |

Logistic Regression was selected based on its higher F1 score.

## How to Run

1. Clone this repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Run the application:

   streamlit run app.py

## Project Structure

- data/ - Dataset and SQLite database
- models/ - Saved ML model
- reports/ - Analysis and visualizations
- app.py - Streamlit application
- ml_model.py - Machine learning
- database.py - SQL integration
- analysis.py - Data analysis
- visualizations.py - Data visualization
- download_data.py - Dataset download

## Author
Supriya V
