# 🎓 Student Placement Prediction & Skill Gap Analysis

## 📌 Project Overview

Student Placement Prediction & Skill Gap Analysis is a complete Machine Learning project that will predict the probability of being placed or not for a student based on academic performance, technical skills, internship experience and project work.

Additionally, the application includes personalised skill-gap recommendations, bench-marking against successful students, interactive analytics dashboards, model performance evaluation and downloadable PDF reports.

---

## 🚀 Key Features

### 🎯 Placement Prediction

- Makes predictions about the status of a student to be placed in/out of a course based on a trained Random Forest Classifier.
- Shows the probability of placing and readiness score.
- Has a clearly stated placement outcome of Placed / Not Placed.

### 📈 Skill Gap Analysis

- Identifies missing skills and improvement areas.
- Generates personalized recommendations.
- Helps students to identify the changes that need to be made for the next placement opportunity.
### 📊 Analytics Dashboard

- Placement distribution analysis.
- Skill distribution visualization.
- Heat map of correlations between features and outcomes of placement.
- Visualisation examples of the dataset.
- Interactive insights into dataset.

### 📉 Model Performance Dashboard

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report

### 🏆 Student Benchmarking

- Compares student profile against average placed students.
- Displays benchmarking metrics.
- Highlights strengths and weaknesses.

### 🕸️ Career Readiness Radar Chart

- Visual comparison between the student's profile and benchmark values.
- Easy-to-understand readiness visualization.

### 📄 PDF Report Generation

- Professional PDF report download.
- Includes:
  - Student Profile
  - Prediction Result
  - Placement Probability
  - Strengths
  - Areas for Improvement

### 📓 Exploratory Data Analysis (EDA)

- Dataset Overview
- Data Quality Checks
- Missing Value Analysis
- Univariate Analysis
- Placement Analysis
- Correlation Analysis
- Business Insights

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Matplotlib
- Seaborn
- ReportLab
- Jupyter Notebook

---

## 📂 Project Structure

```text
student-placement-prediction-and-skill-gap-analysis/
│
├── App.py
├── dataset_generator.py
│
├── data/
│   └── students.csv
│
├── models/
│   └── placement_model.pkl
│
├── notebooks/
│   └── EDA.ipynb
│
├── pages/
│   ├── 1_Analytics_Dashboard.py
│   ├── 2_Model_Performance.py
│   └── 3_Student_Benchmarking.py
│
├── src/
│   ├── predict.py
│   ├── skill_gap.py
│   └── train_model.py
│
└── README.md
```

---

## 🤖 Machine Learning Workflow

1. Generate synthetic student dataset.
2. Perform data validation and quality checks.
3. Conduct Exploratory Data Analysis (EDA).
4. Train a Random Forest Classifier.
5. Evaluate model performance.
6. Save the trained model.
7. Build dashboards using Streamlit.
8. Generate predictions and recommendations.
9. Export professional PDF reports.

---

## 📊 Dashboards Included

- 🎓 Placement Prediction Dashboard
- 📊 Analytics Dashboard
- 📉 Model Performance Dashboard
- 🏆 Student Benchmarking Dashboard

---

## ▶️ Installation

### Clone the Repository

```bash
git clone https://github.com/mohd-zaid11/student-placement-prediction-and-skill-gap-analysis.git
```

### Navigate to the Project Directory

```bash
cd student-placement-prediction-and-skill-gap-analysis
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run App.py
```

---

## 📸 Screenshots

### 🎓 Main Dashboard

<p align="center">
  <img src="screenshots/Dashboard_1.png" width="45%">
  <img src="screenshots/Dashboard_2.png" width="45%">
</p>

---

### 📊 Analytics Dashboard

<p align="center">
  <img src="screenshots/AnalyticsDashboard_1.png" width="45%">
  <img src="screenshots/AnalyticsDashboard_2.png" width="45%">
</p>

---

### 📉 Model Performance Dashboard

<p align="center">
  <img src="screenshots/ModelPerformance_1.png" width="45%">
  <img src="screenshots/ModelPerformance2.png" width="45%">
</p>

---

### 🏆 Student Benchmarking Dashboard

<p align="center">
  <img src="screenshots/StudentBenchmarking_1.png" width="45%">
  <img src="screenshots/StudentBenchmarking_2.png" width="45%">
</p>

---

## 📈 Model Information

| Model | Algorithm |
|---------|---------|
| Placement Predictor | Random Forest Classifier |

### Input Features

- CGPA
- Aptitude Score
- Communication Score
- Internship
- Projects
- Python Skill
- SQL Skill
- Power BI Skill

### Target Variable

- Placement Status (0 = Not Placed, 1 = Placed)

---

## 🔮 Future Improvements

- SHAP Explainability
- Batch CSV Prediction
- Hyperparameter Tuning
- Cloud Deployment
- Real Placement Dataset Integration
- User Authentication

---

## 👨‍💻 Author

**Mohd Zaid Bin Haneef**

Machine Learning | Data Analytics | Python

GitHub: https://github.com/mohd-zaid11

---

⭐ If you found this project useful, consider giving it a star on GitHub.