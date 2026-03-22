# 🎓 Student Performance Predictor

> A Machine Learning project that predicts whether a student will **Pass or Fail** based on study habits, attendance, and personal factors — built with Python & Scikit-learn.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## 📌 Project Overview

This project uses **supervised machine learning** to predict student academic outcomes. Given features like study hours, attendance percentage, and previous scores, the model classifies a student as likely to **Pass** or **Fail**.

### 🎯 Goals
- Practice end-to-end ML pipeline (data → EDA → model → evaluation)
- Compare multiple ML algorithms
- Visualize insights from data

---

## 📁 Project Structure

```
student-performance-predictor/
│
├── data/
│   └── students.csv          # Generated dataset (1000 students)
│
├── notebooks/
│   └── plots/
│       ├── eda.png                  # Exploratory Data Analysis charts
│       ├── confusion_matrix.png     # Model evaluation
│       └── feature_importance.png  # What matters most
│
├── models/
│   ├── best_model.pkl        # Saved best ML model
│   └── scaler.pkl            # Feature scaler
│
├── src/
│   ├── generate_data.py      # Synthetic dataset generator
│   ├── train_model.py        # Model training & evaluation
│   └── predict.py            # Predict for new students
│
├── requirements.txt
└── README.md
```

---

## 🧠 Features Used

| Feature | Description |
|---|---|
| `study_hours` | Daily study hours (1–10) |
| `attendance_pct` | Attendance percentage (40–100%) |
| `prev_score` | Previous exam score (0–100) |
| `sleep_hours` | Average sleep per night |
| `extra_classes` | Enrolled in extra coaching (0/1) |
| `internet_access` | Has internet at home (0/1) |
| `parental_edu` | Parental education level (1–3) |
| `gender` | Gender (0=Female, 1=Male) |

**Target:** `pass_fail` → 1 = Pass, 0 = Fail

---

## 🤖 Models Compared

| Model | Accuracy |
|---|---|
| Logistic Regression | ~85% |
| **Random Forest Classifier** | **~91%** ✅ |

The **Random Forest Classifier** was selected as the best model based on accuracy.

---

## 📊 Key Insights

- **Study hours** and **previous score** are the strongest predictors of performance
- Students with **>75% attendance** have significantly higher pass rates
- **Extra classes** provide a measurable boost to scores

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/student-performance-predictor.git
cd student-performance-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python src/generate_data.py
```

### 4. Train the models
```bash
python src/train_model.py
```

### 5. Predict for new students
```bash
python src/predict.py
```

---

## 📈 Sample Output

```
=============================================
   Student Performance Predictor – Results
=============================================

Student 1:
  Study Hours   : 8.0h/day
  Attendance    : 90.0%
  Previous Score: 85.0
  Prediction    : ✅ PASS

Student 2:
  Study Hours   : 2.0h/day
  Attendance    : 55.0%
  Previous Score: 40.0
  Prediction    : ❌ FAIL
=============================================
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas** – Data manipulation
- **NumPy** – Numerical operations
- **Scikit-learn** – ML models & evaluation
- **Matplotlib / Seaborn** – Data visualization
- **Joblib** – Model serialization

---

## 📚 What I Learned

- How to build a full ML pipeline from scratch
- Difference between **Regression** and **Classification** problems
- How to evaluate models using accuracy, confusion matrix, and classification report
- Importance of **feature scaling** for linear models
- How to interpret **feature importance** from tree-based models

---

## 🔮 Future Improvements

- [ ] Build a web UI using **Streamlit** for live predictions
- [ ] Use a real-world dataset (e.g., UCI Student Performance Dataset)
- [ ] Add hyperparameter tuning with `GridSearchCV`
- [ ] Deploy the model to **Hugging Face Spaces**

---

## 📄 License

This project is licensed under the MIT License.

---

*Built as part of my Data Science learning journey 🚀*
