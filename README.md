# Personalized Learning Path Recommender System (IT41043 — Intelligent Systems)

This repository contains the dataset preprocessing scripts and core project structure for the Personalized Learning Path Recommender System, developed as part of the IT41043 Intelligent Systems module at Horizon Campus.

## Team Members
* **ITBIN-2313-0100**
* **ITBIN-2313-0099**

## Module Coordinator
* **Mr. Isuru Madusanka Samarappulige**

---

## Project Structure

```
├── data/
│   ├── raw/                  # Raw student records and log data (to be placed here)
│   └── processed/            # Cleaned, encoded, and normalized datasets
├── models/                   # Serialized ML model binaries and configuration files
├── notebooks/                # Jupyter Notebooks for exploratory data analysis (EDA)
├── src/                      # Source code for training, recommendation, and inference
│   ├── recommender.py        # Collaborative filtering and content-based recommendation logic
│   └── predictor.py          # Decision Tree classification for student risk prediction
├── web/                      # Flask web application frontend and backend
│   ├── templates/            # HTML pages for student and teacher dashboards
│   ├── static/               # CSS styles, JS assets, and images
│   └── app.py                # Main Flask application entrypoint
├── preprocess.py             # Data preprocessing, cleaning, and normalization script
├── requirements.txt          # Python dependency list
└── README.md                 # Project README
```

---

## Getting Started

### 1. Prerequisites
You need Python 3.10+ installed.

### 2. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

*(Note: dependencies include `pandas`, `numpy`, `scikit-learn`, `flask`, `mysql-connector-python`, and `matplotlib`)*

### 3. Running Data Preprocessing
To clean, normalize, and pre-process the student academic records:
```bash
python preprocess.py
```
This script will:
1. Impute missing values (using column medians and modes).
2. Normalize academic and interaction scores to the `[0, 1]` range using a Min-Max Scaler.
3. Perform One-Hot Encoding on categorical attributes (like VARK learning styles).
4. Save the cleaned CSV file under `data/processed/preprocessed_student_records.csv`.
