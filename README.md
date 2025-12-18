
 📊 Customer Satisfaction Analytics Dashboard

A **data-driven analytics and machine learning dashboard** built using **Python and Streamlit** to analyze customer support tickets, identify satisfaction patterns, and predict customer satisfaction using ML.

---

## 🔍 Project Overview

This project focuses on **understanding customer satisfaction** by analyzing support ticket data across multiple dimensions such as response time, ticket priority, support channel, customer demographics,
and time-based trends.

The dashboard provides:

* Interactive visual analytics
* Business-focused insights
* Machine learning–based satisfaction prediction

---

## 🎯 Objectives

* Analyze customer satisfaction trends and patterns
* Measure support performance using response time and ticket metrics
* Identify high-risk dissatisfaction areas
* Predict high customer satisfaction using machine learning
* Deliver insights through an interactive dashboard

---

## 🛠️ Tech Stack

* **Python**
* **Streamlit** – Interactive dashboard
* **Pandas & NumPy** – Data processing
* **Plotly** – Interactive visualizations
* **Scikit-learn** – Machine Learning (Random Forest)
* **Jupyter Notebook** – Data cleaning & preprocessing

---

## 📂 Project Structure

```
├── Dashboard.py                 # Streamlit dashboard application
├── Data_Cleaning.ipynb          # Data cleaning & preprocessing
├── cleaned_customer_support_tickets.csv
├── README.md
```

---

## 🧹 Data Cleaning (Data_Cleaning.ipynb)

The data preprocessing notebook performs:

* Handling missing values
* Converting date-time columns
* Feature engineering:

  * Response Time (hours)
  * Satisfaction categories
  * Age groups
  * Response time buckets
* Ensuring clean, analysis-ready data for the dashboard

---

## 📊 Dashboard Features

### 🔹 Key Performance Indicators (KPIs)

* Average customer satisfaction
* High satisfaction percentage
* Median response time
* Total ticket count

---

### 🔹 Interactive Filters

* Product selection
* Satisfaction levels
* Age groups
* Ticket priority

---

### 🔹 Visual Analytics

* Customer satisfaction distribution
* Response time impact on satisfaction
* Ticket volume & satisfaction by:

  * Age group
  * Gender
  * Support channel
  * Priority level
* Hourly & daily trends
* Weekday vs weekend analysis

---

### 🔹 Business Insights

* Identification of peak satisfaction hours
* High-risk time periods with low satisfaction
* Best-performing support channels
* Customer segments needing improvement
* Resource allocation insights

---

## 🤖 Machine Learning Module

### Model Used

* **Random Forest Classifier**

### Prediction Goal

* Predict whether a customer will have **High Satisfaction (Rating ≥ 4)**

### Features Used

* Response Time (hours)
* Customer Age
* Ticket Priority (one-hot encoded)

### ML Outputs

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Feature Importance Analysis

---

## 📈 Key ML Insights

* Response time is the **strongest predictor** of satisfaction
* Customer demographics influence satisfaction behavior
* Ticket priority impacts both response speed and satisfaction
* Model provides reliable trend-level predictions

---

## 🚀 How to Run the Project

1. Install dependencies:

```bash
pip install streamlit pandas numpy plotly scikit-learn
```

2. Run the dashboard:

```bash
streamlit run Dashboard.py
```

3. Open the app in your browser (default: `http://localhost:8501`)

---

## 📌 Use Cases

* Customer support performance analysis
* SLA monitoring
* Satisfaction risk prediction
* Business decision support
* Operations optimization

---

## 🏁 Conclusion

This project demonstrates the **end-to-end data science workflow**:

* Data cleaning
* Exploratory analysis
* Interactive visualization
* Business insight generation
* Machine learning modeling



