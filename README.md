🏗️ Predictive Modeling for Concrete Compressive Strength

A data-driven Streamlit dashboard that analyzes, models, and predicts concrete compressive strength using machine learning and GenAI-powered engineering recommendations.

📌 Overview

This project builds an end-to-end predictive modeling application for concrete mix design optimization. It combines:

Statistical analysis

Multiple machine learning models

Interactive visualization

AI-generated engineering recommendations

Professional one-page PDF reporting

The dashboard is designed to be both:

Explainable → Understand how mix components affect strength

Actionable → Receive recommendations to meet target strength

🚀 Features
📊 KPI Insights

Strength-by-bins analysis

Quantile-based grouping

Error bars (SEM)

Clear directional interpretation

🤖 Model Explorer

Explore multiple modeling approaches:

Scatter + OLS Trendline

Multiple Linear Regression (standardized coefficients)

Ridge Regression (handles multicollinearity)

Decision Tree Regressor (depth visualization)

Classification models (Logistic, LDA, QDA, KNN)

Confusion matrix interpretation

🎯 Predict Strength

Interactive mix design sliders

Ridge regression prediction engine

Target comparison gauge visualization

Margin analysis (Pred − Target)

AI-generated structured recommendations

🧠 GenAI Integration

Using OpenRouter (Gemini 2.5 Flash):

Structured output includes:

Executive Summary

Detailed Recommendations

Conclusion

Notes / Assumptions

📄 Professional PDF Report

One-page export including:

Summary

Input mix design

Gauge visualization

Condensed AI recommendations

Clean margins and professional formatting

🛠 Tech Stack

Python

Streamlit

Pandas / NumPy

Scikit-learn

Plotly

ReportLab (PDF generation)

OpenRouter API (GenAI recommendations)

📁 Project Structure
├── app.py
├── concrete.csv
├── requirements.txt
├── .gitignore
└── README.md
⚙️ Installation

Clone the repository:

git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

Create a virtual environment:

python -m venv venv
source venv/bin/activate  # Mac/Linux

Install dependencies:

pip install -r requirements.txt
🔑 OpenRouter Setup (for GenAI)

Set your API key:

export OPENROUTER_API_KEY="your_api_key_here"

Then run:

streamlit run app.py
📈 Model Insights (Key Findings)

Cement → strongest positive driver of strength

Water → strongest negative driver

Age → strong positive curing effect

Superplasticizer → moderate positive (supports water reduction)

Slag & Ash → context-dependent

Aggregates → weaker direct influence

🎯 Use Cases

Concrete mix optimization

Engineering coursework

ML + AI portfolio project

Decision-support dashboards

Interview demonstration project

📌 Future Improvements

Automated mix optimization to reach target strength

Sensitivity analysis module

Model performance metrics (R², RMSE dashboard)

Deployment to Streamlit Cloud / AWS

Multi-page PDF export option

👨‍💻 Author

Harsh Shah
MS Engineering Management
Texas A&M University
