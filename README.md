# 📦 DemandIQ
### AI-Powered Sales Forecasting & Inventory Intelligence

An end-to-end Machine Learning application that forecasts retail sales demand and converts predictions into actionable inventory recommendations.

🌐 **Live Application:** https://demand-iq-wvefbrqclppoqmpzfezn2x.streamlit.app/

💻 **GitHub Repository:** https://github.com/Ayushkumarjha96/demand-iq

---

## 🎯 Problem Statement

Retail businesses frequently struggle with:
- Overstocking and unnecessary inventory costs.
- Product shortages and stockouts.
- Inaccurate sales forecasting.
- Inefficient inventory replenishment.

DemandIQ addresses these challenges using Machine Learning-based demand forecasting and inventory optimization.

## 🚀 Key Features

- **Demand Forecasting:** Predicts future sales using trained ML models.
- **Model Comparison:** Evaluates Random Forest and XGBoost.
- **Interactive Dashboard:** Displays sales trends and business KPIs.
- **Inventory Optimization:** Calculates reorder points and safety stock.
- **Stockout Risk Assessment:** Identifies potential inventory shortages.
- **Future Forecasting:** Supports configurable forecast periods.
- **Sales Anomaly Detection:** Identifies unusual sales observations.
- **Business Intelligence:** Provides actionable inventory insights.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Plotly |
| Model Storage | Joblib |
| Web Application | Streamlit |
| Development | VS Code, Jupyter Notebook |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 🔄 Machine Learning Workflow

Raw Retail Data  
↓  
Data Cleaning  
↓  
Daily Sales Aggregation  
↓  
Exploratory Data Analysis  
↓  
Time-Series Feature Engineering  
↓  
Model Training  
↓  
Model Comparison  
↓  
Model Evaluation  
↓  
Demand Forecasting  
↓  
Inventory Optimization  
↓  
Interactive Streamlit Dashboard

## 🤖 Machine Learning Models

The project compares:

1. Random Forest Regressor
2. XGBoost Regressor

XGBoost was selected as the best-performing model based on the project's evaluation results.

The dashboard uses 22 input features.

## 📊 Model Performance

The deployed dashboard displays the following evaluation metrics:

| Metric | Result |
|---|---:|
| MAE | 80,158 |
| RMSE | 118,219 |
| MAPE | 25.21% |
| WAPE | 9.42% |

These values represent the evaluation results displayed by the current application.

## 📦 Inventory Optimization

DemandIQ transforms demand forecasts into inventory planning recommendations.

It calculates:

- Expected Daily Demand
- Reorder Point
- Safety Stock
- Recommended Inventory
- Days of Inventory
- Stockout Risk

Users can interactively configure:

- Supplier Lead Time
- Target Service Level
- Current Available Inventory
- Forecast Period
- Expected Daily Promotion

## 📁 Project Structure

```text
demand-iq/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│
├── models/
│   ├── best_demand_model.joblib
│   ├── random_forest_model.joblib
│   ├── xgboost_model.joblib
│   ├── model_config.json
│   └── model_comparison.csv
│
├── reports/
│   ├── evaluation_metrics.csv
│   ├── forecast_results.csv
│   └── inventory_recommendations.csv
│
├── src/
│   ├── eda.py
│   ├── prepare_data.py
│   ├── feature_engineering.py
│   ├── feature_schema.py
│   ├── train_models.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── inventory.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

Clone the repository:

```bash
git clone https://github.com/Ayushkumarjha96/demand-iq.git
```

Navigate into the project:

```bash
cd demand-iq
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app/app.py
```

Note: The original large training dataset is excluded from GitHub. Reproduce the training pipeline after placing the required source datasets in the expected data directory.

## 🌐 Deployment

DemandIQ is deployed using Streamlit Community Cloud.

Live Demo:
https://demand-iq-wvefbrqclppoqmpzfezn2x.streamlit.app/

## 🔮 Future Improvements

- Real-time sales data integration.
- Automated inventory replenishment.
- Product-level demand forecasting.
- Advanced hyperparameter optimization.
- Model monitoring and retraining.
- Cloud database integration.

## 👨‍💻 Author

**Ayush Kumar Jha**

B.Tech – Computer Science & Engineering  
Data Science Specialization

GitHub: https://github.com/Ayushkumarjha96

---

⭐ If you find this project interesting, consider giving the repository a star.