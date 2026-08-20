# 🏠 Housing Price Predictor

A machine learning web app that predicts house prices based on key property features, built with **Streamlit** and **scikit-learn**.

## 📋 About

This app uses a pre-trained ML pipeline to predict housing prices instantly. Enter house details in the sidebar (square footage, bedrooms, bathrooms, age, and distance to city center) and get a real-time price prediction along with model performance metrics and visualizations.

## ✨ Features

- 🎯 Instant price prediction based on house features
- 📊 Model performance metrics (MSE, RMSE, R² Score)
- 📈 Actual vs Predicted price visualization
- 📉 Prediction placement within overall price distribution
- 🗂️ View raw dataset directly in the app

## 🛠️ Tech Stack

- **Streamlit** – Web app interface
- **scikit-learn** – Machine learning pipeline
- **pandas / numpy** – Data handling
- **matplotlib** – Visualizations
- **joblib** – Model serialization

## 📁 Project Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `housing_data.csv` | Dataset used for training/evaluation |
| `housing_price_pipeline.joblib` | Pre-trained ML pipeline |
| `requirements.txt` | Python dependencies |

## 🚀 How to Run

1. Clone this repository
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the app
```bash
streamlit run app.py
```

4. Open your browser at `http://localhost:8501`

## 📊 Input Features

| Feature | Description |
|---------|--------------|
| Square Footage | Size of the house (sq ft) |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Age | Age of the house (years) |
| Distance to City | Distance to city center (km) |

## 📈 Model Performance

The app evaluates the model on a held-out test set and displays:
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score** (Coefficient of Determination)

## 📝 License

This project is open source and available for learning purposes.
