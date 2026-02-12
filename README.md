# House Price Prediction using Linear Regression

This project predicts house prices using **Linear Regression** in Python.  
It demonstrates a complete Machine Learning pipeline including **data cleaning, preprocessing, model training, evaluation, and visualization**.

---

## 📌 Project Overview
The goal of this project is to build a regression model that can estimate the price of a house based on features such as:

- Area
- Number of Bedrooms
- Bathrooms
- Stories
- Parking
- Air Conditioning
- Basement
- Furnishing Status
- Preferred Area
- and more…

---

## 🧹 Data Preprocessing
The following steps were performed:

- Handling missing values
- Removing duplicate records
- Outlier removal using IQR
- Encoding categorical features using One-Hot Encoding
- Feature scaling using StandardScaler
- Train/Test split (80/20)

---

## 📊 Model Used
**Linear Regression (Scikit-Learn)**

---

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| R² Score | **0.61** |
| MAE (Mean Absolute Error) | **757,676** |
| RMSE (Root Mean Squared Error) | **1,006,243** |

**Interpretation:**  
The model explains ~61% of the variation in house prices, which is considered good performance for a basic linear regression model.

---

## 📷 Visualizations

### Actual vs Predicted Prices
![Actual vs Predicted](Scatter Plot.png)

### Residual Plot
![Residual Plot](Residual Plot.png)

### Correlation Matrix
![Correlation Matrix](Correlation Matrix.png)

---

## 🧠 Key Insights
- **Area** has the strongest positive impact on price.
- **Bathrooms & Air Conditioning** significantly increase house value.
- **Unfurnished houses** tend to have lower prices.
- Parking and number of stories also influence pricing.

---

## 🛠️ Technologies & Libraries Used
- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn



---

## ▶️ How to Run the Project

1. Clone the repository
https://github.com/iamaadarshhh-cmyk/house-price-prediction.git
2. Install dependencies

3. Run the script
