import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load the data
# Make sure 'train.csv' is in the same directory as your Python script
data = pd.read_csv('train.csv')

# 2. Select your features (X) and target variable (y)
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']
X = data[features]
y = data['SalePrice']

# Check for any missing values in our selected columns and fill them (if any)
X = X.copy() # Avoid SettingWithCopyWarning
X.fillna(0, inplace=True)

# 3. Split the data into training and testing sets
# We use 80% of the data to train the model, and 20% to test it.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make Predictions on the test set
y_pred = model.predict(X_test)

# 6. Evaluate the Model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("--- Model Evaluation ---")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (R2): {r2:.4f}")

# Look at the coefficients to see how much value each feature adds
print("\n--- Feature Coefficients ---")
for feature, coef in zip(features, model.coef_):
    print(f"{feature}: Adds ${coef:,.2f} to the house price")

# 7. Optional: Plot Actual vs Predicted Prices
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--') # Line of perfect prediction
plt.title('Actual vs. Predicted House Prices')
plt.xlabel('Actual Sale Price')
plt.ylabel('Predicted Sale Price')
plt.show()
