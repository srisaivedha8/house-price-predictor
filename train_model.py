import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("data/housing.csv")

# Show first 5 rows
print(data.head())

# Remove missing values
data = data.dropna()

# Features (inputs)
X = data[['sqft_living', 'bedrooms', 'bathrooms']]

# Target (output)
y = data['price']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Check accuracy
score = model.score(X_test, y_test)

print("Model Accuracy:", score)

# Save model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")