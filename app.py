from flask import Flask, render_template, request
import pickle
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    sqft_living = float(request.form["sqft_living"])
    bedrooms = float(request.form["bedrooms"])
    bathrooms = float(request.form["bathrooms"])

    features = np.array([[sqft_living, bedrooms, bathrooms]])

    prediction = model.predict(features)

    return render_template(
    "index.html",
    prediction_text=f"Predicted House Price: ₹{prediction[0]:,.2f}",
    sqft_living=sqft_living,
    bedrooms=bedrooms,
    bathrooms=bathrooms
)

# Run app
if __name__ == "__main__":
    app.run(debug=True)

