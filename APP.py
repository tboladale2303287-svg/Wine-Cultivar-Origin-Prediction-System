from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load("model/wine_cultivar_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from the form
    features = [float(x) for x in request.form.values()]
    
    # Convert to numpy array and reshape
    final_features = np.array(features).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(final_features)[0]
    
    # Show result on the page
    return render_template('index.html', prediction_text=f'Predicted Cultivar: {prediction}')

if __name__ == "__main__":
    app.run(debug=True)
