from flask import Flask, request, render_template
import numpy as np
import pickle
import sklearn

# Loading the models
try:
    dtr = pickle.load(open('dtr.pkl', 'rb'))
    preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
except FileNotFoundError:
    dtr, preprocessor = None, None
    print("Model files not found. Make sure 'dtr.pkl' and 'preprocessor.pkl' are available.")

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route("/predict", methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract form data
            Year = float(request.form['Year'])
            average_rain_fall_mm_per_year = float(request.form['average_rain_fall_mm_per_year'])
            pesticides_tonnes = float(request.form['pesticides_tonnes'])
            avg_temp = float(request.form['avg_temp'])
            Area = request.form['Area']
            Item = request.form['Item']

            # Verify if model files were loaded successfully
            if dtr is None or preprocessor is None:
                raise FileNotFoundError("Model files not loaded. Please check the paths for 'dtr.pkl' and 'preprocessor.pkl'.")

            # Create a feature array and convert it to a format accepted by the preprocessor
            features = np.array([[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]], dtype=object)
            
            # Transform the features using the preprocessor
            transformed_features = preprocessor.transform(features)
            
            # Predict the crop yield
            prediction = dtr.predict(transformed_features)[0]  # Get the first value from the prediction
            
            # Render the prediction in the template
            return render_template('index.html', prediction=round(prediction, 2))
        except Exception as e:
            # Handle errors and return an error message
            error_message = f"An error occurred during prediction: {str(e)}"
            return render_template('index.html', error=error_message)

if __name__ == "__main__":
    app.run(debug=True)
