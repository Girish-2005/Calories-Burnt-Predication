from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load saved model
model = pickle.load(open("calories_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from form
    age = int(request.form['age'])
    gender = int(request.form['gender'])  # 0=Female, 1=Male
    height = float(request.form['height'])
    weight = float(request.form['weight'])
    duration = float(request.form['duration'])
    heart_rate = float(request.form['heart_rate'])
    body_temp = float(request.form['body_temp'])
    
    # Arrange inputs
    features = np.array([[age, gender, height, weight, duration, heart_rate, body_temp]])
    
    # Predict
    prediction = model.predict(features)[0]
    
    return render_template('index.html', prediction_text=f"🔥 Estimated Calories Burned: {round(prediction, 2)} kcal")

if __name__ == "__main__":
    app.run(debug=True)
