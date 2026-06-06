from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model
model = joblib.load('models/gender_model.pkl')

# Load vectorizer
vectorizer = joblib.load('models/vectorizer.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    name = request.form['name']

    # Convert input
    data = vectorizer.transform([name])

    # Predict gender
    prediction = model.predict(data)

    result = prediction[0]

    return render_template(
        'index.html',
        prediction=result,
        entered_name=name
    )

if __name__ == '__main__':
    app.run(debug=True)