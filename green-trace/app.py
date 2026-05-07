from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    fuel = float(request.form['fuel'])
    electricity = float(request.form['electricity'])
    waste = float(request.form['waste'])

    prediction = model.predict([[fuel, electricity, waste]])

    return render_template(
        'index.html',
        prediction=round(prediction[0], 2)
    )

if __name__ == '__main__':
    app.run(debug=True)