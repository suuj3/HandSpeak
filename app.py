from flask import Flask, render_template, request, jsonify
import numpy as np
from keras.models import model_from_json
import base64
import cv2

app = Flask(__name__)

# Load the machine learning model
with open("Model2.0/model20.json", "r") as json_file:
    model_json = json_file.read()
model = model_from_json(model_json)
model.load_weights("Model2.0/model20.h5")

label_names = ['A', 'B', 'C', 'D', 'E', 'F', 'I', 'L', 'M', 'N', 'O', 'S', 'T', 'V', 'W', 'Y', 'nothing']

def preprocess_frame(frame):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert image to grayscale
    frame = cv2.resize(frame, (48, 48))  # Resize image to 48x48
    feature = np.array(frame)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    data_url = request.json['image']
    header, encoded = data_url.split(",", 1)
    data = base64.b64decode(encoded)
    nparr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    crop_frame = frame[40:300, 0:300]

    input_image_features = preprocess_frame(crop_frame)
    predictions = model.predict(input_image_features)
    predicted_label_index = np.argmax(predictions)
    predicted_label = label_names[predicted_label_index]
    prediction_accuracy = np.max(predictions) * 100

    return jsonify({
        'label': predicted_label,
        'accuracy': prediction_accuracy
    })

if __name__ == '__main__':
    # Run the app with Flask's built-in development server
    app.run(debug=True)
