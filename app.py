from flask import Flask, render_template, Response, request, jsonify
from keras.models import model_from_json
import cv2
import numpy as np

app = Flask(__name__)

camera_started = False

with open("Model2.0\model20.json", "r") as json_file:
    model_json = json_file.read()
model = model_from_json(model_json)
model.load_weights("Model2.0\model20.h5")

def extract_features(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert image to grayscale
    image = cv2.resize(image, (48, 48))  # Resize image to 48x48
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

label_names = ['A', 'B', 'C', 'D', 'E', 'F', 'I', 'L', 'M', 'N', 'O', 'S', 'T', 'V', 'W', 'Y', 'nothing']

cap = cv2.VideoCapture(0)

def gen_frames():  
    while True:
        success, frame = cap.read()  
        if not success:
            break
        else:
            cv2.rectangle(frame, (0, 40), (300, 300), (0, 165, 255), 1)
            crop_frame = frame[40:300, 0:300]

            input_image_features = extract_features(crop_frame)

            predictions = model.predict(input_image_features)

            predicted_label_index = np.argmax(predictions)
            predicted_label = label_names[predicted_label_index]
            prediction_accuracy = np.max(predictions) * 100

            cv2.rectangle(frame, (0, 0), (300, 40), (0, 165, 255), -1)
            if predicted_label == 'nothing':
                cv2.putText(frame, " ", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                accu = "{:.2f}".format(prediction_accuracy)
                cv2.putText(frame, f'{predicted_label}  {accu}%', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')



@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/toggle_camera', methods=['POST'])
def toggle_camera():
    global camera_started
    try:
        action = request.json['action']
    except (TypeError, KeyError):
        return jsonify(status='error', message='Invalid JSON or missing "action" key'), 400

    print(f"Received action: {action}")  # Debug statement

    if action == 'start' and not camera_started:
        camera_started = True
        print("Camera started")  # Debug statement
        return jsonify(status='started')
    elif action == 'stop' and camera_started:
        camera_started = False
        print("Camera stopped")  # Debug statement
        return jsonify(status='stopped')
    return jsonify(status='error', message='Invalid action or camera already in desired state'), 400

@app.route('/video_feed')
def video_feed():
    if camera_started:
        return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    else:
        return Response(status=204)

if __name__ == '__main__':
    app.run(debug=True)
