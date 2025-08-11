from flask import Flask, render_template, request, redirect, url_for, Response
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.inception_v3 import preprocess_input
import os
import base64
from io import BytesIO
from PIL import Image
import cv2
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'images', 'uploaded')

# Load Model
MODEL_PATH = r"C:/Users/User/Desktop/mango/saved_model/inceptionv3_mango_classifier.h5"
model = load_model(MODEL_PATH)

# Class names
class_names = [
    'Anwar Ratool', 'Chaunsa(Black)', 'Chaunsa(Summer Bahisht)',
    'Chaunsa(White)', 'Dasheri', 'Fajri', 'Malda', 'Mango', 'Not Mango', 'Sindhri'
]

# Image preprocessing
def preprocess_image(img):
    if img is None:
        raise ValueError("Invalid image for prediction")
    img = cv2.resize(img, (299, 299))  # InceptionV3 input size
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = preprocess_input(img.astype(np.float32))
    return np.expand_dims(img, axis=0)

# Prediction function
def predict_image(img):
    processed = preprocess_image(img)
    predictions = model.predict(processed)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100
    return predicted_class, round(confidence, 2)

# Video feed generator
def generate_frames():
    cap = cv2.VideoCapture(0)  # Open webcam
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Predict on frame
            predicted_class, confidence = predict_image(frame)
            # Overlay prediction on frame (only class name)
            cv2.putText(frame, f'{predicted_class}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/live-cam')
def live_cam():
    return render_template('live-cam.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])

    img = None
    file_path = ""

    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        # Generate a unique filename to avoid conflicts
        filename = f"{int(time.time())}_{file.filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        img = cv2.imread(file_path)
        if img is None:
            return "Error: Could not read the uploaded image", 400

    elif 'image_data' in request.form:
        image_data = request.form['image_data'].split(',')[1]
        data = base64.b64decode(image_data)
        img = Image.open(BytesIO(data))
        filename = f"captured_{int(time.time())}.jpg"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(file_path)
        img = cv2.imread(file_path)
        if img is None:
            return "Error: Could not read the captured image", 400

    if img is None:
        return redirect(url_for('home'))

    predicted_class, confidence = predict_image(img)
    # Ensure the path is relative to the static folder
    relative_path = os.path.join('images', 'uploaded', os.path.basename(file_path))
    # Convert Windows path separators to forward slashes
    relative_path = relative_path.replace('\\', '/')

    return render_template('result.html', 
                         image_path=relative_path, 
                         class_name=predicted_class, 
                         confidence=confidence)

@app.route('/predict', methods=['GET'])
def predict_get():
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)