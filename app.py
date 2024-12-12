from flask import Flask, render_template, Response, request
import cv2
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os
from threading import Lock
import pickle
import pandas as pd
from datetime import datetime, timedelta
import time
import tensorflow as tf
from importnb import Notebook

# Import the generate_frames function from capture.ipynb
with Notebook():
    from capture import capture_faces
    from recognition import run_attendance

app = Flask(__name__)

# Utility function to execute notebooks
def execute_notebook(notebook_path, user_name=""):
    with open(notebook_path) as nb_file:
        notebook = nbformat.read(nb_file, as_version=4)
        ep = ExecutePreprocessor(timeout=600)
        # Update to pass user_name to notebook as context
        ep.preprocess(notebook, {'name': user_name})

# Route for Home Page
@app.route("/")
def home():
    return render_template("index.html")

# Route to set user name
@app.route('/set_user_name', methods=["POST"])
def set_user_name():
    global user_name
    user_name = request.form['name']  # Save the user name
    print('the name is ' + user_name)
    return "Name Set", 200

# Route to set the camera
@app.route('/register_feed', endpoint='register_feed')
def camera_feed():
    def frames():
        yield from capture_faces(user_name)  # Use imported function
    return Response(frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Trigger the training.ipynb code
@app.route("/process_training", methods=["POST"])
def process_training():
    execute_notebook("training.ipynb")
    return "Training Completed", 200

@app.route("/process_recognition", endpoint='process_recognition')
def process_recognition():
    def frames():
        yield from run_attendance()  # Use imported function
    return Response(frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True, threaded=True)