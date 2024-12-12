# AttendSnap

A face-recognition attendance system with a web interface. A new user registers by entering their name and looking at the camera, the app trains a small neural network on the captured faces, and from then on it recognises them and logs their attendance with a timestamp.

## How it works

1. **Register (`capture.ipynb`):** the webcam stream is shown in the browser. OpenCV's Haar cascade finds the face in each frame and saves 100 cropped face images to `dataset/<id>_<name>/`.
2. **Train (`training.ipynb`):** the face images are converted to 100×100 grayscale, labelled by person, split 80/20, and used to train a CNN (Conv2D → MaxPooling → Dense 128 → softmax) with TensorFlow/Keras. The model is saved as `face_recognition_model.h5` and the label mapping as `label_encoder.pkl`.
3. **Take attendance (`recognition.ipynb`):** the live feed is classified frame by frame. Once the same person has been recognised consistently for 3 seconds, their name and the time are written to `attendance.xlsx`.
4. **Web app (`app.py`):** a Flask server ties the steps together and streams the camera to the page (`templates/index.html`, `static/`).

## Project structure

```
app.py                      Flask server and routes
capture.ipynb               face capture for registration
training.ipynb              CNN training
recognition.ipynb           live recognition and attendance logging
debugging.py                quick camera test
face_recognition_model.h5   trained model (stored with Git LFS)
label_encoder.pkl           label ↔ person mapping
attendance.xlsx             attendance log
templates/, static/         web interface
```

The training photos (`dataset/`) are not included, to protect the privacy of the people in them. Register your own faces through the app and retrain to build a new dataset.

## Running it

```bash
git lfs install
git clone https://github.com/Brand750/AttendSnap.git && cd AttendSnap
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`. The included model only recognises the people it was trained on, so register yourself and run training first.

## Tech

Python · Flask · OpenCV · TensorFlow/Keras · scikit-learn · pandas · Jupyter
