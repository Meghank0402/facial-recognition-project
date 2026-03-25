import time
from threading import Thread

from PIL import Image
from keras.applications.vgg16 import preprocess_input
import base64
from io import BytesIO
import json
import random
import cv2
from keras.models import load_model
import numpy as np
import firebase_admin
import google.cloud
from firebase_admin import credentials, firestore
from datetime import datetime
import pyttsx3


today = datetime.now().date()
timed = datetime.now().time()
today = today.strftime("%d-%m-%Y")

def alarm(msg):
    global alarm_status
    global alarm_status2
    global saying

    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.say(msg)
    engine.runAndWait()


cred = credentials.Certificate("./serviceJSON.json")
app = firebase_admin.initialize_app(cred)
store = firestore.client()


from keras.preprocessing import image
model = load_model('facefeatures_new_model.h5')

# Loading the cascades
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

def face_extractor(img):
    # Function detects faces and returns the cropped face
    # If no face detected, it returns the input image

    #gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(img, 1.3, 5)

    if faces is ():
        return None

    # Crop all faces found
    for (x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,255),2)
        cropped_face = img[y:y+h, x:x+w]

    return cropped_face

# Doing some Face Recognition with the webcam
video_capture = cv2.VideoCapture(0)
def upload_data_firebase(roll,name):
    doc_ref1 = store.collection(roll).document(today)
    doc_ref1.set({'Status': "Present"})
    t = Thread(target=alarm, args=('Good Morning! Attendance marked',))
    t.deamon = True
    t.start()

while True:
    _, frame = video_capture.read()
    #canvas = detect(gray, frame)
    #image, face =face_detector(frame)

    face=face_extractor(frame)
    if type(face) is np.ndarray:
        face = cv2.resize(face, (224, 224))
        im = Image.fromarray(face, 'RGB')
           #Resizing into 128x128 because we trained the model with this image size.
        img_array = np.array(im)
                    #Our keras model used a 4D tensor, (images x height x width x channel)
                    #So changing dimension 128x128x3 into 1x128x128x3
        img_array = np.expand_dims(img_array, axis=0)
        pred = model.predict(img_array)
        print(pred)

        name="None matching"
        doc_ref = store.collection("NoOfWorkingDays").document(today).set({'Status': 'Working Day'})
        if(pred[0][1]>0.5):
            name='Rohit'
            upload_data_firebase("177r1a0578@gmail.com",name)
        elif (pred[0][2] > 0.5):
            name = 'Rohit'
            upload_data_firebase("177r1a0571@gmail.com", name)
        elif (pred[0][3] > 0.5):
            name = 'Rohit'
            upload_data_firebase("177r1a0576@gmail.com", name)

        cv2.putText(frame,name, (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
    else:
        cv2.putText(frame,"No face found", (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
    cv2.imshow('Video', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
video_capture.release()
cv2.destroyAllWindows()