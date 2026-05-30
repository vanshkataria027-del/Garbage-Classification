import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
import sys
MODEL_PATH = 'model/garbage_classifier.h5'
CLASSES = ['cardboard','glass','metal','paper','plastic','trash']
model = load_model(MODEL_PATH)
img_path = sys.argv[1]
img = image.load_img(img_path, target_size=(224,224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)
pred = model.predict(x)
class_idx = np.argmax(pred)
confidence = pred[0][class_idx]*100
print(f'Prediction: {CLASSES[class_idx]} ({confidence:.2f}%)')
