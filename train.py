import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

IMG_SIZE=224
BATCH_SIZE=32
EPOCHS=20
LR=1e-4
DATASET="."
MODEL_PATH="model/garbage_classifier.h5"
CLASSES=["cardboard","glass","metal","paper","plastic","trash"]

print("[INFO] Loading dataset...")
train_gen=ImageDataGenerator(preprocessing_function=preprocess_input,rotation_range=20,zoom_range=0.15,width_shift_range=0.2,height_shift_range=0.2,shear_range=0.15,horizontal_flip=True,validation_split=0.2)
train_data=train_gen.flow_from_directory(DATASET,target_size=(IMG_SIZE,IMG_SIZE),batch_size=BATCH_SIZE,subset="training",class_mode="categorical")
val_data=train_gen.flow_from_directory(DATASET,target_size=(IMG_SIZE,IMG_SIZE),batch_size=BATCH_SIZE,subset="validation",class_mode="categorical")

print("[INFO] Building model...")
base_model=MobileNetV2(weights="imagenet",include_top=False,input_tensor=Input(shape=(IMG_SIZE,IMG_SIZE,3)))
base_model.trainable=False
head=base_model.output
head=AveragePooling2D(pool_size=(7,7))(head)
head=Flatten()(head)
head=Dense(128,activation="relu")(head)
head=Dropout(0.5)(head)
head=Dense(len(CLASSES),activation="softmax")(head)
model=Model(inputs=base_model.input,outputs=head)
model.compile(optimizer=Adam(learning_rate=LR),loss="categorical_crossentropy",metrics=["accuracy"])

print("[INFO] Training...")
history=model.fit(train_data,validation_data=val_data,epochs=EPOCHS)

os.makedirs("model",exist_ok=True)
model.save(MODEL_PATH)
print(f"[INFO] Model saved to {MODEL_PATH}")
