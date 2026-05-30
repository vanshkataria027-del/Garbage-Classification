# Garbage Classification 🗑️

A deep learning model to classify garbage into 6 categories using MobileNetV2.

## Classes
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Model
- Architecture: MobileNetV2 (Transfer Learning)
- Accuracy: ~85%
- Framework: TensorFlow/Keras

## Files
- `train.py` - Model training script
- `predict.py` - Predict class of an image

## Usage
```bash
python predict.py path/to/image.jpg
```

## Results
- Training Accuracy: 85%
- Validation Accuracy: 75%
