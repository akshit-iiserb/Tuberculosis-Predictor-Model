from ultralytics import YOLO
import os

model=YOLO(os.path.join(".","models","tb_classifier.pt"))

results=model.predict("/home/forest/Tuberculosis-Model-YOLO/input_images/images.jpeg")

result = results[0]

top_class_id = result.probs.top1
predicted_label = result.names[top_class_id]

confidence = result.probs.top1conf.item()

print(f"Prediction: {predicted_label} ({confidence:.2%})")
