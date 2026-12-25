from ultralytics import YOLO
import os

model=YOLO(os.path.join(".","models","tb_classifier.pt"))

for img in os.listdir(os.path.join(".","input_images")):

    results=model.predict(os.path.join("/home/forest/Tuberculosis-Model-YOLO/input_images/",img))

    result = results[0]

    top_class_id = result.probs.top1
    predicted_label = result.names[top_class_id]

    confidence = result.probs.top1conf.item()

    print(f"Prediction: {predicted_label} ({confidence:.2%})")

