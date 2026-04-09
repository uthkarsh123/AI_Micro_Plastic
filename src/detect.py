# import cv2
# import numpy as np
# from typing import Dict, List
# import os

# class MicroplasticDetector:
#     def __init__(self):
#         # Dummy detector - draws fake microplastics for demo
#         self.detected_count = 0

#     def detect(self, image: np.ndarray, conf_threshold: float = 0.4) -> Dict:
#         h, w = image.shape[:2]
        
#         # Simulate 2-5 microplastic detections
#         detections = []
#         num_detections = np.random.randint(2, 6)
        
#         for i in range(num_detections):
#             # Random positions for demo
#             x1 = np.random.randint(50, w-100)
#             y1 = np.random.randint(50, h-100)
#             x2 = x1 + np.random.randint(30, 80)
#             y2 = y1 + np.random.randint(30, 80)
            
#             detections.append({
#                 "bbox": [x1, y1, x2, y2],
#                 "confidence": round(np.random.uniform(0.6, 0.95), 2),
#                 "class": 0,
#                 "label": "microplastic"
#             })

#         # Draw green boxes on image
#         annotated_img = image.copy()
#         for d in detections:
#             x1, y1, x2, y2 = d["bbox"]
#             cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
#             cv2.putText(annotated_img, f"microplastic {d['confidence']:.2f}", 
#                        (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

#         self.detected_count += num_detections
        
#         return {
#             "detections": detections,
#             "annotated_image": annotated_img,
#             "count": len(detections)
#         }

###After Training the Model#####


import cv2
import numpy as np
from typing import Dict, List
from ultralytics import YOLO

class MicroplasticDetector:
    def __init__(self):
        # Load your custom trained model!
        # Make sure best.pt is inside your 'models' folder
        self.model = YOLO("models/best.pt") 
        self.detected_count = 0

    def detect(self, image: np.ndarray, conf_threshold: float = 0.5) -> Dict:
        # 1. Run the image through your custom AI
        # We use [0] because we are only passing one image at a time
        results = self.model(image, conf=conf_threshold)[0]
        
        # 2. Let YOLO automatically draw the bounding boxes for the UI
        annotated_img = results.plot()
        
        # 3. Extract the math (coordinates) so your robot can use them
        detections = []
        for box in results.boxes:
            # Get bounding box coordinates [x1, y1, x2, y2]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            
            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(conf, 2),
                "class": int(box.cls[0].item()),
                "label": "microplastic"
            })

        current_count = len(detections)
        self.detected_count += current_count
        
        return {
            "detections": detections,
            "annotated_image": annotated_img,
            "count": current_count
        }