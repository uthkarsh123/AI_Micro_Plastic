# from ultralytics import YOLO
# import yaml

# # Example data.yaml (you get this from Roboflow)
# data_yaml = """
# path: ../data/microplastic_detection
# train: ../data/microplastic_detection/train
# val: ../data/microplastic_detection/valid
# names:
#   0: microplastic
# """

# with open("data/microplastic_detection/data.yaml", "w") as f:
#     f.write(data_yaml)

# # Train YOLOv8 small model
# model = YOLO("yolov8n.pt")  # or yolov8s.pt
# results = model.train(
#     data="data/microplastic_detection/data.yaml",
#     epochs=50,
#     imgsz=640,
#     name="microplastic_detection_v1",

    
# )

from ultralytics import YOLO

def main():
    # Load YOLOv8 nano model (best for speed/robotics)
    model = YOLO("yolov8n.pt")  

    # Train the model using the data.yaml we already fixed
    results = model.train(
        data="data/microplastic_detection/data.yaml",
        epochs=50,
        imgsz=640,
        name="microplastic_detection_v1",
        # device="mps"  # Uncomment this line if you are on an M1/M2/M3 Mac!
    )

if __name__ == "__main__":
    main()