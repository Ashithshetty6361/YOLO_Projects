from ultralytics import YOLO
import os

def run_pose_detection():
    model = YOLO("yolov8s-pose.pt")

    source = "pose_data/images"
    print("USING SOURCE:", source)

    if not os.path.exists(source):
        raise FileNotFoundError(f"Source path not found: {source}")

    model.predict(
        source=source,
        conf=0.25,
        save=True,
        show=True
    )

if __name__ == "__main__":
    run_pose_detection()
