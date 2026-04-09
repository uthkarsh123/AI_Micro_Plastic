import time
import random
from typing import List, Dict
from datetime import datetime

class SimulatedMicroplasticRobot:
    def __init__(self):
        self.location = (0.0, 0.0)
        self.route = []
        self.logs = []

    def navigate_to(self, x: float, y: float):
        self.location = (x, y)
        self.route.append(self.location)

    def patrol(self, duration_seconds: int = 10):
        for _ in range(duration_seconds):
            x = random.uniform(-10, 10)
            y = random.uniform(-10, 10)
            self.navigate_to(x, y)
            time.sleep(0.5)

    def on_microplastic_detection(self, detections: List[Dict]):
        count = len(detections)
        if count > 0:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_entry = {
                "time": timestamp,
                "location": self.location,
                "microplastic_count": count,
                "action": "Activate pump / filter"
            }
            self.logs.append(log_entry)
            print(f"[{timestamp}] Detected {count} microplastics at {self.location}. Activating pump.")

    def print_logs(self):
        for log in self.logs:
            print(log)

if __name__ == "__main__":
    robot = SimulatedMicroplasticRobot()
    robot.patrol(5)