import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool

import numpy as np
import cv2

from ultralytics import YOLO


class YoloDetectorNode(Node):

    def __init__(self):
        super().__init__('yolo_detector_node')

        self.model = YOLO("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/best.pt")

        self.publisher = self.create_publisher(Bool, "yolo_active", 10)

        self.create_subscription(
            CompressedImage,
            "camera/image_raw",
            self.image_callback,
            10
        )

        self.get_logger().info("YOLO Rahhhhhhh!!!")

    def image_callback(self, msg):

        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        results = self.model(frame, verbose=False)

        detected = False

        # Draw detections
        for box in results[0].boxes:

            detected = True

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = self.model.names[cls]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

        msg = Bool()
        msg.data = detected
        self.publisher.publish(msg)

        # Show frame
        cv2.imshow("YOLO Detection", frame)
        cv2.waitKey(1)


def main(args=None):

    rclpy.init(args=args)

    node = YoloDetectorNode()

    rclpy.spin(node)

    cv2.destroyAllWindows()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()