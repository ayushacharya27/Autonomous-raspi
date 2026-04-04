import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json


class LLMPlannerNode(Node):

    def __init__(self):
        super().__init__('llm_planner_node')

        self.create_subscription(
            String,
            'latent_scene',
            self.scene_callback,
            10
        )

        self.action_pub = self.create_publisher(
            String,
            'llm_actions',
            10
        )

        self.get_logger().info("LLM Planner Node Started")

    def scene_callback(self, msg):

        try:
            scene = json.loads(msg.data)
        except Exception:
            return

        scene_class = scene.get("scene_class")
        anomaly = scene.get("anomaly", 0)

        x_speed = 0

        # ---- simple speed planner ----

        if scene_class == "clean_road":
            x_speed = 50

        elif scene_class == "dirty_road":
            x_speed = 35

        elif scene_class == "pothole_road":
            x_speed = 25

        elif scene_class == "pedestrian_road":
            x_speed = 15

        elif scene_class == "flood":
            x_speed = 0

        # anomaly safety override
        if anomaly > 0.6:
            x_speed = 10

        output = {
            "recommended_actions": [
                {
                    "action": "maintain_speed",
                    "parameters": {
                        "target_speed_kmph": x_speed
                    }
                }
            ]
        }

        msg_out = String()
        msg_out.data = json.dumps(output)

        self.action_pub.publish(msg_out)

        self.get_logger().info(f"Speed command: {x_speed}")


def main(args=None):

    rclpy.init(args=args)

    node = LLMPlannerNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()