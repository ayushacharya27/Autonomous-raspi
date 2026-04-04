import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Joy
from std_msgs.msg import String

import serial
import time
import json


class ArduinoControlNode(Node):

    def __init__(self):
        super().__init__('arduino_control_node')

        self.serial_port = serial.Serial(
            '/dev/arduino',
            115200,
            timeout=1
        )

        time.sleep(2)

        self.manual_override = False

        self.create_subscription(
            Joy,
            'joy',
            self.joy_callback,
            10
        )

        self.create_subscription(
            String,
            'llm_actions',
            self.llm_callback,
            10
        )

        self.get_logger().info("Arduino Control Node Started")

    def send_command(self, x, y):

        command = f"{x},{y}\n"

        try:
            self.serial_port.write(command.encode())
        except Exception as e:
            self.get_logger().error(f"Serial write failed: {e}")


    # Joystick
    def joy_callback(self, msg):

        x_axis = int(msg.axes[4] * 100)
        y_axis = int(msg.axes[0] * 100)

        if abs(x_axis) > 5 or abs(y_axis) > 5:

            self.manual_override = True
            self.send_command(x_axis, y_axis)

        else:
            self.manual_override = False


    # LLM 
   
    def llm_callback(self, msg):

        if self.manual_override:
            return

        try:
            data = json.loads(msg.data)
        except Exception:
            return

        actions = data.get("recommended_actions", [])

        if not actions:
            return

        action = actions[0]

        params = action.get("parameters", {})

        speed = params.get("target_speed_kmph", 0)

        x = int(speed)
        y = 0

        self.send_command(x, y)


def main(args=None):

    rclpy.init(args=args)

    node = ArduinoControlNode()

    rclpy.spin(node)

    node.serial_port.close()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()