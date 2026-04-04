import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Joy

import serial
import time


class ArduinoSerialNode(Node):

    def __init__(self):
        super().__init__('arduino_serial_node')

        # Open serial connection
        self.serial_port = serial.Serial(
            '/dev/aruino',   # change if needed
            115200,
            timeout=1
        )

        time.sleep(2)  # allow Arduino reset

        # Subscribe to joystick topic
        self.create_subscription(
            Joy,
            'joy',
            self.joy_callback,
            10
        )

        self.get_logger().info("Arduino Serial Node Started")

    def joy_callback(self, msg):

        # Example axis mapping
        x_axis = int(msg.axes[4] * 100)
        y_axis = int(msg.axes[0] * 100)

        command = f"{x_axis},{y_axis}\n"

        try:
            self.serial_port.write(command.encode())

        except Exception as e:
            self.get_logger().error(f"Serial write failed: {e}")


def main(args=None):

    rclpy.init(args=args)

    node = ArduinoSerialNode()

    rclpy.spin(node)

    node.serial_port.close()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()