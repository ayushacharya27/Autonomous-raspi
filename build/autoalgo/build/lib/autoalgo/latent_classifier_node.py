
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge

import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras import layers




class ConvAutoencoder(tf.keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.encoder = tf.keras.Sequential([
            layers.Input(shape=(256, 256, 1)),
            layers.Conv2D(16, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2D(32, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2D(64, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2D(128, 3, strides=2, padding='same', activation='relu'),
        ])

        self.decoder = tf.keras.Sequential([
            layers.Input(shape=(16, 16, 128)),
            layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2DTranspose(16, 3, strides=2, padding='same', activation='relu'),
            layers.Conv2D(1, 3, padding='same', activation='sigmoid'),
        ])

    def call(self, x):
        z = self.encoder(x)
        return self.decoder(z)




class LatentClassifierNode(Node):

    def __init__(self):
        super().__init__('latent_classifier_node')

        self.bridge = CvBridge()

        # Load model
        self.get_logger().info("Loading model...")
        self.model = load_model(
            "/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/best_trained.keras",
            custom_objects={"ConvAutoencoder": ConvAutoencoder}
        )
        self.encoder = self.model.encoder

        # Load signatures
        self.signatures = {
            "dirty_road": np.load("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/Signatures/dirtyroad_signature.npy"),
            "flood": np.load("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/Signatures/flood_signature.npy"),
            "clean_road": np.load("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/Signatures/cleanroad_signature.npy"),
            "pedestrian_road": np.load("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/Signatures/pedestrianroad_signature.npy"),
            "pothole_road": np.load("/home/ayush/Autonomous-raspi/src/autoalgo/autoalgo/Signatures/pothole_signature.npy"),
        }

        # Subscribe to camera topic
        self.create_subscription(
            CompressedImage,
            'camera/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info("Latent Classifier Node Started.")

    # Cosine Similarity 
    def cosine_similarity(self, a, b):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return np.dot(a, b)

    # Image Callback
    def image_callback(self, msg):

        # Decode JPEG compressed image
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            self.get_logger().warning("Failed to decode frame")
            return

        # Grayscale
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Resize
        frame = cv2.resize(frame, (256, 256))

        # Normalize
        frame = frame.astype("float32") / 255.0
        frame = frame[..., np.newaxis]
        frame = np.expand_dims(frame, axis=0)

        # Get latent
        latent = self.encoder(frame, training=False)

        # Flatten
        latent = tf.reshape(latent, (latent.shape[0], -1))
        latent = latent.numpy()[0]

        # Classification
        best_class = None
        best_score = -1

        for cname, sig in self.signatures.items():
            score = self.cosine_similarity(latent, sig)

            if score > best_score:
                best_score = score
                best_class = cname

        anomaly_score = 1 - best_score

        self.get_logger().info(
            f"Predicted: {best_class} | Confidence: {best_score:.3f} | Anomaly: {anomaly_score:.3f}"
     )




def main(args=None):
    rclpy.init(args=args)
    node = LatentClassifierNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()