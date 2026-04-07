import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult

from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

import cv2
import numpy as np
from collections import deque
import time


# ── LK optical flow parameters ───────────────────────────────────────────────
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

FEATURE_PARAMS = dict(
    maxCorners=200,
    qualityLevel=0.01,
    minDistance=10,
    blockSize=7,
    useHarrisDetector=False,
)

FAST_PARAMS = dict(threshold=20, nonmaxSuppression=True)

# ── CLAHE for contrast normalisation ─────────────────────────────────────────
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(gray: np.ndarray) -> np.ndarray:
    """CLAHE → mild Gaussian blur to suppress sensor noise."""
    eq = CLAHE.apply(gray)
    return cv2.GaussianBlur(eq, (5, 5), 0)


def detect_features(gray: np.ndarray) -> np.ndarray | None:
    """Shi-Tomasi with FAST fallback when scene is textureless."""
    pts = cv2.goodFeaturesToTrack(gray, **FEATURE_PARAMS)
    if pts is None or len(pts) < 10:
        fast = cv2.FastFeatureDetector_create(**FAST_PARAMS)
        kps = fast.detect(gray)
        if kps:
            pts = np.array(
                [[kp.pt] for kp in kps], dtype=np.float32
            )
    return pts


def ransac_filter(
    old_pts: np.ndarray, new_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate an affine transform with RANSAC to discard
    outliers (e.g. independently moving objects).
    Returns inlier old/new point pairs and the inlier mask.
    """
    if len(old_pts) < 5:
        return old_pts, new_pts, np.ones(len(old_pts), dtype=bool)

    M, mask = cv2.estimateAffinePartial2D(
        old_pts,
        new_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
    )
    if mask is None:
        return old_pts, new_pts, np.ones(len(old_pts), dtype=bool)

    inliers = mask.ravel().astype(bool)
    return old_pts[inliers], new_pts[inliers], inliers


class TrajectoryPlotter:
    """
    Draws a bird's-eye trajectory trail on a fixed canvas.
    Supports zoom, auto-centering, and a colour-coded speed gradient.
    """

    CANVAS_SIZE = 800
    MARGIN = 60
    TRAIL_LEN = 2000

    def __init__(self):
        self.canvas_size = self.CANVAS_SIZE
        self.margin = self.MARGIN
        self.history: deque[tuple[float, float, float]] = deque(
            maxlen=self.TRAIL_LEN
        )  # (x, y, speed)
        self._bg = self._make_bg()

    def _make_bg(self) -> np.ndarray:
        bg = np.full(
            (self.canvas_size, self.canvas_size, 3), 18, dtype=np.uint8
        )
        # Subtle grid
        step = self.canvas_size // 10
        for i in range(0, self.canvas_size, step):
            cv2.line(bg, (i, 0), (i, self.canvas_size), (35, 35, 35), 1)
            cv2.line(bg, (0, i), (self.canvas_size, i), (35, 35, 35), 1)
        return bg

    def _speed_color(self, speed: float, max_speed: float) -> tuple[int, int, int]:
        """Blue (slow) → cyan → green → yellow → red (fast)."""
        t = float(np.clip(speed / max(max_speed, 1e-3), 0.0, 1.0))
        stops = [
            (0.00, (180, 80, 20)),
            (0.25, (200, 180, 0)),
            (0.50, (0, 200, 80)),
            (0.75, (0, 180, 220)),
            (1.00, (0, 60, 255)),
        ]
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                alpha = (t - t0) / (t1 - t0)
                return tuple(int(c0[j] + alpha * (c1[j] - c0[j])) for j in range(3))
        return stops[-1][1]

    def update(self, x: float, y: float, tx: float, ty: float) -> np.ndarray:
        speed = float(np.sqrt(tx**2 + ty**2))
        self.history.append((x, y, speed))
        return self.render()

    def render(self) -> np.ndarray:
        canvas = self._bg.copy()
        if len(self.history) < 2:
            return canvas

        xs = [p[0] for p in self.history]
        ys = [p[1] for p in self.history]
        max_speed = max(p[2] for p in self.history) or 1e-3

        # Auto-scale so trail always fills the canvas
        span_x = max(max(xs) - min(xs), 1.0)
        span_y = max(max(ys) - min(ys), 1.0)
        draw_w = self.canvas_size - 2 * self.margin
        draw_h = self.canvas_size - 2 * self.margin
        scale = min(draw_w / span_x, draw_h / span_y)

        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2

        def to_px(x, y):
            px = int((x - cx) * scale + self.canvas_size / 2)
            py = int((y - cy) * scale + self.canvas_size / 2)
            return px, py

        # Draw trail segments with speed colouring
        pts_px = [to_px(p[0], p[1]) for p in self.history]
        for i in range(1, len(pts_px)):
            color = self._speed_color(self.history[i][2], max_speed)
            alpha = 0.4 + 0.6 * (i / len(pts_px))  # fade-in older points
            color = tuple(int(c * alpha) for c in color)
            thickness = max(1, int(2 * alpha))
            cv2.line(canvas, pts_px[i - 1], pts_px[i], color, thickness, cv2.LINE_AA)

        # Current position dot
        cv2.circle(canvas, pts_px[-1], 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, pts_px[-1], 9, (100, 200, 255), 1, cv2.LINE_AA)

        # Origin cross
        ox, oy = to_px(0.0, 0.0)
        if 0 <= ox < self.canvas_size and 0 <= oy < self.canvas_size:
            cv2.drawMarker(
                canvas, (ox, oy), (80, 80, 80), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA
            )

        # HUD
        x_now, y_now, spd = self.history[-1]
        cv2.putText(
            canvas,
            f"X:{x_now:+.1f}  Y:{y_now:+.1f}  spd:{spd:.2f}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"pts: {len(self.history)}",
            (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (100, 100, 100),
            1,
            cv2.LINE_AA,
        )
        return canvas


class OpticalFlowNode(Node):

    def __init__(self):
        super().__init__("optical_flow_node")

        # ── Declare ROS 2 parameters (tunable at runtime) ─────────────────
        self.declare_parameter("alpha", 0.25)
        self.declare_parameter("min_mag", 0.3)
        self.declare_parameter("max_mag", 80.0)
        self.declare_parameter("deadzone", 0.05)
        self.declare_parameter("redetect_threshold", 20)
        self.declare_parameter("show_viz", True)

        self._read_params()
        self.add_on_set_parameters_callback(self._on_param_change)

        # ── Subscribers / publishers ───────────────────────────────────────
        self.create_subscription(
            CompressedImage, "camera/image_raw", self.image_callback, 10
        )
        self.pub_flow = self.create_publisher(Float32MultiArray, "optical_flow", 10)
        self.pub_path = self.create_publisher(Path, "optical_flow/path", 10)

        # ── State ──────────────────────────────────────────────────────────
        self.prev_gray: np.ndarray | None = None
        self.p0: np.ndarray | None = None

        self.prev_tx = 0.0
        self.prev_ty = 0.0
        self.x = 0.0
        self.y = 0.0

        self.path_msg = Path()
        self.path_msg.header.frame_id = "camera"

        self.plotter = TrajectoryPlotter()
        self._frame_count = 0
        self._t0 = time.time()

        self.get_logger().info("OpticalFlowNode started ✓")

    # ── Parameter helpers ──────────────────────────────────────────────────

    def _read_params(self):
        self.alpha = self.get_parameter("alpha").value
        self.min_mag = self.get_parameter("min_mag").value
        self.max_mag = self.get_parameter("max_mag").value
        self.deadzone = self.get_parameter("deadzone").value
        self.redetect_threshold = self.get_parameter("redetect_threshold").value
        self.show_viz = self.get_parameter("show_viz").value

    def _on_param_change(self, params):
        self._read_params()
        return SetParametersResult(successful=True)

    # ── Main callback ──────────────────────────────────────────────────────

    def image_callback(self, msg: CompressedImage):
        # Decode
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = preprocess(gray_raw)

        # First frame
        if self.prev_gray is None:
            self.prev_gray = gray
            self.p0 = detect_features(gray)
            return

        if self.p0 is None or len(self.p0) == 0:
            self.p0 = detect_features(gray)
            self.prev_gray = gray
            return

        # ── Track ──────────────────────────────────────────────────────────
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.p0, None, **LK_PARAMS
        )

        if p1 is None:
            self.prev_gray = gray
            self.p0 = detect_features(gray)
            return

        # LK status filter
        good_new = p1[st.ravel() == 1].reshape(-1, 2)
        good_old = self.p0[st.ravel() == 1].reshape(-1, 2)

        if len(good_new) < 4:
            self.prev_gray = gray
            self.p0 = detect_features(gray)
            return

        # Magnitude pre-filter (removes sub-pixel noise & jumps)
        dx_all = good_new[:, 0] - good_old[:, 0]
        dy_all = good_new[:, 1] - good_old[:, 1]
        mag_all = np.hypot(dx_all, dy_all)
        valid_mask = (mag_all > self.min_mag) & (mag_all < self.max_mag)

        if valid_mask.sum() < 4:
            self.prev_gray = gray
            self.p0 = detect_features(gray)
            return

        # RANSAC outlier rejection
        old_in, new_in, _ = ransac_filter(
            good_old[valid_mask], good_new[valid_mask]
        )

        if len(old_in) == 0:
            self.prev_gray = gray
            self.p0 = detect_features(gray)
            return

        dx = new_in[:, 0] - old_in[:, 0]
        dy = new_in[:, 1] - old_in[:, 1]

        tx_raw = float(np.median(dx))
        ty_raw = float(np.median(dy))

        # Exponential smoothing
        tx = self.alpha * tx_raw + (1 - self.alpha) * self.prev_tx
        ty = self.alpha * ty_raw + (1 - self.alpha) * self.prev_ty
        self.prev_tx, self.prev_ty = tx, ty

        # Dead-zone
        tx = 0.0 if abs(tx) < self.deadzone else tx
        ty = 0.0 if abs(ty) < self.deadzone else ty

        self.x += tx
        self.y += ty

        # ── Publish flow ────────────────────────────────────────────────────
        flow_msg = Float32MultiArray()
        flow_msg.data = [float(tx), float(ty), float(self.x), float(self.y)]
        self.pub_flow.publish(flow_msg)

        # ── Publish nav_msgs/Path ───────────────────────────────────────────
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "camera"
        pose.pose.position.x = self.x
        pose.pose.position.y = self.y
        self.path_msg.poses.append(pose)
        self.path_msg.header.stamp = pose.header.stamp
        self.pub_path.publish(self.path_msg)

        # ── Update state ────────────────────────────────────────────────────
        self.prev_gray = gray
        self.p0 = good_new.reshape(-1, 1, 2)

        # Re-detect when points drop below threshold
        if len(self.p0) < self.redetect_threshold:
            new_pts = detect_features(gray)
            if new_pts is not None:
                self.p0 = new_pts

        # ── Visualisation ───────────────────────────────────────────────────
        self._frame_count += 1
        if self.show_viz:
            self._draw_debug(frame, old_in, new_in, tx, ty)

        # FPS log every 60 frames
        if self._frame_count % 60 == 0:
            fps = 60 / (time.time() - self._t0 + 1e-9)
            self._t0 = time.time()
            self.get_logger().info(
                f"x={self.x:.2f} y={self.y:.2f}  "
                f"pts={len(self.p0)}  fps={fps:.1f}"
            )

    # ── Visualisation helpers ──────────────────────────────────────────────

    def _draw_debug(
        self,
        frame: np.ndarray,
        old_pts: np.ndarray,
        new_pts: np.ndarray,
        tx: float,
        ty: float,
    ):
        vis = frame.copy()
        h, w = vis.shape[:2]

        # Draw flow vectors
        for o, n in zip(old_pts, new_pts):
            ox, oy = int(o[0]), int(o[1])
            nx, ny = int(n[0]), int(n[1])
            mag = float(np.hypot(nx - ox, ny - oy))
            color = self._vel_color(mag)
            cv2.line(vis, (ox, oy), (nx, ny), color, 1, cv2.LINE_AA)
            cv2.circle(vis, (nx, ny), 2, color, -1, cv2.LINE_AA)

        # Global motion arrow
        cx, cy = w // 2, h // 2
        scale = 6
        ex = int(cx + tx * scale)
        ey = int(cy + ty * scale)
        cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.3)

        # HUD
        cv2.putText(
            vis,
            f"tx:{tx:+.2f} ty:{ty:+.2f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"X:{self.x:+.1f} Y:{self.y:+.1f}  inliers:{len(new_pts)}",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        traj = self.plotter.update(self.x, self.y, tx, ty)

        cv2.imshow("Optical Flow", vis)
        cv2.imshow("Trajectory", traj)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            rclpy.shutdown()

    @staticmethod
    def _vel_color(mag: float) -> tuple[int, int, int]:
        """Map speed magnitude to green→yellow→red."""
        t = min(mag / 20.0, 1.0)
        r = int(255 * t)
        g = int(255 * (1 - t))
        return (0, g, r)


def main(args=None):
    rclpy.init(args=args)
    node = OpticalFlowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == "__main__":
    main()