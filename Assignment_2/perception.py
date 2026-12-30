from ed5315 import sim_interface, robot_params
from ed5315.sensors import TrackedObstacle

import math

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

IMAGE_WIDTH = robot_params.vision_upscale * robot_params.vision_resolution
FOCAL_PX = (IMAGE_WIDTH / 2) / math.tan(robot_params.vision_fov / 2)
CAM_MAT = np.array([[FOCAL_PX, 0, IMAGE_WIDTH / 2],
                    [0, FOCAL_PX, IMAGE_WIDTH / 2],
                    [0, 0, 1]])
DIST_COEFFS = np.zeros(5)

HALF_TAG = robot_params.aruco_tag_size / 2
OBJ_PTS = np.array([[-HALF_TAG,  HALF_TAG, 0],
                    [ HALF_TAG,  HALF_TAG, 0],
                    [ HALF_TAG, -HALF_TAG, 0],
                    [-HALF_TAG, -HALF_TAG, 0]], dtype=np.float32)

OBSTACLE_RADIUS = robot_params.obstacle_radius

LIDAR_MATCH_TOLERANCE = math.radians(5.0)
LIDAR_RANGE_GATE = 1.5
LIDAR_RANGE_GATE_FRAC = 0.4

CLUSTER_JUMP = 0.4
CLUSTER_MAX_RANGE = 6.0
ASSOC_GATE_CHI2 = 9.21
ASSOC_MAX_DIST = 0.8

LIDAR_POS_STD = 0.05
CAM_POS_STD_PER_M = 0.30
ACCEL_STD = 0.5
VEL_INIT_STD = 5.0


class KalmanTrack:
    H = np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0]])

    def __init__(self, x, y, t, pos_std):
        self.x = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([pos_std ** 2, pos_std ** 2, VEL_INIT_STD ** 2, VEL_INIT_STD ** 2])
        self.t = t

    @property
    def position(self):
        return float(self.x[0]), float(self.x[1])

    def predict(self, t):
        dt = t - self.t
        if dt <= 0.0:
            return
        F = np.array([[1.0, 0.0, dt, 0.0],
                      [0.0, 1.0, 0.0, dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]])
        G = np.array([[dt * dt / 2, 0.0],
                      [0.0, dt * dt / 2],
                      [dt, 0.0],
                      [0.0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + (G @ G.T) * ACCEL_STD ** 2
        self.t = t

    def innovation(self, zx, zy, pos_std):
        y = np.array([zx, zy]) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + np.eye(2) * pos_std ** 2
        return y, S

    def mahalanobis2(self, zx, zy, pos_std):
        y, S = self.innovation(zx, zy, pos_std)
        return float(y @ np.linalg.solve(S, y))

    def update(self, zx, zy, pos_std):
        y, S = self.innovation(zx, zy, pos_std)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        IKH = np.eye(4) - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ (np.eye(2) * pos_std ** 2) @ K.T


def detect_obstacles(image, lidar_scan, robot_state, tracked_obstacles):
    t = sim_interface.sim_time()
    robot_x, robot_y, theta = robot_state

    def to_world(bearing, centre_range):
        return (robot_x + centre_range * math.cos(theta + bearing),
                robot_y + centre_range * math.sin(theta + bearing))

    def record(ob, kf):
        x, y = kf.position
        dt = t - ob.detected_time
        if dt > 0.0:
            ob.velocity_x = (x - ob.world_x) / dt
            ob.velocity_y = (y - ob.world_y) / dt
        ob.world_x, ob.world_y, ob.detected_time = x, y, t

    def filter_of(ob):
        kf = getattr(ob, "kalman", None)
        if kf is None:
            kf = KalmanTrack(ob.world_x, ob.world_y, ob.detected_time, LIDAR_POS_STD)
            setattr(ob, "kalman", kf)
        return kf

    ids, cam_detections = read_aruco(image)
    lidar_fixes = objects_lidar(lidar_scan, cam_detections)
    updated_ids = set()
    for tag_id, (bearing, cam_range), lidar_fix in zip(ids, cam_detections, lidar_fixes):
        if lidar_fix is not None:
            bearing, surface_range = lidar_fix
            pos_std = LIDAR_POS_STD
        else:
            surface_range = cam_range
            pos_std = max(LIDAR_POS_STD, CAM_POS_STD_PER_M * cam_range)
        zx, zy = to_world(bearing, surface_range + OBSTACLE_RADIUS)

        ob = next((o for o in tracked_obstacles if o.id == tag_id), None)
        if ob is None:
            ob = TrackedObstacle(tag_id, zx, zy, 0.0, 0.0, t)
            setattr(ob, "kalman", KalmanTrack(zx, zy, t, pos_std))
            tracked_obstacles.append(ob)
        else:
            kf = filter_of(ob)
            kf.predict(t)
            kf.update(zx, zy, pos_std)
            record(ob, kf)
        updated_ids.add(tag_id)

    clusters = [to_world(bearing, surface_range + OBSTACLE_RADIUS)
                for bearing, surface_range in lidar_clusters(lidar_scan)]
    for ob in tracked_obstacles:
        if ob.id in updated_ids or not clusters:
            continue
        kf = filter_of(ob)
        kf.predict(t)
        pred_x, pred_y = kf.position
        best_k, best_d2 = None, ASSOC_GATE_CHI2
        for k, (cluster_x, cluster_y) in enumerate(clusters):
            if math.hypot(cluster_x - pred_x, cluster_y - pred_y) > ASSOC_MAX_DIST:
                continue
            d2 = kf.mahalanobis2(cluster_x, cluster_y, LIDAR_POS_STD)
            if d2 < best_d2:
                best_k, best_d2 = k, d2
        if best_k is None:
            continue
        cluster_x, cluster_y = clusters.pop(best_k)
        kf.update(cluster_x, cluster_y, LIDAR_POS_STD)
        record(ob, kf)

    return tracked_obstacles


def objects_lidar(lidar_scan, cam_detections) -> list[tuple[float, float] | None]:
    n = len(lidar_scan)
    if n == 0:
        return [None] * len(cam_detections)
    tolerance = max(LIDAR_MATCH_TOLERANCE, 2 * math.pi / n)

    fixes = []
    for bearing, cam_range in cam_detections:
        k_nearest = None
        for k, (angle, dist) in enumerate(lidar_scan):
            if dist is None or abs(wrap(angle - bearing)) > tolerance:
                continue
            if k_nearest is None or dist < lidar_scan[k_nearest][1]:
                k_nearest = k
        if k_nearest is None or abs(lidar_scan[k_nearest][1] - cam_range) > LIDAR_RANGE_GATE + LIDAR_RANGE_GATE_FRAC * cam_range:
            fixes.append(None)
            continue
        fixes.append(footprint_centre(lidar_scan, k_nearest))
    return fixes


def footprint_centre(lidar_scan, k_nearest):
    n = len(lidar_scan)
    surface_range = lidar_scan[k_nearest][1]
    footprint = [k_nearest]
    for direction in (1, -1):
        k = k_nearest
        for _ in range(n - 1):
            k = (k + direction) % n
            dist = lidar_scan[k][1]
            if dist is None or dist > surface_range + OBSTACLE_RADIUS:
                break
            footprint.append(k)
    sum_cos = sum(math.cos(lidar_scan[k][0]) for k in footprint)
    sum_sin = sum(math.sin(lidar_scan[k][0]) for k in footprint)
    return math.atan2(sum_sin, sum_cos), surface_range


def lidar_clusters(lidar_scan):
    n = len(lidar_scan)
    if n == 0:
        return []
    spacing = 2 * math.pi / n

    runs, run = [], []
    for k in range(n):
        dist = lidar_scan[k][1]
        prev = lidar_scan[k - 1][1] if run else None
        if dist is None or dist > CLUSTER_MAX_RANGE or (prev is not None and abs(dist - prev) > CLUSTER_JUMP):
            if run:
                runs.append(run)
            run = [k] if dist is not None and dist <= CLUSTER_MAX_RANGE else []
        else:
            run.append(k)
    if run:
        runs.append(run)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1 \
            and abs(lidar_scan[0][1] - lidar_scan[n - 1][1]) <= CLUSTER_JUMP:
        runs[0] = runs.pop() + runs[0]

    clusters = []
    for run in runs:
        k_nearest = min(run, key=lambda k: lidar_scan[k][1])
        surface_range = lidar_scan[k_nearest][1]
        extent = len(run) * spacing
        sphere_extent = 2 * math.asin(min(1.0, OBSTACLE_RADIUS / (surface_range + OBSTACLE_RADIUS)))
        if extent <= sphere_extent + 2 * spacing + math.radians(5.0):
            clusters.append(footprint_centre(lidar_scan, k_nearest))
    return clusters


def read_aruco(img) -> tuple[list[int], list[tuple[float, float]]]:
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return [], []

    widest: dict[int, tuple[float, float, float]] = {}
    for corner, tag_id in zip(corners, ids.flatten()):
        offset = aruco_offset(corner)
        if offset is None:
            continue
        right, forward = offset
        pts = corner.reshape(4, 2)
        pixel_width = float(pts[:, 0].max() - pts[:, 0].min())
        tag_id = int(tag_id)
        if tag_id not in widest or pixel_width > widest[tag_id][0]:
            widest[tag_id] = (pixel_width, math.atan2(-right, forward), math.hypot(right, forward))

    ids_out = list(widest)
    detections = [(widest[i][1], widest[i][2]) for i in ids_out]
    return ids_out, detections


def aruco_offset(corner):
    ok, _, tvec = cv2.solvePnP(OBJ_PTS, corner, CAM_MAT, DIST_COEFFS)
    if not ok:
        return None
    return float(tvec[0, 0]), float(tvec[2, 0])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))
