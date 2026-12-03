"""
Stereo geometry: SBS split, rectification, left/right fish matching,
refraction-corrected triangulation, and the tank coordinate grid.

Coordinate frames
-----------------
- raw px      : pixels in the unrectified left/right image (what YOLO sees).
- rect px     : pixels in the rectified images (same row = same epipolar line).
- cam (cm)    : rectified-left camera frame. x right, y down, z forward (down
                toward the water for a top-down rig).
- tank (cm)   : the "grid". Origin = water surface directly below the tank
                centre. X/Y horizontal along the image axes, Z = depth below
                the surface (positive down). r = horizontal distance from centre.

Refraction
----------
Calibration is done in air. Each camera ray is intersected with the flat water
plane, bent with Snell's law (n_air=1.0 -> n_water), and the two refracted rays
are intersected (closest point). Ignoring this makes fish look ~25% shallower.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment


def split_sbs(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Side-by-side frame -> (left, right)."""
    w = image.shape[1] // 2
    return image[:, :w], image[:, w:]


@dataclass
class WaterPlane:
    distance_cm: float            # left camera centre -> water surface, along `normal`
    normal: np.ndarray            # unit vector in cam frame, pointing from camera into the water
    n_water: float = 1.333


class StereoRig:
    def __init__(self, calib_path: str, water_cfg: dict, tank_cfg: dict | None = None) -> None:
        with open(calib_path) as f:
            c = yaml.safe_load(f)
        self.size = tuple(c["image_size"])
        a = lambda k: np.array(c[k], dtype=np.float64)
        self.K1, self.D1, self.K2, self.D2 = a("K1"), a("D1"), a("K2"), a("D2")
        self.R1, self.R2, self.P1, self.P2 = a("R1"), a("R2"), a("P1"), a("P2")
        self.f = self.P1[0, 0]
        self.cx1, self.cy = self.P1[0, 2], self.P1[1, 2]
        self.cx2 = self.P2[0, 2]
        self.baseline = -self.P2[0, 3] / self.f                 # cm, >0
        self.c_left = np.zeros(3)
        self.c_right = np.array([self.baseline, 0.0, 0.0])

        # Rectification maps (built once, applied per frame with cv2.remap).
        self.map1 = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1, self.size, cv2.CV_16SC2)
        self.map2 = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2, self.size, cv2.CV_16SC2)

        n = np.array(water_cfg.get("normal", [0, 0, 1]), dtype=np.float64)
        self.water = WaterPlane(
            distance_cm=float(water_cfg["distance_cm"]),
            normal=n / np.linalg.norm(n),
            n_water=float(water_cfg.get("n_water", 1.333)),
        )
        self.max_depth_cm = float(water_cfg.get("max_depth_cm", 125))

        # Tank grid origin: water-plane point under the tank centre pixel (raw left).
        tank_cfg = tank_cfg or {}
        cpx = tank_cfg.get("center_px")
        if cpx is not None:
            u, v = self.rectify_points(np.array([cpx], float), "left")[0]
            self.origin = self._ray_plane(self.c_left, self._ray(u, v, "left"))[0]
        else:
            self.origin = self.water.distance_cm * self.water.normal
        # Horizontal axes: rectified x projected onto the water plane; Z = plane normal.
        nz = self.water.normal
        ex = np.array([1.0, 0, 0]) - nz[0] * nz
        ex /= np.linalg.norm(ex)
        ey = np.cross(nz, ex)
        self.R_tank = np.stack([ex, ey, nz])                    # rows = tank axes in cam frame

    # ---------- images / points ----------
    def rectify_images(self, left: np.ndarray, right: np.ndarray):
        return (cv2.remap(left, *self.map1, cv2.INTER_LINEAR),
                cv2.remap(right, *self.map2, cv2.INTER_LINEAR))

    def rectify_points(self, pts: np.ndarray, side: str) -> np.ndarray:
        """raw px (N,2) -> rect px (N,2)."""
        if len(pts) == 0:
            return np.zeros((0, 2))
        K, D, R, P = ((self.K1, self.D1, self.R1, self.P1) if side == "left"
                      else (self.K2, self.D2, self.R2, self.P2))
        return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, D, R=R, P=P).reshape(-1, 2)

    def disparity_range(self) -> tuple[float, float]:
        """Plausible disparities (px) from the water surface to the tank floor (apparent depth)."""
        z_near = self.water.distance_cm * 0.8
        z_far = self.water.distance_cm + self.max_depth_cm / self.water.n_water * 1.2
        return self.f * self.baseline / z_far, self.f * self.baseline / z_near

    # ---------- matching ----------
    def match(self, left_rect: np.ndarray, right_rect: np.ndarray,
              left_sizes: np.ndarray, right_sizes: np.ndarray,
              max_dy: float = 6.0) -> list[tuple[int, int]]:
        """
        Hungarian matching of left/right fish centres in rectified px.
        Valid pair: |dy| small (epipolar), disparity inside the tank range,
        similar box size. Returns [(i_left, j_right)].
        """
        if len(left_rect) == 0 or len(right_rect) == 0:
            return []
        dmin, dmax = self.disparity_range()
        dy = left_rect[:, None, 1] - right_rect[None, :, 1]
        d = left_rect[:, None, 0] - right_rect[None, :, 0]
        size_ratio = np.abs(np.log((left_sizes[:, None] + 1) / (right_sizes[None, :] + 1)))
        ok = (np.abs(dy) <= max_dy + 0.05 * left_sizes[:, None]) & (d >= dmin) & (d <= dmax) & (size_ratio < 0.5)
        cost = np.abs(dy) / max_dy + size_ratio + 0.01 * np.abs(d - np.median(d[ok]) if ok.any() else 0)
        cost = np.where(ok, cost, 1e6)
        rows, cols = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < 1e6]

    @staticmethod
    def refine_disparity(left_r: np.ndarray, right_r: np.ndarray, u: float, v: float,
                         d0: float, half: int, search: int = 6) -> tuple[float, float]:
        """
        Sub-pixel disparity by NCC of a left patch along the right epipolar row,
        searched in d0 +/- search px. Returns (disparity, ncc_score); score < 0.5 = unreliable.
        """
        h, w = left_r.shape[:2]
        half = int(np.clip(half, 6, 40))
        x0, y0 = int(round(u)), int(round(v))
        if not (half <= y0 < h - half and half <= x0 < w - half):
            return d0, 0.0
        tpl = left_r[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
        xs = int(round(u - d0)) - search - half
        xe = int(round(u - d0)) + search + half + 1
        if xs < 0 or xe > w:
            return d0, 0.0
        strip = right_r[y0 - half:y0 + half + 1, xs:xe]
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)[0]
        k = int(np.argmax(res))
        sub = 0.0
        if 0 < k < len(res) - 1:
            a, b, c = res[k - 1], res[k], res[k + 1]
            den = a - 2 * b + c
            sub = 0.5 * (a - c) / den if den != 0 else 0.0
        x_right = xs + half + k + sub
        return float(u - x_right), float(res[k])

    # ---------- geometry ----------
    def _ray(self, u: float, v: float, side: str) -> np.ndarray:
        cx = self.cx1 if side == "left" else self.cx2
        d = np.array([(u - cx) / self.f, (v - self.cy) / self.f, 1.0])
        return d / np.linalg.norm(d)

    def _ray_plane(self, o: np.ndarray, d: np.ndarray):
        n, h = self.water.normal, self.water.distance_cm
        t = (h - n @ o) / (n @ d)
        return o + t * d, t

    def _refract(self, d: np.ndarray) -> np.ndarray:
        n = -self.water.normal                     # surface normal facing the camera
        eta = 1.0 / self.water.n_water
        cosi = -n @ d
        k = 1 - eta ** 2 * (1 - cosi ** 2)
        t = eta * d + (eta * cosi - np.sqrt(max(k, 0.0))) * n
        return t / np.linalg.norm(t)

    @staticmethod
    def _closest(p1, a, p2, b):
        w0 = p1 - p2
        A, B, C, D, E = a @ a, a @ b, b @ b, a @ w0, b @ w0
        den = A * C - B * B
        if abs(den) < 1e-12:
            return None, np.inf
        s, t = (B * E - C * D) / den, (A * E - B * D) / den
        q1, q2 = p1 + s * a, p2 + t * b
        return 0.5 * (q1 + q2), float(np.linalg.norm(q1 - q2))

    def triangulate_air(self, u: float, v: float, disp: float) -> np.ndarray:
        z = self.f * self.baseline / disp
        return np.array([(u - self.cx1) * z / self.f, (v - self.cy) * z / self.f, z])

    def triangulate_water(self, u: float, v: float, disp: float) -> tuple[np.ndarray, float]:
        """rect-left (u, v) + disparity -> point in cam frame (cm), ray gap (cm)."""
        ur = u - disp + (self.cx2 - self.cx1)
        pl, _ = self._ray_plane(self.c_left, self._ray(u, v, "left"))
        pr, _ = self._ray_plane(self.c_right, self._ray(ur, v, "right"))
        dl = self._refract(self._ray(u, v, "left"))
        dr = self._refract(self._ray(ur, v, "right"))
        return self._closest(pl, dl, pr, dr)

    def surface_point(self, u: float, v: float) -> np.ndarray:
        """rect-left pixel -> its point on the water surface (cm). Used when no stereo match."""
        return self._ray_plane(self.c_left, self._ray(u, v, "left"))[0]

    def to_tank(self, p_cam: np.ndarray) -> np.ndarray:
        """cam frame (cm) -> tank grid (X, Y, Z=depth below surface), cm."""
        return self.R_tank @ (np.asarray(p_cam) - self.origin)

    def from_tank(self, p_tank: np.ndarray) -> np.ndarray:
        return self.R_tank.T @ np.asarray(p_tank) + self.origin

    def project_tank_point(self, p_tank: np.ndarray) -> np.ndarray | None:
        """
        Tank-grid point (may be underwater) -> raw LEFT pixel, through refraction.
        Used to draw the grid. Solves Snell's law by bisection along the surface.
        """
        P = self.from_tank(p_tank)
        n, h = self.water.normal, self.water.distance_cm
        depth = n @ P - h
        if depth <= 1e-6:
            q = P
        else:
            foot = P - depth * n                         # surface point straight above P
            cam_foot = self.c_left - (n @ self.c_left - h) * n
            hc = h - n @ self.c_left                     # camera height above surface
            dvec = foot - cam_foot
            L = np.linalg.norm(dvec)
            if L < 1e-9:
                q = foot
            else:
                e = dvec / L
                lo, hi = 0.0, L
                for _ in range(50):                      # find x where Snell holds
                    x = 0.5 * (lo + hi)
                    s1 = x / np.hypot(x, hc)
                    s2 = (L - x) / np.hypot(L - x, depth)
                    if s1 - self.water.n_water * s2 > 0:
                        hi = x
                    else:
                        lo = x
                q = cam_foot + x * e
        if q[2] <= 0:
            return None
        rvec = cv2.Rodrigues(self.R1.T)[0]               # rect-left -> raw-left camera rotation
        px, _ = cv2.projectPoints(q.reshape(1, 1, 3), rvec, np.zeros(3), self.K1, self.D1)
        return px.reshape(2)
