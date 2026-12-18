"""U2 development reference: color/depth circle fitting and public SDK kinematics.

Run as a JSON-lines policy. The only openable asset is the SDK URDF.
"""

import base64
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

URDF = Path(__file__).resolve().parents[1] / "robot" / "l1_sdk_resolved.urdf"


def largest(mask, min_size):
    labels, n = ndimage.label(mask)
    counts = np.bincount(labels.ravel())
    if n == 0 or counts[1:].max() < min_size:
        raise ValueError("visible colored feature too small")
    return labels == 1 + np.argmax(counts[1:])


def circle(xy, expected=None):
    if len(xy) < 12:
        raise ValueError("insufficient perimeter samples")
    origin = np.median(xy, axis=0)
    radius = np.median(np.linalg.norm(xy - origin, axis=1))

    def err(v):
        errors = np.linalg.norm(xy - v[:2], axis=1) - v[2]
        if expected is not None:
            errors = np.r_[errors, (v[2] - expected) * 2]
        return errors

    fit = least_squares(err, np.r_[origin, radius], loss="soft_l1", f_scale=0.005)
    return fit.x[:2], fit.x[2]


def locate(rgb, depth, k, extrinsic, prior=None):
    fx, fy, cx, cy = k
    y, x = np.indices(depth.shape)
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(depth)), axis=-1) @ extrinsic[:3, :3].T
    origin = extrinsic[:3, 3]
    points = origin + rays * depth[..., None]
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    valid = (depth > 0.05) & (depth < 3) & np.isfinite(depth)
    if prior is None:
        blue = (b > 1.65 * r + 7) & (b > 1.22 * g + 3) & (b > 23)
        marker = largest(ndimage.binary_closing(blue, iterations=2), 30)
        heights = points[marker & valid, 2]
        if len(heights) < 15:
            vicinity = ndimage.binary_dilation(marker, iterations=7)
            heights = points[vicinity & valid, 2]
        if len(heights) < 15:
            raise ValueError("missing metric surface around ring")
        support = float(np.median(heights))
        rays0 = rays[marker]
        good = np.abs(rays0[:, 2]) > 0.05
        rays0 = rays0[good]
        distance = (support - origin[2]) / rays0[:, 2]
        ringxy = (origin + distance[:, None] * rays0)[distance > 0, :2]
        center, radius = circle(ringxy)
        if not 0.065 < radius < 0.23:
            raise ValueError("implausible metric ring")
    else:
        center, radius, support, initial_height = prior

    light = (r > 65) & (np.max(rgb, axis=-1).astype(float) - np.min(rgb, axis=-1) < 30)
    near = np.linalg.norm(points[:, :, :2] - center, axis=2) < 0.66
    layer = points[:, :, 2] - support
    candidates = light & near & valid & (layer > 0.005) & (layer < 0.046)
    h = layer[candidates]
    if len(h) < 25:
        raise ValueError("plate top absent")
    counts, edges = np.histogram(h, bins=np.arange(0.005, 0.047, 0.002))
    height = float((edges[counts.argmax()] + edges[counts.argmax() + 1]) * 0.5)
    if prior is not None:
        height = initial_height
    pts = points[candidates & (np.abs(layer - height) < 0.0032), :2]
    if len(pts) < 25:
        raise ValueError("insufficient plate top samples")
    # Separate disconnected neutral surfaces in metric XY. The candidate
    # whose measured radius best agrees with the painted service ring wins.
    lower = pts.min(axis=0)
    grid = np.floor((pts - lower) / 0.009).astype(int)
    occupied = np.zeros(grid.max(axis=0) + 1, dtype=bool)
    occupied[tuple(grid.T)] = True
    labels, n = ndimage.label(ndimage.binary_dilation(occupied, iterations=1))
    cluster = labels[tuple(grid.T)]
    options = []
    for i in range(1, n + 1):
        subset = pts[cluster == i]
        if len(subset) < 20 or min(np.ptp(subset, axis=0)) < radius * 0.7:
            continue
        try:
            hull = ConvexHull(subset)
        except QhullError:
            continue
        boundary = subset[hull.vertices]
        if len(boundary) < 12:
            continue
        middle, pr = circle(boundary, radius * 0.96)
        if 0.65 * radius < pr < 1.26 * radius:
            options.append((abs(pr / radius - 0.96), middle, pr))
    if not options:
        raise ValueError("no circular neutral plate on support")
    _, middle, pr = min(options, key=lambda a: a[0])
    return middle, center, float(pr), support, height


def xyz(s):
    return np.fromstring(s, sep=" ")


class Arm:
    def __init__(self, side):
        self.side = side
        root = ET.parse(URDF)
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}
        self.chain = []
        child = f"xarm_{side}_hand_tcp"
        while child != "xarm_body_link0":
            j = joints[child]
            o = j.find("origin")
            m = np.eye(4)
            m[:3, :3] = Rotation.from_euler("xyz", xyz(o.get("rpy"))).as_matrix()
            m[:3, 3] = xyz(o.get("xyz"))
            axis = None if j.get("type") == "fixed" else xyz(j.find("axis").get("xyz"))
            self.chain.append((m, axis))
            child = j.find("parent").get("link")
        self.chain.reverse()

    def pose(self, q):
        T = np.eye(4)
        # Public SDK torso-to-dock assembly transform measured at mounting.
        T[2, 3] = 0.252387592193
        i = 0
        links = []
        for origin, axis in self.chain:
            T = T @ origin
            if axis is not None:
                T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(axis * q[i]).as_matrix()
                links.append(T[:3, 3].copy())
                i += 1
        return T, np.array(links)

    def ik(self, q, target, table, lim, seed=None):
        # The SDK link0/link2 hulls share a separating shoulder plane. The
        # signed gap is >=10 mm through this joint-2 interval; joint 1 rotates
        # around the plane normal. Preserve the margin in the mirrored chain.
        lim = lim.copy()
        if self.side == "left":
            lim[1, 1] = min(lim[1, 1], 0.22)
        else:
            lim[1, 0] = max(lim[1, 0], -0.22)

        def residual(candidate):
            pose, links = self.pose(candidate)
            # Near-vertical closed fingers put their distal ends near the rim.
            z = pose[:3, 2]
            return np.r_[
                pose[:3, 3] - target,
                0.023 * (z - [0, 0, -1]),
                0.009 * (candidate - q),
                np.minimum(0, links[3:, 2] - table - 0.028),
            ]

        x = q if seed is None else seed
        return least_squares(
            residual,
            np.clip(x, lim[:, 0] + 1e-6, lim[:, 1] - 1e-6),
            bounds=(lim[:, 0] + 1e-7, lim[:, 1] - 1e-7),
            max_nfev=55,
        ).x


def decoded(value):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(value))))


class Policy:
    def __init__(self):
        self.phase = "rise"
        self.goal = None
        self.missed = 0
        self.count = 0
        self.last_plate = None
        self.seed = None
        self.ring_prior = None
        self.reapproaches = 0
        self.top_strokes = 0

    def observe(self, o):
        rgb = decoded(o["rgb_jpeg"])
        dep = decoded(o["depth_registered_mm_png"]).astype(float) / 1000.0
        return locate(rgb, dep, o["K_rgb"], np.asarray(o["rgb_optical_to_base"]), self.ring_prior)

    def act(self, o):
        self.count += 1
        q = np.asarray(o["q"], dtype=float)
        bounds = np.asarray(o["joint_limits"])
        previous = self.last_plate
        try:
            pc, rc, radius, table, height = self.observe(o)
            # Reject jumps caused by wrist occlusion onto another neutral surface.
            if self.last_plate is not None and np.linalg.norm(pc - self.last_plate) > 0.07:
                raise ValueError("discontinuous visible plate estimate")
            self.measure = (pc, rc, radius, table, height)
            self.last_plate = pc
            if self.ring_prior is None:
                self.ring_prior = (rc, radius / 0.96, table, height)
            self.missed = 0
        except ValueError as e:
            self.missed += 1
            if self.goal is None or self.missed > 18:
                print(f"U2 stopped at {self.phase}: {e}", file=sys.stderr, flush=True)
                return {"finish": True}
        pc, rc, radius, table, height = self.measure
        if self.goal is None:
            self.side = "left" if pc[1] >= 0 else "right"
            self.arm = Arm(self.side)
            self.indices = [o["joint_order"].index(f"xarm_{self.side}_joint{i}") for i in range(1, 8)]
            self.finger = o["joint_order"].index(f"xarm_{self.side}_finger_joint1")
            d = rc - pc
            self.direction = d / max(np.linalg.norm(d), 1e-6)
            self.push_z = table + min(0.020, max(0.008, height * 0.49))
            self.behind = pc - (radius + 0.023) * self.direction
            self.high_goal = np.r_[self.behind, self.push_z + 0.115]
            home_pose, _ = self.arm.pose(q[self.indices])
            self.goal = home_pose[:3, 3].copy()
            self.goal[2] = self.high_goal[2]
            self.phase_start = self.count
            print(
                json.dumps(
                    dict(
                        phase=self.phase,
                        plate=pc.tolist(),
                        ring=rc.tolist(),
                        table=table,
                        radius=radius,
                        hand=self.side,
                    )
                ),
                file=sys.stderr,
                flush=True,
            )
        idx = self.indices
        qa = q[idx]
        pose, _ = self.arm.pose(qa)
        pos = pose[:3, 3]
        gap = np.linalg.norm(pos - self.goal)
        if self.phase == "rise" and gap < 0.025:
            self.phase = "approach"
            self.goal = self.high_goal.copy()
        elif self.phase == "approach" and gap < 0.023:
            self.phase = "descend"
            self.goal = np.r_[self.behind, self.push_z]
        elif self.phase == "descend" and gap < 0.020:
            self.phase = "push"
            self.recent = (self.count, pc.copy())
            self.drift = np.zeros(2)
        elif self.phase == "backoff" and gap < 0.032 and self.missed == 0:
            # When the far rim is outside the workspace, a friction push on
            # the nearer plate surface can correct in either planar direction.
            # Stay inside the observed boundary throughout a short stroke.
            shoulder_y = 0.14 if self.side == "left" else -0.14
            toward_arm = np.array([0.0, shoulder_y]) - pc
            toward_arm /= max(np.linalg.norm(toward_arm), 1e-6)
            self.surface_xy = pc + 0.45 * radius * toward_arm
            self.surface_z = table + height
            self.phase = "top_approach"
            self.goal = np.r_[self.surface_xy, self.surface_z + 0.065]
        elif self.phase == "top_approach" and gap < 0.032:
            self.phase = "top_lower"
            self.goal = np.r_[self.surface_xy, self.surface_z + 0.003]
            self.stroke_start = self.count
        elif self.phase == "top_lower" and (gap < 0.015 or self.count - self.stroke_start > 8):
            self.phase = "top_push"
            self.top_strokes += 1
            self.stroke_start = self.count
            self.stroke_plate = pc.copy()
        if self.phase == "top_push":
            delta = rc - pc
            remaining = np.linalg.norm(delta)
            stalled = self.count - self.stroke_start >= 15 and np.linalg.norm(pc - self.stroke_plate) < 0.005
            if remaining < 0.010 or self.missed > 3 or stalled or self.count - self.stroke_start > 35:
                self.phase = "lift"
                self.goal = pos + np.array([-0.010, 0.0, 0.095])
            else:
                step = delta * min(1.0, 0.014 / max(remaining, 1e-6))
                # Limit how far the fingertips can run over the observed disc.
                target = pos[:2] + step
                offset = target - pc
                target = pc + offset * min(1.0, 0.70 * radius / max(np.linalg.norm(offset), 1e-6))
                self.goal = np.r_[target, self.surface_z - 0.004]
        if self.phase == "push":
            displacement = rc - pc
            remaining = np.linalg.norm(displacement)
            projected = displacement @ self.direction
            cross = displacement - projected * self.direction
            arrived = remaining < 0.014 or (
                previous is not None and np.linalg.norm(displacement - 0.65 * (pc - previous)) < 0.012
            )
            rotate_stroke = projected < 0.04 or (np.linalg.norm(cross) > 0.018 and projected < 0.135)
            stalled = self.count - self.recent[0] >= 10 and np.linalg.norm(pc - self.recent[1]) < 0.010
            if arrived or self.reapproaches >= 8:
                self.phase = "lift"
                self.goal = pos + np.r_[-0.025 * self.direction, 0.10]
            elif (rotate_stroke and projected < remaining * 0.87) or stalled or self.missed > 2:
                self.phase = "backoff"
                self.reapproaches += 1
                self.goal = pos + np.r_[-0.025 * self.direction, 0.090]
                print(f"U2 repositioning with {remaining:.3f} m remaining", file=sys.stderr, flush=True)
            else:
                if self.count - self.recent[0] >= 10:
                    observed = pc - self.recent[1]
                    advance = observed @ self.direction
                    if advance > 0.010:
                        self.drift = 0.6 * self.drift + 0.4 * np.clip(
                            (observed - advance * self.direction) / advance, -0.35, 0.35
                        )
                    self.recent = (self.count, pc.copy())
                # Adjust the rim contact normal to compensate the plate's
                # measured sideways travel since this stroke started.
                push_direction = displacement / max(remaining, 1e-6) - 1.35 * self.drift
                push_direction /= np.linalg.norm(push_direction)
                rim = pc - (radius - min(0.027, remaining / 2)) * push_direction
                delta = rim - pos[:2]
                delta *= min(1.0, 0.033 / max(np.linalg.norm(delta), 1e-6))
                self.goal = np.r_[pos[:2] + delta, self.push_z]
        if self.phase == "lift" and gap < 0.02 and pos[2] > self.push_z + 0.06:
            self.phase = "settle"
            self.phase_start = self.count
        if self.phase == "settle" and self.count - self.phase_start >= 7:
            if np.linalg.norm(pc - rc) < 0.014 or self.top_strokes >= 4:
                return {"finish": True}
            self.phase = "backoff"
            self.goal = pos.copy()
        if self.count > 294:
            print("U2 development action budget reached", file=sys.stderr, flush=True)
            return {"finish": True}
        seed = self.seed if self.seed is not None else qa
        wanted = self.arm.ik(qa, self.goal, table, bounds[idx], seed)
        self.seed = wanted
        qa_lim = 0.027 if self.phase in ("descend", "push") else 0.042
        if self.phase == "top_push":
            qa_lim = min(0.013, max(0.004, 0.13 * np.linalg.norm(rc - pc)))
        trajectory = []
        for step in range(1, 5):
            cmd = np.clip(q, bounds[:, 0], bounds[:, 1])
            cmd[idx] = np.clip(
                qa + np.clip(wanted - qa, -qa_lim * step, qa_lim * step), bounds[idx, 0], bounds[idx, 1]
            )
            aperture = 0.029 if self.phase.startswith("top") else 0.010
            if self.top_strokes:
                aperture = 0.029
            cmd[self.finger] = np.clip(
                q[self.finger] + np.clip(aperture - q[self.finger], -0.002 * step, 0.002 * step),
                *bounds[self.finger],
            )
            trajectory.append(cmd.tolist())
        if self.count % 10 == 1:
            print(
                f"U2 tick={o['tick']} phase={self.phase} tcp_error_m={np.linalg.norm(pos-self.goal):.3f}",
                file=sys.stderr,
                flush=True,
            )
        return {"joint_trajectory": trajectory}


if __name__ == "__main__":
    policy = Policy()
    for line in sys.stdin:
        print(json.dumps(policy.act(json.loads(line)), allow_nan=False), flush=True)
