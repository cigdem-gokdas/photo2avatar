"""The space each limb takes up, for telling an arm or a leg from the cloth or the limb it touches.

numpy only: Blender's Python reads it as well. All coordinates are glTF's (x right, y up, z to the camera).
"""

from __future__ import annotations

import numpy as np

GAP = 0.004          # m between a limb and what it was cut from


class Tube:
    """A limb as a stack of rings: centres along the bone line and a radius for every direction round it."""

    def __init__(self, centres, radii, start: float = 0.0):
        self.C = np.asarray(centres, float)                      # (K, 3)
        self.R = np.asarray(radii, float)                        # (K, A)
        self.start = float(start)                                # m along the line: joined to the body above it
        seg = np.linalg.norm(np.diff(self.C, axis=0), axis=1)
        self.s = np.r_[0, np.cumsum(seg)]
        self.T, self.U, self.V = frames(self.C)

    @property
    def angles(self) -> np.ndarray:
        return np.arange(self.R.shape[1]) * 2 * np.pi / self.R.shape[1]

    def ring(self, k: int, grow: float = 0.0) -> np.ndarray:
        a = self.angles
        r = (self.R[k] + grow)[:, None]
        return self.C[k] + r * (np.cos(a)[:, None] * self.U[k] + np.sin(a)[:, None] * self.V[k])

    def field(self, P) -> tuple[np.ndarray, np.ndarray]:
        """(distance outside the limb's surface, negative inside; m along the limb) for each point."""
        P = np.asarray(P, float)
        a, d = self.C[:-1], np.diff(self.C, axis=0)
        best, near = np.full(len(P), np.inf), np.zeros(len(P), int)
        frac = np.zeros(len(P))
        for k in range(len(a)):
            f = np.clip(((P - a[k]) @ d[k]) / max(d[k] @ d[k], 1e-12), 0, 1)
            q = np.linalg.norm(P - a[k] - f[:, None] * d[k], axis=1)
            m = q < best
            best[m], near[m], frac[m] = q[m], k, f[m]
        def mix(X):
            return X[near] * (1 - frac[:, None]) + X[near + 1] * frac[:, None]
        q = P - mix(self.C)
        ang = np.arctan2((q * mix(self.V)).sum(1), (q * mix(self.U)).sum(1)) % (2 * np.pi)
        n = self.R.shape[1]
        t = ang / (2 * np.pi) * n
        i = np.floor(t).astype(int) % n
        w = (t - np.floor(t))[:, None]
        rows = mix(self.R)
        r = np.take_along_axis(rows, i[:, None], 1) * (1 - w) + np.take_along_axis(rows, (i[:, None] + 1) % n, 1) * w
        return best - r[:, 0], self.s[near] + frac * np.diff(self.s)[near]

    def pack(self, name: str) -> dict:
        return {f"{name}/centres": self.C, f"{name}/radii": self.R, f"{name}/start": np.array(self.start)}

    @staticmethod
    def unpack(npz, name: str) -> Tube | None:
        if f"{name}/centres" not in npz:
            return None
        return Tube(npz[f"{name}/centres"], npz[f"{name}/radii"], float(npz[f"{name}/start"]))


def frames(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tangent and two normals per centre, carried along the line without twisting."""
    T = np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    u = np.array([0, 0, 1.0]) - T[0, 2] * T[0]                   # angle 0 faces the camera
    if np.linalg.norm(u) < 0.1:
        u = np.array([1.0, 0, 0]) - T[0, 0] * T[0]
    U = [u / np.linalg.norm(u)]
    for t in T[1:]:
        u = U[-1] - (U[-1] @ t) * t
        U.append(u / np.linalg.norm(u))
    U = np.array(U)
    return T, U, np.cross(T, U)


class Divide:
    """The surface half-way between the two legs: per height, a point and the direction to the left leg."""

    def __init__(self, y, mid, normal):
        self.y, self.mid, self.n = (np.asarray(x, float) for x in (y, mid, normal))   # y falls; (K, 2) in x, z

    @property
    def top(self) -> float:
        return float(self.y[0])

    def side(self, P) -> np.ndarray:
        """Signed distance: positive on the left leg's side."""
        P = np.asarray(P, float)
        h = -P[:, 1]
        m = np.stack([np.interp(h, -self.y, self.mid[:, i]) for i in (0, 1)], 1)
        n = np.stack([np.interp(h, -self.y, self.n[:, i]) for i in (0, 1)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return ((P[:, [0, 2]] - m) * n).sum(1)

    def pack(self) -> dict:
        return {"legs/y": self.y, "legs/mid": self.mid, "legs/normal": self.n}

    @staticmethod
    def unpack(npz) -> Divide | None:
        return Divide(npz["legs/y"], npz["legs/mid"], npz["legs/normal"]) if "legs/y" in npz else None


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


ARM_BONES = ("Arm", "ForeArm", "Hand")
LEG_BONES = ("UpLeg", "Leg", "Foot", "ToeBase", "Toe_End")
INSIDE = 0.004               # m outside the measured surface that still belongs to the limb (half-way into the cut)


class Limbs:
    """The limbs post/split.py cut free: which points are theirs, and the weights that follow from it."""

    def __init__(self, tubes: dict[str, Tube], legs: Divide | None, draped: list[str] = ()):
        self.tubes, self.legs = tubes, legs                      # "Left" / "Right" -> Tube
        self.draped = list(draped)                               # arms whose cloth is one with the body's

    @staticmethod
    def load(path) -> Limbs:
        npz = np.load(path)
        found = {side.capitalize(): Tube.unpack(npz, side) for side in ("left", "right")}
        return Limbs({k: v for k, v in found.items() if v is not None}, Divide.unpack(npz),
                     [str(s).capitalize() for s in npz["draped"]] if "draped" in npz else ())

    def weights(self, W: dict, P: np.ndarray, joints: dict) -> dict:
        """Bone weights that respect the cuts: the limb's bones move the limb and nothing beside it.
        `joints`: {"LeftForeArm": head position, ...} in the points' frame."""
        W = {k: w.copy() for k, w in W.items()}
        n = len(P)
        def get(k):
            return W.setdefault(k, np.zeros(n))
        for side, tube in self.tubes.items():
            f, s = tube.field(P)
            elbow, wrist = (float(tube.field(joints[side + b][None])[1][0]) for b in ("ForeArm", "Hand"))
            own = [side + b for b in ARM_BONES]
            limb = (f < INSIDE) * sstep(tube.start, tube.start + 0.05, s)
            fore, hand = sstep(elbow - 0.04, elbow + 0.04, s), sstep(wrist - 0.02, wrist + 0.02, s)
            for k in list(W):
                if k not in own:
                    W[k] = W[k] * (1 - limb)
            for k, goal in zip(own, (1 - fore, fore * (1 - hand), fore * hand), strict=True):
                W[k] = get(k) * (1 - limb) + goal * limb
            beside = (f >= INSIDE) * sstep(tube.start - 0.03, tube.start + 0.01, s)
            moved = np.zeros(n)
            for k in own:
                moved += W[k] * beside
                W[k] = W[k] * (1 - beside)
            rest = [k for k in W if not any(k.endswith(b) for b in ARM_BONES) and "Shoulder" not in k]
            total = sum((W[k] for k in rest), np.zeros(n))
            for k in rest:
                W[k] = W[k] + moved * np.where(total > 1e-6, W[k] / np.maximum(total, 1e-6), 0)
            W["Hips"] = get("Hips") + np.where(total > 1e-6, 0, moved)
        if self.legs is not None:
            left = self.legs.side(P) > 0
            below = sstep(-self.legs.top, -self.legs.top + 0.03, -P[:, 1])
            for b in LEG_BONES:
                a, c = "Left" + b, "Right" + b
                if a not in W and c not in W:
                    continue
                wa, wc = get(a).copy(), get(c).copy()
                W[a] = np.where(left, wa + wc * below, wa * (1 - below))
                W[c] = np.where(left, wc * (1 - below), wc + wa * below)
        return W

    def owner(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per point: 1 / 2 on the left / right arm that was cut free, else 0; and metres along that arm."""
        own, along = np.zeros(len(P), int), np.zeros(len(P))
        for i, side in enumerate(("Left", "Right"), 1):
            if side in self.tubes:
                f, s = self.tubes[side].field(P)
                on = (f < INSIDE) & (s > self.tubes[side].start)
                own[on], along[on] = i, s[on]
        return own, along

    def in_hand(self, side: str, P: np.ndarray, wrist: np.ndarray, start: float, grow: float = 0.0):
        """Per point: part of this limb's hand, `start` metres past the wrist."""
        tube = self.tubes[side]
        f, s = tube.field(P)
        return (f < INSIDE + grow) & (s > float(tube.field(wrist[None])[1][0]) + start - grow)
