"""Basketball players as smooth 3D shapes, rendered flat like a screen print.

A figure is a signed distance field posed by where its hands and feet go. The same field gives the
picture (seen along any parallel projection) and the shadow (seen along the sun), so shadows always
match the pose that casts them. Units are metres: x right, y up the page, z off the floor.
"""
import contourpy
import numpy as np
import torch
from shapely.geometry import Polygon
from shapely.ops import unary_union

V = lambda *a: torch.tensor(a, dtype=torch.float32)
unit = lambda v: v / v.norm()
SKIN = ("#5b3322", "#7a4630", "#9a5b3b", "#b9754c")
HAIR, WHITE = "#1a1c3d", "#f7f4ee"


def bend(a, b, l1, l2, hint):
    """Joint between a and b for two bones, bent towards hint. Returns the joint and the reachable end."""
    d = b - a
    n = d.norm().clamp(1e-4, (l1 + l2) * .995)
    u = unit(d)
    x = (l1 ** 2 - l2 ** 2 + n ** 2) / (2 * n)
    h = (l1 ** 2 - x ** 2).clamp(0).sqrt()
    side = hint - (hint @ u) * u
    return a + u * x + unit(side) * h, a + u * n


def cone(p, a, b, ra, rb):
    """Capsule whose radius runs from ra to rb."""
    ab = b - a
    t = (((p - a) @ ab) / (ab @ ab).clamp(1e-9)).clamp(0, 1)
    return (p - a - t[:, None] * ab).norm(dim=1) - (ra + (rb - ra) * t)


def melt(ds, k):
    """Smooth union."""
    out = ds[0]
    for d in ds[1:]:
        h = (k - (out - d).abs()).clamp(0) / k
        out = torch.minimum(out, d) - h * h * k / 4
    return out


class Figure:
    """facing in degrees; lean, hands and feet as (forward, left, up) from the hips, shoulders and floor under the hips."""

    def __init__(self, facing=0, hips=.95, lean=(.12, 0), twist=0, look=0, nod=0, left=(.3, .25, -.3), right=(.3, -.25, -.3), lfoot=(0, .2, 0),
                 rfoot=(0, -.2, 0), elbows=(-.5, 1, -.6), kit="#f6c026", shorts="#c8322b", trim=None, skin=1, hair="short", sock=WHITE, shoe=WHITE, sole=None,
                 ball=None, build=1.0):
        a = np.radians(facing)
        f, s, up = V(np.cos(a), np.sin(a), 0), V(-np.sin(a), np.cos(a), 0), V(0, 0, 1)
        self.at = lambda o, v: o + f * v[0] + s * v[1] + up * v[2]
        hip = up * hips
        u = unit(f * lean[0] + s * lean[1] + up * .52)
        t = np.radians(twist)
        across = s * np.cos(t) - f * np.sin(t)
        across = unit(across - (across @ u) * u)
        front = torch.linalg.cross(across, u)
        chest, neck = hip + u * .36, hip + u * .55
        mid = hip + u * .46
        self.sh = [mid + across * .2 * build, mid - across * .2 * build]
        self.hp = [hip + s * .1 - up * .03, hip - s * .1 - up * .03]
        self.arms, self.legs = [], []
        for i, (h, sh) in enumerate(zip((left, right), self.sh)):
            sg = 1 - 2 * i
            el, ha = bend(sh, self.at(mid, h), .31, .28, self.at(V(0, 0, 0), (elbows[0], sg * elbows[1], elbows[2])))
            self.arms.append((sh, el, ha))
        for (fx, fy, fz, *turn), h in zip((lfoot, rfoot), self.hp):
            toe = a + np.radians(turn[0] if turn else 0)
            d = V(np.cos(toe), np.sin(toe), 0)
            ank = self.at(V(0, 0, 0), (fx, fy, fz + .1))
            kn, an = bend(h, ank, .47, .46, d + up * .2)
            drop = V(0, 0, turn[1] if len(turn) > 1 else 0)  # a lifted foot points down
            self.legs.append((h, kn, an, d, drop))
        b = np.radians(look)
        gaze = unit(f * np.cos(b) + s * np.sin(b) - up * nod)
        self.head = neck + unit(u + up * .6) * .17 + gaze * .025
        self.gaze, self.hip, self.chest, self.neck = gaze, hip, chest, neck
        self.axes, self.build = torch.stack([across, front, u]), build
        self.hair, self.ball = hair, None if ball is None else self.at(mid, ball)
        sk = skin if isinstance(skin, str) else SKIN[skin]
        self.colors = [sk, kit, shorts, HAIR, sock, shoe, sole or shoe, "#e4622c", trim or kit]

    def local(self, p, o):
        return (p - o) @ self.axes.T

    def parts(self, p):
        """Distance to each material: skin, kit, shorts, hair, sock, shoe, sole, ball, trim."""
        far = torch.full((len(p),), 9.)
        squash = V(1, 1.55, 1)
        q = self.local(p, self.hip) * squash
        g = self.build
        torso = melt([cone(q, V(0, 0, 0), V(0, 0, .3), .135 * g, .175 * g), cone(q, V(-.1 * g, 0, .42), V(.1 * g, 0, .42), .115 * g, .115 * g)], .12)
        neck = cone(p, self.neck - (self.neck - self.chest) * .3, self.head, .062, .055)
        limbs = [torso + .012, neck]
        for a, b, c in self.arms:
            fore = unit(c - b)
            arm = melt([cone(p, a, a, .078 * g, .078 * g), cone(p, a, b, .066 * g, .046 * g), cone(p, b, c, .05 * g, .032)], .05)
            side = unit(torch.linalg.cross(fore, self.axes[1] + V(.01, .02, .03)))
            hand = [cone(p, c, c + fore * .07, .036, .034)]
            hand += [cone(p, c + fore * .07 + side * k * .018, c + fore * (.165 - abs(k) * .012) + side * k * .034, .014, .01) for k in (-1.5, -.5, .5, 1.5)]
            hand += [cone(p, c + fore * .02, c + fore * .08 + side * .07, .016, .011)]
            limbs += [arm, melt(hand, .025)]
        sock, shoe, sole = far, far, far
        for h, k, a, d, drop in self.legs:
            shin = unit(a - k)
            limbs += [melt([cone(p, h, k, .088 * g, .06 * g), cone(p, k, k + shin * .18, .058 * g, .062 * g), cone(p, k + shin * .18, a, .062 * g, .038)], .05)]
            sock = torch.minimum(sock, cone(p, a - shin * .17, a, .052, .046))
            heel, toe = a - d * .05 - V(0, 0, .045), a + d * .17 + drop * .2 - V(0, 0, .055)
            shoe = torch.minimum(shoe, melt([cone(p, heel, toe, .052, .042), cone(p, a, heel + d * .08, .05, .05)], .04))
            sole = torch.minimum(sole, cone(p, heel - V(0, 0, .022), toe - V(0, 0, .012), .052, .046))
        skin = melt(limbs, .035)
        z = q[:, 2]
        kit = torso - .016
        for sh in self.sh:
            kit = torch.maximum(kit, .098 * g - (p - sh - (sh - self.chest) * .12).norm(dim=1))
        kit = torch.maximum(kit, .082 - (p - self.neck - self.axes[1] * .03 - self.axes[2] * .01).norm(dim=1))
        trim = torch.maximum(kit - .003, (q[:, 0].abs() * -1 + .115 * g).maximum(z - .3))  # side panels
        kit = torch.maximum(kit, -.07 - z)
        trim = torch.maximum(trim, -.07 - z)
        short = [cone(q, V(0, 0, -.02), V(0, 0, .04), .15 * g, .14 * g)]
        for h, k, *_ in self.legs:
            e = h + (k - h) * .8
            short.append(torch.maximum(cone(p, h, e, .108 * g, .122 * g), (p - e) @ unit(k - h) - .01))
        shorts = melt(short, .05)
        c = self.head
        face = (p - c).norm(dim=1) - .098
        jaw = cone(p, c, c + self.gaze * .035 - V(0, 0, .075), .085, .05)
        ear = torch.linalg.cross(self.gaze, V(0, 0, 1))
        ears = torch.minimum(cone(p, c + ear * .095, c + ear * .1, .02, .02), cone(p, c - ear * .095, c - ear * .1, .02, .02))
        skin = melt([skin, melt([face, jaw], .05)], .03).minimum(ears)
        size = {"short": .109, "afro": .15, "bun": .11, "band": .109}[self.hair]
        o = c - self.gaze * .014 + V(0, 0, .012 if self.hair != "afro" else .04)
        hair = torch.maximum((p - o).norm(dim=1) - size, ((p - c) @ unit(self.gaze - V(0, 0, 1.15))) - .012)
        if self.hair == "bun":
            hair = melt([hair, (p - c + self.gaze * .1 - V(0, 0, .09)).norm(dim=1) - .05], .03)
        if self.hair == "band":
            w = (p - c) @ unit(V(0, 0, 1) - self.gaze * .2)
            trim = torch.minimum(trim, torch.maximum((p - c).norm(dim=1) - .116, (w - .035).abs() - .02))
        ball = far if self.ball is None else (p - self.ball).norm(dim=1) - .121
        return torch.stack([skin, kit, shorts, hair, sock, shoe, sole, ball, trim])

    def dist(self, p):
        return self.parts(p).amin(0)

    def march(self, A, lo, hi, scale, top=2.9):
        """Follow one ray per pixel. A (2x3) maps metres to the page. Returns hit points and the closest approach."""
        A = torch.tensor(A, dtype=torch.float32)
        w, h = int((hi[0] - lo[0]) * scale), int((hi[1] - lo[1]) * scale)
        y, x = torch.meshgrid(hi[1] - (torch.arange(h) + .5) / scale, lo[0] + (torch.arange(w) + .5) / scale, indexing="ij")
        page = torch.stack([x.ravel(), y.ravel()], 1)
        ground = torch.linalg.solve(A[:, :2], page.T).T
        slide = -torch.linalg.solve(A[:, :2], A[:, 2:]).ravel()  # ground shift per metre of height
        d = unit(torch.cat([-slide, V(-1)]))
        o = torch.cat([ground + slide * top, torch.full((len(page), 1), top)], 1)
        o = o + d * max(0., (top - self.top()) / -d[2].item())
        t, near, live = torch.zeros(len(o)), torch.full((len(o),), 9.), torch.arange(len(o))
        end = min(self.top(), top) / -d[2]
        for _ in range(150):
            r = self.dist(o[live] + d * t[live, None])
            near[live] = torch.minimum(near[live], r)
            t[live] += r * .65
            live = live[(r > .002) & (t[live] < end)]
            if not len(live):
                break
        return o + d * t[:, None], near, (h, w), d

    def top(self):
        """Highest point of the figure."""
        return max(float(self.head[2]) + .2, *(float(a[2][2]) + .2 for a in self.arms), 0 if self.ball is None else float(self.ball[2]) + .13)

    def box(self, A, pad=.12):
        """Page rectangle that holds the whole figure."""
        pts = [self.head, self.hip] + [j for a in self.arms for j in a] + [j for l in self.legs for j in l[:3]] + ([self.ball] if self.ball is not None else [])
        q = torch.stack(pts) @ torch.tensor(A, dtype=torch.float32).T
        return (q.amin(0) - pad - .14).tolist(), (q.amax(0) + pad + .14).tolist()

    def picture(self, A, scale, sun, tint="#1f3f86"):
        """RGBA array of the lit figure, and the page position of its top left corner."""
        lo, hi = self.box(A)
        over = 2
        p, near, (h, w), _ = self.march(A, lo, hi, scale * over)
        hit = near < .0035
        q = p[hit]
        e = .004
        n = torch.stack([self.dist(q + e * V(*[float(i == j) for j in range(3)])) - self.dist(q - e * V(*[float(i == j) for j in range(3)])) for i in range(3)], 1)
        n = n / n.norm(dim=1, keepdim=True).clamp(1e-6)
        sun = unit(torch.tensor(sun, dtype=torch.float32))
        t, lit = torch.full((len(q),), .03), torch.ones(len(q))
        for _ in range(36):  # self shadow
            r = self.dist(q + n * .012 + sun * t[:, None])
            lit = torch.minimum(lit, (r * 18 / t.clamp(.05)).clamp(0, 1))
            t += r.clamp(.012, .2)
        k = (n @ sun).clamp(0) * lit
        parts = self.parts(q)
        m = parts.argmin(0)
        rgb = lambda c: torch.tensor([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
        col = torch.stack([rgb(c) for c in self.colors])[m]
        if self.ball is not None:
            b = (q - self.ball) / .121
            seam = (b[:, 0].abs() < .05) | (b[:, 2].abs() < .05) | (((b[:, 1].abs() - .95) ** 2 + b[:, 0] ** 2 - .42).abs() < .05)
            col[(m == 7) & seam] = rgb("#7c2a14")
        step = lambda x, a, b: ((x - a) / (b - a)).clamp(0, 1)
        sky = (n[:, 2] * .5 + .5)
        tone = .5 + .16 * sky + .3 * step(k, .04, .14) + .1 * step(k, .5, .62)  # shade, light, highlight
        shade = rgb(tint) * .55
        out = col * tone[:, None] + (col * shade * (1 - tone)[:, None]) * .9
        img = torch.zeros(h * w, 4)
        img[hit] = torch.cat([out.clamp(0, 1), torch.ones(len(q), 1)], 1)
        img = img.reshape(h, w, 4)[:h // over * over, :w // over * over]
        small = img.reshape(h // over, over, w // over, over, 4).mean((1, 3))  # edges blend, colour stays true
        small[..., :3] /= small[..., 3:].clamp(1e-3)
        return (small.numpy() * 255).round().clip(0, 255).astype("uint8"), (lo[0], hi[1])

    def shadow(self, slide, scale=90):
        """Outline on the floor, in metres, when each metre of height lands `slide` (x, y) away."""
        A = [[1, 0, slide[0]], [0, 1, slide[1]]]
        lo, hi = self.box(A, .2)
        _, near, (h, w), _ = self.march(A, lo, hi, scale)
        xs, ys = lo[0] + (np.arange(w) + .5) / scale, hi[1] - (np.arange(h) + .5) / scale
        rings = contourpy.contour_generator(xs, ys, near.reshape(h, w).numpy(), fill_type="OuterOffset").filled(-9, .004)
        polys = [Polygon(r[o[0]:o[1]], [r[i:j] for i, j in zip(o[1:-1], o[2:])]).buffer(0) for r, o in zip(*rings) if len(r) > 8]
        return unary_union(polys).simplify(.004)
