"""Draw the court scene of every section into web/art. Run: python art/courts.py [name ...]

Each scene is a real court measured in metres, seen from above or at an angle. Courts are drawn as
vectors. Players come from figure.py as small pictures, their shadows as vectors.
"""
import base64
import io
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from figure import Figure

OUT = pathlib.Path(__file__).parents[1] / "web" / "art"
W, H = 1600, 800
LENGTH, WIDTH, HOOP, KEY, FREE, CIRCLE, THREE = 28.65, 15.24, 1.6, 2.44, 5.8, 1.83, 7.24
NAVY = "#1b2340"


def num(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def d(geom):
    """SVG path of a shapely shape."""
    if geom.is_empty:
        return ""
    out = ""
    for g in getattr(geom, "geoms", [geom]):
        rings = [g.coords] if isinstance(g, LineString) else [g.exterior.coords, *(r.coords for r in g.interiors)] if isinstance(g, Polygon) else []
        for r in rings:
            out += "M" + "L".join(f"{num(x)} {num(y)}" for x, y in r) + ("" if isinstance(g, LineString) else "Z")
    return out


def arc(cx, cy, r, a=0, b=360, n=72):
    t = np.radians(np.linspace(a, b, n))
    return LineString(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])


def three_point(end=0):
    """Area inside the three-point line; end 1 is the far basket."""
    half = WIDTH / 2 - .91
    a = np.degrees(np.arcsin(half / THREE))
    pts = [(0, -half), *arc(HOOP, 0, THREE, -a, a).coords, (0, half)]
    return Polygon([(LENGTH - x if end else x, y) for x, y in pts])


def key(end=0):
    return box(LENGTH - FREE, -KEY, LENGTH, KEY) if end else box(0, -KEY, FREE, KEY)


def blob(*pts):
    """Smooth closed curve through points."""
    p, out = np.array(pts, float), []
    for i in range(len(p)):
        a, b, c, e = (p[(i + k) % len(p)] for k in (-1, 0, 1, 2))
        for t in np.linspace(0, 1, 14, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    return Polygon(out).buffer(0)


class Scene:
    def __init__(self, right, up, scale, origin, slide, ground, shade, tint="#1f3f86", height=H):
        self.A, self.s, self.o, self.slide, self.shade, self.tint, self.h = [list(right), list(up)], scale, origin, slide, shade, tint, height
        self.body, self.casts, self.top, self.defs, self.queue, self.dense = [f'<path fill="{ground}" d="M0 0H{W}V{height}H0Z"/>'], [], [], [], [], 1.9

    @classmethod
    def above(cls, scale, origin, slide, *a, turn=0, lift=(0, .36), **k):
        t = np.radians(turn)
        return cls((np.cos(t), -np.sin(t), lift[0]), (np.sin(t), np.cos(t), lift[1]), scale, origin, slide, *a, **k)

    @classmethod
    def angled(cls, az, el, scale, origin, slide, *a, **k):
        t, e = np.radians(az), np.radians(el)
        return cls((np.cos(t), np.sin(t), 0), (-np.sin(t) * np.sin(e), np.cos(t) * np.sin(e), np.cos(e)), scale, origin, slide, *a, **k)

    def at(self, x, y, z=0):
        r, u = self.A
        return self.o[0] + self.s * (r[0] * x + r[1] * y + r[2] * z), self.o[1] - self.s * (u[0] * x + u[1] * y + u[2] * z)

    def flat(self, g):
        r, u, s = *self.A, self.s
        return affine_transform(g, [s * r[0], s * r[1], -s * u[0], -s * u[1], *self.o])

    def paint(self, g, color, extra=""):
        self.body.append(f'<path fill="{color}" {extra} d="{d(self.flat(g))}"/>')

    def line(self, *gs, color="#fff", width=.07, extra=""):
        for g in gs:
            self.body.append(f'<path fill="none" stroke="{color}" stroke-width="{num(width * self.s)}" {extra} d="{d(self.flat(g))}"/>')

    def cast(self, pts3, grow=0):
        """Shadow of a solid given by its corner points."""
        g = MultiPoint([(x + z * self.slide[0], y + z * self.slide[1]) for x, y, z in pts3]).convex_hull
        self.casts.append(g.buffer(grow) if grow else g)

    def poly(self, pts3, fill, edge=None, width=0, to=None, extra=""):
        p = "M" + "L".join(f"{num(a)} {num(b)}" for a, b in (self.at(*q) for q in pts3))
        e = f'stroke="{edge}" stroke-width="{num(width)}" stroke-linejoin="round" stroke-linecap="round"' if edge else ""
        (self.top if to is None else to).append(f'<path fill="{fill}" {e} {extra} d="{p}{"" if fill == "none" else "Z"}"/>')

    def player(self, x, y, **pose):
        self.queue.append((x, y, pose))

    def ball(self, x, y, z=.12, r=.121, color="#e4622c", seam="#7c2a14", shadow=True):
        if shadow:
            self.cast([(x + r * np.cos(t), y + r * np.sin(t), z) for t in np.linspace(0, 6.3, 24)], .01)
        cx, cy = self.at(x, y, z)
        q = r * self.s
        self.top.append(f'<g transform="translate({num(cx)} {num(cy)}) rotate(-24) scale({q:.2f})"><circle r="1" fill="{color}"/><path fill="#000" opacity=".16" d="M-.72 .7A1 1 0 0 0 .98-.2 1.15 1.15 0 0 1-.72 .7Z"/>'
                        f'<path d="M-1 0H1M0-1V1M-.72-.7Q-.2 0-.72 .7M.72-.7Q.2 0 .72 .7" fill="none" stroke="{seam}" stroke-width=".09"/></g>')

    def hoop(self, x, y, face=1, board="#fff", edge=NAVY, pole=NAVY, rim="#e4512b", net="#fff", reach=1.9, side=False, post=True):
        """Basket over (x, y). face: +1 looks towards larger x."""
        b, zb, zt, w = x - face * .38, 2.9, 3.97, .92
        foot = b - face * reach
        t = .11 * self.s
        frame = []
        if post:
            for seg, r in (([(foot, y, 0), (foot, y, 3.0)], .09), ([(foot, y, 3.0), (b, y, 3.5)], .07)):
                self.poly(seg, "none", pole, r * 2 * self.s, frame)
                g = LineString([(a + z * self.slide[0], c + z * self.slide[1]) for a, c, z in seg])
                self.casts.append(g.buffer(r))
        corners = [(b, y - w, zb), (b, y + w, zb), (b, y + w, zt), (b, y - w, zt)]
        back = [(a - face * .07, c, z) for a, c, z in corners]
        self.cast(corners + back)
        ring = [(x + .24 * np.cos(a), y + .24 * np.sin(a), 3.05) for a in np.linspace(0, 2 * np.pi, 40)]
        low = [(x + .15 * np.cos(a), y + .15 * np.sin(a), 2.62) for a in np.linspace(0, 2 * np.pi, 40)]
        g = lambda pts: LineString([(a + z * self.slide[0], c + z * self.slide[1]) for a, c, z in pts])
        self.casts += [g(ring).buffer(.025), g([(b, y, 3.05), (x - face * .2, y, 3.05)]).buffer(.05)]
        self.casts += [g([ring[i], low[(i + 3) % 39]]).buffer(.008) for i in range(0, 39, 4)] + [g([ring[i], low[(i - 3) % 39]]).buffer(.008) for i in range(0, 39, 4)]
        hull = MultiPoint([self.at(*p) for p in corners + back]).convex_hull
        faces = [f'<path fill="{edge}" stroke="{edge}" stroke-width="{num(.03 * self.s)}" stroke-linejoin="round" d="{d(hull)}"/>']
        self.poly(corners, board, edge, .035 * self.s, faces)
        sq = [(b, y - .3, 3.08), (b, y + .3, 3.08), (b, y + .3, 3.53), (b, y - .3, 3.53), (b, y - .3, 3.08)]
        self.poly(sq, "none", edge, .04 * self.s, faces)
        nets = []
        for k in (3, -3) if self.A[1][2] > .5 else (0,):  # seen from above a net is a wheel of cords
            for i in range(0, 39, 4 if k else 3):
                self.poly([ring[i], low[(i + k) % 39]], "none", net, .018 * self.s, nets)
        self.poly(low, "none", net, .018 * self.s, nets)
        self.poly([(b, y, 3.05), (x - face * .22, y, 3.05)], "none", rim, .1 * self.s, nets)
        self.poly(ring, "none", rim, .05 * self.s, nets)
        # The board hides the post when it faces the viewer, and the post hides the board when it does not.
        away = face * self.A[1][0] > .05
        self.top += nets + faces + frame if away else frame + faces + nets

    def sprite(self, pose):
        torch.set_num_threads(2)
        f = Figure(**pose)
        k = np.hypot(*self.slide)
        img, corner = f.picture(self.A, round(self.s * self.dense), (-self.slide[0] / max(k, .01), -self.slide[1] / max(k, .01), max(1 / k, .55)), self.tint)
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "WEBP", quality=86, method=6)
        return buf.getvalue(), img.shape, corner, f.shadow(self.slide, 70)

    def svg(self, pool=None):
        jobs = [(self, q[2]) for q in self.queue]
        made = pool.starmap(Scene.sprite, jobs) if pool else [Scene.sprite(*j) for j in jobs]
        people = []
        for (x, y, _), (data, (h, w, _), corner, shadow) in zip(self.queue, made):
            self.casts.append(affine_transform(shadow, [1, 0, 0, 1, x, y]))
            px, py = self.at(x, y)
            k = self.s / round(self.s * self.dense)
            people.append((py, f'<image x="{num(px + corner[0] * self.s)}" y="{num(py - corner[1] * self.s)}" width="{num(w * k)}" height="{num(h * k)}" href="data:image/webp;base64,{base64.b64encode(data).decode()}"/>'))
        cast = f'<path fill="{self.shade[0]}" opacity="{self.shade[1]}" d="{d(self.flat(unary_union(self.casts)).simplify(.25))}"/>' if self.casts else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" preserveAspectRatio="xMidYMid slice">' + "".join(self.defs) + "".join(self.body)
                + cast + "".join(p for _, p in sorted(people, key=lambda p: p[0])) + "".join(self.top) + "</svg>")


FLOOR = box(0, -WIDTH / 2, LENGTH, WIDTH / 2)
HALFWAY = LineString([(LENGTH / 2, -WIDTH / 2), (LENGTH / 2, WIDTH / 2)])
DARK, LIGHT = dict(sock=NAVY, shoe=NAVY), dict(sock="#f7f4ee", shoe="#f7f4ee")

# Poses, seen from the player: forward, left, up.
RUN = dict(hips=.9, lean=(.2, 0), left=(.34, .2, -.12), right=(-.18, -.32, -.3), lfoot=(-.5, .1, .18, 0, -.5), rfoot=(.34, -.1, 0))
GUARD = dict(hips=.8, lean=(.2, 0), left=(.25, .5, .02), right=(.25, -.5, .02), lfoot=(.1, .38, 0, 15), rfoot=(-.05, -.38, 0, -15))
STAND = dict(hips=.95, lean=(.06, 0), left=(.08, .22, -.5), right=(.14, -.22, -.48), lfoot=(.04, .13, 0), rfoot=(-.04, -.13, 0))
WAIT = dict(hips=.93, lean=(.1, 0), left=(.3, .16, -.2), right=(.3, -.16, -.2), lfoot=(.08, .17, 0), rfoot=(-.08, -.17, 0))
CALL = dict(hips=.94, lean=(.08, .03), left=(.25, .3, .42), right=(.1, -.3, -.4), lfoot=(.2, .14, 0), rfoot=(-.15, -.14, 0))
DRIBBLE = dict(hips=.88, lean=(.2, -.02), left=(.3, .3, -.2), right=(.34, -.3, -.34), lfoot=(.36, .12, 0), rfoot=(-.42, -.1, .1, 0, -.4), ball=(.42, -.34, -.62))
SHOOT = dict(hips=1.12, lean=(.03, 0), left=(.3, .05, .42), right=(.4, -.06, .44), lfoot=(-.08, .12, .2, 0, -.5), rfoot=(.04, -.12, .24, 0, -.5), elbows=(.3, .5, -.6), nod=-.25)


def desk():
    s = Scene.angled(200, 40, 108, (1340, 590), (.95, 1.55), "#1e2150", ("#1e2150", 1), "#14163a")
    s.paint(Point(2.4, 2.3).buffer(9.6, 64), "#4793cb")
    wing = [LineString([(0, -12), (0, 12)])]
    s.line(*wing, LineString(three_point().exterior.coords[1:-1]), key().exterior, arc(FREE, 0, CIRCLE), width=.13)
    s.line(LineString([(14.3, -30), (14.3, 14)]), arc(14.3, 0, 1.83), LineString([(0, -7.6), (30, -7.6)]), color="#4793cb", width=.11)
    for x in (2.2, 3.1, 4.0, 4.9):
        s.line(*(LineString([(x, k * KEY), (x, k * (KEY + .32))]) for k in (1, -1)), width=.13)
    s.hoop(HOOP, 0, pole="#1e2150", edge="#1e2150", reach=2.2)
    s.player(6.9, .3, facing=180, skin="#2b2346", kit="#7fd6cf", shorts="#7fd6cf", trim="#e8603a", sock="#2b2346", shoe="#ee5f2e", **SHOOT)
    s.ball(4.9, .15, 4.1, r=.17)
    return s


def ask():
    s = Scene.angled(38, 50, 78, (930, 400), (.32, -.42), "#62c3de", ("#2b87a4", .75))
    s.paint(box(-9, -30, -3.6, 30), "#3f9cc9")
    s.paint(box(0, -WIDTH / 2, 40, WIDTH / 2), "#49afc6")
    s.paint(three_point(), "#f4b9c8")
    s.paint(key(), "#3f9fb5")
    s.paint(Point(FREE, 0).buffer(CIRCLE, 48), "#3f9fb5")
    s.paint(Point(FREE, 0).buffer(CIRCLE, 48).intersection(box(0, -9, FREE, 9)), "#f4b9c8")
    s.line(LineString([(40, -WIDTH / 2), (0, -WIDTH / 2), (0, WIDTH / 2), (40, WIDTH / 2)]), LineString(three_point().exterior.coords[1:-1]), key().exterior, arc(FREE, 0, CIRCLE), width=.1)
    s.hoop(HOOP, 0, board="#f4b9c8", edge="#2f8aa6", pole="#eda5b8", rim="#f6c6d2", reach=1.2)
    s.ball(3.6, -.5, color="#f0a3b6", seam="#c9758c", r=.2, z=.2)
    for i in range(4):  # courtside seats
        y, x = 2.6 + i * 1.2, -1.9
        s.cast([(x - .3, y - .4, .5), (x + .35, y - .4, .5), (x + .35, y + .4, .5), (x - .3, y + .4, .5), (x - .45, y - .4, 1.3), (x - .45, y + .4, 1.3)])
        s.poly([(x, y, 0), (x, y, .5)], "none", "#d98aa0", 9)
        s.poly([(x - .32, y - .4, .52), (x + .36, y - .4, .55), (x + .36, y + .4, .55), (x - .32, y + .4, .52)], "#f4b9c8", "#f4b9c8", 12)
        s.poly([(x + .36, y - .4, .5), (x + .36, y + .4, .5)], "none", "#dc8fa5", 7)
        s.poly([(x - .36, y - .38, .66), (x - .36, y + .38, .66), (x - .5, y + .34, 1.35), (x - .5, y - .34, 1.35)], "#eda5b8", "#eda5b8", 14)
    return s


def full(s, outer, inner, paint, circle, lower=None, line="#fff", width=.07):
    s.paint(FLOOR, outer)
    for e in (0, 1):
        x = LENGTH - FREE if e else FREE
        s.paint(three_point(e), inner)
        s.paint(key(e), paint)
        if circle:
            s.paint(Point(x, 0).buffer(CIRCLE, 48), lower or inner)
            s.paint(Point(x, 0).buffer(CIRCLE, 48).intersection(key(e)), circle)
        s.line(LineString(three_point(e).exterior.coords[1:-1]), key(e).exterior, arc(x, 0, CIRCLE), color=line, width=width)
    s.line(FLOOR.exterior, color=line, width=width)


def markets():
    s = Scene.above(62, (560, 470), (-.9, -.55), "#5b5f61", ("#1d3b44", .66), lift=(-.24, .34))
    for x in range(-12, 30, 5):
        s.line(LineString([(x, -12), (x, 12)]), color="#4e5254", width=.04)
    s.line(LineString([(-12, 4.2), (30, 4.2)]), LineString([(-12, -4.6), (30, -4.6)]), color="#4e5254", width=.04)
    full(s, "#2fa9b8", "#d3d6d3", "#2fa9b8", "#f0572f", lower="#d3d6d3", width=.08)
    s.hoop(HOOP, 0, board="#f5b91f", edge="#3a3d3f", pole="#c9d3d6", reach=1.0)
    for x, y, f, pose, kw in [(5.1, .9, 190, RUN, dict(kit="#f7f4ee", shorts=NAVY, skin=1)), (8.6, 4.2, 200, GUARD, dict(kit="#f7f4ee", shorts="#33507c", skin=3)),
                              (9.4, -1.6, 160, CALL, dict(kit="#1c3358", shorts=NAVY, skin=2)), (7.6, -3.9, 120, RUN, dict(kit="#24508e", shorts="#24508e", skin=0)),
                              (11.2, 1.9, 185, DRIBBLE, dict(kit="#c2283f", shorts=NAVY, skin=2)), (12.9, -3.3, 170, STAND, dict(kit="#f3a51d", shorts=NAVY, skin=1)),
                              (13.9, 4.6, 200, WAIT, dict(kit="#d93a57", shorts="#f7f4ee", skin=3))]:
        s.player(x, y, facing=f, **pose, **kw)
    return s


def replays():
    s = Scene.angled(-32, 40, 74, (610, 520), (.75, -2.5), "#5f6a3b", ("#141d33", .8), "#101830")
    s.defs.append('<defs><linearGradient id="sun" x1="1" y1="0" x2=".25" y2=".9"><stop offset="0" stop-color="#ffe9bf" stop-opacity=".95"/><stop offset=".3" stop-color="#ffd58f" stop-opacity=".5"/><stop offset=".7" stop-color="#ffd58f" stop-opacity="0"/></linearGradient>'
                  '<filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="9"/></filter></defs>')
    for k in (0, 1):
        m = lambda g: affine_transform(g, [1, 0, 0, 1, 0, k * 17.2])
        s.paint(m(FLOOR), "#3b4f74")
        s.paint(m(key()), "#a2553c")
        s.paint(m(Point(LENGTH / 2, 0).buffer(1.83, 48)), "#a2553c")
        s.line(m(FLOOR.exterior), m(LineString(three_point().exterior.coords[1:-1])), m(key().exterior), m(arc(FREE, 0, CIRCLE, -90, 90)), m(HALFWAY), m(arc(LENGTH / 2, 0, 1.83)), color="#e9e6dc", width=.07)
        s.line(m(LineString([(0, -5.2), (LENGTH, -5.2)])), m(LineString([(0, 5.2), (LENGTH, 5.2)])), m(LineString([(9.4, -7.6), (9.4, 7.6)])), color="#c9a14a", width=.05)
    s.body.append(f'<path fill="url(#sun)" d="M0 0H{W}V{H}H0Z"/>')
    rng = np.random.default_rng(4)
    leaves = [Point(x, y).buffer(r, 6) for x, y, r in zip(rng.normal(16.5, 2.4, 150), rng.normal(1.5, 2.8, 150), rng.uniform(.12, .6, 150))]
    s.body.append(f'<path fill="#1a2440" opacity=".55" filter="url(#soft)" d="{d(s.flat(unary_union(leaves)))}"/>')
    s.hoop(HOOP, 0, board="#e9e6dc", edge="#b2442c", pole="#1b2a4f", reach=1.6)
    for x, y, f, pose, kw in [(4.4, 2.2, -60, CALL, dict(kit="#efe9dc", shorts="#39422c", skin=2)), (7.5, .6, 200, WAIT, dict(kit="#efe9dc", shorts=NAVY, skin=1)),
                              (8.6, 1.4, 190, RUN, dict(kit="#28407a", shorts="#c9a14a", skin=3)), (7.1, -.5, 175, GUARD, dict(kit="#23262e", shorts="#23262e", skin=1)),
                              (6.3, -1.7, 150, SHOOT, dict(kit="#20232c", shorts="#3b4152", skin=2))]:
        s.player(x, y, facing=f, **pose, **kw)
    s.ball(5.0, -.9, 3.0)
    return s


def upcoming():
    s = Scene.above(74, (-290, 480), (1.25, .45), "#4f7350", ("#17243c", .9))
    full(s, "#c5bdbd", "#3c6a94", "#eec650", "#3c6a94", lower="#eec650", width=.075)
    s.paint(Point(LENGTH / 2, 0).buffer(1.83, 48), "#3c6a94")
    s.paint(Point(LENGTH / 2, 0).buffer(1.83, 48).intersection(box(0, -9, LENGTH / 2, 9)), "#eec650")
    s.paint(Point(LENGTH / 2, 0).buffer(.9, 48), "#eec650")
    s.paint(Point(LENGTH / 2, 0).buffer(.9, 48).intersection(box(0, -9, LENGTH / 2, 9)), "#3c6a94")
    s.line(HALFWAY, arc(LENGTH / 2, 0, 1.83), arc(LENGTH / 2, 0, .9), FLOOR.exterior, width=.075)
    s.hoop(LENGTH - HOOP, 0, -1, board="#f3b81c", edge=NAVY, pole="#dfe3e6", reach=1.2)
    for y in (3.6,):  # hoops out of frame still throw their shadows in
        s.casts += [LineString([(10.2, -7.9), (10.2, -3.2)]).buffer(.07), Polygon([(9.1, -3.3), (11.2, -3.1), (11.6, -2.6), (9.5, -2.8)]), arc(10.9, -2.1, .25).buffer(.03)]
    s.player(14.5, .1, facing=205, kit="#c5303a", shorts="#c5303a", skin=3, **DRIBBLE)
    return s


def rights():
    s = Scene.above(70, (520, 410), (-.5, -.5), "#a3a19c", ("#23323c", .55), lift=(-.24, .34))
    clip = lambda g: g.intersection(FLOOR)
    s.paint(FLOOR, "#3f5b68")
    s.paint(clip(blob((-3, 3), (4, 1.2), (9, 2.4), (14, 1.4), (20, -3), (22, -9), (12, -10), (9, -4), (4, -5), (-3, -4))), "#d83c3a")
    s.paint(clip(blob((-2, 8), (-2, 1.5), (3, 2.4), (6, 5.2), (5, 9))), "#ee5a33")
    s.paint(clip(blob((1, -9), (1, -4), (6, -1.8), (9, -4), (8, -9))), "#d9687a")
    s.paint(clip(blob((11, 9), (11, 4), (16, 1.6), (21, 4), (22, 9))), "#71808c")
    s.paint(clip(blob((12, -2), (15.5, .4), (19, -2.4), (17, -6.4), (12.6, -5.6))), "#ee5a33")
    s.paint(clip(blob((-2, -1), (2.5, -3.4), (5, -7), (3, -10), (-2, -10))), "#e98792", 'opacity=".85"')
    s.paint(Point(FREE, 0).buffer(CIRCLE, 48).intersection(box(FREE, -9, 20, 9)), "#71808c")
    s.paint(Point(LENGTH / 2, 0).buffer(1.83, 48), "#ee5a33")
    s.paint(Point(LENGTH / 2, 0).buffer(1.83, 48).intersection(box(LENGTH / 2, -9, 30, 9)), "#d9687a")
    for e in (0, 1):
        s.line(LineString(three_point(e).exterior.coords[1:-1]), key(e).exterior, color="#eee6d8", width=.08)
    s.line(arc(FREE, 0, CIRCLE, -90, 90), FLOOR.exterior, HALFWAY, arc(LENGTH / 2, 0, 1.83), color="#eee6d8", width=.08)
    s.hoop(HOOP, 0, pole="#eceff0", edge="#23323c", reach=1.0)
    s.ball(11.3, -1.9, r=.2, z=.2)
    return s


def teams():
    s = Scene.above(58, (1130, 400), (-.95, -.62), "#9a3046", ("#1a1626", .74), "#2a1838", turn=180, lift=(.24, .34))
    s.defs.append('<defs><pattern id="tile" width="15" height="15" patternUnits="userSpaceOnUse"><path d="M0 0H15M0 0V15" stroke="#fff" stroke-width="1.6" opacity=".13"/></pattern></defs>')
    s.slide = (.95, .62)
    s.paint(FLOOR, "#2c6b69")
    for e in (0, 1):
        s.paint(key(e), "#9a3046")
        s.line(LineString(three_point(e).exterior.coords[1:-1]), key(e).exterior, arc(LENGTH - FREE if e else FREE, 0, CIRCLE, 90 if e else -90, 270 if e else 90), color="#f1ece2")
    s.line(box(2.1, -5.4, LENGTH - 2.1, 5.4).exterior, color="#dcc98d", width=.05)
    s.line(FLOOR.exterior, HALFWAY, arc(LENGTH / 2, 0, 1.83), arc(LENGTH / 2, 0, .8), color="#f1ece2")
    s.body.append(f'<path fill="url(#tile)" d="M0 0H{W}V{H}H0Z"/>')
    s.hoop(HOOP, 0, board="#f4f1ea", pole="#d9d4ca", reach=1.0)
    red, white = dict(kit="#c5332f", shorts="#8e1f22"), dict(kit="#f4f1ea", shorts="#4a4f86")
    for i, (x, y, f, pose) in enumerate([(2.5, 2.6, -20, GUARD), (3.3, 3.2, 200, WAIT), (2.7, .3, 180, GUARD), (2.3, -2.8, 150, STAND), (2.6, -3.7, 170, WAIT), (5.5, 3.9, 200, RUN),
                                         (5.7, -3.0, 170, GUARD), (6.9, -2.3, 160, RUN), (7.2, -4.8, 150, RUN), (7.4, 1.3, 180, WAIT), (9.3, -.3, 180, DRIBBLE)]):
        s.player(x, y, facing=f, skin=i % 4, **pose, **(white if i in (0, 2, 3, 6, 7) else red), **(LIGHT if i % 2 else DARK))
    return s


def players():
    s = Scene.above(112, (1690, 400), (.75, -.9), "#b5493b", ("#152a48", .82), "#1b2c5c", turn=180, lift=(.2, .42))
    s.slide = (.9, .8)
    s.paint(box(0, -20, 40, 20), "#356292")
    s.paint(key().union(Point(FREE, 0).buffer(KEY, 64)), "#b5493b")
    s.line(LineString([(0, -20), (0, 20)]), LineString([(0, -KEY), (FREE, -KEY), *arc(FREE, 0, KEY, -90, 90).coords, (FREE, KEY), (0, KEY)]), LineString([(FREE, -KEY), (FREE, KEY)]),
           LineString(three_point().exterior.coords[1:-1]), width=.075)
    s.line(arc(FREE, 0, KEY, 90, 270), width=.075, extra='stroke-dasharray="34 26"')
    s.casts.append(Polygon([(16, 4.2), (16, -9), (9.2, 4.2)]))
    s.hoop(HOOP, 0, board="#e7ecef", edge="#4a5560", pole="#4a5560", reach=1.0)
    s.player(9.6, -.2, facing=180, kit="#7b1f35", shorts="#7b1f35", trim="#f4f1ea", skin=2, **{**DRIBBLE, "ball": (.45, -.42, -.55)}, **LIGHT)
    return s


def evidence():
    s = Scene.angled(-28, 36, 84, (300, 420), (-.55, -.85), "#6d4fc4", ("#1a2a5c", .62), "#26205c")
    s.paint(box(-30, 7.62, 60, 14), "#d8324c")
    s.paint(box(-30, 11.5, 60, 30), "#1f8f83")
    s.paint(box(-4, -30, 60, -9.4), "#d8324c")
    s.paint(FLOOR, "#2f6fae")
    s.paint(three_point().intersection(box(0, -20, FREE, 20)).union(key()), "#f0832c")
    s.paint(Point(FREE, 0).buffer(CIRCLE, 48), "#f0832c")
    s.line(FLOOR.exterior, LineString(three_point().exterior.coords[1:-1]), key().exterior, arc(FREE, 0, CIRCLE), width=.09)
    for x, y, f, pose, kw in [(5.2, 1.3, -40, STAND, dict(kit="#1f8a56", shorts="#1f8a56", skin=0, build=1.25, trim="#f0c22c")), (6.7, .9, 190, WAIT, dict(kit="#3d63c4", shorts=NAVY, skin=2)),
                              (6.3, .1, 150, STAND, dict(kit="#e8d8cf", shorts="#2c8b94", skin=3, hair="bun")), (9.6, 1.6, 180, WAIT, dict(kit="#8e1f4a", shorts="#3a2149", skin=1)),
                              (8.3, -3.4, 90, STAND, dict(kit="#b32a4d", shorts="#27305f", skin=3, build=1.2))]:
        s.player(x, y, facing=f, **pose, **kw)
    # Fence along the near side, between the viewer and the court.
    y, mesh, rail = -8.6, [], []
    for k in np.arange(-14, 34, .2):
        for sg in (1, -1):
            s.poly([(k, y, 0), (k + sg * 2.2, y, 2.2)], "none", "#24307e", 1.3, mesh)
    for z in (0, 1.1, 2.2):
        s.poly([(-16, y, z), (36, y, z)], "none", "#2b3fae", 10 if z != 1.1 else 7, rail)
    for x in range(-14, 36, 4):
        s.poly([(x, y, 0), (x, y, 2.35)], "none", "#2b3fae", 13, rail)
    s.top += ['<g opacity=".8">', *mesh, "</g>", *rail]
    return s


def hero():
    """Six players, one per team. app.js stretches each shadow to that team's share of breaks in garbage time."""
    s = Scene.above(68, (0, 0), (-2.5, -1.97), "#5fb1e4", ("#1766a8", 1), lift=(-.14, .36), height=738)
    s.dense = 2.8
    gold, white = dict(kit="#f7c32c", shorts="#cf3a2c"), dict(kit="#f8f5ef", shorts=NAVY)
    return s, [
        (440, 196, dict(facing=12, hips=.86, lean=(.16, .02), look=-10, left=(.28, .42, -.02), right=(.42, -.3, -.05), lfoot=(.42, .3, 0), rfoot=(-.42, -.38, 0, -20), skin=2, **gold, **DARK)),
        (580, 212, dict(facing=-25, hips=.84, lean=(.34, 0), left=(.45, .18, -.25), right=(.28, -.3, -.35), lfoot=(-.25, .38, 0), rfoot=(-.5, -.22, 0), skin=1, hair="bun", **white, **DARK)),
        (746, 396, dict(facing=150, hips=.95, lean=(.12, .05), left=(.1, .28, -.5), right=(.15, -.26, -.5), lfoot=(-.05, .12, 0), rfoot=(.12, -.12, 0), skin=3, **gold, **LIGHT)),
        (1016, 246, dict(facing=-60, hips=.93, lean=(.16, 0), left=(.5, .32, -.1), right=(.35, -.25, -.3), lfoot=(-.1, .16, 0), rfoot=(.05, -.16, 0), skin=3, **white, **DARK)),
        (1076, 392, dict(facing=10, hips=.72, lean=(.22, -.02), left=(.4, .15, 0), right=(.42, -.25, -.1), lfoot=(-.1, .58, 0, 40), rfoot=(.1, -.5, 0, -30), skin=2, **white, **LIGHT)),
        (976, 524, dict(facing=185, hips=.84, lean=(.2, 0), twist=12, left=(.15, .5, -.15), right=(.1, -.52, -.02), lfoot=(-.35, .2, 0), rfoot=(.2, -.35, 0), skin=3, **gold, **DARK))]


def write_hero(pool):
    s, people = hero()
    made = pool.starmap(Scene.sprite, [(s, p) for *_, p in people])
    casts, bodies = "", ""
    for i, ((x, y, _), (data, (h, w, _), corner, shadow)) in enumerate(zip(people, made), 1):
        (OUT / f"player-{i}.webp").write_bytes(data)
        k = s.s / round(s.s * s.dense)
        casts += f'<g transform="translate({x} {y})"><path d="{d(s.flat(shadow).simplify(.3))}"/></g>'
        bodies += (f'<a data-player><circle class="ring" cx="{x - 8}" cy="{y - 32}" r="50"/><image class="body" x="{num(x + corner[0] * s.s)}" y="{num(y - corner[1] * s.s)}" '
                   f'width="{num(w * k)}" height="{num(h * k)}" href="art/player-{i}.webp"/></a>')
    spokes = "".join(f"M{num(1184 + 36 * np.cos(t))} {num(354 + 36 * np.sin(t))}L{num(1184 + 22 * np.cos(t))} {num(354 + 22 * np.sin(t))}" for t in np.arange(12) * np.pi / 6)
    art = (f'<path class="line" d="M446-6Q356 176 356 372T450 744M650 152A218 210 0 0 0 650 572M1324 76H650V644H1324M1164 204A180 156 0 1 0 1164 514"/>'
           f'<g class="cast">{casts}<path d="M1324 400V456L924 744H868L1262 470V446Z"/></g>{bodies}'
           f'<g fill="none"><path d="M1262 260H1274L1320 302M1262 428H1276L1324 384" stroke="#fff" stroke-width="5"/><path d="M1260 355H1324" stroke="#d5dce8" stroke-width="18"/>'
           f'<path d="M1228 222 1262 194V508L1228 488Z" fill="#16324f" stroke="#16324f" stroke-width="5" stroke-linejoin="round"/><path d="M1230 226 1254 206V496L1230 482Z" fill="#eceff8"/>'
           f'<path d="M1230 306 1244 300V404H1230" stroke="#16324f" stroke-width="5"/><path d="M1216 342H1232V370H1216Z" fill="#e4512b"/><path d="M1216 356H1232" stroke="#b83a1b" stroke-width="2"/>'
           f'<path d="{spokes}" stroke="#fff" stroke-width="3.5"/><circle cx="1184" cy="354" r="22" stroke="#fff" stroke-width="3.5"/><circle cx="1184" cy="354" r="38" stroke="#e4512b" stroke-width="6"/>'
           f'<g transform="translate(1170 403) rotate(28)"><circle r="21" fill="#e4512b" stroke="#a5341a" stroke-width="2"/><path d="M-21 0H21M0-21V21M-15-15Q-5 0-15 15M15-15Q5 0 15 15" stroke="#a5341a" stroke-width="2"/></g></g>')
    page = OUT.parent / "index.html"
    html = page.read_text(encoding="utf-8")
    a, b = html.index("<!--court-->") + 12, html.index("<!--/court-->")
    page.write_text(html[:a] + art + html[b:], encoding="utf-8", newline="\n")
    print("hero", len(art) // 1024, "KB in the page")


SCENES = dict(desk=desk, ask=ask, markets=markets, replays=replays, upcoming=upcoming, rights=rights, teams=teams, players=players, evidence=evidence)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with Pool(7) as pool:
        for name in sys.argv[1:] or ["hero", *SCENES]:
            if name == "hero":
                write_hero(pool)
                continue
            (OUT / f"{name}.svg").write_text(SCENES[name]().svg(pool), encoding="utf-8", newline="\n")
            print(name, (OUT / f"{name}.svg").stat().st_size // 1024, "KB", flush=True)
