"""
Snowfall -> Snowflake : thousands of falling dots gather into an ice crystal,
while the code that draws them types itself out underneath.

    pip install pygame-ce numpy PyOpenGL
    python snowflake.py                   live window (loops forever)

    pip install imageio-ffmpeg
    python snowflake.py --save            write a 1080x1920 snowflake.mp4

Options:  --no-code             only the snowflake, no code panel
          --quality low         skip the automatic speed test (high/medium/low/lowest)
          --software            draw without the graphics card
Keys:     SPACE restart   P pause   F fullscreen   ESC quit

Runs on Windows, macOS and Linux. It measures the computer at start-up and picks
the best quality that stays smooth; without a usable graphics card (or PyOpenGL)
it falls back to drawing on the processor.
"""
import argparse
import ctypes
import inspect
import math
import re
import time

try:
    import numpy as np
    import pygame
except ImportError as err:
    raise SystemExit(f"Missing package: {err.name}\n"
                     "Run:  pip install pygame-ce numpy PyOpenGL")
try:
    import OpenGL
    OpenGL.ERROR_CHECKING = False           # much faster draw calls
    from OpenGL import GL as gl
except Exception:                           # not installed, or no OpenGL on this system
    gl = None

# ----------------------------------------------------------------- settings --
DENSITY = 1.0          # dots in the snowflake (0.5 = fewer, 1.5 = more)
DOT_SIZE = 1.0         # dot size multiplier
FLAKE_SIZE = 0.42      # arm length, as a fraction of the picture width
AMBIENT_SNOW = 1100    # extra dots that keep falling in the background
BLOOM = 0.75           # glow strength
TRAIL = 0.45           # streaks behind dots flying into place (0 = none, 0.9 = long)
SEED = 7

SHOW_CODE = True       # the code panel at the bottom
CODE_HEIGHT = 0.38     # its share of the picture height
CODE_SIZE = 25         # letter size, on a 1080-wide picture

# timeline, in seconds
SNOW_ONLY = 3.0        # plain snowfall before the first dot is pulled in
GROW_START = 4.8       # first dots land in the centre
GROW_END = 11.0        # last dots land on the tips
RELEASE = 18.0         # crystal starts to crumble back into snow
CYCLE = 24.5           # loop length

# quality levels: (name, share of dots, sharpness)
QUALITY = (("high", 1.0, 1.0), ("medium", 0.75, 0.8), ("low", 0.5, 0.62), ("lowest", 0.35, 0.5))

# colours (r, g, b)
SKY_TOP = (9, 9, 24)
SKY_MID = (34, 30, 62)
SKY_BOTTOM = (13, 11, 27)
WHITE = (0.93, 0.95, 1.00)
ICE = (0.56, 0.72, 1.00)
LAVENDER = (0.70, 0.60, 1.00)
ROSE = (1.00, 0.66, 0.80)

# code panel colours
CODE_BACK, CODE_BAR, CODE_LINE = (11, 11, 22), (18, 18, 34), (22, 22, 42)
CODE_TEXT, CODE_DIM = (205, 210, 235), (78, 80, 118)
CODE_CURSOR = (150, 205, 255)
CODE_STYLE = (                                    # first match wins
    (r"#.*", (108, 112, 158)),
    (r"\"\"\".*?\"\"\"|f?\"[^\"]*\"|f?'[^']*'", (255, 184, 208)),
    (r"\b(?:def|class|return|for|in|if|else|while|import|from|and|or|not|None|True|False)\b",
     (190, 160, 255)),
    (r"\bself\b", (150, 150, 205)),
    (r"\b\d+\.?\d*\b", (255, 205, 150)),
    (r"\b[A-Z][A-Z_]+\b", (255, 205, 150)),
    (r"\b\w+(?=\()", (130, 195, 255)),
)

rng = np.random.default_rng(SEED)


def smooth(x):
    """0 -> 1 with a gentle start and a gentle stop."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def rand(n):
    return rng.random(n, dtype=np.float32)


# ---------------------------------------------------------- snowflake shape --
class Crystal:
    """Collects dots. Each one has a position, a facet normal and a brightness.

    One arm is drawn pointing along +u (v is sideways, z towards the viewer),
    then copied six times. The arm length is 1.
    """

    def __init__(self, density):
        self.density = density
        self.pos, self.normal, self.light, self.tint = [], [], [], []

    def add(self, pos, normal, light, tint):
        n = len(pos)
        normal = np.asarray(normal, float)
        normal = normal / np.linalg.norm(normal)
        self.pos.append(pos)
        self.normal.append(np.tile(normal, (n, 1)))
        self.light.append(np.full(n, light, float))
        self.tint.append(np.tile(np.asarray(tint, float), (n, 1)))

    def line(self, a, b, normal, light, tint=WHITE, step=0.0085):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step * self.density))
        t = (np.arange(n) + 0.5)[:, None] / n
        self.add(a + (b - a) * t, normal, light, tint)

    def triangle(self, a, b, c, light, tint, per_area=6500):
        a, b, c = (np.asarray(p, float) for p in (a, b, c))
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal) / 2
        n = int(area * per_area * self.density + rng.random())
        if n == 0:
            return
        if normal[2] < 0:
            normal = -normal
        # evenly spread (low-discrepancy) points look far cleaner than random
        i = np.arange(n) + rng.random()
        s, t = (i * 0.7548776662) % 1, (i * 0.5698402910) % 1
        flip = s + t > 1
        s, t = np.where(flip, 1 - s, s), np.where(flip, 1 - t, t)
        self.add(a + s[:, None] * (b - a) + t[:, None] * (c - a), normal, light, tint)

    def prism(self, a, b, half, tip_a, tip_b, height, face=0.42, edge=0.95):
        """A faceted ice bar from a to b: bright rim, bright ridge, dim faces."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        s = np.array([-d[1], d[0]])

        def p(q, z=0.0):
            return np.array([q[0], q[1], z])

        a1, b1 = a + d * tip_a, b - d * tip_b
        end_a, end_b = p(a), p(b)
        ridge_a, ridge_b = p(a1, height), p(b1, height)
        self.line(ridge_a, ridge_b, (0, 0, 1), edge)
        for sign, tint in ((1, ICE), (-1, LAVENDER)):
            out = s * sign * half
            ra, rb = p(a1 + out), p(b1 + out)
            rim = (out[0] / half, out[1] / half, 0.8)
            self.line(ra, rb, rim, edge, ICE)
            self.line(end_a, ra, rim, edge, ICE)
            self.line(rb, end_b, rim, edge, WHITE)
            self.triangle(ra, rb, ridge_b, face, tint)
            self.triangle(ra, ridge_b, ridge_a, face, tint)
            self.triangle(end_a, ra, ridge_a, face, ROSE)
            self.triangle(rb, end_b, ridge_b, face * 1.4, ROSE)


def build_snowflake(density):
    c = Crystal(density)

    # main arm, the thicker joint, the collar near the tip, and small ridges
    c.prism((0.02, 0), (1.0, 0), 0.023, 0.03, 0.065, 0.035)
    c.prism((0.46, 0), (0.60, 0), 0.050, 0.03, 0.03, 0.045, face=0.36)
    c.prism((0.72, 0), (0.80, 0), 0.046, 0.012, 0.012, 0.045, face=0.6)
    for u in (0.635, 0.660, 0.685):
        c.line((u, -0.040, 0.01), (u, 0.040, 0.01), (0.4, 0, 1), 0.8)

    for m in (1, -1):
        # long side branches
        c.prism((0.585, m * 0.015), (0.752, m * 0.292), 0.023, 0.02, 0.05, 0.035)
        # small stems ending in a hexagonal bead
        c.line((0.365, m * 0.02, 0.02), (0.408, m * 0.072, 0.02), (0, 0, 1), 0.9)
        c.line((0.385, m * 0.02, 0.02), (0.424, m * 0.066, 0.02), (0, 0, 1), 0.7)
        c.prism((0.402, m * 0.055), (0.462, m * 0.142), 0.034, 0.030, 0.030, 0.030)
        # wide inner petals
        c.prism((0.225, m * 0.030), (0.345, m * 0.172), 0.050, 0.055, 0.045, 0.030,
                face=0.40)

        # one twelfth of the concave star plate in the middle
        a, b = math.radians(30), 0.150
        corner = np.array([0.225, 0.0, 0.0])
        valley = np.array([b * math.cos(a), m * b * math.sin(a), 0.0])
        top = np.array([0.0, 0.0, 0.05])
        bend = (corner + valley) / 2 - np.array([0.012, m * 0.012, 0])
        for scale, light in ((1.0, 1.0), (0.62, 0.55)):
            k = np.array([scale, scale, 1])
            c.line(corner * k, bend * k, (1, m, 1), light, ICE)
            c.line(bend * k, valley * k, (1, m, 1), light, ICE)
        c.triangle(top, corner, bend, 0.34, LAVENDER)
        c.triangle(top, bend, valley, 0.34, ROSE)

    pos, normal = np.concatenate(c.pos), np.concatenate(c.normal)
    light, tint = np.concatenate(c.light), np.concatenate(c.tint)

    # growth order: distance travelled along the arm, then out along a branch
    order = pos[:, 0] + 0.45 * np.abs(pos[:, 1])

    pos, normal = six_arms(pos), six_arms(normal)
    return (pos, normal, np.tile(light, 6), np.tile(tint, (6, 1)),
            np.tile(order / order.max(), 6))


def six_arms(points):
    """Copy one arm six times, turning it 60 degrees each time."""
    arms = []
    for k in range(6):
        a = math.radians(60 * k - 90)      # first arm points up
        ca, sa = math.cos(a), math.sin(a)
        turn = np.array([[ca, sa, 0],
                         [-sa, ca, 0],
                         [0, 0, 1]])
        arms.append(points @ turn)
    return np.concatenate(arms)


# ---------------------------------------------------------------- animation --
class Scene:
    """Where every dot is, and how bright, at any moment."""

    def __init__(self, width, height, dots=1.0):
        W, H = self.W, self.H = width, height
        parts = build_snowflake(DENSITY * dots)
        parts = [p.astype(np.float32) for p in parts]
        self.home, self.normal, self.light, self.tint, self.order = parts
        self.reach = min(W * FLAKE_SIZE, H * 0.42)
        self.bigger = min(1.4, dots ** -0.3)       # fewer dots: draw them a bit larger
        n = self.n = len(self.home)
        self.rand = rand(n)

        # snowfall: near flakes are bigger, brighter and faster
        self.depth = rand(n) ** 3.2
        self.speed = H * (0.10 + 0.17 * self.depth + 0.03 * rand(n))
        self.sway = W * (0.008 + 0.022 * rand(n))
        self.sway_speed = 0.5 + 0.9 * rand(n)
        self.phase = rand(n) * math.tau
        self.snow_x, self.snow_y = rand(n) * W, rand(n) * H
        self.next_x = rand(n) * W

        # when each dot takes off, lands, and lets go again
        grow = GROW_END - GROW_START
        self.land = GROW_START + grow * (0.92 * self.order ** 0.9 + 0.08 * self.rand)
        flight = 2.0 + 1.6 * rand(n)
        self.launch = np.maximum(SNOW_ONLY - 1.0 + self.rand, self.land - flight)
        self.curl = 0.9 + 1.0 * rand(n)
        self.drop = RELEASE + 1.8 * (1 - self.order) + 1.0 * rand(n)

        # snow that never joins, and a few blurred flakes close to the camera
        m = int(AMBIENT_SNOW * dots)
        self.a_depth = rand(m) ** 2.4
        self.a_x, self.a_y = rand(m) * W, rand(m) * H
        self.a_speed = H * (0.06 + 0.20 * self.a_depth)
        self.a_phase = rand(m) * math.tau
        b = 14
        self.b_r = W * (0.010 + 0.022 * rand(b))
        self.b_light = 0.04 + 0.06 * rand(b)
        self.b_x, self.b_y = rand(b) * W, rand(b) * H
        self.b_speed = H * (0.18 + 0.16 * rand(b))
        self.b_phase = rand(b) * math.tau
        self.cycle, self.last = 0, None

    # The next methods are also what the code panel shows, so lines stay short.
    def fall(self, t, clock):
        """Snowfall: drift down, sway, wrap to the top."""
        wind = np.sin(clock * self.sway_speed + self.phase)
        x = self.snow_x + self.sway * wind
        y = self.snow_y + self.speed * np.minimum(t, self.launch)
        y = self.wrap(y)
        # once a dot is called in, it no longer wraps
        y += self.speed * np.maximum(0, t - self.launch)
        return x, y

    def wrap(self, y):
        edge = self.H * 0.03
        return (y + edge) % (self.H + 2 * edge) - edge

    def gather(self, t, x, y, tx, ty):
        """Pull each dot along a curl to its place."""
        flight = self.land - self.launch
        e = smooth((t - self.launch) / flight)
        dx = (x - tx) * (1 - e)
        dy = (y - ty) * (1 - e)
        angle = self.curl * e
        ca, sa = np.cos(angle), np.sin(angle)
        x = tx + dx * ca - dy * sa
        y = ty + dx * sa + dy * ca
        return x, y, e

    def pose(self, t):
        """Sway the finished crystal slowly in 3D."""
        k = smooth((t - GROW_END + 2.5) / 4.0)
        yaw = math.radians(6 + 30 * k) * math.sin(t * 0.85)
        tip = math.radians(4 + 11 * k) * math.sin(t * 0.62 + 1)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(tip), math.sin(tip)
        turn = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        lean = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return (turn @ lean).T.astype(np.float32)

    def shade(self, t, clock, normal):
        """Ice light: soft facets, glints and sparkle."""
        half = np.array([0.30, -0.42, 0.86], np.float32)
        facing = np.abs(normal @ half)
        glint = np.exp(26 * (facing - 1))
        spark = np.sin(clock * (1.5 + 3 * self.rand)
                       + self.phase * 9)
        spark = np.exp(24 * (spark - 1))
        # one pulse of light runs outward when it is complete
        front = (t - GROW_END - 0.2) / 1.5
        wave = np.exp(-((self.order - front) / 0.09) ** 2)
        landed = t > self.land
        flash = np.exp(-np.maximum(0, t - self.land) / 0.35)
        flash = flash * landed
        light = self.light * (0.42 + 0.50 * facing + 0.95 * glint)
        light += 0.75 * spark + 0.80 * wave * self.light
        light += 0.75 * flash
        white = 0.3 * glint + 0.8 * spark + 0.5 * wave + 0.6 * flash
        return light, np.minimum(white, 1), spark

    def let_go(self, t, x, y, e, tx, wind_x):
        """Crumble back into evenly spread snow."""
        dt = np.maximum(0, t - self.drop)
        free = smooth(dt / 4.6)
        x = x + (self.next_x - tx) * free
        x += wind_x * free
        # start slowly, then reach normal falling speed
        ease = dt - 0.9 * (1 - np.exp(-dt / 0.9))
        fallen = self.wrap(y + self.speed * ease)
        y = np.where(dt > 0, fallen, y)
        return x, y, e * (1 - smooth(dt / 1.6))

    def dots(self, t, clock):
        rot = self.pose(t)
        p, normal = self.home @ rot, self.normal @ rot
        zoom = self.reach / (1 - 0.28 * p[:, 2])
        tx = self.W * 0.50 + p[:, 0] * zoom
        ty = self.H * 0.48 + p[:, 1] * zoom

        x, y = self.fall(t, clock)
        wind_x = x - self.snow_x
        x, y, e = self.gather(t, x, y, tx, ty)
        if t > RELEASE:
            x, y, e = self.let_go(t, x, y, e, tx, wind_x)

        light, white, spark = self.shade(t, clock, normal)
        moving = 4 * e * (1 - e)
        bright = (0.07 + 0.85 * self.depth) * (1 - e) + light * e + 0.18 * moving
        tint = self.tint + (np.float32(WHITE) - self.tint) * white[:, None]
        colour = np.float32((0.80, 0.86, 1.0)) * (1 - e)[:, None] + tint * e[:, None]
        size = (0.75 + 1.35 * self.depth) * (1 - e) + (0.98 + 0.30 * spark) * e
        return x, y, size * self.bigger, colour * bright[:, None], moving

    def ambient(self, clock):
        x = self.a_x + self.W * 0.02 * np.sin(clock * 0.7 + self.a_phase)
        y = self.wrap(self.a_y + self.a_speed * clock)
        light = (0.12 + 0.50 * self.a_depth)[:, None] * np.float32((0.78, 0.84, 1.0))
        return x, y, 0.7 + 1.2 * self.a_depth, light

    def bokeh(self, clock):
        x = self.b_x + self.W * 0.04 * np.sin(clock * 0.5 + self.b_phase)
        edge = 2 * self.b_r
        y = (self.b_y + self.b_speed * clock) % (self.H + 2 * edge) - edge
        return x, y, self.b_r, self.b_light[:, None] * np.float32((0.85, 0.88, 1.0))

    def in_place(self, clock):
        t = clock % CYCLE
        return int(np.count_nonzero((t > self.land) & (t < self.drop)))

    def frame(self, clock):
        """Everything to draw at this moment: (crisp dots, streaking dots, bokeh).

        Each row is  x, y, previous x, previous y, size, r, g, b.
        """
        cycle, t = divmod(clock, CYCLE)
        if cycle != self.cycle:                     # start the next loop seamlessly
            x, y, *_ = self.dots(CYCLE, clock)
            self.snow_x = x - self.sway * np.sin(clock * self.sway_speed + self.phase)
            self.snow_y = y
            self.next_x = rand(self.n) * self.W
            self.cycle, self.last = cycle, None

        x, y, size, colour, moving = self.dots(t, clock)
        px, py = self.last if self.last else (x, y)
        self.last = (x, y)
        jumped = np.abs(x - px) + np.abs(y - py) > self.W * 0.12
        px, py = np.where(jumped, x, px), np.where(jumped, y, py)

        def rows(x, y, px, py, size, colour):
            return np.column_stack((x, y, px, py, size, colour)).astype(np.float32)

        dots = rows(x, y, px, py, size, colour)
        fly = (moving > 0.02) & (t < RELEASE) & (TRAIL > 0)
        # dots fade between "crisp" and "streaking" so nothing pops
        k = (np.clip((moving - 0.02) / 0.25, 0, 1) * fly)[:, None]
        streak = dots[fly]
        streak[:, 5:] *= 0.75 * k[fly]
        dots[:, 5:] *= 1 - k
        dots[:, 2:4] = dots[:, :2]
        x, y, size, colour = self.ambient(clock)
        snow = rows(x, y, x, y, size, colour)
        x, y, size, colour = self.bokeh(clock)
        return np.concatenate((snow, dots)), streak, rows(x, y, x, y, size, colour)


# --------------------------------------------------------------- code panel --
class CodePanel:
    """Types out this file's own source, in step with the animation."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        k = width / 1080
        self.k = k
        pygame.font.init()
        self.font = self.find_font(max(9, round(CODE_SIZE * k)))
        self.small = self.find_font(max(8, round(21 * k)))
        self.cell = max(1, round(self.font.size("M" * 20)[0] / 20))
        self.row = max(10, round(CODE_SIZE * 1.52 * k))
        self.bar = round(58 * k)
        self.gutter = round(26 * k) + self.cell * 5
        self.glyphs = {}
        self.surface = pygame.Surface((width, height), 0, 32)
        self.lines = self.write_script()
        self.art = [self.draw_line(no, text) for no, text, *_ in self.lines]
        self.begins = np.array([line[2] for line in self.lines])
        self.key = None

    @staticmethod
    def find_font(size):
        names = "cascadiamono,consolas,menlo,dejavusansmono,liberationmono,ubuntumono,couriernew"
        try:
            path = next(filter(None, map(pygame.font.match_font, names.split(","))), None)
        except Exception:
            path = None                             # pygame's own font still works
        return pygame.font.Font(path, size)

    def write_script(self):
        """List of (line number, text, start time, end time) for one loop."""
        script = ((0.0, GROW_START, (Scene.fall,)),
                  (GROW_START, GROW_END, (Scene.gather, six_arms)),
                  (GROW_END, RELEASE, (Scene.pose, Scene.shade)),
                  (RELEASE, CYCLE, (Scene.let_go, smooth)))
        lines = []
        for start, end, functions in script:
            part = []
            for function in functions:
                try:
                    source, first = inspect.getsourcelines(function)
                except (OSError, TypeError):        # source not available
                    source, first = ["# snowflake\n"], 1
                indent = len(source[0]) - len(source[0].lstrip())
                part += [(first + i, line.rstrip()[indent:]) for i, line in enumerate(source)]
                part.append(("", ""))
            cost = [len(text.strip()) + 3 for _, text in part]
            speed, t = (end - start) / sum(cost), start
            for (no, text), c in zip(part, cost):
                lines.append((no, text, t, t + c * speed))
                t += c * speed
        return lines

    def draw_line(self, no, text):
        art = pygame.Surface((self.w, self.row), pygame.SRCALPHA, 32)
        colours = [CODE_TEXT] * len(text)
        taken = [False] * len(text)
        for pattern, colour in CODE_STYLE:
            for hit in re.finditer(pattern, text):
                a, b = hit.span()
                if not any(taken[a:b]):
                    colours[a:b], taken[a:b] = [colour] * (b - a), [True] * (b - a)
        label = f"{no:>4}"
        cells = [(i, c, CODE_DIM) for i, c in enumerate(label)]
        shift = self.gutter - round(26 * self.k * 0.5)
        for i, c, colour in cells:
            self.put(art, round(13 * self.k) + i * self.cell, c, colour)
        for i, (c, colour) in enumerate(zip(text, colours)):
            self.put(art, shift + i * self.cell, c, colour)
        self.shift = shift
        return art

    def put(self, art, x, c, colour):
        if c == " ":
            return
        if (c, colour) not in self.glyphs:
            self.glyphs[c, colour] = self.font.render(c, True, colour)
        g = self.glyphs[c, colour]
        art.blit(g, (x + (self.cell - g.get_width()) // 2, (self.row - g.get_height()) // 2))

    def render(self, clock, landed, total):
        """Return (surface, changed)."""
        cycle, t = divmod(clock, CYCLE)
        now = int(np.searchsorted(self.begins, t, side="right")) - 1
        _, text, begin, end = self.lines[now]
        done = (t - begin) / (end - begin)
        indent = len(text) - len(text.lstrip())
        typed = indent + math.ceil((len(text) - indent) * min(1, done * 1.08)) if text else 0
        # glide to the next line instead of jumping
        glide = float(smooth(min(1.0, (t - begin) / 0.16)))
        top = round(self.bar + (self.h - self.bar) * 0.66 + (1 - glide) * self.row)
        blink = done < 1 or int(clock * 2) % 2 == 0
        key = (now, typed, top, landed, blink)
        if key == self.key:
            return self.surface, False
        self.key = key

        s = self.surface
        s.fill(CODE_BACK)
        s.fill(CODE_LINE, (0, top, self.w, self.row))
        index = int(cycle) * len(self.lines) + now
        for back in range(int((top - self.bar) / self.row) + 2):
            if index - back < 0:
                break
            art = self.art[(index - back) % len(self.lines)]
            y = top - back * self.row
            if back:
                s.blit(art, (0, y))
            else:
                x = self.shift + typed * self.cell
                s.blit(art, (0, y), (0, 0, x, self.row))
                if blink:
                    pad = max(1, round(self.row * 0.14))
                    s.fill(CODE_CURSOR, (x + 1, y + pad, max(2, round(self.cell * 0.55)),
                                        self.row - 2 * pad))
        # title bar
        s.fill(CODE_BAR, (0, 0, self.w, self.bar))
        s.fill((52, 50, 92), (0, 0, self.w, max(1, round(2 * self.k))))
        for i, colour in enumerate(((255, 150, 175), (190, 160, 255), (130, 195, 255))):
            pygame.draw.circle(s, colour, (round((34 + 30 * i) * self.k), self.bar // 2),
                               max(2, round(8 * self.k)))
        name = self.small.render("snowflake.py", True, CODE_TEXT)
        s.blit(name, (round(130 * self.k), (self.bar - name.get_height()) // 2))
        count = self.small.render(f"{landed:,} / {total:,} dots in place", True, (150, 150, 205))
        s.blit(count, (self.w - count.get_width() - round(28 * self.k),
                       (self.bar - count.get_height()) // 2))
        return s, True


# -------------------------------------------------- drawing: graphics card --
DOT_VERTEX = """#version 330 core
layout(location=0) in vec4 seg;      // position now, position one frame ago
layout(location=1) in float size;
layout(location=2) in vec3 colour;
uniform vec2 world, target;
uniform float dot_size;              // 0 = soft bokeh disc, radius in 'size'
flat out vec4 ends; flat out float r; flat out vec3 col;
void main() {
    float scale = target.x / world.x;
    vec4 p = seg * scale;
    ends = vec4(p.x, target.y - p.y, p.z, target.y - p.w);
    r = dot_size > 0. ? max(0.55, size * dot_size * target.x * 0.00118) : size * scale;
    col = colour;
    vec2 mid = (ends.xy + ends.zw) * 0.5;
    gl_Position = vec4(mid / target * 2. - 1., 0., 1.);
    gl_PointSize = distance(ends.xy, ends.zw) + r * (dot_size > 0. ? 6. : 2.) + 1.;
}"""

DOT_FRAGMENT = """#version 330 core
flat in vec4 ends; flat in float r; flat in vec3 col;
uniform float dot_size;
out vec4 frag;
void main() {
    vec2 a = gl_FragCoord.xy - ends.xy, b = ends.zw - ends.xy;
    float h = clamp(dot(a, b) / max(dot(b, b), 1e-5), 0., 1.);
    float d = length(a - b * h);
    float w = dot_size > 0. ? exp(-0.5 * d * d / (r * r)) : clamp((1. - d / r) * 2.2, 0., 1.);
    frag = vec4(col * w, 1.);
}"""

SCREEN_VERTEX = """#version 330 core
out vec2 uv;
void main() {
    uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(uv * 2. - 1., 0., 1.);
}"""

COPY = """#version 330 core
in vec2 uv; uniform sampler2D tex; uniform float gain; out vec4 frag;
void main() { frag = vec4(texture(tex, uv).rgb * gain, 1.); }"""

SHRINK = """#version 330 core
in vec2 uv; uniform sampler2D tex; uniform float gain; out vec4 frag;
void main() {
    vec2 o = gain / vec2(textureSize(tex, 0));
    vec3 c = texture(tex, uv).rgb * 4.;
    c += texture(tex, uv + o).rgb + texture(tex, uv - o).rgb;
    c += texture(tex, uv + vec2(o.x, -o.y)).rgb + texture(tex, uv + vec2(-o.x, o.y)).rgb;
    frag = vec4(c / 8., 1.);
}"""

GROW = """#version 330 core
in vec2 uv; uniform sampler2D tex; uniform float gain; out vec4 frag;
void main() {
    vec2 o = 0.5 / vec2(textureSize(tex, 0));
    vec3 c = texture(tex, uv + vec2(-2. * o.x, 0.)).rgb + texture(tex, uv + vec2(2. * o.x, 0.)).rgb
           + texture(tex, uv + vec2(0., -2. * o.y)).rgb + texture(tex, uv + vec2(0., 2. * o.y)).rgb;
    c += 2. * (texture(tex, uv + o).rgb + texture(tex, uv - o).rgb
             + texture(tex, uv + vec2(o.x, -o.y)).rgb + texture(tex, uv + vec2(-o.x, o.y)).rgb);
    frag = vec4(c / 12. * gain, 1.);
}"""

FINISH = """#version 330 core
in vec2 uv;
uniform sampler2D tex, bloom;
uniform vec3 sky_top, sky_mid, sky_bottom;
uniform float gain, fade;
out vec4 frag;
void main() {
    float y = 1. - uv.y, x = uv.x * 2. - 1.;
    float spot = exp(-(pow(x / 0.95, 2.) + pow((y - 0.47) / 0.30, 2.)));
    vec3 sky = mix(mix(sky_top, sky_bottom, y), sky_mid, spot) / 255.;
    vec3 v = texture(tex, uv).rgb;
    v += texture(bloom, uv).rgb * gain * vec3(0.86, 0.90, 1.0);
    v = v / (1. + 0.28 * v);                                    // soft highlight roll-off
    float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    frag = vec4((sky + v) * fade + (n - 0.5) / 255., 1.);       // noise hides banding
}"""


def program(vertex, fragment):
    prog = gl.glCreateProgram()
    for kind, src in ((gl.GL_VERTEX_SHADER, vertex), (gl.GL_FRAGMENT_SHADER, fragment)):
        shader = gl.glCreateShader(kind)
        gl.glShaderSource(shader, src)
        gl.glCompileShader(shader)
        if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
            raise RuntimeError(gl.glGetShaderInfoLog(shader))
        gl.glAttachShader(prog, shader)
    gl.glLinkProgram(prog)
    if not gl.glGetProgramiv(prog, gl.GL_LINK_STATUS):
        raise RuntimeError(gl.glGetProgramInfoLog(prog))
    return prog


class Layer:
    """An off-screen picture that can hold very bright light."""

    def __init__(self, w, h, fmt=gl.GL_RGBA16F):
        self.w, self.h = max(1, int(w)), max(1, int(h))
        self.tex, self.fbo = gl.glGenTextures(1), gl.glGenFramebuffers(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, fmt, self.w, self.h, 0,
                        gl.GL_RGBA, gl.GL_FLOAT, None)
        for key in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, key, gl.GL_LINEAR)
        for key in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, key, gl.GL_CLAMP_TO_EDGE)
        self.use()
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                                  gl.GL_TEXTURE_2D, self.tex, 0)
        self.clear()

    def free(self):
        gl.glDeleteTextures([self.tex])
        gl.glDeleteFramebuffers(1, [self.fbo])

    def use(self):
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glViewport(0, 0, self.w, self.h)

    def clear(self):
        self.use()
        gl.glClearColor(0, 0, 0, 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)


IMAGE = """#version 330 core
in vec2 uv; uniform sampler2D tex; uniform float gain; out vec4 frag;
void main() { frag = vec4(texture(tex, vec2(uv.x, 1. - uv.y)).rgb * gain, 1.); }"""


class CardRenderer:
    """Draws with OpenGL 3.3."""

    def __init__(self, layout, offscreen=False):
        self.layout, self.offscreen = layout, offscreen
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_PROGRAM_POINT_SIZE)
        gl.glBindVertexArray(gl.glGenVertexArrays(1))
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, gl.glGenBuffers(1))
        for i, (count, start) in enumerate(((4, 0), (1, 16), (3, 20))):
            gl.glEnableVertexAttribArray(i)
            gl.glVertexAttribPointer(i, count, gl.GL_FLOAT, False, 32, ctypes.c_void_p(start))

        self.names = {}
        self.dot = self.load(DOT_VERTEX, DOT_FRAGMENT)
        self.copy, self.shrink, self.grow, self.finish, self.image = (
            self.load(SCREEN_VERTEX, f) for f in (COPY, SHRINK, GROW, FINISH, IMAGE))
        gl.glUseProgram(self.finish)
        gl.glUniform1i(self.names[self.finish]["bloom"], 1)
        for name, c in (("sky_top", SKY_TOP), ("sky_mid", SKY_MID), ("sky_bottom", SKY_BOTTOM)):
            gl.glUniform3f(self.names[self.finish][name], *c)

        self.layers = []
        self.out = Layer(*layout.window, gl.GL_RGBA8) if offscreen else None
        self.panel_tex = None
        if layout.panel:
            _, _, w, h = layout.panel
            self.panel_tex = gl.glGenTextures(1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.panel_tex)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0,
                            gl.GL_BGRA, gl.GL_UNSIGNED_BYTE, None)
            for key in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, key, gl.GL_NEAREST)
        self.set_sharpness(1.0)

    def load(self, vertex, fragment):
        prog = program(vertex, fragment)
        names = ("world", "target", "dot_size", "gain", "fade", "bloom",
                 "sky_top", "sky_mid", "sky_bottom")
        self.names[prog] = {n: gl.glGetUniformLocation(prog, n) for n in names}
        return prog

    def set_sharpness(self, k):
        for layer in self.layers:
            layer.free()
        w, h = round(self.layout.art[2] * k), round(self.layout.art[3] * k)
        self.light, self.trail = Layer(w, h), Layer(w, h)
        self.glow = [Layer(w / 2 ** i, h / 2 ** i) for i in range(1, 7)]
        self.layers = [self.light, self.trail] + self.glow
        gl.glUseProgram(self.dot)
        gl.glUniform2f(self.names[self.dot]["world"], *self.layout.world)
        gl.glUniform2f(self.names[self.dot]["target"], w, h)

    def screen(self, prog, tex, gain):
        """Run a full-picture shader."""
        gl.glUseProgram(prog)
        gl.glUniform1f(self.names[prog]["gain"], gain)
        gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)

    def draw(self, parts, clock, dt, panel=None):
        crisp, streak, bokeh = parts
        data = np.concatenate(parts)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data, gl.GL_STREAM_DRAW)
        dot_size = self.names[self.dot]["dot_size"]
        gl.glEnable(gl.GL_BLEND)

        # streak layer: fade what is there, then keep the brighter of old and new
        self.trail.use()
        fade = TRAIL ** (dt * 60) if TRAIL > 0 else 0.0
        gl.glBlendEquation(gl.GL_FUNC_ADD)
        gl.glBlendColor(fade, fade, fade, 1)
        gl.glBlendFunc(gl.GL_ZERO, gl.GL_CONSTANT_COLOR)
        self.screen(self.copy, 0, 0.0)
        gl.glUseProgram(self.dot)
        gl.glUniform1f(dot_size, DOT_SIZE)
        gl.glBlendEquation(gl.GL_MAX)
        gl.glDrawArrays(gl.GL_POINTS, len(crisp), len(streak))

        # light layer: streaks + crisp dots + bokeh, all added together
        gl.glBlendEquation(gl.GL_FUNC_ADD)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
        self.light.clear()
        self.screen(self.copy, self.trail.tex, 1.0)
        gl.glUseProgram(self.dot)
        gl.glDrawArrays(gl.GL_POINTS, 0, len(crisp))
        gl.glUniform1f(dot_size, 0.0)
        gl.glDrawArrays(gl.GL_POINTS, len(crisp) + len(streak), len(bokeh))

        # bloom: shrink step by step, then grow back adding every size together
        gl.glDisable(gl.GL_BLEND)
        source = self.light
        for layer in self.glow:
            layer.use()
            self.screen(self.shrink, source.tex, 1.0)
            source = layer
        gl.glEnable(gl.GL_BLEND)
        for small, big in zip(self.glow[:0:-1], self.glow[-2::-1]):
            big.use()
            self.screen(self.grow, small.tex, 1.0)
        gl.glDisable(gl.GL_BLEND)

        # final picture
        if self.out:
            self.out.clear()
        else:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
            gl.glViewport(0, 0, *self.layout.window)
            gl.glClearColor(0, 0, 0, 1)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        self.viewport(self.layout.art)
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.glow[0].tex)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glUseProgram(self.finish)
        gl.glUniform1f(self.names[self.finish]["fade"], float(smooth(clock / 1.2)))
        self.screen(self.finish, self.light.tex, 0.24 * BLOOM)
        if panel:
            surface, changed = panel
            if changed:
                gl.glBindTexture(gl.GL_TEXTURE_2D, self.panel_tex)
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, *surface.get_size(),
                                   gl.GL_BGRA, gl.GL_UNSIGNED_BYTE, surface.get_buffer().raw)
            self.viewport(self.layout.panel)
            self.screen(self.image, self.panel_tex, 1.0)

    def viewport(self, rect):
        x, y, w, h = rect
        gl.glViewport(x, self.layout.window[1] - y - h, w, h)

    def finish_work(self):
        gl.glFinish()

    def pixels(self):
        w, h = self.layout.window
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        raw = gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1]


# ------------------------------------------------------ drawing: processor --
class SoftRenderer:
    """Draws with numpy and pygame only, for computers without usable OpenGL."""

    PAD = 14

    def __init__(self, layout, offscreen=False):
        self.layout = layout
        self.frame = pygame.Surface(layout.window, 0, 32) if offscreen else None
        self.set_sharpness(1.0)

    def set_sharpness(self, k):
        w, h = self.w, self.h = (max(64, round(self.layout.art[2] * k)),
                                 max(64, round(self.layout.art[3] * k)))
        self.trail = np.zeros((w + 2 * self.PAD, h + 2 * self.PAD, 3), np.float32)
        x = np.linspace(-1, 1, w)[:, None]
        y = np.linspace(0, 1, h)[None, :]
        top, mid, low = (np.array(c, float) for c in (SKY_TOP, SKY_MID, SKY_BOTTOM))
        spot = np.exp(-((x / 0.95) ** 2 + ((y - 0.47) / 0.30) ** 2))[..., None]
        sky = top + (low - top) * y[..., None]
        sky = sky + (mid - sky) * spot + np.random.random((w, h, 1)) - 0.5
        self.sky = sky.clip(0, 255).astype(np.float32)
        self.discs = {}

    def splat(self, rows):
        """Add every dot to the picture as a tiny soft spot, all at once."""
        P = self.PAD
        w, h = self.w + 2 * P, self.h + 2 * P
        out = np.zeros((w, h, 3), np.float32)
        k = self.w / self.layout.world[0]
        x, y = rows[:, 0] * k + P, rows[:, 1] * k + P
        sigma = np.maximum(0.55, rows[:, 4] * DOT_SIZE * self.w * 0.00118)
        reach = np.clip(np.ceil(2.1 * sigma), 1, P - 1).astype(int)
        index, weight = [np.zeros(0, np.int32)], [np.zeros((0, 3), np.float32)]
        for r in np.unique(reach):                  # group dots by footprint
            ok = (reach == r) & (x > r) & (x < w - r - 1) & (y > r) & (y < h - r - 1)
            px, py, f = x[ok], y[ok], (-0.5 / sigma[ok] ** 2)[:, None]
            ix, iy = np.rint(px).astype(np.int32), np.rint(py).astype(np.int32)
            o = np.arange(-r, r + 1, dtype=np.int32)
            gx = np.exp(((ix - px)[:, None] + o) ** 2 * f)
            gy = np.exp(((iy - py)[:, None] + o) ** 2 * f)
            spot = gx[:, :, None] * gy[:, None, :]
            index.append(((ix[:, None] + o)[:, :, None] * h
                          + (iy[:, None] + o)[:, None, :]).ravel())
            weight.append((spot[..., None] * rows[ok, 5:][:, None, None, :]).reshape(-1, 3))
        index, weight = np.concatenate(index), np.concatenate(weight)
        for c in range(3):
            out[..., c] = np.bincount(index, weight[:, c], w * h).reshape(w, h)
        return out

    def draw(self, parts, clock, dt, panel=None):
        crisp, streak, bokeh = parts
        light = self.splat(crisp)
        if TRAIL > 0:
            self.trail *= TRAIL ** (dt * 60)
            if len(streak):
                np.maximum(self.trail, self.splat(streak), out=self.trail)
            light += self.trail
        P = self.PAD
        view = light[P:-P, P:-P]
        view = 255 * view / (1 + 0.28 * view)       # soft highlight roll-off
        art = pygame.surfarray.make_surface(np.minimum(self.sky + view, 255).astype(np.uint8))
        glow = pygame.surfarray.make_surface(np.minimum(view, 255).astype(np.uint8))
        for div, gain in ((4, 0.5), (10, 0.45), (28, 0.5)):
            glow = pygame.transform.smoothscale(
                glow, (max(2, self.w // div), max(2, self.h // div)))
            big = pygame.transform.smoothscale(glow, (self.w, self.h))
            g = min(255, 255 * gain * BLOOM)
            big.fill((int(g * 0.86), int(g * 0.90), int(g)), special_flags=pygame.BLEND_RGB_MULT)
            art.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        k = self.w / self.layout.world[0]
        for x, y, _, _, r, *colour in bokeh:
            r = max(1, int(r * k))
            key = (r, round(float(colour[2]), 3))
            if key not in self.discs:
                g = np.arange(-r, r + 1)
                a = np.clip((1 - np.hypot(*np.meshgrid(g, g)) / r) * 2.2, 0, 1)
                self.discs[key] = pygame.surfarray.make_surface(
                    (a[..., None] * np.array(colour) * 255).astype(np.uint8))
            art.blit(self.discs[key], (int(x * k) - r, int(y * k) - r),
                     special_flags=pygame.BLEND_RGB_ADD)
        if clock < 1.2:
            f = int(255 * smooth(clock / 1.2))
            art.fill((f, f, f), special_flags=pygame.BLEND_RGB_MULT)

        screen = self.frame or pygame.display.get_surface()
        x, y, w, h = self.layout.art
        if (w, h) != (self.w, self.h):
            art = pygame.transform.smoothscale(art, (w, h))
        screen.blit(art, (x, y))
        if panel:
            screen.blit(panel[0], self.layout.panel[:2])

    def finish_work(self):
        pass

    def pixels(self):
        return pygame.surfarray.array3d(self.frame).swapaxes(0, 1)


# ------------------------------------------------------------------ running --
class Layout:
    """Where the snowflake and the code panel go inside the window."""

    def __init__(self, window, shape, code):
        k = min(window[0] / shape[0], window[1] / shape[1])
        w, h = round(shape[0] * k), round(shape[1] * k)
        x, y = (window[0] - w) // 2, (window[1] - h) // 2
        below = round(h * CODE_HEIGHT) if code else 0
        self.window = tuple(window)
        self.art = (x, y, w, h - below)
        self.panel = (x, y + h - below, w, below) if code else None
        share = 1 - CODE_HEIGHT if code else 1
        self.world = (1080, 1080 * shape[1] / shape[0] * share)


def open_window(size, card, flags=0):
    if card:
        for key, value in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3),
                           (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                           (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
                           (pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG)):
            pygame.display.gl_set_attribute(key, value)
        flags |= pygame.OPENGL | pygame.DOUBLEBUF
    try:                                            # vsync = one frame per screen refresh
        pygame.display.set_mode(size, flags, vsync=1 if card else 0)
    except pygame.error:
        pygame.display.set_mode(size, flags)
    pygame.display.set_caption("Snowflake")
    return pygame.display.get_window_size()


class Show:
    """Scene + code panel + whichever renderer works on this computer."""

    def __init__(self, size, code, quality="auto", software=False, offscreen=None):
        self.shape, self.code, self.offscreen = size, code, offscreen
        self.card = gl is not None and not software
        self.open(size)
        names = [q[0] for q in QUALITY]
        if quality == "auto":
            self.level, speed = self.measure()
            if self.card and speed > 0.022 and not offscreen:
                # OpenGL without a real graphics card behind it: try the processor
                self.card = False
                self.open(size)
                level, soft_speed = self.measure()
                if soft_speed < speed:
                    self.level = level
                else:
                    self.card = True
                    self.open(size)
        else:
            self.level = names.index(quality)
        self.restart()

    def open(self, window, flags=0):
        if self.offscreen:
            if self.card:
                try:
                    open_window((64, 64), True, pygame.HIDDEN)
                    self.start(self.offscreen)
                    return
                except Exception:
                    self.card = False
            self.start(self.offscreen)
            return
        if self.card:
            try:
                self.start(open_window(window, True, flags))
                return
            except Exception as err:
                print(f"Graphics card drawing is not available ({type(err).__name__}); "
                      "using the processor instead.")
                self.card = False
                pygame.display.quit()               # drop the half-made window
                pygame.display.init()
        self.start(open_window(window, False, flags))

    def start(self, window):
        self.layout = Layout(window, self.shape, self.code)
        kind = CardRenderer if self.card else SoftRenderer
        self.view = kind(self.layout, bool(self.offscreen))
        self.panel = CodePanel(*self.layout.panel[2:]) if self.code else None

    def sharpness(self, level):
        k = QUALITY[level][2]
        if not self.card and not self.offscreen:    # the processor needs a smaller picture
            k = min(k, 560 * k / self.layout.art[2])
        return k

    def measure(self):
        """Time the busiest moment at each quality; keep the best smooth one."""
        for level, (_, dots, _) in enumerate(QUALITY):
            self.scene = Scene(*self.layout.world, dots)
            self.view.set_sharpness(self.sharpness(level))
            clock, times = 7.5, []
            for i in range(14):
                pygame.event.pump()
                begin = time.perf_counter()
                self.draw(clock, 1 / 60)
                self.view.finish_work()
                times.append(time.perf_counter() - begin)
                clock += 1 / 60
            speed = sorted(times[3:])[7]
            if speed < 0.0115:                      # leaves headroom for 60 fps
                break
        return level, speed

    def restart(self):
        self.scene = Scene(*self.layout.world, QUALITY[self.level][1])
        self.view.set_sharpness(self.sharpness(self.level))

    def reopen(self, window, flags=0):
        self.open(window, flags)
        self.view.set_sharpness(self.sharpness(self.level))

    def lower(self):
        """Running slow after all: soften the picture a little, keep every dot."""
        if self.level + 1 < len(QUALITY):
            self.level += 1
            self.view.set_sharpness(self.sharpness(self.level))

    def draw(self, clock, dt):
        panel = None
        if self.panel:
            panel = self.panel.render(clock, self.scene.in_place(clock), self.scene.n)
        self.view.draw(self.scene.frame(clock), clock, dt, panel)


def play(size, code, quality, software):
    try:
        ctypes.windll.user32.SetProcessDPIAware()   # sharp picture on scaled Windows screens
    except (AttributeError, OSError):
        pass
    pygame.display.init()
    desktop = pygame.display.get_desktop_sizes()[0]
    if size is None:                                # 9:16 window that fits the screen
        h = int(min(1280, desktop[1] * 0.86))
        size = (int(h * 9 / 16), h)
    show = Show(size, code, quality, software)
    print(f"Drawing with the {'graphics card' if show.card else 'processor'}, "
          f"quality: {QUALITY[show.level][0]}, {show.scene.n:,} dots")

    clock, paused, full, slow = 0.0, False, False, 0
    limiter, dt = pygame.time.Clock(), 1 / 60
    before = since = time.perf_counter()
    frames = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return pygame.quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return pygame.quit()
                if event.key == pygame.K_SPACE:
                    clock = 0.0
                    show.restart()
                if event.key == pygame.K_p:
                    paused = not paused
                if event.key == pygame.K_f:
                    full = not full
                    if full:
                        show.reopen(desktop, pygame.FULLSCREEN)
                    else:
                        show.reopen(size)
                before = since = time.perf_counter()
                frames = 0

        step = 0.0 if paused else dt
        clock += step
        show.draw(clock, step)
        pygame.display.flip()
        limiter.tick(240 if show.card else 60)

        # average the frame time a little: uneven steps are what the eye sees as stutter
        now = time.perf_counter()
        dt += (min(now - before, 0.1) - dt) * 0.12
        before = now
        frames += 1
        if now - since > 1:
            fps = frames / (now - since)
            pygame.display.set_caption(f"Snowflake  -  {fps:.0f} fps")
            frames, since = 0, now
            slow = slow + 1 if fps < 48 else 0
            if slow == 3 and quality == "auto":     # three slow seconds in a row
                show.lower()
                slow = 0


def save(path, size, fps, code, quality, software):
    try:
        import imageio_ffmpeg
    except ImportError:
        raise SystemExit("Saving needs one more package:  pip install imageio-ffmpeg")
    size = tuple(v // 2 * 2 for v in (size or (1080, 1920)))
    pygame.display.init()
    show = Show(size, code, "high" if quality == "auto" else quality, software, offscreen=size)
    out = imageio_ffmpeg.write_frames(path, size, fps=fps, codec="libx264",
                                      macro_block_size=2, output_params=["-crf", "16"])
    out.send(None)
    total = int(CYCLE * fps)
    for i in range(total):
        show.draw(i / fps, 1 / fps)
        out.send(show.view.pixels().tobytes())
        print(f"\rSaving {path}: {100 * (i + 1) // total}%", end="", flush=True)
    out.close()
    pygame.quit()
    print("  done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Falling dots that form a snowflake")
    ap.add_argument("--save", nargs="?", const="snowflake.mp4", metavar="FILE",
                    help="write a video instead of opening a window")
    ap.add_argument("--size", nargs=2, type=int, metavar=("W", "H"))
    ap.add_argument("--fps", type=int, default=60, help="frame rate for --save")
    ap.add_argument("--no-code", action="store_true", help="hide the code panel")
    ap.add_argument("--quality", default="auto", choices=["auto"] + [q[0] for q in QUALITY])
    ap.add_argument("--software", action="store_true", help="do not use the graphics card")
    args = ap.parse_args()
    size, code = tuple(args.size) if args.size else None, SHOW_CODE and not args.no_code
    if args.save:
        save(args.save, size, args.fps, code, args.quality, args.software)
    else:
        play(size, code, args.quality, args.software)
