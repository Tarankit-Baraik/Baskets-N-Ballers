// A real basketball has eight panels. Two full circles cross at the ends of the x axis, and an oval lies on each side of the y axis.
const { sin, cos, hypot, PI } = Math;
const oval = side => t => { const a = .72 + .33 * cos(t) ** 2; return [sin(a) * cos(t), side * cos(a), sin(a) * sin(t)]; };
export const GROOVES = [t => [cos(t), sin(t), 0], t => [cos(t), 0, sin(t)], oval(1), oval(-1)];
const lines = GROOVES.map(g => Array.from({ length: 61 }, (_, i) => g(i * PI / 30)));

// How the ball lies: one row per page axis (right, down, towards the viewer), in the ball's own x, y and z.
export const FRONT = [[0, 1, 0], [0, 0, 1], [1, 0, 0]];

// Roll the ball by an angle in radians, towards (dx, dy) on the page.
export function roll(turn, dx, dy, angle) {
  const d = hypot(dx, dy), x = -dy / d, y = dx / d, c = cos(angle), s = sin(angle), k = 1 - c;
  const m = [[c + x * x * k, x * y * k, y * s], [x * y * k, c + y * y * k, -x * s], [-y * s, x * s, c]];
  return m.map(row => [0, 1, 2].map(j => row[0] * turn[0][j] + row[1] * turn[1][j] + row[2] * turn[2][j]));
}

// The grooves on the near side, as an SVG path on a ball of radius 50.
export function grooves(turn) {
  let d = "";
  for (const line of lines) {
    let pen = "M";
    for (const p of line) {
      const [x, y, front] = turn.map(row => row[0] * p[0] + row[1] * p[1] + row[2] * p[2]);
      if (front < 0) { pen = "M"; continue; }
      d += `${pen}${(x * 50).toFixed(1)} ${(y * 50).toFixed(1)}`;
      pen = "L";
    }
  }
  return d;
}

export const LOGO = roll(FRONT, 1, 0, .24); // the logo's resting pose, also the favicon's
