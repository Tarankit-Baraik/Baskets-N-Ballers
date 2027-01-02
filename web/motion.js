import { LOGO, grooves, roll } from "./ball.js";

// Smooth wheel scrolling, and the one ball of the site: it bounces from court to court while the page scrolls
// and comes to rest when the page stops.
const still = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const mix = (a, b, t) => a + (b - a) * t;
const ease = (from, to, v) => { const t = clamp((v - from) / (to - from), 0, 1); return t * t * (3 - 2 * t); };
const KEYS = ["x", "y", "r", "ux", "uy", "sx", "sy"]; // spot and radius, then the page shift per metre of height: ball, shadow
const blend = (a, b, t) => Object.fromEntries(KEYS.map(k => [k, mix(a[k], b[k], t)]));

const ball = document.querySelector(".ball"), shadow = document.querySelector(".ball-shadow"), seams = ball.querySelector(".seams");
const courts = [...document.querySelectorAll("[data-ball]")];
let stops = [], gutter = 0;

function measure() {
  const wide = document.documentElement.clientWidth, floor = document.querySelector(".floor");
  gutter = (floor.getBoundingClientRect().left + parseFloat(getComputedStyle(floor).paddingLeft)) / 2;
  stops = courts.map(c => {
    const box = c.getBoundingClientRect(), top = box.top + scrollY, [w, h] = c.viewBox ? [1312, 738] : [1600, 800];
    const k = Math.max(box.width / w, box.height / h); // the art covers its box, so it may be cropped at the sides
    const [atX, atY] = c.viewBox ? [.5, 0] : [parseFloat(getComputedStyle(c).objectPosition) / 100, .5]; // a short window crops the first court at the bottom, never at the links
    const [x, y, r, ...shift] = c.dataset.ball.split(" ").map(v => v * k), [ux, uy, sx, sy] = shift;
    return { top, height: box.height, shade: c.dataset.shade, x: clamp(box.left + (box.width - w * k) * atX + x, 24, wide - 24), y: top + (box.height - h * k) * atY + y, r, ux, uy, sx, sy };
  });
}

// Where the ball belongs at scroll position s: on a court while that court is in view, beside the text in between.
function place(s) {
  const i = Math.max(stops.findLastIndex(c => c.top <= s + 30), 0), here = stops[i], next = stops[i + 1];
  const side = { x: i % 2 ? gutter : document.documentElement.clientWidth - gutter, y: s + innerHeight * .6, r: clamp(gutter * .45, 9, 24), ux: 0, uy: -62, sx: -46, sy: 34 };
  const near = next && next.top - s < innerHeight * .6 ? next : here;
  shadow.style.background = near.shade;
  const g = blend(here, side, ease(here.height * .2, here.height * .8, s - here.top));
  return next ? blend(g, next, ease(innerHeight * .9, innerHeight * .3, next.top - s)) : g;
}

let turn = [[.8, .36, .48], [-.6, .48, .64], [0, -.8, .6]]; // how the ball lies

function draw(g, z) {
  const h = z + .2, r = g.r * (1 + .1 * z), long = Math.hypot(1, Math.hypot(g.sx, g.sy) * .2 / g.r); // a low sun stretches the shadow
  ball.style.transform = `translate(${g.x + g.ux * h}px, ${g.y + g.uy * h}px) scale(${r / 50})`;
  shadow.style.transform = `translate(${g.x + g.sx * h}px, ${g.y + g.sy * h}px) rotate(${Math.atan2(g.sy, g.sx)}rad) scale(${g.r * long / 50}, ${g.r / 50})`;
  shadow.style.opacity = .75 / (1 + z * .5);
  seams.setAttribute("d", grooves(turn));
}

let now, z = 0, fall = 0, speed = 0, seen = 0, clock = 0, running = false, goal = null, glide = 0;

function frame(t) {
  const dt = clamp((t - clock) / 1000, 1 / 240, 1 / 30);
  clock = t;
  if (goal !== null) {
    if (Math.abs(scrollY - seen) > 2) goal = null; // something else moved the page
    else {
      glide = mix(glide, goal, 1 - Math.exp(-dt / .13));
      if (Math.abs(goal - glide) < .5) [glide, goal] = [goal, null];
      scrollTo({ top: glide, behavior: "instant" });
    }
  }
  speed = mix(speed, Math.abs(scrollY - seen) / dt, 1 - Math.exp(-dt / .09));
  seen = scrollY;
  const want = place(seen), was = now;
  now = blend(now, want, 1 - Math.exp(-dt / .12));
  now.y = clamp(now.y, Math.min(want.y, seen + innerHeight * .12), Math.max(want.y, seen + innerHeight * .9)); // stay in sight on a long jump
  fall -= 15 * dt;
  z += fall * dt;
  if (z <= 0) {
    z = 0;
    fall = speed > 40 ? clamp(2.8 + speed / 700, 3.2, 5.8) : fall < -1.3 ? -fall * .58 : 0;
  }
  const dx = (now.x - was.x) / now.r, dy = (now.y - was.y) / now.r + (z > 0 ? dt * 2 : 0), far = Math.hypot(dx, dy);
  if (far > .001) turn = roll(turn, dx, dy, Math.min(far, .4));
  draw(now, z);
  running = goal !== null || z > 0 || fall > 0 || speed > 40 || Math.hypot(want.x - now.x, want.y - now.y) > .3;
  if (running) requestAnimationFrame(frame);
}

function wake() {
  if (still.matches) { // no travel and no bounce: the ball lies on the court that fills the screen
    const c = stops.findLast(c => c.top <= scrollY + innerHeight / 2) ?? stops[0];
    shadow.style.background = c.shade;
    return draw(now = c, 0);
  }
  if (running) return;
  running = true;
  clock = performance.now();
  requestAnimationFrame(frame);
}

// The logo turns in place, once in eight seconds.
const logo = document.querySelector(".logo path");
function spin(t) {
  logo.setAttribute("d", grooves(roll(LOGO, 1, 0, t / 8000 * 2 * Math.PI)));
  requestAnimationFrame(spin);
}

export function start() {
  if (!still.matches) requestAnimationFrame(spin);
  measure();
  now = place(seen = scrollY);
  if (!still.matches && scrollY < 50) [now.x, now.y, z] = [now.x - now.ux * 4.5, now.y - now.uy, 3.05]; // the first shot drops through the hoop
  draw(now, z);
  ball.hidden = shadow.hidden = false;
  wake();
  new ResizeObserver(() => { measure(); wake(); }).observe(document.body);
  addEventListener("resize", () => { measure(); wake(); });
  addEventListener("scroll", wake, { passive: true });
  for (const e of ["pointerdown", "keydown"]) addEventListener(e, () => { goal = null; });
  addEventListener("wheel", e => {
    if (still.matches || e.ctrlKey || e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.target.closest("textarea, select, .all")) return;
    e.preventDefault();
    if (goal === null) { glide = seen = scrollY; goal = glide; }
    goal = clamp(goal + e.deltaY * [1, 40, innerHeight][e.deltaMode], 0, document.documentElement.scrollHeight - innerHeight);
    wake();
  }, { passive: false });
}
