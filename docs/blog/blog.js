/* The CalcLM post: a drawn calculator that replays two filmed runs beside the words, and pictures
   drawn like its screen. No libraries. The replays read their text and times from runs.js. */
(() => {
"use strict";
const $ = id => document.getElementById(id), RUNS = window.CALCLM_RUNS;
const calm = matchMedia("(prefers-reduced-motion: reduce)"), narrow = matchMedia("(max-width: 960px)");
if (!calm.matches) document.documentElement.classList.add("go");
const INK = "#10191b", SOFT = "#4d626b", PALE = "#a9bfca", LCD = "#d9eaf2", BLUE = "#1746c4", RED = "#c01f1f";
const hash = (x, y = 7) => { let h = (x * 374761393 + y * 668265263) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), mix = (a, b, k) => a + (b - a) * k;
const ease = p => p <= 0 ? 0 : p >= 1 ? 1 : 1 - Math.exp(-6.5 * p) * Math.cos(7.5 * p) * (1 - p * p);   // settles after a small overshoot
class Spring {
  constructor(v) { this.v = this.to = v; this.s = 0; }
  step(dt) {
    if (calm.matches) { this.v = this.to; this.s = 0; return false; }
    if (this.v === this.to && !this.s) return false;
    for (let i = 0; i < 4; i++) { const h = dt / 4; this.s += (210 * (this.to - this.v) - 17 * this.s) * h; this.v += this.s * h; }
    if (Math.abs(this.to - this.v) < 1e-3 && Math.abs(this.s) < 1e-2) { this.v = this.to; this.s = 0; }
    return true;
  }
}

/* ---- a screen: a canvas drawn in the calculator's own type ------------------------------------ */
const screens = [];
class Screen {
  constructor(cv, size) {                       // size: [320, 240] for a calculator, or width => height
    this.cv = cv; this.g = cv.getContext("2d"); this.size = size; this.seen = false; this.dirty = true; screens.push(this);
    new ResizeObserver(() => this.fit()).observe(cv);
    new IntersectionObserver(es => { const on = es[es.length - 1].isIntersecting; if (on && !this.seen) this.dirty = true; this.seen = on; }).observe(cv);
    new IntersectionObserver(es => { if (es.some(e => e.isIntersecting) && !this.met) { this.met = true; this.onmeet?.(); } }, { threshold: .45 }).observe(cv);
  }
  fit() {
    const w = this.cv.clientWidth; if (!w) return;
    const fixed = Array.isArray(this.size), dpr = Math.min(devicePixelRatio || 1, 3);
    this.W = fixed ? this.size[0] : w; this.H = fixed ? this.size[1] : Math.round(this.size(w));
    this.k = w / this.W * dpr; this.dpr = dpr;
    if (!fixed) this.cv.style.height = this.H + "px";
    this.cv.width = Math.round(this.W * this.k); this.cv.height = Math.round(this.H * this.k);
    this.dirty = true; this.onfit?.();
  }
  clear() { const g = this.g; g.setTransform(this.k, 0, 0, this.k, 0, 0); g.globalAlpha = 1; g.fillStyle = LCD; g.fillRect(0, 0, this.W, this.H); }
  type(px) { return Math.max(1, Math.round(px * this.k / 8)) * 8 / this.k; }        // a size whose pixels land on the display's
  plain(x, y, s, px, color) { const g = this.g; g.font = `500 ${px}px "Funnel Sans", sans-serif`; g.fillStyle = color; g.fillText(s, x, y + px * .8); }
  text(x, y, s, px = 8, color = INK, align = 0) {                                     // y is the top of the line; align 0, .5 or 1
    const g = this.g; g.font = `${px}px "CalcLM Screen"`; g.fillStyle = color; x -= s.length * px * align;
    const r = v => Math.round(v * this.k) / this.k; g.fillText(s, r(x), r(y + px * 7 / 8));
  }
  bar(s, px = 8, h = px + 2) { this.g.fillStyle = INK; this.g.fillRect(0, 0, this.W, h); this.text(px / 2, (h - px) / 2 + px / 16, s, px, LCD); return h; }
  box(x, y, w, h, color) { this.g.fillStyle = color; this.g.fillRect(x, y, w, h); }
}

/* ---- the calculator --------------------------------------------------------------------------- */
// [face, 2nd label, alpha label, class, action]; the first three rows stay on a short calculator
const KEYS = [
  ["y=", "stat plot", "f1", "f"], ["window", "tblset", "f2", "f"], ["zoom", "format", "f3", "f"], ["trace", "calc", "f4", "f"], ["graph", "table", "f5", "f"],
  ["2nd", "", "", "", "2nd"], ["mode", "quit", "", "", "mode"], ["del", "ins", ""], "arrows",
  ["alpha", "A-lock", "", "gold"], ["X,T,θ,n", "link", ""], ["stat", "list", ""],
  ["math", "test", "A"], ["apps", "angle", "B"], ["prgm", "draw", "C"], ["vars", "distr", ""], ["clear", "", "", "", "clear"],
  ["x⁻¹", "matrix", "D"], ["sin", "sin⁻¹", "E"], ["cos", "cos⁻¹", "F"], ["tan", "tan⁻¹", "G"], ["^", "π", "H"],
  ["x²", "√", "I"], [",", "EE", "J"], ["(", "{", "K"], [")", "}", "L"], ["÷", "e", "M"],
  ["log", "10ˣ", "N"], ["7", "u", "O", "n", "7"], ["8", "v", "P", "n", "8"], ["9", "w", "Q", "n", "9"], ["×", "[", "R"],
  ["ln", "eˣ", "S"], ["4", "L4", "T", "n", "4"], ["5", "L5", "U", "n", "5"], ["6", "L6", "V", "n", "6"], ["−", "]", "W"],
  ["sto→", "rcl", "X"], ["1", "L1", "Y", "n", "1"], ["2", "L2", "Z", "n", "2"], ["3", "L3", "θ", "n", "3"], ["+", "mem", "\""],
  ["on", "off", ""], ["0", "catalog", "", "n", "0"], [".", "i", ":", "n"], ["(−)", "ans", "?", "n"], ["enter", "entry", "", "", "enter"],
];
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const calcs = {};
class Calc {
  constructor(root) {
    this.root = root; this.keys = {};
    this.box = el("div", "case");
    const face = el("div", "face"), bezel = el("div", "bezel"), pad = el("div", "pad"), cv = el("canvas", "lcd");
    cv.tabIndex = 0; cv.setAttribute("role", "application"); pad.setAttribute("role", "group"); pad.setAttribute("aria-label", "Calculator keys");
    bezel.append(cv); face.append(el("div", "brand", "TI-84 Plus CE"), el("div", "model", "PYTHON"), bezel); this.box.append(face, pad); root.append(this.box);
    KEYS.forEach((k, i) => {
      const low = i > 11 ? " low" : "";
      if (k === "arrows") {
        const a = el("div", "arrows"), d = el("div", "dial");
        for (const [c, n] of [["up", "up"], ["lt", "left"], ["rt", "right"], ["dn", "down"]]) { const b = el("button", "key " + c); b.dataset.k = n; b.setAttribute("aria-label", n); d.append(b); }
        a.append(d); pad.append(a); return;
      }
      const [name, second, alpha, cls = "", act] = k, c = el("div", "cell " + cls + low), s = el("small");
      s.setAttribute("aria-hidden", "true"); s.append(el("span", "", second), el("b", "", alpha));
      const b = el(act ? "button" : "span", "key", name); if (act) b.dataset.k = act; else b.setAttribute("aria-hidden", "true");
      c.append(s, b); pad.append(c);
    });
    pad.querySelectorAll("[data-k]").forEach(b => { b.type = "button"; b.tabIndex = -1; this.keys[b.dataset.k] = b; b.addEventListener("click", () => this.press(b.dataset.k, false)); });
    this.scr = new Screen(cv, [320, 240]);
    cv.addEventListener("keydown", e => {
      const k = { ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right", Enter: "enter", Escape: "clear", m: "mode" }[e.key] || (/^[0-9]$/.test(e.key) ? e.key : null);
      if (k && !e.metaKey && !e.ctrlKey) { e.preventDefault(); this.press(k); }
    });
  }
  tap(k) {                                      // move a key without a finger on it
    const b = this.keys[k]; if (!b) return;
    b.classList.add("down"); setTimeout(() => b.classList.remove("down"), 110);
    if (k === "enter" && !calm.matches) { this.box.classList.remove("thump"); void this.box.offsetWidth; this.box.classList.add("thump"); }
  }
  press(k, show = true) { if (show || k === "enter") this.tap(k); this.scene?.key(k); this.scr.dirty = true; }
  show(scene) {
    if (this.scene === scene) return;
    this.scene = scene; scene.calc = this; this.wipe = this.shown ? 0 : 1; this.shown = true; this.scr.dirty = true;
    this.scr.cv.setAttribute("aria-label", scene.label()); 
    if (this.scr.met) scene.meet?.();
  }
  frame(dt) {
    const s = this.scr, sc = this.scene; if (!s.seen || !sc || !s.k) return;
    if (sc.tick(dt)) s.dirty = true;
    if (this.wipe < 1) { this.wipe = calm.matches ? 1 : Math.min(1, this.wipe + dt / .28); s.dirty = true; }
    if (!s.dirty) return;
    s.dirty = false;
    if (this.wipe < 1) {                        // a new picture is drawn from the top down, as on the real screen
      const g = s.g; g.save(); g.setTransform(s.k, 0, 0, s.k, 0, 0); g.beginPath(); g.rect(0, 0, 320, 240 * this.wipe); g.clip(); s.clear(); sc.draw(s); g.restore();
    } else { s.clear(); sc.draw(s); }
  }
  say(t) { this.scr.cv.setAttribute("aria-label", t); }
}

/* ---- on the calculator: the two filmed runs ---------------------------------------------------- */
const TOPICS = [["Cylinder volume", "9 in 10", "2 min", 85], ["Circle area", "8 in 10", "2 min", 81], ["Hypotenuse", "3 in 10", "3 min", 26], ["Temperature F to C", "2 in 10", "3 min", 22],
  ["Ohm's law voltage", "2 in 10", "4 min", 21], ["Quadratic root", "1 in 10", "5 min", 12], ["Sphere volume", "1 in 10", "2 min", 11], ["Heat energy Q=MCT", "1 in 10", "4 min", 10],
  ["Average speed", "rarely", "4 min", 9], ["Temperature C to F", "rarely", "3 min", 3], ["Random program", "rarely", "16 min", null]];
const replay = {
  mode: "menu", sel: 0, seed: 81, t: 0, post: 0, shown: 0, saved: false, step: -1, home: 0, speed: 10, blink: 0,
  label() { return "Calculator screen"; },
  run() { return RUNS[this.seed]; }, total() { return RUNS.opening.length + this.run().written.length; },
  timeOf(n) { const r = this.run(), o = RUNS.opening.length; return n <= o ? r.read * n / o : r.read + (r.total - r.read) * (n - o) / (r.written.length + 1); },
  start(seed) {
    Object.assign(this, { mode: "run", sel: 0, seed, t: 0, post: 0, shown: 0, saved: false, step: -1, home: 0 });
    if (calm.matches) { this.shown = this.total(); this.t = this.run().total; this.verdict(); }
    tries(); if (this.calc) { this.calc.say("The calculator is writing a cylinder volume program."); this.calc.scr.dirty = true; }
  },
  verdict() {
    const r = this.run(); this.mode = "shown"; this.home = 4; this.calc?.say(`The program shows ${r.shown}. ` + (r.right ? "That is right." : "It should show 37.69911184."));
  },
  steps: [[1.5, s => { s.calc.tap("enter"); s.saved = true; }], [2.4, s => { s.mode = "home"; s.home = 0; }], [3, s => { s.calc.tap("2"); s.home = 1; }], [3.4, s => { s.calc.tap("enter"); s.home = 2; }],
    [3.9, s => { s.calc.tap("3"); s.home = 3; }], [4.4, s => { s.calc.tap("enter"); s.verdict(); }]],
  tick(dt) {
    if (this.mode === "run") {
      this.t += dt * this.speed; const n = this.total(), was = this.shown;
      while (this.shown < n && this.timeOf(this.shown + 1) <= this.t) this.shown++;
      if (this.shown !== was) tries(was);
      if (this.t >= this.run().total) { this.mode = "done"; this.t = this.run().total; this.post = 0; }
      return true;
    }
    if (this.mode === "done" || this.mode === "home") { this.post += dt; while (this.steps[this.step + 1]?.[0] <= this.post && this.mode !== "shown") this.steps[++this.step][1](this); return true; }
    return false;
  },
  key(k) {
    if (this.mode === "menu") {
      if (k === "up" && this.sel) this.sel--; else if (k === "down" && this.sel < 10) this.sel++; else if (k === "0") this.sel = 10; else if (/^[1-9]$/.test(k)) this.sel = +k - 1;
      else if (k === "enter") { if (!this.sel) return this.start(this.seed); this.mode = "info"; }
      this.calc.say(`CalcLM menu. ${TOPICS[this.sel][0]}, right ${TOPICS[this.sel][1]}.`);
    } else if (this.mode === "run") { if (k === "clear") this.mode = "stopped"; }
    else if (k === "mode" || k === "clear" || (k === "enter" && this.mode === "info")) { this.mode = "menu"; tries(); }
    else if ((k === "2nd" || k === "enter") && this.mode !== "done" && this.mode !== "home") this.start(k === "2nd" ? (this.seed === 81 ? 151 : 81) : this.seed);
  },
  draw(s) {
    const name = "CalcLM  ctx 256  vocab 781  fast ld2", foot = (a, b) => { s.text(0, 216, a); s.text(0, 228, b); };
    if (this.mode === "home" || this.mode === "shown") {
      const big = (x, y, t) => s.text(x, y, t, 12), r = this.run(), h = this.home;
      s.bar(" NORMAL FLOAT AUTO REAL DEGREE MP", 8, 10); big(4, 24, "CYLINDER VOLUME"); big(4, 42, "RADIUS R, HEIGHT H"); big(4, 60, "R=?" + (h ? "2" : ""));
      if (h > 1) big(4, 78, "H=?" + (h > 2 ? "3" : "")); if (h > 3) { big(4, 96, r.label); s.text(316, 114, r.shown, 12, INK, 1); }
      return;
    }
    s.box(0, 1, name.length * 8, 10, INK); s.text(0, 2, name, 8, LCD);
    if (this.mode === "menu") {
      s.text(0, 16, "What should CalcLM write? right   time");
      TOPICS.forEach(([n, r, t], i) => s.text(0, 30 + 13 * i, (this.sel === i ? ">" : " ") + (i === 10 ? "0" : i < 9 ? i + 1 : " ") + " " + n.padEnd(20) + r.padStart(8) + t.padStart(7)));
      return foot("[enter] write  [mode] settings", "[clear] quit");
    }
    if (this.mode === "info") {
      const [n, , , c] = TOPICS[this.sel]; s.text(0, 24, n); s.text(0, 54, c === null ? "Any program it likes. Most don't work." : `${c} of 100 were right in the emulator.`);
      s.text(0, 74, "There's no filmed run of this one."); return s.text(0, 228, "[mode] menu");
    }
    const toks = [...RUNS.opening, ...this.run().written], o = RUNS.opening.length; s.text(0, 12, "Cylinder volume  seed " + this.seed);
    let x = 1, row = 0; const put = [[0, 0, ":", 1]];
    for (let i = 0; i < this.shown; i++) for (const c of toks[i]) {
      if (c === "\n") { row++; x = 1; put.push([0, row, ":", i + 1 < o]); continue; }
      if (x >= 40) { row++; x = 1; }
      put.push([x++, row, c, i < o]);
    }
    const top = Math.max(0, row - 17); for (const [cx, cy, c, fed] of put) if (cy >= top) s.text(8 * cx, 24 + 10 * (cy - top), c, 8, fed ? "#6f8791" : INK);
    if (this.mode === "run" || this.mode === "stopped") s.box(8 * x, 23.5 + 10 * (row - top), 8, 9, INK);
    if (this.mode === "run") foot(this.shown < o ? `reading the topic ${this.shown}/${o}` : `tokens ${this.shown}   ${(this.shown / Math.max(this.t, .1)).toFixed(2)} tok/s`, "[clear] stop");
    else if (this.mode === "stopped") foot(`stopped: ${this.shown} tok`, "[enter] again  [mode] menu");
    else { const l = toks.length + 1; s.text(0, 204, this.saved ? "saved as prgmGEN" : `done: ${l} tok, ${(l / this.run().total).toFixed(2)} tok/s`); foot("Check: R=2, H=3 should show 37.70", "[enter] save  [2nd] retry  [mode] menu"); }
  },
};
// the squares under "both tries": full when nothing runs, and filled one by one while that try is replayed
const tries = from => {
  for (const seed of [81, 151]) {
    const live = replay.mode === "run" && replay.seed === seed, sq = $("s" + seed).querySelector(".sq").children, o = RUNS.opening.length;
    for (let i = live && from ? from : 0; i < sq.length; i++) { const on = !live || i < replay.shown; sq[i].className = on ? (i < o ? "g" : "m") + (live && from !== undefined ? " now" : "") : ""; if (live && from !== undefined && !on) break; }
  }
};

/* ---- on the calculator: the home screen -------------------------------------------------------- */
const home = {
  lines: [["2→R", "2"], ["3→H", "3"], ["πR²H", "37.69911184"]], n: 0, wait: 0, going: false,
  label() { return "The home screen. 2 stored in R, 3 stored in H, then pi R squared H gives 37.69911184."; },
  end() { return this.lines.reduce((a, l) => a + l[0].length + 1, 0); },
  meet() { if (calm.matches) this.n = this.end(); else this.going = true; this.calc.scr.dirty = true; },
  key(k) { if (k === "clear") { this.n = 0; this.going = false; } else if (k === "enter") { if (this.n >= this.end()) this.n = 0; this.going = true; } },
  tick(dt) {
    if (!this.going) return false; this.wait += dt; if (this.wait < .16) return false; this.wait = 0; this.n++;
    if (this.n >= this.end()) this.going = false; return true;
  },
  draw(s) {
    s.bar(" NORMAL FLOAT AUTO REAL DEGREE MP", 8, 10); let n = this.n, y = 20;
    for (const [t, a] of this.lines) { if (n < 0) return; s.text(4, y, t.slice(0, n), 16); if (n <= t.length) { s.box(4 + 16 * n, y - 1, 14, 16, INK); return; } s.text(316, y + 20, a, 16, INK, 1); n -= t.length + 1; y += 44; }
    s.box(4, y - 1, 14, 16, INK);
  },
};

/* ---- the pictures ------------------------------------------------------------------------------ */
const figures = [];
class Figure {
  constructor(id, height) { this.t = 0; this.scr = new Screen($(id), height); this.scr.onmeet = () => { this.go = true; if (calm.matches) this.t = 99; this.scr.dirty = true; }; this.scr.onfit = () => this.lay?.(); figures.push(this); }
  frame(dt) { const s = this.scr; if (!s.seen || !s.k) return; if (this.go && this.t < this.len) { this.t += dt; s.dirty = true; } if (this.tick?.(dt)) s.dirty = true; if (s.dirty) { s.dirty = false; s.clear(); this.draw(s); } }
}

const ti = v => String(+v.toPrecision(10));
class Solids extends Figure {
  constructor() {
    super("solids", w => w < 480 ? w * .72 : w * .46); this.len = 0; this.r = new Spring(2); this.h = new Spring(3); this.set();
    for (const id of ["rad", "hei"]) $(id).oninput = () => this.set();
  }
  set() {
    const R = this.R = +$("rad").value, H = this.H = +$("hei").value; this.r.to = R; this.h.to = H; for (const id of ["rad", "hei"]) $(id).nextElementSibling.textContent = $(id).value;
    this.scr.cv.setAttribute("aria-label", `A cylinder and a cone, both with radius ${R} and height ${H}. Cylinder ${ti(Math.PI * R * R * H)}, cone ${ti(Math.PI * R * R * H / 3)}.`);
  }
  tick(dt) { const a = this.r.step(dt), b = this.h.step(dt); return a || b; }
  draw(s) {
    const g = s.g, px = s.type(s.W < 480 ? 10.7 : 16), low = px * 4.6, U = Math.min(s.W / 19, (s.H - low - 24) / 7.2), base = s.H - low - U * 1.1, r = this.r.v * U, h = this.h.v * U, ry = r * .27, V = Math.PI * this.R ** 2 * this.H;
    g.lineWidth = 2; g.lineJoin = "round";
    const oval = (x, y, a, b, t = 0, e = Math.PI * 2, back) => g.ellipse(x, y, Math.max(0, a), Math.max(0, b), 0, t, e, back);
    const paint = (path, x, color) => { g.fillStyle = color; g.beginPath(); path(); g.globalAlpha = .16; g.fill(); g.save(); g.clip(); g.globalAlpha = .2; g.fillRect(x + r * .3, 0, s.W, s.H); g.restore(); g.globalAlpha = 1; g.strokeStyle = color; };
    let x = s.W * .27; const side = () => { g.moveTo(x - r, base - h); g.lineTo(x - r, base); oval(x, base, r, ry, Math.PI, 0, true); g.lineTo(x + r, base - h); };
    paint(() => { side(); oval(x, base - h, r, ry, 0, Math.PI, false); }, x, BLUE); g.beginPath(); side(); g.stroke(); g.beginPath(); oval(x, base - h, r, ry); g.globalAlpha = .16; g.fill(); g.globalAlpha = 1; g.stroke();
    x = s.W * .73; const cone = () => { g.moveTo(x, base - h); g.lineTo(x - r, base); oval(x, base, r, ry, Math.PI, 0, true); g.closePath(); };
    paint(cone, x, RED); g.beginPath(); cone(); g.stroke();
    [["πR²H", V, .27, BLUE], ["πR²H/3", V / 3, .73, RED]].forEach(([f, v, at, c]) => { s.text(s.W * at, s.H - low + px * .7, f, px, SOFT, .5); s.text(s.W * at, s.H - low + px * 2.3, ti(v), px, c, .5); });
  }
}

const FORMULAS = [["Cylinder", "volume", 85], ["Circle", "area", 81], ["Hypotenuse", "", 26], ["Fahrenheit", "to Celsius", 22], ["Ohm's", "law", 21], ["Quadratic", "root", 12], ["Sphere", "volume", 11], ["Heat", "energy", 10], ["Average", "speed", 9], ["Celsius to", "Fahrenheit", 3]];
class Many extends Figure {
  constructor() { super("many", w => w < 560 ? w * 1.3 + 200 : w * .76); this.len = 2.4; }
  lay() {
    const s = this.scr, small = s.W < 560, bc = small ? 2 : 5, br = 10 / bc, pad = small ? 14 : 24, gap = small ? 16 : 22, cw = (s.W - 2 * pad + gap) / bc, ch = (s.H - 2 * pad + gap) / br; this.px = small ? 14 : 15; this.num = s.type(24);
    const bk = small ? 20 : 10, lh = this.lh = this.num + this.px * 3.1, c = this.c = Math.min((cw - gap) / bk, (ch - gap - lh) / (100 / bk)); this.bk = bk;
    this.at = FORMULAS.map((_, i) => [pad + (i % bc) * cw, pad + (i / bc | 0) * ch]); void c;
  }
  draw(s) {
    const { c, bk, px, num, lh } = this;
    FORMULAS.forEach(([a, b, n], f) => {
      const [x, y] = this.at[f]; s.text(x, y, String(n), num); s.plain(x, y + num + px * .4, a, px, INK); s.plain(x, y + num + px * 1.55, b, px, INK);
      for (let i = 0; i < 100; i++) { const on = i < n && this.t > .3 + f * .08 + i * .009, k = this.t - .3 - f * .08 - i * .009, z = c * .8 * (on ? 1 + .5 * Math.exp(-k * 9) * Math.cos(k * 22) : 1); s.box(x + (i % bk + .5) * c - z / 2, y + lh + ((i / bk | 0) + .5) * c - z / 2, z, z, on ? BLUE : PALE); }
    });
  }
}
class Fresh extends Figure {
  constructor() { super("fresh", w => w < 560 ? w * .95 : w * .5); this.len = 2.2; }
  lay() {                                       // 32,000 dots, drawn once; which 78 are blue is random
    const s = this.scr, pad = s.W < 560 ? 12 : 20, n = Math.round(Math.sqrt(32000 * (s.W - 2 * pad) / (s.H - 2 * pad))), m = this.m = (s.W - 2 * pad) / n, rows = Math.ceil(32000 / n), y0 = (s.H - rows * m) / 2, off = this.off = document.createElement("canvas");
    off.width = s.cv.width; off.height = s.cv.height; const g = off.getContext("2d"); g.scale(s.k, s.k); g.fillStyle = PALE; for (let i = 0; i < 32000; i++) g.fillRect(pad + (i % n) * m, y0 + (i / n | 0) * m, m * .7, m * .7);
    this.lit = Array.from({ length: 78 }, (_, i) => { const j = Math.floor(hash(i, 23) * 32000); return [pad + (j % n + .35) * m, y0 + ((j / n | 0) + .35) * m, hash(i, 5)]; });
  }
  draw(s) {
    const g = s.g, u = Math.max(this.m * 1.9, 5); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(this.off, 0, 0); g.setTransform(s.k, 0, 0, s.k, 0, 0);
    for (const [x, y, d] of this.lit) { const e = ease((this.t - .4 - d) / .6); s.box(x - u * e / 2, y - u * e / 2, u * e, u * e, BLUE); }
  }
}

/* ---- five weights, and the table their byte looks up ------------------------------------------- */
const sums = () => {
  const xs = [3, 7, 2, 5, 4], ws = [1, -1, 0, 1, -1], sign = v => v > 0 ? "+" + v : v < 0 ? "−" + -v : "0", name = t => el("small", "", t), plain = v => sign(v).replace("+", "");
  const row = () => xs.map((_, i) => { const b = el("button", "wt"); b.type = "button"; b.onclick = () => { ws[i] = ws[i] === 1 ? -1 : ws[i] + 1; put(); }; return b; }), a = row(), b = row();
  const outs = xs.map(() => el("span")), total = el("output"), foot = el("div", "total"), byte = el("output"), rows = el("div", "rows"), five = el("div", "five"), keys = el("div");
  const at = n => xs.reduce((s, x, i) => s + x * (Math.floor(n / 3 ** i) % 3 - 1), 0);          // the sum in row n of the table
  const put = () => {
    ws.forEach((w, i) => { for (const r of [a, b]) { r[i].dataset.w = w; r[i].textContent = sign(w); r[i].setAttribute("aria-label", `Input ${xs[i]}, weight ${sign(w)}`); } outs[i].textContent = w ? sign(w * xs[i]) : "skip"; outs[i].className = w ? "" : "skip"; });
    const n = ws.reduce((s, w, i) => s + (w + 1) * 3 ** i, 0), top = clamp(n - 2, 0, 238); total.textContent = plain(at(n)); byte.textContent = "byte " + n;
    const line = (l, r, cls) => { const d = el("div", cls); d.append(el("span", "", l), el("span", "", r)); return d; };
    rows.replaceChildren(line("byte", "sum", "cap"), ...Array.from({ length: 5 }, (_, i) => line(String(top + i), plain(at(top + i)), top + i === n ? "on" : "")));
  };
  foot.append(name("sum"), total); $("sum").append(name("inputs"), ...xs.map(x => el("span", "", String(x))), name("weights"), ...a, name("result"), ...outs, foot);
  keys.append(...b); five.append(keys, byte); $("look").append(five, rows); put();
};

/* ---- put it together --------------------------------------------------------------------------- */
document.querySelectorAll("[data-g]").forEach(d => d.append(...Array.from({ length: +d.dataset.g + +d.dataset.m }, (_, i) => el("i", i < +d.dataset.g ? "g" : "m"))));
$("wall").append(...Array.from({ length: 150 }, (_, i) => { const s = el("i"); s.style.setProperty("--i", i); return s; }));
const meet = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) { e.target.classList.add("met"); meet.unobserve(e.target); } }, { threshold: .5 }); meet.observe($("wall")); meet.observe($("moves"));
document.querySelectorAll("[data-calc]").forEach(r => { calcs[r.dataset.calc] = new Calc(r); });
const main = calcs.main; main.show(replay); calcs.home.show(home);
for (const c of Object.values(calcs)) c.scr.onmeet = () => c.scene.meet?.();
new Solids(); new Many(); new Fresh(); sums();

const play = seed => { main.tap("enter"); replay.start(seed); };
let part = 81;                                  // beside the words about the second try, the calculator runs the second try
const follow = () => { if (narrow.matches || !ready) return; const now = $("second").getBoundingClientRect().top < innerHeight * .5 ? 151 : 81; if (now !== part) { part = now; if (replay.seed !== now) play(now); } };
let ready = false; addEventListener("scroll", follow, { passive: true });
for (const seed of [81, 151]) $("s" + seed).onclick = () => { play(seed); if (narrow.matches) main.root.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" }); };
$("real").onclick = () => { const slow = replay.speed > 1; replay.speed = slow ? 1 : 10; $("real").textContent = slow ? "Speed it up again" : "Watch it at real speed"; if (replay.mode !== "run") play(replay.seed); };
let last = 0;
const frame = now => { const dt = Math.min(.05, (now - last) / 1000); last = now; for (const c of Object.values(calcs)) c.frame(dt); for (const f of figures) f.frame(dt); requestAnimationFrame(frame); };
Promise.all([document.fonts.load('16px "CalcLM Screen"'), document.fonts.load('600 16px "Funnel Sans"'), document.fonts.load('600 16px "Funnel Display"')]).finally(() => {
  screens.forEach(s => s.fit()); last = performance.now(); requestAnimationFrame(frame);
  const go = () => { ready = true; if (replay.mode === "menu") play(81); follow(); }; if (calm.matches) go(); else setTimeout(go, 1500);
});
window.__calclm = { replay, home, figures, calcs };
})();
