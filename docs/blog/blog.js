/* The CalcLM post: a drawn calculator that replays two filmed runs beside the words, and pictures
   drawn like its screen. No libraries. The replays read their text and times from runs.js. */
(() => {
"use strict";
const $ = id => document.getElementById(id), RUNS = window.CALCLM_RUNS;
const calm = matchMedia("(prefers-reduced-motion: reduce)"), loose = matchMedia("(max-width: 700px) and (max-height: 599px)");   // loose: the calculator scrolls away with the page
if (!calm.matches) document.documentElement.classList.add("go");
const INK = "#10191b", SOFT = "#4d626b", PALE = "#a9bfca", LCD = "#d9eaf2", FED = "#6f8791", BLUE = "#1746c4", RED = "#c01f1f";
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

/* frames are only asked for while something on the page is moving */
let raf = 0, last = 0;
const wake = () => { if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); } };

/* ---- a screen: a canvas drawn in the calculator's own type ------------------------------------ */
const screens = [];
class Screen {
  constructor(cv, size) {                       // size: [320, 240] for a calculator, or width => height
    this.cv = cv; this.g = cv.getContext("2d"); this.size = size; this.seen = false; this.dirty = true; screens.push(this);
    new ResizeObserver(() => this.fit()).observe(cv);
    new IntersectionObserver(es => { const on = es[es.length - 1].isIntersecting; if (on && !this.seen) this.dirty = true; this.seen = on; }).observe(cv);
    new IntersectionObserver(es => { if (es.some(e => e.isIntersecting) && !this.met) { this.met = true; this.onmeet?.(); } }, { threshold: .45 }).observe(cv);
  }
  set dirty(v) { this.stale = v; if (v) wake(); }
  get dirty() { return this.stale; }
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
const PUTS = { "X,T,θ,n": "X", "^": "^", "x²": "²", "(": "(", ")": ")", "÷": "/", "×": "*", "−": "−", "+": "+", ".": ".", "(−)": "⁻", "sto→": "→", "x⁻¹": "^⁻1", sin: "sin(", cos: "cos(", tan: "tan(", log: "log(", ln: "ln(" }, SECOND = { "^": "π", "x²": "√(", "(−)": "Ans" };
const calcs = {}, WORKS = new Set(["alpha", "del", "X,T,θ,n", "math", "apps", "prgm", "x⁻¹", "sin", "cos", "tan", "^", "x²", ",", "(", ")", "÷", "log", "×", "ln", "−", "sto→", "+", ".", "(−)"]);
class Calc {
  constructor(root, works) {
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
      const [name, second, alpha, cls = "", act] = k, c = el("div", "cell " + cls + low + (name in SECOND ? " two" : "")), s = el("small");
      s.setAttribute("aria-hidden", "true"); s.append(el("span", "", second), el("b", "", alpha));
      const can = act || (works && WORKS.has(name) ? name : ""), b = el(can ? "button" : "span", "key", name); if (can) b.dataset.k = can; else b.setAttribute("aria-hidden", "true");
      c.append(s, b); pad.append(c);
    });
    pad.querySelectorAll("[data-k]").forEach(b => { b.type = "button"; b.tabIndex = -1; this.keys[b.dataset.k] = b; b.addEventListener("click", () => this.press(b.dataset.k, false)); });
    this.scr = new Screen(cv, [320, 240]);
    cv.addEventListener("keydown", e => {
      if (this.scene?.typed?.(e)) { e.preventDefault(); return; }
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
    const s = this.scr, sc = this.scene; if (!s.seen || !sc || !s.k) return false;
    const busy = !sc.peek && sc.tick(dt); if (busy) s.stale = true;
    if (this.wipe < 1) { this.wipe = calm.matches ? 1 : Math.min(1, this.wipe + dt / .28); s.stale = true; }
    if (!s.stale) return false;
    s.stale = false;
    if (this.wipe < 1) {                        // a new picture is drawn from the top down, as on the real screen
      const g = s.g; g.save(); g.setTransform(s.k, 0, 0, s.k, 0, 0); g.beginPath(); g.rect(0, 0, 320, 240 * this.wipe); g.clip(); s.clear(); sc.draw(s); g.restore();
    } else { s.clear(); sc.draw(s); }
    return busy || this.wipe < 1;
  }
  say(t) { this.scr.cv.setAttribute("aria-label", t); }
}

/* ---- on the calculator: the two filmed runs ---------------------------------------------------- */
const TOPICS = [["Cylinder volume", "9 in 10", "2 min", 85], ["Circle area", "8 in 10", "2 min", 81], ["Hypotenuse", "3 in 10", "3 min", 26], ["Temperature F to C", "2 in 10", "3 min", 22],
  ["Ohm's law voltage", "2 in 10", "4 min", 21], ["Quadratic root", "1 in 10", "5 min", 12], ["Sphere volume", "1 in 10", "2 min", 11], ["Heat energy Q=MCT", "1 in 10", "4 min", 10],
  ["Average speed", "rarely", "4 min", 9], ["Temperature C to F", "rarely", "3 min", 3], ["Random program", "rarely", "16 min", null]];
const NAME = "CalcLM  ctx 256  vocab 781  fast ld2";
const replay = {
  mode: "menu", sel: 0, seed: 81, t: 0, post: 0, shown: 0, saved: false, step: -1, home: 0, speed: 15, peek: null,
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
  look(peek) { this.peek = peek; if (this.calc) this.calc.scr.dirty = true; },      // hold the run and show what a word in the text names
  steps: [[.7, s => { s.calc.tap("enter"); s.saved = true; }], [1.2, s => { s.mode = "home"; s.home = 0; }], [1.6, s => { s.calc.tap("2"); s.home = 1; }], [1.9, s => { s.calc.tap("enter"); s.home = 2; }],
    [2.3, s => { s.calc.tap("3"); s.home = 3; }], [2.7, s => { s.calc.tap("enter"); s.verdict(); }]],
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
  // the program so far; paint(token, typed by the calculator?) gives a color and a background. Returns where the cursor goes
  list(s, seed, shown, paint) {
    const toks = [...RUNS.opening, ...RUNS[seed].written], o = RUNS.opening.length, put = [[0, 0, ":", FED]]; let x = 1, row = 0;
    s.text(0, 12, "Cylinder volume  seed " + seed);
    for (let i = 0; i < shown; i++) for (const c of toks[i]) {
      if (c === "\n") { row++; x = 1; put.push([0, row, ":", i + 1 < o ? FED : INK]); continue; }
      if (x >= 40) { row++; x = 1; }
      put.push([x++, row, c, ...paint(i, i < o)]);
    }
    const top = Math.max(0, row - 17), at = y => 24 + 10 * (y - top);
    for (const [cx, cy, c, color, back] of put) if (cy >= top) { if (back) s.box(8 * cx, at(cy) - 1, 8, 10, back); s.text(8 * cx, at(cy), c, 8, color); }
    return [8 * x, at(row)];
  },
  answer(s, r, h) {
    const big = (x, y, t) => s.text(x, y, t, 12);
    s.bar(" NORMAL FLOAT AUTO REAL DEGREE MP", 8, 10); big(4, 24, "CYLINDER VOLUME"); big(4, 42, "RADIUS R, HEIGHT H"); big(4, 60, "R=?" + (h ? "2" : ""));
    if (h > 1) big(4, 78, "H=?" + (h > 2 ? "3" : "")); if (h > 3) { big(4, 96, r.label); s.text(316, 114, r.shown, 12, INK, 1); }
  },
  point(s, { show, seed = this.seed, at }) {
    if (show === "answer") { this.answer(s, RUNS[seed], 4); const w = 12 * RUNS[seed].shown.length; s.box(314 - w, 111, w + 6, 17, INK); return s.text(316, 114, RUNS[seed].shown, 12, LCD, 1); }
    const o = RUNS.opening.length, n = o + RUNS[seed].written.length, foot = t => s.text(0, 138, t);
    s.box(0, 1, NAME.length * 8, 10, INK); s.text(0, 2, NAME, 8, LCD);
    if (at !== undefined) { this.list(s, seed, at + 1, (i, fed) => i === at ? [LCD, INK] : [fed ? FED : INK]); return foot(`token ${at + 1}, from the ${at < o ? "calculator" : "model"}`); }
    if (show === "tokens") { this.list(s, seed, n, i => [INK, i % 2 ? "#c9dde7" : "#86abbd"]); return foot("one block for each token"); }
    this.list(s, seed, n, (i, fed) => fed === (show === "given") ? [LCD, INK] : [FED]);
    foot(show === "given" ? `${o} tokens from the calculator` : `${n - o} tokens from the model`);
  },
  draw(s) {
    if (this.peek) return this.point(s, this.peek);
    const foot = (a, b) => { s.text(0, 216, a); s.text(0, 228, b); };
    if (this.mode === "home" || this.mode === "shown") return this.answer(s, this.run(), this.home);
    s.box(0, 1, NAME.length * 8, 10, INK); s.text(0, 2, NAME, 8, LCD);
    if (this.mode === "menu") {
      s.text(0, 16, "What should CalcLM write? right   time");
      TOPICS.forEach(([n, r, t], i) => s.text(0, 30 + 13 * i, (this.sel === i ? ">" : " ") + (i === 10 ? "0" : i < 9 ? i + 1 : " ") + " " + n.padEnd(20) + r.padStart(8) + t.padStart(7)));
      return foot("[enter] write  [mode] settings", "[clear] quit");
    }
    if (this.mode === "info") {
      const [n, , , c] = TOPICS[this.sel]; s.text(0, 24, n); s.text(0, 54, c === null ? "Any program it likes. Most don't work." : `${c} of 100 were right in the emulator.`);
      s.text(0, 74, "There's no filmed run of this one."); return s.text(0, 228, "[mode] menu");
    }
    const o = RUNS.opening.length, l = this.total() + 1, [x, y] = this.list(s, this.seed, this.shown, (i, fed) => [fed ? FED : INK]);
    if (this.mode === "run" || this.mode === "stopped") s.box(x, y - .5, 8, 9, INK);
    if (this.mode === "run") foot(this.shown < o ? `reading the topic ${this.shown}/${o}` : `tokens ${this.shown}   ${(this.shown / Math.max(this.t, .1)).toFixed(2)} tok/s`, "[clear] stop");
    else if (this.mode === "stopped") foot(`stopped: ${this.shown} tok`, "[enter] again  [mode] menu");
    else { s.text(0, 204, this.saved ? "saved as prgmGEN" : `done: ${l} tok, ${(l / this.run().total).toFixed(2)} tok/s`); foot("Check: R=2, H=3 should show 37.70", "[enter] save  [2nd] retry  [mode] menu"); }
  },
};
// the squares under "both tries": full when nothing runs, and filled one by one while that try is replayed
const tries = from => {
  for (const seed of [81, 151]) {
    const live = replay.mode === "run" && replay.seed === seed, sq = $("s" + seed).querySelector(".sq").children, o = RUNS.opening.length;
    for (let i = live && from ? from : 0; i < sq.length; i++) { const on = !live || i < replay.shown; sq[i].className = on ? (i < o ? "g" : "m") + (live && from !== undefined ? " now" : "") : ""; if (live && from !== undefined && !on) break; }
  }
};

/* ---- on the calculator: a home screen that works ----------------------------------------------- */
const ti = v => { const a = Math.abs(v); if (!a) return "0"; const t = a >= 1e10 || a < 1e-3 ? v.toExponential(9).replace(/\.?0+e/, "e").replace("e+", "E").replace("e-", "E⁻") : String(+v.toPrecision(10)).replace(/^(-?)0\./, "$1."); return t.replace("-", "⁻"); };
const turn = f => v => +f(v * Math.PI / 180).toFixed(14), FUNCS = { sin: turn(Math.sin), cos: turn(Math.cos), tan: v => turn(Math.cos)(v) ? turn(Math.sin)(v) / turn(Math.cos)(v) : NaN, log: Math.log10, ln: Math.log };
// TI order: implied and written multiplication are equal, powers bind tighter than a leading minus
const work = (text, vars) => {
  let i = 0; const bad = (m = "SYNTAX") => { throw new Error(m); }, real = v => Number.isFinite(v) ? v : bad("DOMAIN");
  const sum = () => { let v = product(); while (text[i] === "+" || text[i] === "−") v = text[i++] === "+" ? v + product() : v - product(); return v; };
  const product = () => { let v = signed(); while (i < text.length && !"+−)→".includes(text[i])) { if (text[i] === "/") { i++; const d = signed(); if (!d) bad("DIVIDE BY 0"); v /= d; } else { if (text[i] === "*") i++; v *= signed(); } } return v; };
  const signed = () => { if (text[i] === "⁻") { i++; return -signed(); } return power(); };
  const power = () => { let v = atom(); for (;;) { if (text[i] === "²") { i++; v *= v; } else if (text[i] === "^") { i++; let m = 1; while (text[i] === "⁻") { i++; m = -m; } v = real(v ** (m * atom())); } else return v; } };
  const atom = () => {
    const c = text[i]; if (c === undefined) bad();
    if (/[\d.]/.test(c)) { const m = /^(\d+\.?\d*|\.\d+)/.exec(text.slice(i)); if (!m) bad(); i += m[0].length; if (text[i] === ".") bad(); return +m[0]; }
    if (c === "π") { i++; return Math.PI; }
    if (text.startsWith("Ans", i)) { i += 3; return vars.Ans ?? 0; }
    if (c === "(" || c === "√") { i += c === "√" ? 2 : 1; const v = sum(); if (text[i] === ")") i++; else if (i < text.length) bad(); return c === "√" ? real(Math.sqrt(v)) : v; }
    const f = /^(sin|cos|tan|log|ln)\(/.exec(text.slice(i));                         // angles are in degrees, as the bar on the screen says
    if (f) { i += f[0].length; const v = sum(); if (text[i] === ")") i++; else if (i < text.length) bad(); return real(FUNCS[f[1]](v)); }
    if (/[A-Zθ]/.test(c)) { i++; return vars[c] ?? 0; }
    return bad();
  };
  const v = real(sum()); let to = null; if (text[i] === "→") { to = text[i + 1]; if (!/^[A-Zθ]$/.test(to || "")) bad(); i += 2; } if (i < text.length) bad();
  if (to) vars[to] = v; vars.Ans = v; return v;
};
const home = {
  demo: ["2→R", "3→H", "πR²H"], step: 0, line: "", past: [], vars: {}, shift: "", wait: 0, going: false,
  label() { return "A working calculator. Type a sum and press Enter. 2 is stored in R and 3 in H, and pi R squared H gives 37.69911184."; },
  meet() { this.going = true; if (calm.matches) while (this.going) this.play(); this.calc.scr.dirty = true; },
  play() {                                      // types three lines by itself, and stops as soon as somebody uses it
    const t = this.demo[this.step]; if (!t) { this.going = false; return; }
    if (this.line.length < t.length) this.line += t[this.line.length]; else { this.step++; this.enter(); if (this.step === this.demo.length) this.going = false; }
  },
  enter() {
    if (!this.line) return; let out; try { out = ti(work(this.line, this.vars)); } catch (e) { out = "ERR:" + e.message; }
    this.past.push([this.line, out]); this.past = this.past.slice(-8); this.line = ""; if (!this.going) this.calc.say(`${this.past.at(-1)[0]} gives ${out}`);
  },
  put(t) { if (!this.line && /^[+−*/²^→]/.test(t)) t = "Ans" + t; if (this.line.length + t.length <= 57) this.line += t; },
  turn(k) { this.shift = this.shift === k ? "" : k; if (this.shift) this.calc.root.dataset.shift = this.shift; else delete this.calc.root.dataset.shift; },
  key(k) {
    if (this.going) { this.going = false; if (this.step < this.demo.length) this.line = ""; Object.assign(this.vars, { R: this.vars.R ?? 2, H: this.vars.H ?? 3 }); }
    if (k === "2nd" || k === "alpha") return this.turn(k);
    const s = this.shift, label = KEYS.find(x => Array.isArray(x) && (x[4] || x[0]) === k); if (s) this.turn(s);
    if (s === "alpha" && /^[A-Zθ]$/.test(label?.[2] || "")) return this.put(label[2]);
    if (s === "2nd") { if (SECOND[k]) this.put(SECOND[k]); return; }
    if (k === "enter") this.enter(); else if (k === "clear") { if (this.line) this.line = ""; else this.past = []; } else if (k === "del") this.line = this.line.replace(/(Ans|[a-z]+\(|√\(|.)$/, "");
    else if (/^\d$/.test(k)) this.put(k); else if (PUTS[k]) this.put(PUTS[k]);
  },
  typed(e) {                                    // from a real keyboard
    if (e.metaKey || e.ctrlKey || e.altKey) return false;
    const t = { "*": "*", "/": "/", "-": "−", "+": "+", "^": "^", "(": "(", ")": ")", ".": ".", p: "π" }[e.key] || (/^[a-z]$/.test(e.key) && e.key !== "p" ? e.key.toUpperCase() : null);
    if (e.key === "Backspace") this.key("del"); else if (t) { if (this.going) this.key("clear"); this.put(t); } else return false;
    this.calc.scr.dirty = true; return true;
  },
  tick(dt) { if (!this.going) return false; this.wait += dt; if (this.wait >= .16) { this.wait = 0; this.play(); } return true; },
  draw(s) {
    s.bar(" NORMAL FLOAT AUTO REAL DEGREE MP", 8, 10); const rows = [], wrap = t => { for (let i = 0; i < Math.max(1, t.length); i += 19) rows.push([t.slice(i, i + 19), 0]); };
    for (const [t, a] of this.past) { wrap(t); rows.push([a, 1]); }
    wrap(this.line); const cut = Math.max(0, rows.length - 10); rows.slice(cut).forEach(([t, a], i) => s.text(a ? 316 : 4, 20 + 22 * i, t, 16, INK, a));
    s.box(4 + 16 * rows.at(-1)[0].length, 19 + 22 * (rows.length - cut - 1), 14, 16, INK);
  },
};

/* ---- the pictures ------------------------------------------------------------------------------ */
const figures = [];
class Figure {
  constructor(id, height) { this.t = 0; this.scr = new Screen($(id), height); this.scr.onmeet = () => { this.go = true; if (calm.matches) this.t = 99; this.scr.dirty = true; }; this.scr.onfit = () => this.lay?.(); figures.push(this); }
  frame(dt) {
    const s = this.scr; if (!s.seen || !s.k) return false;
    const busy = [this.go && this.t < this.len, this.tick?.(dt)].some(Boolean); if (this.go && this.t < this.len) this.t += dt;
    if (busy || s.stale) { s.stale = false; s.clear(); this.draw(s); }
    return busy;
  }
}

const TOP = { rad: 4, hei: 5 }, num = v => String(+v.toPrecision(10));
class Solids extends Figure {
  constructor() {
    super("solids", w => w < 480 ? w * .72 : w * .46); this.len = 0; this.n = { rad: 2, hei: 3 }; this.r = new Spring(2); this.h = new Spring(3); this.fill = new Spring(0);
    document.querySelectorAll(".num").forEach(e => this.grip(e)); this.set("rad", 2);
    const cv = this.scr.cv; let from = null;                                          // a mouse can also pull the shapes themselves
    cv.addEventListener("pointerdown", e => { if (e.pointerType === "touch") return; cv.setPointerCapture(e.pointerId); const x = e.offsetX / cv.clientWidth; from = { x: e.clientX, y: e.clientY, side: (x < .5 ? x > .27 : x > .73) ? 1 : -1, ...this.n }; });
    cv.addEventListener("pointermove", e => { if (from) { this.set("rad", from.rad + from.side * (e.clientX - from.x) / this.U); this.set("hei", from.hei - (e.clientY - from.y) / this.U); } });
    for (const t of ["pointerup", "pointercancel"]) cv.addEventListener(t, () => { from = null; });
  }
  grip(e) {                                     // a number in the text: drag it, press it, or use the arrow keys
    const k = e.dataset.n; let from = null; e.tabIndex = 0;
    for (const [a, v] of [["role", "slider"], ["aria-label", k === "rad" ? "Radius" : "Height"], ["aria-valuemin", 1], ["aria-valuemax", TOP[k]]]) e.setAttribute(a, v);
    e.addEventListener("pointerdown", v => { e.setPointerCapture(v.pointerId); from = { x: v.clientX, n: this.n[k], far: 0 }; });
    e.addEventListener("pointermove", v => { if (!from) return; const d = v.clientX - from.x; from.far = Math.max(from.far, Math.abs(d)); if (from.far > 4) this.set(k, from.n + d / 28); });
    e.addEventListener("pointerup", () => { if (from && from.far <= 4) this.set(k, this.n[k] >= TOP[k] ? 1 : Math.floor(this.n[k]) + 1); from = null; }); e.addEventListener("pointercancel", () => { from = null; });
    e.addEventListener("keydown", v => { const d = { ArrowRight: .5, ArrowUp: .5, ArrowLeft: -.5, ArrowDown: -.5, Home: -9, End: 9 }[v.key]; if (d) { v.preventDefault(); this.set(k, this.n[k] + d); } });
  }
  set(k, v) {
    this.n[k] = clamp(Math.round(v * 2) / 2, 1, TOP[k]); const { rad: R, hei: H } = this.n; this.r.to = R; this.h.to = H; this.scr.dirty = true;
    document.querySelectorAll(".num").forEach(e => { const n = this.n[e.dataset.n]; e.textContent = n; e.setAttribute("aria-valuenow", n); });
    this.scr.cv.setAttribute("aria-label", `A cylinder and a cone, both with radius ${R} and height ${H}. Cylinder ${num(Math.PI * R * R * H)}, cone ${num(Math.PI * R * R * H / 3)}.`);
  }
  tick(dt) { return [this.r, this.h, this.fill].map(s => s.step(dt)).some(Boolean); }
  draw(s) {
    const g = s.g, px = s.type(s.W < 330 ? 8 : s.W < 480 ? 10.7 : 16), low = px * 4.6, U = this.U = Math.min(s.W / 19, (s.H - low - 24) / 7.2), base = s.H - low - U * 1.1, r = this.r.v * U, h = this.h.v * U, ry = r * .27, V = Math.PI * this.n.rad ** 2 * this.n.hei, f = clamp(this.fill.v, 0, 1.1);
    g.lineWidth = 2; g.lineJoin = "round";
    const oval = (x, y, a, b, t = 0, e = Math.PI * 2, back) => g.ellipse(x, y, Math.max(0, a), Math.max(0, b), 0, t, e, back);
    const paint = (path, x, color, k = 1) => { g.fillStyle = color; g.beginPath(); path(); g.globalAlpha = .16 * k; g.fill(); g.save(); g.clip(); g.globalAlpha = .2 * k; g.fillRect(x + r * .3, 0, s.W, s.H); g.restore(); g.globalAlpha = 1; g.strokeStyle = color; };
    let x = s.W * .27; const side = () => { g.moveTo(x - r, base - h); g.lineTo(x - r, base); oval(x, base, r, ry, Math.PI, 0, true); g.lineTo(x + r, base - h); };
    if (f > .01) {                              // the cone's volume, poured into the cylinder: it reaches a third of the way up
      const up = h / 3 * f; g.fillStyle = RED; g.beginPath(); g.moveTo(x - r, base - up); g.lineTo(x - r, base); oval(x, base, r, ry, Math.PI, 0, true); g.lineTo(x + r, base - up); oval(x, base - up, r, ry, 0, Math.PI, false); g.globalAlpha = .75; g.fill();
      g.beginPath(); oval(x, base - up, r, ry); g.fillStyle = "#e2726f"; g.globalAlpha = 1; g.fill();
    }
    paint(() => { side(); oval(x, base - h, r, ry, 0, Math.PI, false); }, x, BLUE, 1 - f * .5); g.beginPath(); side(); g.stroke(); g.beginPath(); oval(x, base - h, r, ry); g.globalAlpha = .16; g.fill(); g.globalAlpha = 1; g.stroke();
    x = s.W * .73; const cone = () => { g.moveTo(x, base - h); g.lineTo(x - r, base); oval(x, base, r, ry, Math.PI, 0, true); g.closePath(); };
    paint(cone, x, RED, clamp(1 - f, 0, 1)); g.beginPath(); cone(); g.stroke();
    [["πR²H", V, .27, BLUE], ["πR²H/3", V / 3, .73, RED]].forEach(([f, v, at, c]) => { s.text(s.W * at, s.H - low + px * .7, f, px, SOFT, .5); s.text(s.W * at, s.H - low + px * 2.3, num(v), px, c, .5); });
  }
}

const FORMULAS = [["Cylinder", "volume", 85], ["Circle", "area", 81], ["Hypotenuse", "", 26], ["Fahrenheit", "to Celsius", 22], ["Ohm's", "law", 21], ["Quadratic", "root", 12], ["Sphere", "volume", 11], ["Heat", "energy", 10], ["Average", "speed", 9], ["Celsius to", "Fahrenheit", 3]];
class Many extends Figure {
  constructor() { super("many", w => w < 560 ? w * 1.3 + 200 : w * .6); this.len = 2.4; this.all = new Spring(0); this.pair = new Spring(0); }
  tick(dt) { return [this.all, this.pair].map(s => s.step(dt)).some(Boolean); }
  lay() {
    const s = this.scr, small = s.W < 560, bc = small ? 2 : 5, br = 10 / bc, pad = small ? 14 : 28, gap = small ? 16 : 28, cw = (s.W - 2 * pad + gap) / bc, ch = (s.H - 2 * pad + gap) / br; this.px = small ? 14 : 16; this.num = s.type(24);
    const bk = small ? 20 : 10, lh = this.num + this.px * 3.1, c = this.c = Math.min((cw - gap) / bk, (ch - gap - lh) / (100 / bk)), off = (cw - gap - c * bk) / 2;
    this.at = FORMULAS.map((_, i) => [pad + off + (i % bc) * cw, pad + (i / bc | 0) * ch]);
    // the same 1,000 squares in one block, the right ones first
    const cols = small ? 25 : 50, rows = 1000 / cols, d = this.d = Math.min((s.W - 2 * pad) / cols, (s.H - 2 * pad - lh) / rows), x0 = this.x0 = (s.W - d * cols) / 2, y0 = this.y0 = (s.H - d * rows - lh) / 2 + lh;
    this.sq = []; let on = 0, not = 280;
    FORMULAS.forEach(([, , n], f) => { for (let i = 0; i < 100; i++) { const j = i < n ? on++ : not++; this.sq.push([f, i, this.at[f][0] + (i % bk + .5) * c, this.at[f][1] + lh + ((i / bk | 0) + .5) * c, x0 + (small ? j % cols + .5 : (j / rows | 0) + .5) * d, y0 + (small ? (j / cols | 0) + .5 : j % rows + .5) * d]); } });
  }
  draw(s) {
    const { c, d, px, num } = this, g = s.g, all = clamp(this.all.v, 0, 1), dim = f => f > 1 ? 1 - .8 * clamp(this.pair.v, 0, 1) : 1;
    FORMULAS.forEach(([a, b, n], f) => { const [x, y] = this.at[f]; g.globalAlpha = clamp(1 - all * 3, 0, 1) * dim(f); s.text(x, y, String(n), num); s.plain(x, y + num + px * .4, a, px, INK); s.plain(x, y + num + px * 1.55, b, px, INK); });
    if (all > .6) { const y = this.y0 - num - px * 2; g.globalAlpha = clamp(all * 3 - 2, 0, 1); s.text(this.x0, y, "280 of 1,000", num); s.plain(this.x0, y + num + px * .4, "right, all ten formulas together", px, INK); }
    for (const [f, i, x, y, X, Y] of this.sq) {
      const n = FORMULAS[f][2], k = this.t - .3 - f * .08 - i * .009, on = i < n && k > 0, m = clamp(all * 1.4 - .4 * f / 9, 0, 1), z = mix(c, d, m) * .8 * (on ? 1 + .5 * Math.exp(-k * 9) * Math.cos(k * 22) : 1);
      g.globalAlpha = dim(f); s.box(mix(x, X, m) - z / 2, mix(y, Y, m) - z / 2, z, z, on ? BLUE : PALE);
    }
    g.globalAlpha = 1;
  }
}
class Fresh extends Figure {
  constructor() { super("fresh", w => w < 560 ? w * 1.15 : Math.min(w * .36, 620)); this.len = 2.6; this.flood = new Spring(0); }
  tick(dt) { return this.flood.step(dt); }
  lay() {                                       // 32,000 dots, drawn once; which ones are blue is random
    const s = this.scr, pad = s.W < 560 ? 12 : 20, n = Math.round(Math.sqrt(32000 * (s.W - 2 * pad) / (s.H - 2 * pad))), m = this.m = (s.W - 2 * pad) / n, rows = Math.ceil(32000 / n), y0 = (s.H - rows * m) / 2;
    const deck = Array.from({ length: 32000 }, (_, i) => i); for (let i = 0; i < 8960; i++) { const j = i + Math.floor(hash(i, 23) * (32000 - i)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
    const sheet = (cells, color) => { const off = document.createElement("canvas"); off.width = s.cv.width; off.height = s.cv.height; const g = off.getContext("2d"); g.scale(s.k, s.k); g.fillStyle = color; for (const j of cells) g.fillRect(pad + (j % n) * m, y0 + (j / n | 0) * m, m * .7, m * .7); return off; };
    this.grid = { pad, y0, n, rows }; this.off = sheet(deck, PALE); this.wet = sheet(deck.slice(0, 8960), BLUE);
    this.lit = deck.slice(0, 78).map((j, i) => [pad + (j % n + .35) * m, y0 + ((j / n | 0) + .35) * m, hash(i, 5)]);
    this.near = this.lit.reduce((a, b) => Math.hypot(b[0] - s.W / 2, b[1] - s.H / 2) < Math.hypot(a[0] - s.W / 2, a[1] - s.H / 2) ? b : a);
  }
  close(g, z, s) {                              // near the start only some dots are in view, so each one is drawn sharp
    const { pad, y0, n, rows } = this.grid, m = this.m, [nx, ny] = this.near, at = (v, near, from, max) => clamp(Math.floor(((v - near) / z + near - from) / m), 0, max); g.fillStyle = PALE; g.beginPath();
    for (let y = at(0, ny, y0, rows - 1), b = at(s.H, ny, y0, rows - 1); y <= b; y++) for (let x = at(0, nx, pad, n - 1), e = at(s.W, nx, pad, n - 1); x <= e; x++) if (y * n + x < 32000) g.rect(pad + x * m, y0 + y * m, m * .7, m * .7);
    g.fill();
  }
  draw(s) {
    // it opens on a few dots and pulls back until all 32,000 are in the picture
    const g = s.g, p = clamp(this.t / 1.5, 0, 1), far = p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2, z = 9 ** (1 - far), [nx, ny] = this.near, wet = clamp(this.flood.v, 0, 1);
    g.save(); g.translate(nx, ny); g.scale(z, z); g.translate(-nx, -ny); g.imageSmoothingEnabled = false;
    if (z < 1.6) g.drawImage(this.off, 0, 0, s.W, s.H); else this.close(g, z, s); if (wet) { g.globalAlpha = wet; g.drawImage(this.wet, 0, 0, s.W, s.H); } g.globalAlpha = 1;
    const u = Math.max(this.m * 1.9, 5) * (1 - wet * .6);
    for (const [x, y, d] of this.lit) { const e = ease((this.t - 1 - d) / .6); if (e > 0) s.box(x - u * e / 2, y - u * e / 2, u * e, u * e, BLUE); }
    g.restore();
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
const meet = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) { e.target.classList.add("met"); meet.unobserve(e.target); } }, { threshold: .5 }); meet.observe($("wall"));
document.querySelectorAll("[data-calc]").forEach(r => { calcs[r.dataset.calc] = new Calc(r, r.dataset.calc === "home"); });
const main = calcs.main; main.show(replay); calcs.home.show(home);
for (const c of Object.values(calcs)) c.scr.onmeet = () => c.scene.meet?.();
const solids = new Solids(), many = new Many(), fresh = new Fresh(); sums();
document.querySelectorAll(".prog code").forEach(c => { const t = c.textContent, i = t.indexOf("\n", t.indexOf("Prompt ")) + 1; if (i) c.replaceChildren(el("span", "fed", t.slice(0, i)), t.slice(i)); });   // the calculator's part ends with the Prompt line

const play = seed => { main.tap("enter"); replay.start(seed); };
let part = 81;                                  // beside the words about the second try, the calculator runs the second try
// on a phone the screen stays at the top while the story scrolls, and its empty lower part slides away
const face = main.root.querySelector(".face"), pad = main.root.querySelector(".pad"); let cut = 0;
const trim = () => { const f = face.getBoundingClientRect(), c = Math.round(clamp(f.bottom - pad.getBoundingClientRect().top, 0, f.width * .283)); if (c !== cut) { cut = c; face.style.setProperty("--cut", c + "px"); } };
const follow = () => { trim(); if (loose.matches || !ready) return; const now = $("second").getBoundingClientRect().top < innerHeight * .5 ? 151 : 81; if (now !== part) { part = now; if (replay.seed !== now) play(now); } if (lit && !holds(lit)) light(null); };
let ready = false; addEventListener("scroll", follow, { passive: true });
for (const seed of [81, 151]) $("s" + seed).onclick = () => { play(seed); if (loose.matches) main.root.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" }); };
$("real").onclick = () => { const slow = replay.speed > 1; replay.speed = slow ? 1 : 15; $("real").textContent = slow ? "Speed it up again" : "Watch it at real speed"; if (replay.mode !== "run") play(replay.seed); };

/* ---- words that light up their picture ---------------------------------------------------------- */
const spring = (f, k) => on => { f[k].to = on ? 1 : 0; f.scr.dirty = true; }, mark = (id, v) => on => { if (on) $(id).dataset.show = v; else delete $(id).dataset.show; };
const peek = o => on => { replay.look(on ? o : null); if (o.show !== "answer") mark("tries", o.show)(on); };
const LIGHTS = {
  given: peek({ show: "given" }), model: peek({ show: "model" }), tokens: peek({ show: "tokens" }), right: peek({ show: "answer", seed: 81 }), wrong: peek({ show: "answer", seed: 151 }),
  pour: spring(solids, "fill"), all: spring(many, "all"), pair: spring(many, "pair"), flood: spring(fresh, "flood"),
  junk: mark("wall", "junk"), cube: mark("wall", "cube"),
};
let lit = null, held = false, soon = 0;
const holds = e => { const b = e.getBoundingClientRect(); return b.bottom > 0 && b.top < innerHeight; };
const light = (e, hold = false) => {
  clearTimeout(soon); held = !!e && hold; if (e === lit) return e?.setAttribute("aria-pressed", held);
  if (lit) { lit.classList.remove("on"); lit.setAttribute("aria-pressed", false); LIGHTS[lit.dataset.lit](false); }
  lit = e; if (e) { e.classList.add("on"); e.setAttribute("aria-pressed", held); LIGHTS[e.dataset.lit](true); }
};
document.querySelectorAll(".lit").forEach(e => {
  e.tabIndex = 0; e.setAttribute("role", "button"); e.setAttribute("aria-pressed", false);
  e.addEventListener("pointerenter", v => { if (v.pointerType === "touch" || held) return; clearTimeout(soon); soon = setTimeout(() => light(e), lit ? 0 : 70); });
  e.addEventListener("pointerleave", v => { if (v.pointerType === "touch" || held) return; clearTimeout(soon); soon = setTimeout(() => light(null), 90); });
  e.addEventListener("click", () => light(held && lit === e ? null : e, true));
  e.addEventListener("keydown", v => { if (v.key === "Enter" || v.key === " ") { v.preventDefault(); light(held && lit === e ? null : e, true); } });
});
addEventListener("keydown", e => { if (e.key === "Escape") light(null); });
addEventListener("pointerdown", e => { if (held && !e.target.closest?.(".lit")) light(null); });
for (const seed of [81, 151]) {                 // slide along the squares of a try to go through it token by token
  const sq = $("s" + seed).querySelector(".sq");
  sq.addEventListener("pointermove", e => { if (e.pointerType === "touch") return; const i = [...sq.children].indexOf(e.target); if (i >= 0) replay.look({ seed, at: i }); });
  sq.addEventListener("pointerleave", () => { if (replay.peek?.at !== undefined) replay.look(null); });
}

function frame(now) {
  const dt = Math.min(.05, Math.max(0, now - last) / 1000); last = now; let busy = false; raf = 0;
  for (const c of [...Object.values(calcs), ...figures]) if (c.frame(dt)) busy = true;
  if (busy && !raf) raf = requestAnimationFrame(frame);
}
Promise.all(['16px "CalcLM Screen"', '600 16px "Funnel Sans"', '600 16px "Funnel Display"'].map(f => document.fonts.load(f))).finally(() => {
  screens.forEach(s => s.fit()); const go = () => { ready = true; if (replay.mode === "menu") play(81); follow(); }; if (calm.matches) go(); else setTimeout(go, 800);
});
window.__calclm = { replay, home, figures, calcs, frames: () => raf };
})();
