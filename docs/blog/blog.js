/* The CalcLM post: a drawn calculator that replays two filmed runs beside the words, and pictures
   drawn like its screen. No libraries. The replays read their text and times from runs.js. */
(() => {
"use strict";
const $ = id => document.getElementById(id), RUNS = window.CALCLM_RUNS;
const calm = matchMedia("(prefers-reduced-motion: reduce)"), loose = matchMedia("(max-width: 700px) and (max-height: 599px)");   // loose: the calculator scrolls away with the page
if (!calm.matches) document.documentElement.classList.add("go");
const INK = "#14201e", SOFT = "#4d5b5a", PALE = "#c3cfd4", LCD = "#e7ecef", FED = "#6d828c", BLUE = "#1746c4", RED = "#c01f1f";
const rem = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 16;                    // the page grows with the window, and so do the pictures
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
    const fixed = Array.isArray(this.size); let dpr = Math.min(devicePixelRatio || 1, 3); if (fixed && w * dpr < this.size[0]) dpr *= 2;      // too few pixels for the letters
    this.W = fixed ? this.size[0] : w; this.H = fixed ? this.size[1] : Math.round(this.size(w));
    this.k = w / this.W * dpr; this.dpr = dpr;
    if (!fixed) this.cv.style.height = this.H + "px";
    this.cv.width = Math.round(this.W * this.k); this.cv.height = Math.round(this.H * this.k);
    this.dirty = true; this.onfit?.();
  }
  clear() { const g = this.g; g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1; g.fillStyle = LCD; g.fillRect(0, 0, this.cv.width, this.cv.height); g.setTransform(this.k, 0, 0, this.k, 0, 0); }
  type(px) { return Math.max(1, Math.round(px * this.k / 7)) * 7 / this.k; }        // a size whose pixels land on the display's
  tall(px) { const w = px * this.k / 7; return (w < 1.25 ? 2 : Math.round(w * 1.4)) / this.k; }      // the height of one pixel of that type, in units
  plain(x, y, s, px, color, face = '500 # "Funnel Sans"') { const g = this.g; g.font = face.replace("#", px + "px") + ", sans-serif"; g.fillStyle = color; g.fillText(s, x, y + px * .8); }
  text(x, y, s, px = 8, color = INK, align = 0) {                                     // y is the top of the letters; align 0, .5 or 1
    const g = this.g, h = this.tall(px), sy = h / (px / 7 * 1.4), at = v => Math.round(v * this.k) / this.k; x -= s.length * px * align;
    g.save(); g.translate(at(x), at(y) + 7 * h); g.scale(1, sy); g.font = `${px}px "CalcLM Screen"`; g.fillStyle = color; g.fillText(s.replaceAll("°", " "), 0, 0); g.restore();
    for (let i = s.indexOf("°"); i >= 0; i = s.indexOf("°", i + 1)) { const p = px / 7, a = at(x) + i * px + p, b = at(y); g.fillStyle = color; g.fillRect(a, b, 3 * p, h); g.fillRect(a, b + 2 * h, 3 * p, h); g.fillRect(a, b + h, p, h); g.fillRect(a + 2 * p, b + h, p, h); }      // the font has no degree sign
  }
  tile(x, y, w, color) { const g = this.g; g.fillStyle = color; if (w < 7) return g.fillRect(x, y, w, w); g.beginPath(); g.roundRect(x, y, w, w, Math.min(3, w * .08)); g.fill(); }
  grid() {                                      // the calculator's lines: about 23 letters across and 9 lines down, each letter on whole pixels
    const c = Math.max(1, Math.min(Math.round(this.k * 1.8), Math.floor(314 * this.k / 154))), w = 7 * c / this.k, p = this.tall(w); return { w, p, h: 9.2 * p, cols: Math.floor(314 / w), x: 4, top: 10.5 * p + 5 };
  }
  bar(l, r = "") { const { w, p } = this.grid(); this.box(0, 0, this.W, 10.5 * p, INK); this.text(4, 1.9 * p, l, w, LCD); if (r) this.text(this.W - 4, 1.9 * p, r, w, LCD, 1); }
  box(x, y, w, h, color) { this.g.fillStyle = color; this.g.fillRect(x, y, w, h); }
}

/* ---- the calculator --------------------------------------------------------------------------- */
// [face, face after 2nd, face after alpha, class, action]
const KEYS = [
  ["y=", "", "", "d"], ["window", "", "", "d"], ["zoom", "", "", "d"], ["trace", "", "", "d"], ["graph", "", "", "d"],
  ["2nd", "", "", "l", "2nd"], ["mode", "", "", "", "mode"], ["del", "", ""], "arrows",
  ["alpha", "", "", "g"], ["X,T,θ,n", "", ""], ["stat", "", ""],
  ["math", "", "A"], ["apps", "", "B"], ["prgm", "", "C"], ["vars", "", ""], ["clear", "", "", "", "clear"],
  ["x⁻¹", "", "D"], ["sin", "", "E"], ["cos", "", "F"], ["tan", "", "G"], ["^", "π", "H"],
  ["x²", "√", "I"], [",", "", "J"], ["(", "", "K"], [")", "", "L"], ["÷", "", "M"],
  ["log", "", "N"], ["7", "", "O", "n", "7"], ["8", "", "P", "n", "8"], ["9", "", "Q", "n", "9"], ["×", "", "R"],
  ["ln", "", "S"], ["4", "", "T", "n", "4"], ["5", "", "U", "n", "5"], ["6", "", "V", "n", "6"], ["−", "", "W"],
  ["sto→", "", "X"], ["1", "", "Y", "n", "1"], ["2", "", "Z", "n", "2"], ["3", "", "θ", "n", "3"], ["+", "", ""],
  ["on", "", ""], ["0", "", "", "n", "0"], [".", "", "", "n"], ["(−)", "Ans", "", "n"], ["enter", "", "", "d", "enter"],
];
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const PUTS = { "X,T,θ,n": "X", "^": "^", "x²": "²", "(": "(", ")": ")", "÷": "/", "×": "*", "−": "−", "+": "+", ".": ".", "(−)": "⁻", "sto→": "→", "x⁻¹": "^⁻1", sin: "sin(", cos: "cos(", tan: "tan(", log: "log(", ln: "ln(" }, SECOND = { "^": "π", "x²": "√(", "(−)": "Ans" };
const calcs = {}, WORKS = new Set(["alpha", "del", "X,T,θ,n", "math", "apps", "prgm", "x⁻¹", "sin", "cos", "tan", "^", "x²", ",", "(", ")", "÷", "log", "×", "ln", "−", "sto→", "+", ".", "(−)"]);
class Calc {
  constructor(root) {
    this.root = root; this.keys = {}; this.faces = [];
    this.box = el("div", "case");
    const face = el("div", "face"), bezel = el("div", "bezel"), pad = el("div", "pad"), cv = el("canvas", "lcd");
    cv.tabIndex = 0; cv.setAttribute("role", "application"); pad.setAttribute("role", "group"); pad.setAttribute("aria-label", "Calculator keys");
    bezel.append(cv); face.append(el("div", "brand", "TI-84 Plus CE"), bezel); this.box.append(face, pad); root.append(this.box);
    for (const k of KEYS) {
      if (k === "arrows") {
        const d = el("div", "dial"); for (const [c, n] of [["up", "up"], ["lt", "left"], ["rt", "right"], ["dn", "down"]]) { const b = el("button", c); b.dataset.k = n; b.setAttribute("aria-label", n); d.append(b); }
        pad.append(d); continue;
      }
      const [name, second, alpha, cls = "", act] = k, can = act || (WORKS.has(name) ? name : ""), b = el(can ? "button" : "span", "key " + cls, name); if (can) b.dataset.k = can; else b.setAttribute("aria-hidden", "true");
      pad.append(b); this.faces.push([b, name, second, alpha]);
    }
    pad.querySelectorAll("[data-k]").forEach(b => { b.type = "button"; b.tabIndex = -1; this.keys[b.dataset.k] = b; b.addEventListener("click", () => { this.press(b.dataset.k, false); if (!matchMedia("(hover: none)").matches) cv.focus({ preventScroll: true }); }); });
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
  shift(k) {                                    // after 2nd or alpha the keys that can do something show what it is
    if (k) this.root.dataset.shift = k; else delete this.root.dataset.shift;
    for (const [b, name, second, alpha] of this.faces) { const t = k === "2nd" ? second : k ? alpha : ""; b.textContent = t || name; b.classList.toggle("can", !!t || (!!k && b.dataset.k === k)); }
  }
  say(t) { this.scr.cv.setAttribute("aria-label", t); }
}

/* ---- on the calculator: the two filmed runs ---------------------------------------------------- */
const TOPICS = [["Cylinder volume", "9/10", 85], ["Circle area", "8/10", 81], ["Hypotenuse", "3/10", 26], ["Temp F to C", "2/10", 22], ["Ohm's law", "2/10", 21], ["Quadratic root", "1/10", 12],
  ["Sphere volume", "1/10", 11], ["Heat energy", "1/10", 10], ["Average speed", "rare", 9], ["Temp C to F", "rare", 3], ["Any program", "rare", null]];
const replay = {
  mode: "menu", sel: 0, seed: 81, t: 0, post: 0, shown: 0, saved: false, step: -1, home: 0, speed: 15, peek: null, used: -1e9, own: null, desk: null,
  label() { return "Calculator screen"; },
  run() { return RUNS[this.seed]; }, total() { return RUNS.opening.length + this.run().written.length; },
  timeOf(n) { const r = this.run(), o = RUNS.opening.length; return n <= o ? r.read * n / o : r.read + (r.total - r.read) * (n - o) / (r.written.length + 1); },
  start(seed) {
    Object.assign(this, { mode: "run", sel: 0, seed, t: 0, post: 0, shown: 0, saved: false, step: -1, home: 0, own: null });
    if (calm.matches) { this.shown = this.total(); this.t = this.run().total; this.verdict(); }
    tries(); if (this.calc) { this.calc.say("The calculator is writing a cylinder volume program."); this.calc.scr.dirty = true; }
  },
  verdict() {
    const r = this.run(); this.mode = "shown"; this.home = 4; this.calc?.say(`The program shows ${r.shown}. ` + (r.right ? "That is right." : "It should show 37.69911184.") + " Press Enter to run it with your own numbers.");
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
  // once somebody presses a key it is theirs: ENTER runs the program on numbers they type, and other keys do sums
  ask() { this.mode = "ask"; this.own = ["", ""]; this.at = 0; this.calc.say("The program asks for a radius. Type a number and press Enter."); },
  sums(k) {
    const d = this.desk ||= sheet([]), [r, h, out] = this.vals(); d.calc = this.calc; d.line = ""; d.past = this.mode === "shown" ? [["CYLINDER VOLUME"], ["RADIUS R, HEIGHT H"], ["R=?" + r], ["H=?" + h], [this.run().label, out]] : [];
    this.mode = "desk"; tries(); if (k && k !== "clear") d.key(k); else if (k) d.past = [];
  },
  vals() { return this.own?.[2] ? this.own : ["2", "3", this.run().shown]; },
  key(k) {
    this.used = performance.now(); const m = this.mode;
    if (k === "mode") { this.calc.shift(""); this.mode = "menu"; tries(); }
    else if (m === "menu") {
      if (k === "up" && this.sel) this.sel--; else if (k === "down" && this.sel < 10) this.sel++; else if (k === "0") this.sel = 10; else if (/^[1-9]$/.test(k)) this.sel = +k - 1;
      else if (k === "enter") { if (!this.sel) return this.start(this.seed); this.mode = "info"; } else if (k === "clear") return this.sums(k);
      this.calc.say(`CalcLM menu. ${TOPICS[this.sel][0]}, right ${TOPICS[this.sel][1].replace("/", " in ")}.`);
    } else if (m === "info") { this.mode = "menu"; tries(); }
    else if (m === "ask") {
      const v = this.own[this.at]; if (/^[\d.]$/.test(k)) { if (v.length < 7 && !(k === "." && v.includes("."))) this.own[this.at] += k; }
      else if (k === "del") this.own[this.at] = v.slice(0, -1); else if (k === "clear") { if (v) this.own[this.at] = ""; else this.sums(k); }
      else if (k === "enter" && /\d/.test(v)) {
        if (++this.at < 2) return this.calc.say("Now a height.");
        const V = Math.PI * this.own[0] ** 2 * this.own[1]; this.own[2] = ti(this.run().right ? V : V / 3); this.mode = "shown"; this.calc.say(`The program shows ${this.own[2]}.`);
      }
    } else if (m === "desk") { if (k === "prgm") this.ask(); else this.desk.key(k); }
    else if (k === "prgm" || (k === "enter" && m === "shown")) this.ask();
    else if (m === "run" && k === "enter") { this.shown = this.total(); this.t = this.run().total; this.verdict(); tries(); }
    else if (m === "run" && k === "clear") { this.mode = "stopped"; }
    else if (m === "stopped" && k === "enter") this.start(this.seed);
    else if (!/^(up|down|left|right)$/.test(k)) this.sums(k);
  },
  typed(e) {                                    // from a real keyboard
    if (e.metaKey || e.ctrlKey || e.altKey) return false; this.used = performance.now();
    if (this.mode === "ask") { const k = e.key === "Backspace" ? "del" : /^[\d.]$/.test(e.key) ? e.key : ""; if (!k) return false; this.calc.press(k); return true; }
    if (this.mode === "menu" || this.mode === "info" || !/^([\d.+\-*/^()p]|Backspace)$/.test(e.key) && this.mode !== "desk") return false;
    if (this.mode !== "desk") this.sums(); return this.desk.typed(e);
  },
  // the program so far; paint(token, typed by the calculator?) gives a color and a background. Returns where the cursor goes
  list(s, seed, shown, paint, toks = [...RUNS.opening, ...RUNS[seed].written], o = RUNS.opening.length) {
    const G = s.grid(), put = [[0, 0, ":", FED]]; let x = 1, row = 0;
    for (let i = 0; i < shown; i++) for (const c of toks[i]) {
      if (c === "\n") { row++; x = 1; put.push([0, row, ":", i + 1 < o ? FED : INK]); continue; }
      if (x >= G.cols) { row++; x = 1; }
      put.push([x++, row, c, ...paint(i, i < o)]);
    }
    const top = Math.max(0, row + 1 - Math.floor((228 - G.top) / G.h)), at = y => G.top + G.h * (y - top);
    for (const [cx, cy, c, color, back] of put) if (cy >= top) { if (back) s.box(G.x + G.w * cx - G.w / 14, at(cy) - G.p, G.w * 1.01, G.h, back); s.text(G.x + G.w * cx, at(cy), c, G.w, color); }
    return [G.x + G.w * x, at(row)];
  },
  answer(s, r, h, [R, H, out]) {
    const G = s.grid(), line = (n, t, a) => s.text(a ? 316 : G.x, G.top + G.h * n, t, G.w, INK, a);
    s.bar("CYLINDER VOLUME"); line(0, "RADIUS R, HEIGHT H"); line(1, "R=?" + (h ? R : "")); if (h > 1) line(2, "H=?" + (h > 2 ? H : "")); if (h > 3) { line(3, r.label); line(4, out, 1); }
    return G;
  },
  point(s, { show, seed = this.seed, at }) {
    const G = s.grid(), r = RUNS[seed];
    if (show === "answer") { this.answer(s, r, 4, ["2", "3", r.shown]); const w = G.w * r.shown.length, y = G.top + G.h * 4; s.box(314 - w, y - 1.6 * G.p, w + 6, G.h + .8 * G.p, r.right ? BLUE : RED); return s.text(316, y, r.shown, G.w, "#fff", 1); }
    const o = RUNS.opening.length, n = o + r.written.length;
    if (at !== undefined) { this.list(s, seed, at + 1, (i, fed) => i === at ? [LCD, INK] : [fed ? FED : INK]); return s.bar(`Token ${at + 1}`, at < o ? "calculator" : "model"); }
    if (show === "tokens") { this.list(s, seed, n, i => [INK, i % 2 ? "#cfdade" : "#a5b7bf"]); return s.bar("One block, one token"); }
    this.list(s, seed, n, (i, fed) => fed === (show === "given") ? [LCD, INK] : ["#9fb0b7"]);
    s.bar(show === "given" ? "Calculator" : "Model", (show === "given" ? o : n - o) + " tokens");
  },
  draw(s) {
    if (this.peek) return this.point(s, this.peek);
    if (this.mode === "desk") return this.desk.draw(s);
    const G = s.grid(), r = this.run(), low = t => s.text(G.x, 238 - 8 * G.p, t, G.w, SOFT);
    if (this.mode === "ask") { const [a, b] = this.own, n = this.at; this.answer(s, r, n ? 3 : 1, [a, b]); return s.box(G.x + G.w * (3 + (n ? b : a).length), G.top + G.h * (n + 1) - .5 * G.p, G.w * .9, 8 * G.p, INK); }
    if (this.mode === "home" || this.mode === "shown") { this.answer(s, r, this.home, this.vals()); if (this.mode === "shown") low("[enter] your numbers"); return; }
    if (this.mode === "menu") {
      const n = TOPICS.length, rows = Math.min(n, Math.floor((240 - G.top) / G.h)), top = clamp(this.sel - rows + 2, 0, n - rows); s.bar("What to write?", "right");
      for (let i = 0; i < rows; i++) {                                                // like the real menus, an arrow where there's more
        const at = top + i, [name, a] = TOPICS[at], y = G.top + G.h * i, on = this.sel === at, more = !i && top ? "↑" : i === rows - 1 && at < n - 1 ? "↓" : " ";
        if (on) s.box(0, y - G.p, 320, 9 * G.p, INK); s.text(G.x, y, (at + 1) % 10 + more + name, G.w, on ? LCD : INK); s.text(316, y, a, G.w, on ? LCD : SOFT, 1);
      }
      return;
    }
    if (this.mode === "info") {
      const [n, , c] = TOPICS[this.sel], say = c === null ? ["Any program it likes.", "Most don't work."] : [`${c} of 100 were right`, "in the emulator."]; s.bar(n);
      [...say, "", "There's no film", "of this one."].forEach((t, i) => s.text(G.x, G.top + G.h * (i + .4), t, G.w)); return low("[mode] menu");
    }
    const o = RUNS.opening.length, [x, y] = this.list(s, this.seed, this.shown, (i, fed) => [fed ? FED : INK]), run = this.mode === "run";
    if (run || this.mode === "stopped") s.box(x, y - .5 * G.p, G.w * .9, 8 * G.p, INK);
    s.bar(run ? this.shown < o ? "Reading" : "Writing" : this.mode === "stopped" ? "Stopped" : "Done", run && this.shown < o ? `${this.shown} of ${o}` : `${this.shown} tokens`);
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
const sheet = demo => ({
  demo, step: 0, line: "", past: [], vars: {}, shift: "", wait: 0, going: false,
  label() { return "A working calculator. Type a sum and press Enter. 2 is stored in R and 3 in H, and pi R squared H gives 37.69911184."; },
  meet() { this.going = true; if (calm.matches) while (this.going) this.play(); this.calc.scr.dirty = true; },
  play() {                                      // types three lines by itself, and stops as soon as somebody uses it
    const t = this.demo[this.step]; if (!t) { this.going = false; return; }
    if (this.line.length < t.length) this.line += t[this.line.length]; else { this.step++; this.enter(); if (this.step === this.demo.length) this.going = false; }
  },
  enter() {
    if (!this.line) return; let out; try { out = ti(work(this.line, this.vars)); } catch (e) { out = "ERR:" + e.message; }
    this.past.push([this.line, out]); this.past = this.past.slice(-12); this.line = ""; if (!this.going) this.calc.say(`${this.past.at(-1)[0]} gives ${out}`);
  },
  put(t) { if (!this.line && /^[+−*/²^→]/.test(t)) t = "Ans" + t; if (this.line.length + t.length <= 60) this.line += t; },
  turn(k) { this.shift = this.shift === k ? "" : k; this.calc.shift(this.shift); },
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
    const G = s.grid(), n = G.cols, max = Math.floor((240 - 4) / G.h), rows = [], wrap = t => { for (let i = 0; i < Math.max(1, t.length); i += n) rows.push([t.slice(i, i + n), 0]); };
    for (const [t, a] of this.past) { wrap(t); if (a) rows.push([a, 1]); }
    wrap(this.line); if (rows.at(-1)[0].length === n) rows.push(["", 0]);
    const cut = Math.max(0, rows.length - max), y = i => 5 + G.h * i; rows.slice(cut).forEach(([t, a], i) => s.text(a ? 316 : G.x, y(i), t, G.w, INK, a));
    s.box(G.x + G.w * rows.at(-1)[0].length, y(rows.length - cut - 1) - .5 * G.p, G.w * .9, 8 * G.p, INK);
  },
});
/* ---- on the calculator: a second model, running here --------------------------------------------- */
// runs the lines a program has after its Prompt, and returns the last label and number it shows
const runs = (text, vars) => {
  const out = { label: "", v: null };
  for (const line of text.split("\n").map(l => l.trim())) {
    if (!line || line === "Pause") continue; if (line === "Stop") break;
    if (!line.startsWith("Disp ")) { work(line, vars); continue; }
    for (const a of line.slice(5).match(/"[^"]*"?|[^,"]+/g) || []) if (a[0] === '"') out.label = a.replace(/"/g, ""); else out.v = work(a, vars);
  }
  if (out.v === null) throw new Error("NO ANSWER"); return out;
};
// the ten formulas, in the model's own order: name, right out of 100, numbers to try, the true answer
const TEN = [["Cylinder volume", 100, [2, 3], (r, h) => Math.PI * r * r * h], ["Circle area", 100, [2], r => Math.PI * r * r], ["Average speed", 98, [90, 6], (d, t) => d / t], ["Ohm’s law", 100, [2, 6], (i, r) => i * r],
  ["Celsius to Fahrenheit", 100, [10], c => c * 9 / 5 + 32], ["Fahrenheit to Celsius", 100, [212], f => (f - 32) * 5 / 9], ["Hypotenuse", 100, [6, 8], Math.hypot], ["Heat energy", 99, [2, 3, 4], (m, c, t) => m * c * t],
  ["Quadratic root", 100, [1, 5, 6], (a, b, c) => a > 0 ? (Math.sqrt(b * b - 4 * a * c) - b) / (2 * a) : NaN], ["Sphere volume", 100, [3], r => 4 / 3 * Math.PI * r ** 3]];
const fetchModel = () => fetchModel.once ||= ["live.js", "live-model.js"].reduce((p, src) => p.then(() => new Promise((ok, no) => { const s = el("script"); s.src = src; s.onload = ok; s.onerror = () => { s.remove(); no(new Error(src)); }; document.head.append(s); })), Promise.resolve())
  .then(() => CalcLM.create(CalcLM.base64ToBytes(CALCLM_WASM_B64), CALCLM_MODEL)).catch(e => { fetchModel.once = null; throw e; });
const live = {
  mode: "menu", sel: 0, toks: [], shown: 0, fed: 0, wait: 0, own: [], at: 0, names: [], haul: [], out: null, eng: null,
  label() { return "Calculator screen. Choose one of ten formulas and press Enter, and a model writes a program for it."; },
  say(t, ...html) { t = t.replaceAll("⁻", "−"); html = html.map(x => typeof x === "string" ? x.replaceAll("⁻", "−") : x); this.calc.say(t); $("said").replaceChildren(...(html.length ? html : [t])); },
  face() {
    const b = $("next"), t = { run: "Skip to the end", done: "Run it", shown: "Write another one" }[this.mode]; b.hidden = !t; b.textContent = t || ""; this.calc.scr.dirty = true;
    document.querySelectorAll("#ten button").forEach((e, i) => { const on = i === this.sel && this.mode !== "menu"; e.classList.toggle("on", on); e.setAttribute("aria-pressed", on); });
  },
  async write(i) {
    const turn = this.turn = {}; this.sel = i; this.out = null;
    if (!this.eng) {
      this.mode = "load"; this.say("Loading the model. It’s about 1 MB."); this.face();
      try { this.eng = await fetchModel(); } catch { if (this.turn === turn) { this.mode = "menu"; this.say("The model didn’t load. Check your connection, then pick a formula to try again."); this.face(); } return; }
      if (this.turn !== turn) return;
    }
    const e = this.eng, text = t => t < 4 ? "" : e.model.vocab_text[t].replace("\\'", "'").replaceAll("-", "−"); e.start({ topic: i, seed: Math.floor(Math.random() * 1e6) });
    this.fed = e.topics[i].opening.length; this.toks = e.topics[i].opening.map(text); this.text = text; this.names = this.toks.join("").match(/Prompt (.*)\n/)[1].split(","); this.titles = this.toks.join("").match(/Disp (.*)\n/)[1].match(/[^"]+(?="(?:,|$))/g).filter(x => x !== ",");
    for (let n = 0; n < this.fed; n++) e.step();                                      // the calculator's part, which is always the same
    Object.assign(this, { mode: "run", shown: 0, wait: 0, over: false }); this.say("The grey part is typed by the calculator. The model writes the rest."); if (calm.matches) this.end(); this.face();
  },
  more() { const s = this.eng.step(); if (s && s.token >= 4) this.toks.push(this.text(s.token)); if (!s || this.eng.endedBy) this.over = true; },
  end() { while (!this.over) this.more(); this.shown = this.toks.length; this.mode = "done"; this.say("It’s finished. Now run it with your own numbers."); this.face(); },
  tick(dt) {
    if (this.mode !== "run") return false; this.wait += dt;
    while (this.mode === "run") {
      const gap = this.shown < this.fed ? .012 : .07; if (this.wait < gap) break; this.wait -= gap;
      if (this.shown === this.toks.length && !this.over) this.more(); if (this.shown < this.toks.length) this.shown++; else if (this.over) this.end();
    }
    return true;
  },
  ask() { this.mode = "ask"; this.own = this.names.map(() => ""); this.at = 0; this.tell(); this.face(); if (!matchMedia("(hover: none)").matches) this.calc.scr.cv.focus({ preventScroll: true }); },
  tell() { this.say(`Type a number for ${this.names[this.at]} on the calculator, then press ENTER.` + (this.at ? "" : ` You could try ${TEN[this.sel][2].map((v, i) => `${this.names[i]} = ${v}`).join(", ").replace(/, ([^,]*)$/, " and $1")}.`)); },
  solve() {
    const n = this.own.map(v => +v.replace("⁻", "-")), want = TEN[this.sel][3](...n); this.mode = "shown"; this.truth = null;
    if (!Number.isFinite(want)) { this.out = { label: "", v: "No answer" }; this.say(this.sel === 8 ? "This one needs A above 0, and an equation that has a real answer. Try A = 1, B = 5 and C = 6." : "There’s no answer for those numbers. Try some others."); return this.face(); }
    let o; try { o = runs(this.toks.slice(this.fed).join(""), Object.fromEntries(this.names.map((k, i) => [k, n[i]]))); o.ok = Math.abs(o.v - want) <= 1e-9 * Math.max(1, Math.abs(want)); o.v = ti(o.v); } catch (e) { o = { label: "", v: "ERR:" + e.message, ok: false }; }
    this.out = o; this.truth = [o.ok, ti(want)]; this.haul.push(o.ok); const rest = o.ok ? ` The answer is ${ti(want)}.` : ` The answer is ${ti(want)}, and this program says ${o.v}.`;
    this.say((o.ok ? "Right." : "Wrong.") + rest, el("b", o.ok ? "ok" : "no", o.ok ? "Right." : "Wrong."), rest);
    const y = this.haul.filter(Boolean).length, c = this.haul.length; $("haul").append(el("i", o.ok ? "y" : "")); $("count").textContent = `${c} ${c === 1 ? "program" : "programs"} so far, ${y} right.`; $("haul").setAttribute("aria-label", $("count").textContent); this.face();
  },
  key(k) {
    const m = this.mode; if (k === "mode" && m !== "load") { this.turn = null; this.mode = "menu"; this.say("Pick a formula."); return this.face(); }
    if (m === "menu") {
      if (k === "up" && this.sel) this.sel--; else if (k === "down" && this.sel < 9) this.sel++; else if (/^\d$/.test(k)) this.sel = (+k + 9) % 10; else if (k === "enter") return this.write(this.sel);
      this.calc.say(`${TEN[this.sel][0]}, right ${TEN[this.sel][1]} times in 100.`);
    } else if (m === "ask") {
      const v = this.own[this.at], put = x => { this.own[this.at] = x; };
      if (/^[\d.]$/.test(k)) { if (v.length < 8 && !(k === "." && v.includes("."))) put(v + k); } else if (k === "(−)" || k === "−") put(v[0] === "⁻" ? v.slice(1) : "⁻" + v); else if (k === "del") put(v.slice(0, -1)); else if (k === "clear") put("");
      else if (k === "enter" && /\d/.test(v)) { if (++this.at < this.names.length) this.tell(); else this.solve(); }
    } else if (k === "enter") { if (m === "run") this.end(); else if (m === "done") this.ask(); else if (m === "shown") this.write(this.sel); }
  },
  typed(e) { if (this.mode !== "ask" || e.metaKey || e.ctrlKey || e.altKey) return false; const k = e.key === "Backspace" ? "del" : e.key === "-" ? "(−)" : /^[\d.]$/.test(e.key) ? e.key : ""; if (k) this.calc.press(k); return !!k; },
  draw(s) {
    const G = s.grid(), m = this.mode, y = n => G.top + G.h * n, low = t => s.text(G.x, 238 - 8 * G.p, t, G.w, SOFT), cut = t => t.length > G.cols ? t.slice(0, G.cols - 1) + "…" : t;
    if (m === "menu" || m === "load") {
      const rows = Math.min(10, Math.floor((240 - G.top) / G.h)), top = clamp(this.sel - rows + 2, 0, 10 - rows); s.bar("What to write?", "right");
      if (m === "load") { s.bar(cut(TEN[this.sel][0].replace("’", "'"))); return s.text(G.x, y(.4), "Loading...", G.w); }
      for (let i = 0; i < rows; i++) { const at = top + i, on = at === this.sel, more = !i && top ? "↑" : i === rows - 1 && at < 9 ? "↓" : " "; if (on) s.box(0, y(i) - G.p, 320, 9 * G.p, INK); s.text(G.x, y(i), (at + 1) % 10 + more + SHORT[at], G.w, on ? LCD : INK); s.text(316, y(i), String(TEN[at][1]), G.w, on ? LCD : SOFT, 1); }
      return;
    }
    if (m === "ask" || m === "shown") {
      const rows = this.titles.slice(1).map(cut), max = Math.floor((228 - G.top) / G.h) - (m === "shown" ? 2 : 0); s.bar(cut(this.titles[0]));
      this.names.forEach((k, i) => { if (m === "shown" || i <= this.at) rows.push(`${k}=?${this.own[i]}`); }); const last = rows.length; if (m === "shown") rows.push(...(this.out.label ? [this.out.label] : []), [this.out.v]);
      const off = Math.max(0, rows.length - max); rows.slice(off).forEach((t, i) => Array.isArray(t) ? s.text(316, y(i), t[0], G.w, INK, 1) : s.text(G.x, y(i), t, G.w));
      if (m === "ask") return s.box(G.x + G.w * rows[last - 1].length, y(last - 1 - off) - .5 * G.p, G.w * .9, 8 * G.p, INK);
      if (this.truth) { const [ok, v] = this.truth, b = 238 - 8 * G.p - 1.35 * G.h; s.box(0, b - G.p, 320, 9 * G.p, ok ? BLUE : RED); s.text(G.x, b, ok ? "Right!" : "Wrong. It's", G.w, "#fff"); if (!ok) s.text(316, b, v, G.w, "#fff", 1); }
      return low("[enter] another one");
    }
    const [x, at] = replay.list.call(this, s, 0, this.shown, (i, fed) => [fed ? FED : INK], this.toks, this.fed);
    if (m === "run") s.box(x, at - .5 * G.p, G.w * .9, 8 * G.p, INK); s.bar(m === "done" ? "Done" : this.shown < this.fed ? "Reading" : "Writing", `${this.shown} tokens`); if (m === "done") low("[enter] run it");
  },
};
const SHORT = ["Cylinder volume", "Circle area", "Average speed", "Ohm's law", "Temp C to F", "Temp F to C", "Hypotenuse", "Heat energy", "Quadratic root", "Sphere volume"];

/* ---- the pictures ------------------------------------------------------------------------------ */
const figures = [];
class Figure {
  constructor(id, height) { this.t = calm.matches ? 99 : 0; this.scr = new Screen($(id), height); this.scr.onmeet = () => { this.go = true; if (calm.matches) this.t = 99; this.scr.dirty = true; }; this.scr.onfit = () => this.lay?.(); figures.push(this); }
  frame(dt) {
    const s = this.scr; if (!s.seen || !s.k) return false;
    const busy = [this.go && this.t < this.len, this.tick?.(dt)].some(Boolean); if (this.go && this.t < this.len) this.t += dt;
    if (busy || s.stale) { s.stale = false; s.clear(); this.draw(s); }
    return busy;
  }
}

const TOP = { rad: 3, hei: 4 }, num = v => String(+v.toPrecision(10));
class Solids extends Figure {
  constructor() {
    super("solids", w => w * .55); this.len = 0; this.n = { rad: 2, hei: 3 }; this.r = new Spring(2); this.h = new Spring(3); this.fill = new Spring(0);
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
    const g = s.g, fit = s.type(s.W / 25), px = fit * 23.5 > s.W ? fit - 7 / s.k : fit, low = px * 4.4, line = Math.max(2, s.W / 190), R = this.r.v, U = this.U = Math.min(s.W / (4 * Math.max(R, 2.5) + 2.2), (s.H - low - line * 2) / (Math.max(this.h.v, 3) + .6 * Math.max(R, 2) + .1)), r = R * U, h = this.h.v * U, ry = r * .3, base = s.H - low - ry - line, V = Math.PI * this.n.rad ** 2 * this.n.hei, f = clamp(this.fill.v, 0, 1.1);
    g.lineWidth = line; g.lineJoin = "round"; g.strokeStyle = INK; const oval = (x, y, t = 0, e = Math.PI * 2, back) => g.ellipse(x, y, Math.max(0, r), Math.max(0, ry), 0, t, e, back), fill = (color, path) => { g.fillStyle = color; g.beginPath(); path(); g.fill(); };
    let x = s.W * .25; const wall = y => { g.moveTo(x - r, base - y); g.lineTo(x - r, base); oval(x, base, Math.PI, 0, true); g.lineTo(x + r, base - y); };
    fill("#c5cfe8", () => { wall(h); oval(x, base - h, 0, Math.PI, true); }); fill("#94a6dc", () => oval(x, base - h));
    if (f > .01) {                              // the cone's volume, poured into the cylinder: it reaches a third of the way up
      const up = h / 3 * f; fill("#d8888a", () => { wall(up); oval(x, base - up, 0, Math.PI, true); }); fill("#e6a9aa", () => oval(x, base - up)); g.beginPath(); oval(x, base - up); g.globalAlpha = .5; g.stroke(); g.globalAlpha = 1;
    } else fill("#adbbe4", () => oval(x, base - h, Math.PI, 0));
    g.beginPath(); wall(h); g.stroke(); g.beginPath(); oval(x, base - h); g.stroke();
    x = s.W * .75; const cone = () => { g.moveTo(x, base - h); g.lineTo(x - r, base); oval(x, base, Math.PI, 0, true); g.closePath(); };
    g.globalAlpha = clamp(1 - f, 0, 1); fill("#dcc2c4", cone); g.globalAlpha = 1; g.beginPath(); cone(); g.stroke();
    [["πR²H", V, .25, BLUE], ["πR²H/3", V / 3, .75, RED]].forEach(([t, v, at, c]) => { s.text(s.W * at, s.H - low + px * .4, t, px, SOFT, .5); s.text(s.W * at, s.H - low + px * 2.5, num(v), px, c, .5); });
  }
}

const FORMULAS = [["Cylinder", "volume", 85], ["Circle", "area", 81], ["Hypotenuse", "", 26], ["Fahrenheit", "to Celsius", 22], ["Ohm's", "law", 21], ["Quadratic", "root", 12], ["Sphere", "volume", 11], ["Heat", "energy", 10], ["Average", "speed", 9], ["Celsius to", "Fahrenheit", 3]];
const HEAD = '600 # "Funnel Display"';
class Many extends Figure {
  // five blocks across, or two on a phone; the height follows from the squares
  static plan(w) { const R = rem(), small = w < 600, bc = small ? 2 : 5, bk = small ? 20 : 10, gap = small ? 22 * R : 44 * R, cw = (w + gap) / bc, c = (cw - gap) / bk, num = (small ? 28 : 40) * R, px = (small ? 15 : 17) * R, lh = num + px * 2.9, ch = lh + c * 100 / bk + (small ? 26 : 44) * R; return { small, bc, bk, gap, cw, c, num, px, lh, ch }; }
  constructor() {
    super("many", w => { const p = Many.plan(w); return p.ch * 10 / p.bc - (p.small ? 26 : 44) * rem(); }); this.len = 2.4; this.all = new Spring(0); this.pair = new Spring(0); this.one = new Spring(0); this.hot = -1;
    const cv = this.scr.cv, on = i => { if (i >= 0) this.hot = i; this.one.to = i >= 0 ? 1 : 0; this.scr.dirty = true; };       // point at a block to see it alone
    cv.addEventListener("pointermove", e => { if (e.pointerType !== "touch") { const { bc, cw, ch } = this; on(this.all.to ? -1 : clamp(Math.floor(e.offsetX / cw), 0, bc - 1) + bc * Math.floor(e.offsetY / ch)); } }); cv.addEventListener("pointerleave", () => on(-1));
  }
  tick(dt) { return [this.all, this.pair, this.one].map(s => s.step(dt)).some(Boolean); }
  lay() {
    const s = this.scr; Object.assign(this, Many.plan(s.W)); const { small, bc, bk, cw, ch, c, lh } = this;
    this.at = FORMULAS.map((_, i) => [(i % bc) * cw, (i / bc | 0) * ch]);
    // the same 1,000 squares in one block, the right ones first
    const cols = small ? 25 : 50, rows = 1000 / cols, d = this.d = Math.min(s.W / cols, (s.H - lh) / rows);
    this.sq = []; let on = 0, not = 280;
    FORMULAS.forEach(([, , n], f) => { for (let i = 0; i < 100; i++) { const j = i < n ? on++ : not++; this.sq.push([f, i, this.at[f][0] + (i % bk + .5) * c, this.at[f][1] + lh + ((i / bk | 0) + .5) * c, (small ? j % cols + .5 : (j / rows | 0) + .5) * d, lh + (small ? (j / cols | 0) + .5 : j % rows + .5) * d]); } });
  }
  draw(s) {
    const { c, d, px, num } = this, g = s.g, all = clamp(this.all.v, 0, 1), one = clamp(this.one.v, 0, 1), dim = f => (f > 1 ? 1 - .82 * clamp(this.pair.v, 0, 1) : 1) * (f === this.hot ? 1 : 1 - .7 * one);
    FORMULAS.forEach(([a, b, n], f) => { const [x, y] = this.at[f]; g.globalAlpha = clamp(1 - all * 3, 0, 1) * dim(f); s.plain(x, y, String(n), num, BLUE, HEAD); s.plain(x, y + num, a, px, INK); s.plain(x, y + num + px * 1.2, b, px, INK); });
    if (all > .6) { g.globalAlpha = clamp(all * 3 - 2, 0, 1); s.plain(0, 0, "280 of 1,000", num, BLUE, HEAD); s.plain(0, num, "right, all ten formulas together", px, INK); }
    for (const [f, i, x, y, X, Y] of this.sq) {
      const n = FORMULAS[f][2], k = this.t - .3 - f * .08 - i * .009, on = i < n && k > 0, m = clamp(all * 1.4 - .4 * f / 9, 0, 1), z = mix(c, d, m) * .86 * (on ? 1 + .4 * Math.exp(-k * 9) * Math.cos(k * 22) : 1);
      g.globalAlpha = dim(f); s.tile(mix(x, X, m) - z / 2, mix(y, Y, m) - z / 2, z, on ? BLUE : PALE);
    }
    g.globalAlpha = 1;
  }
}
class Fresh extends Figure {
  // a square and its gap are a whole number of the display's pixels, so every edge is sharp
  static plan(w) { const d = Math.min(devicePixelRatio || 1, 3), p = Math.max(2, Math.floor(w * d / Math.sqrt(32000 / (w < 600 ? 1.15 : .44)) + .4)), n = Math.floor(w * d / p); return { n, m: p / d, q: Math.max(1, Math.round(p * .72)) / d }; }
  constructor() {
    super("fresh", w => { const { n, m } = Fresh.plan(w); return Math.ceil(Math.ceil(32000 / n) * m); }); this.len = 2.6; this.edge = new Spring(1);         // edge: how far across the real result reaches
    const cv = this.scr.cv; let on = false; cv.tabIndex = 0; cv.setAttribute("role", "slider"); cv.setAttribute("aria-valuemin", 0); cv.setAttribute("aria-valuemax", 100); cv.style.cursor = "ew-resize"; this.set(1);
    const to = e => this.set(e.offsetX / cv.clientWidth, true);
    cv.addEventListener("pointerdown", e => { on = true; cv.setPointerCapture(e.pointerId); if (e.pointerType !== "touch") to(e); }); cv.addEventListener("pointermove", e => { if (on) to(e); });
    for (const t of ["pointerup", "pointercancel"]) cv.addEventListener(t, e => { if (on && t === "pointerup") to(e); on = false; });
    cv.addEventListener("keydown", e => { const d = { ArrowLeft: -.1, ArrowDown: -.1, ArrowRight: .1, ArrowUp: .1, Home: -1, End: 1 }[e.key]; if (d) { e.preventDefault(); this.set(this.edge.to + d); } });
  }
  set(v, now) {
    v = clamp(v, 0, 1); this.edge.to = v; if (now) { this.edge.v = v; this.edge.s = 0; } this.scr.dirty = true; const cv = this.scr.cv, n = Math.round(v * 100); cv.setAttribute("aria-valuenow", n);
    cv.setAttribute("aria-label", "32,000 small squares, one for each program, with 78 blue for right. Move the handle left to compare with 8,960 right."); cv.setAttribute("aria-valuetext", n > 99 ? "Showing the real result, 78 right" : n < 1 ? "Showing 28 percent, 8,960 right" : `The real result on the left ${n} percent, 28 percent right on the rest`);
  }
  tick(dt) {
    if (this.t > 2.4 && !this.shy) { this.shy = true; if (!calm.matches && this.edge.to === 1) { this.set(.82); setTimeout(() => { if (this.edge.to === .82) this.set(1); }, 700); } }       // once, to show that it moves
    return this.edge.step(dt);
  }
  lay() {                                       // 32,000 squares, drawn once; which ones are blue is random
    const s = this.scr, { n, m, q } = Object.assign(this, Fresh.plan(s.W));
    const deck = Array.from({ length: 32000 }, (_, i) => i); for (let i = 0; i < 8960; i++) { const j = i + Math.floor(hash(i, 23) * (32000 - i)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
    const sheet = (cells, color, from) => { const off = document.createElement("canvas"); off.width = s.cv.width; off.height = s.cv.height; const g = off.getContext("2d"); if (from) g.drawImage(from, 0, 0); g.scale(s.k, s.k); g.fillStyle = color; for (const j of cells) g.fillRect((j % n) * m, (j / n | 0) * m, q, q); return off; };
    this.off = sheet(deck, PALE); this.wet = sheet(deck.slice(0, 8960), BLUE, this.off);
    this.lit = deck.slice(0, 78).map((j, i) => [(j % n + .37) * m, ((j / n | 0) + .37) * m, hash(i, 5)]);
    this.near = this.lit.reduce((a, b) => Math.hypot(b[0] - s.W / 2, b[1] - s.H / 2) < Math.hypot(a[0] - s.W / 2, a[1] - s.H / 2) ? b : a);
  }
  close(g, z, s) {                              // near the start only some squares are in view, so each one is drawn sharp
    const { m, n, q } = this, rows = Math.ceil(32000 / n), [nx, ny] = this.near, at = (v, near, max) => clamp(Math.floor(((v - near) / z + near) / m), 0, max); g.fillStyle = PALE; g.beginPath();
    for (let y = at(0, ny, rows - 1), b = at(s.H, ny, rows - 1); y <= b; y++) for (let x = at(0, nx, n - 1), e = at(s.W, nx, n - 1); x <= e; x++) if (y * n + x < 32000) g.rect(x * m, y * m, q, q);
    g.fill();
  }
  draw(s) {
    // it opens on a few squares and pulls back until all 32,000 are in the picture
    const g = s.g, R = rem(), p = clamp(this.t / 1.5, 0, 1), far = p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2, z = 9 ** (1 - far), [nx, ny] = this.near, X = clamp(this.edge.v, 0, 1) * s.W;
    g.save(); g.beginPath(); g.rect(0, 0, X, s.H); g.clip(); g.translate(nx, ny); g.scale(z, z); g.translate(-nx, -ny); g.imageSmoothingEnabled = false;
    if (z < 1.6) g.drawImage(this.off, 0, 0, s.W, s.H); else this.close(g, z, s);
    const u = Math.max(this.m * 2.1, 5 * R); for (const [x, y, d] of this.lit) { const e = ease((this.t - 1 - d) / .6); if (e > 0) s.box(x - u * e / 2, y - u * e / 2, u * e, u * e, BLUE); }
    g.restore(); if (this.t < 1.5) return;
    if (X < s.W) { g.save(); g.beginPath(); g.rect(X, 0, s.W, s.H); g.clip(); g.imageSmoothingEnabled = false; g.drawImage(this.wet, 0, 0, s.W, s.H); g.restore(); }
    const px = 17 * R, tag = (t, side, room, color) => { g.font = `600 ${px}px "Funnel Sans", sans-serif`; const w = g.measureText(t).width + px * 1.4; if (room < w + 48 * R) return; const x = side < 0 ? X - 30 * R - w : X + 30 * R; g.fillStyle = color; g.beginPath(); g.roundRect(x, s.H / 2 - px * 1.05, w, px * 2.1, px * .3); g.fill(); s.plain(x + px * .7, s.H / 2 - px * .47, t, px, "#fff", '600 # "Funnel Sans"'); };
    if (X < s.W - 40 * R) { tag("78 right", -1, X, INK); tag("28% would be 8,960", 1, s.W - X, BLUE); }
    const r = 20 * R, x = clamp(X, r + 16 * R, s.W - r - 16 * R), w = 3 * R; g.globalAlpha = clamp(Math.min(X, s.W - X) / (36 * R), 0, 1); s.box(X - w / 2, 0, w, s.H, INK); g.globalAlpha = 1; g.fillStyle = INK; g.beginPath(); g.arc(x, s.H / 2, r, 0, 7); g.fill();
    g.fillStyle = "#fff"; for (const k of [-1, 1]) { g.beginPath(); g.moveTo(x + k * 12 * R, s.H / 2); g.lineTo(x + k * 5 * R, s.H / 2 - 6 * R); g.lineTo(x + k * 5 * R, s.H / 2 + 6 * R); g.fill(); }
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

/* ---- the engine: one square for each tick, each million ticks or each KB ------------------------- */
const small = matchMedia("(max-width: 700px)"), SVG = "http://www.w3.org/2000/svg";
// squares a to b of a block that fills column by column; the last one can be part of a square
const block = (cols, rows, parts) => {
  const s = document.createElementNS(SVG, "svg"); s.setAttribute("viewBox", `0 0 ${cols} ${rows}`); s.setAttribute("aria-hidden", "true");
  for (const [a, b, set] of parts) { let d = ""; for (let i = a; i < b; i++) d += `M${Math.floor(i / rows) + .07} ${i % rows + .07}h${.86 * Math.min(1, b - i)}v.86h${-.86 * Math.min(1, b - i)}z`; const p = document.createElementNS(SVG, "path"); p.setAttribute("d", d); set(p); s.append(p); }
  return s;
};
document.querySelectorAll(".cuts").forEach(f => {
  const rows = +f.dataset.rows, cols = +f.dataset.cols, cls = c => p => p.setAttribute("class", c); let was = 0;
  f.querySelectorAll(".cut").forEach((d, i) => { const n = +d.dataset.n, top = Math.max(was, n), v = block(cols, rows, [[Math.ceil(n), top, cls("was")], [0, n, cls("is")], [Math.ceil(n), top, cls("gone")]]); v.style.setProperty("--i", i); d.append(v); was = n; });
});
const pools = () => document.querySelectorAll(".pool").forEach(d => {
  d.querySelector("svg")?.remove(); const rows = d.classList.contains("wide") ? small.matches ? 20 : 10 : small.matches ? 4 : 6; let at = 0;
  const parts = [...d.querySelectorAll("li")].map(l => { const a = at; at += +l.dataset.n; return [a, at, p => { p.dataset.p = l.dataset.p; }]; }), cols = Math.ceil(at / rows), v = block(cols, rows, parts); v.style.width = `calc(${cols} * var(--cell))`; d.querySelector("h4").after(v);
});
pools(); small.addEventListener("change", pools);

/* ---- put it together --------------------------------------------------------------------------- */
document.querySelectorAll("[data-g]").forEach(d => d.append(...Array.from({ length: +d.dataset.g + +d.dataset.m }, (_, i) => el("i", i < +d.dataset.g ? "g" : "m"))));
$("wall").append(...Array.from({ length: 150 }, (_, i) => { const s = el("i"); s.style.setProperty("--i", i); return s; }));
const meet = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) { e.target.classList.add("met"); meet.unobserve(e.target); } }, { threshold: .5 }); meet.observe($("wall")); document.querySelectorAll(".cuts").forEach(e => meet.observe(e));
document.querySelectorAll("[data-calc]").forEach(r => { calcs[r.dataset.calc] = new Calc(r); });
const main = calcs.main; main.show(replay); calcs.live.show(live);
TEN.forEach(([name], i) => { const b = el("button", "", name); b.type = "button"; b.onclick = () => { live.write(i); near(); }; $("ten").append(b); });
const near = () => { if (matchMedia("(max-width: 700px)").matches) calcs.live.root.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "center" }); };
$("next").onclick = () => { calcs.live.press("enter"); near(); };
for (const c of Object.values(calcs)) c.scr.onmeet = () => c.scene.meet?.();
const solids = new Solids(), many = new Many(), fresh = new Fresh(); sums();
document.querySelectorAll(".prog code").forEach(c => { const t = c.textContent, i = t.indexOf("\n", t.indexOf("Prompt ")) + 1; if (i) c.replaceChildren(el("span", "fed", t.slice(0, i)), t.slice(i)); });   // the calculator's part ends with the Prompt line

const play = seed => { main.tap("enter"); replay.start(seed); };
let part = 81;                                  // beside the words about the second try, the calculator runs the second try
const busy = () => (/desk|ask|menu|info/.test(replay.mode) || replay.own) && performance.now() - replay.used < 12000;          // somebody is using it
const follow = () => { if (loose.matches || !ready) return; const now = $("second").getBoundingClientRect().top < innerHeight * .5 ? 151 : 81; if (now !== part) { part = now; if (replay.seed !== now && !busy()) play(now); } if (lit && !holds(lit)) light(null); };
let ready = false; addEventListener("scroll", follow, { passive: true });
for (const seed of [81, 151]) $("s" + seed).onclick = () => { play(seed); if (loose.matches) main.root.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" }); };
$("real").onclick = () => { const slow = replay.speed > 1; replay.speed = slow ? 1 : 15; $("real").textContent = slow ? "Speed it up again" : "Watch it at real speed"; if (replay.mode !== "run") play(replay.seed); };

/* ---- words that light up their picture ---------------------------------------------------------- */
const spring = (f, k) => on => { f[k].to = on ? 1 : 0; f.scr.dirty = true; }, mark = (id, v) => on => { if (on) $(id).dataset.show = v; else delete $(id).dataset.show; };
const peek = o => on => { replay.look(on ? o : null); if (o.show !== "answer") mark("tries", o.show)(on); };
const LIGHTS = {
  given: peek({ show: "given" }), model: peek({ show: "model" }), tokens: peek({ show: "tokens" }), right: peek({ show: "answer", seed: 81 }), wrong: peek({ show: "answer", seed: 151 }),
  pour: spring(solids, "fill"), all: spring(many, "all"), pair: spring(many, "pair"), flood: on => fresh.set(on ? 0 : 1),
  keys: mark("mem", "keys"), values: mark("mem", "values"), tables: mark("mem", "tables"),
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

// as in the film, loose squares fly in and make the calculator, once
const burst = () => {
  const box = document.querySelector(".story .hold"), w = main.box.offsetWidth; if (calm.matches || !w || scrollY > 200 || !box.offsetWidth) return;
  for (let i = 0; i < 42; i++) {
    const b = el("i", "bit"), z = (.02 + .05 * hash(i)) * w, x = hash(i, 2) * w * .9, y = hash(i, 3) * w * 1.7, a = hash(i, 4) * 6.28, d = w * (.35 + .9 * hash(i, 6)); b.style.cssText = `width:${z}px;height:${z}px;background:${["#1746c4", "#6fb79c", "#14201e"][i % 3]}`; box.append(b);
    b.animate([{ transform: `translate(${x + Math.cos(a) * d}px,${y + Math.sin(a) * d}px) rotate(${hash(i, 8) * 300 - 150}deg)` }, { transform: `translate(${x}px,${y}px) rotate(0deg)`, opacity: 1, offset: .8 }, { transform: `translate(${x}px,${y}px) rotate(0deg)`, opacity: 0 }], { duration: 750 + 450 * hash(i, 9), easing: "cubic-bezier(.3,.7,.2,1)", fill: "forwards" }).onfinish = () => b.remove();
  }
};

function frame(now) {
  const dt = Math.min(.05, Math.max(0, now - last) / 1000); last = now; let busy = false; raf = 0;
  for (const c of [...Object.values(calcs), ...figures]) if (c.frame(dt)) busy = true;
  if (busy && !raf) raf = requestAnimationFrame(frame);
}
Promise.all(['16px "CalcLM Screen"', '600 16px "Funnel Sans"', '600 16px "Funnel Display"'].map(f => document.fonts.load(f))).finally(() => {
  screens.forEach(s => s.fit()); burst(); const go = () => { ready = true; if (replay.mode === "menu") play(81); follow(); }; if (calm.matches) go(); else setTimeout(go, 800);
});
window.__calclm = { replay, live, runs, TEN, figures, calcs, frames: () => raf };
})();
