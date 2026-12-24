"use strict";
// Everything shown here was prepared by dashboard.py from the metrics file. This script only shows, filters and links it.
const V = JSON.parse(document.getElementById("view").textContent);
const $ = (id) => document.getElementById(id);
const NS = document.querySelector(".art svg").namespaceURI;
const store = { get() { try { return localStorage.getItem("pare-theme"); } catch (e) { return null; } }, set(t) { try { localStorage.setItem("pare-theme", t); } catch (e) { /* a page from disk may have no storage */ } } };

function el(tag, props, ...inside) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "on") for (const [n, f] of Object.entries(v)) e.addEventListener(n, f);
    else if (k === "class") e.className = v;
    else if (v !== null && v !== undefined) e.setAttribute(k, v);
  }
  e.append(...inside.filter((x) => x !== null && x !== undefined));
  return e;
}
function shape(tag, props, ...inside) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  e.append(...inside);
  return e;
}
function tabs(where, names, pick, extra) {
  const buttons = names.map((n, i) => el("button", { type: "button", role: "tab", on: { click: () => choose(i) } }, n));
  function choose(i) { buttons.forEach((b, k) => b.setAttribute("aria-selected", String(k === i))); pick(i); }
  $(where).setAttribute("role", "tablist");
  $(where).replaceChildren(...buttons, ...(extra ? [extra] : []));
  choose(0);
}
const tip = el("div", { class: "tip", hidden: "" });
document.body.append(tip);
function hint(e, text) {
  tip.hidden = !text;
  if (!text) return;
  tip.textContent = text;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px";
  tip.style.top = Math.max(8, e.clientY - h - 12) + "px";
}

// -- theme --
function theme(t) {
  document.documentElement.dataset.theme = t;
  for (const b of $("theme").children) b.setAttribute("aria-pressed", String(b.dataset.t === t));
  store.set(t);
}
for (const b of $("theme").children) b.addEventListener("click", () => theme(b.dataset.t));
theme(store.get() === "light" ? "light" : "dark");

// -- shaved down --
let split = 0, words = "";
const search = el("input", { type: "search", placeholder: "filter programs", "aria-label": "filter programs", on: { input: (e) => { words = e.target.value.toLowerCase(); speeds(); } } });
function at(r) { return 100 * Math.min(r, V.speed.over) + "%"; }
function span(kind, i) { return i ? el("span", { class: "span " + kind, style: `left:${at(i[0])};width:calc(${at(i[1])} - ${at(i[0])})` }) : null; }
function speeds() {
  const name = V.speed.tabs[split];
  const rows = V.speed.rows.filter((r) => (split === 0 || r.group === name) && (r.name + " " + r.isa + " " + r.what).toLowerCase().includes(words));
  $("speeds").replaceChildren(el("div", { class: "row key faint" }, el("span", {}, "program"), el("span", {}, V.speed.note), el("span", {}, ""), el("span", { class: "r accent" }, V.product), el("span", { class: "r" }, V.baseline), el("span", { class: "r" }, "")),
    ...rows.flatMap((r) => {
      const more = el("div", { class: "more", hidden: "" }, ...r.more.map(([a, b]) => el("div", {}, a + " ", el("b", {}, b))));
      const b = el("button", { type: "button", class: "row", "aria-expanded": "false", on: { click: () => { more.hidden = !more.hidden; b.setAttribute("aria-expanded", String(!more.hidden)); } } },
        el("span", { class: "name" }, r.name),
        el("span", { class: "track" }, el("span", { class: "fill " + r.tone, style: `width:${at(r.ratio)}` }), span("one", r.interval), span("links", r.links)),
        el("span", { class: r.tone }, r.speed + " " + r.word), el("span", { class: "r" }, r.pare), el("span", { class: "r dim" }, r.base), el("span", { class: "r isa faint" }, r.isa));
      return [b, more];
    }), ...(rows.length ? [] : [el("p", { class: "dim" }, "nothing matches")]));
}
tabs("speed-tabs", V.speed.tabs, (i) => { split = i; speeds(); }, search);

// -- proved before emitted --
let K = null, lane = 0, bytes = "";
const HEX = "0123456789abcdef";
function digit(ch) { return ch ? HEX.indexOf(ch.toLowerCase()) : -1; }
function kernel(i) {
  K = V.kernels[i]; lane = 0; bytes = K.input;
  $("code").replaceChildren(...K.code.map((t, n) => el("div", { class: K.wires.some((w) => w.from === n) ? "has" : "", on: { click: () => link(n, null) } }, t || " ")));
  $("asm").replaceChildren(...K.asm.map((a, n) => el("div", { class: a.op === "-" ? "minus" : "", on: { click: () => link(null, n) } }, el("b", {}, a.op), a.text, el("i", {}, a.note))));
  $("kernel-note").textContent = K.note;
  $("kernel-speed").textContent = K.speed;
  $("kernel-where").textContent = K.where;
  $("kernel-hint").textContent = K.decode === "hex" ? "type other digits, or a wrong one, to see where the kernel stops." : "type other bytes to see their bits.";
  $("kernel-work").textContent = K.work;
  $("typed").value = bytes;
  $("typed-label").textContent = K.input_label;
  $("verdict").textContent = K.verdict;
  $("facts").replaceChildren(...K.facts.map(([a, b, ok]) => el("div", {}, el("span", {}, a), el("b", { class: ok ? "second" : "bad" }, b))));
  $("obligations").replaceChildren(...K.obligations.map((o) => el("li", {}, o)));
  inspect(0);
}
function draw() {
  const s = $("lanes"), W = 12, out = [];
  for (let i = 0; i < 32; i++) {
    const ch = bytes[i] || " ", code = ch.charCodeAt(0) & 255, on = i === lane;
    const g = shape("g", { role: "button", tabindex: "0", "aria-label": "lane " + i });
    g.append(shape("rect", { x: i * W, y: 0, width: W, height: 118, fill: on ? "var(--plus)" : "transparent" }));
    const t = shape("text", { x: i * W + 5.5, y: 11 }); t.textContent = ch; if (on) t.setAttribute("style", "fill:var(--accent);font-weight:700"); g.append(t);
    for (let b = 7; b >= 0; b--) {
      const set = code >> b & 1, y = 20 + (7 - b) * 10;
      g.append(shape("rect", set ? { x: i * W + 1, y, width: W - 3, height: 7.5, fill: on ? "var(--accent)" : "var(--head)" } : { x: i * W + 4.5, y: y + 3, width: 1.8, height: 1.8, fill: "var(--faint)" }));
    }
    const pick = () => inspect(i);
    g.addEventListener("click", pick);
    g.addEventListener("keydown", (e) => {
      const n = { ArrowRight: i + 1, ArrowLeft: i - 1, Enter: i, " ": i }[e.key];
      if (n === undefined) return;
      e.preventDefault(); inspect((n + 32) % 32); $("lanes").children[lane].focus();
    });
    out.push(g);
  }
  if (K.decode === "hex") for (let i = 0; i < 16; i++) {
    const h = digit(bytes[2 * i]), l = digit(bytes[2 * i + 1]), good = h >= 0 && l >= 0, v = h * 16 + l;
    const t = shape("text", { x: i * 2 * W + W - 1, y: 116, style: `fill:var(${good ? "--accent" : "--bad"});font-weight:600` });
    t.textContent = good ? (v > 32 && v < 127 ? String.fromCharCode(v) : v === 32 ? "␣" : "·") : "×";
    out.push(t);
  }
  const x = lane * W + 5.5, y = 58;
  out.push(shape("circle", { cx: x, cy: y, r: 11, fill: "none", stroke: "var(--ground)", "stroke-width": 5 }), shape("circle", { cx: x, cy: y, r: 11, fill: "none", stroke: "var(--second)", "stroke-width": 1.5 }),
    shape("path", { d: `M${x - 16} ${y}h8M${x + 8} ${y}h8M${x} ${y - 16}v8M${x} ${y + 8}v8`, stroke: "var(--second)", "stroke-width": 1.5 }), shape("circle", { cx: x, cy: y, r: 2.4, fill: "var(--second)" }));
  s.replaceChildren(...out);
}
function mark(codes, asms) {
  [...$("code").children].forEach((e, n) => { e.classList.toggle("lit", codes.includes(n)); });
  [...$("asm").children].forEach((e, n) => { e.classList.toggle("lit", asms.includes(n)); });
}
function wires(pairs) {
  const s = $("wires"), box = s.getBoundingClientRect();
  s.replaceChildren(...pairs.flatMap(([a, b, tone]) => {
    const p = a.getBoundingClientRect(), q = b.getBoundingClientRect();
    const range = document.createRange(); range.selectNodeContents(a);
    const x1 = Math.min(range.getBoundingClientRect().right, p.right) - box.left + 8, y1 = p.top + p.height / 2 - box.top, x2 = q.left - box.left - 5, y2 = q.top + q.height / 2 - box.top;
    const turn = Math.max(x1, x2 - 64), d = `M${x1} ${y1}H${turn}C${turn + 40} ${y1} ${x2 - 40} ${y2} ${x2} ${y2}`, c = `var(--${tone})`;
    return [shape("path", { d, fill: "none", stroke: "var(--ground)", "stroke-width": 5.5 }), shape("path", { d, fill: "none", stroke: c, "stroke-width": 1.5 }), shape("circle", { cx: x1, cy: y1, r: 2.6, fill: c }), shape("circle", { cx: x2, cy: y2, r: 2.6, fill: c })];
  }));
}
function inspect(i) {
  lane = i; draw();
  const per = K.lane_bits / 8;
  let l = K.lane_links[Math.floor(i / per) % K.lane_links.length];
  const ch = bytes[i] || " ", out = Math.floor(i / 2), rows = [];
  rows.push(["lane", `${i}, bits ${8 * i} to ${8 * i + 7} of ${K.register}`], ["byte", `'${ch}' = 0x${ch.charCodeAt(0).toString(16).padStart(2, "0")}`]);
  let stop = false;
  if (K.decode === "hex") {
    const v = digit(ch), h = digit(bytes[2 * out]), w = digit(bytes[2 * out + 1]);
    stop = v < 0;
    if (stop && K.bad_link) l = K.bad_link;
    rows.push(["digit", stop ? "none: mask bit " + i + " is set, the kernel stops, the old loop reports the error" : `value ${v}, ${i % 2 ? "the low half" : "the high half"} of byte ${out}`]);
    if (h >= 0 && w >= 0) rows.push(["result", `${h} << 4 | ${w} = 0x${(h * 16 + w).toString(16).padStart(2, "0")}`]);
  } else rows.push(["group", `64-bit lane ${Math.floor(i / per)} of ${32 / per}`]);
  $("trace").replaceChildren(...rows.map(([a, b]) => el("div", {}, el("span", { class: "faint" }, a.padEnd(8)), el("span", { class: a === "digit" && stop ? "bad" : "ink" }, b))),
    el("ul", {}, ...K.lane_obligations.map((o) => el("li", {}, o.replaceAll("{lane}", i).replaceAll("{out}", out)))));
  const code = $("code").children[l.code], asm = $("asm").children[l.asm];
  mark([l.code], [l.asm]);
  requestAnimationFrame(() => wires([[code, $("lanes"), "second"], [code, asm, "accent"]]));
}
function link(code, asm) {
  const w = K.wires.filter((x) => (code === null || x.from === code) && (asm === null || x.to === "asm:" + asm));
  if (!w.length) return;
  mark(w.map((x) => x.from), w.filter((x) => x.to.startsWith("asm:")).map((x) => Number(x.to.slice(4))));
  wires(w.map((x) => [$("code").children[x.from], x.to.startsWith("asm:") ? $("asm").children[Number(x.to.slice(4))] : $("lanes"), x.tone === "second" ? "second" : "accent"]));
}
$("typed").addEventListener("input", (e) => { bytes = e.target.value; inspect(lane); });
tabs("kernel-tabs", V.kernels.map((k) => k.title), kernel);
addEventListener("resize", () => inspect(lane));

// -- caught before codegen --
$("coverage").replaceChildren(...V.coverage.map((s) => el("div", { class: "cov" }, el("span", {}, s.name, s.blind ? el("span", { class: "second small" }, " blind") : null),
  el("div", { class: "stack" }, ...s.parts.map((p) => el("span", { style: `width:${p.share}%;background-image:var(--${p.fill})`, on: { mousemove: (e) => hint(e, `${s.name}, ${s.workloads} programs\n${p.name}: ${p.text}`), mouseleave: () => hint(null, "") } }))),
  el("b", { class: "accent" }, s.firm), el("span", { class: "dim" }, s.explained))));

// -- no layout luck --
function lanesplot(i) {
  const L = V.layout, name = L.tabs[i], rows = L.lanes.filter((v) => i === 0 || v.group === name), s = $("plot"), H = 38, top = 14, left = 150, wide = 560;
  const x = (r) => left + wide * (r - L.low) / (L.high - L.low), out = [];
  for (const t of L.ticks) {
    out.push(shape("path", { d: `M${x(t)} 0V${top + rows.length * H}`, stroke: t === 1 ? "var(--dim)" : "var(--rule)", ...(t === 1 ? {} : { "stroke-dasharray": "1 3" }) }));
    const e = shape("text", { x: x(t), y: top + rows.length * H + 16, "text-anchor": "middle", style: "fill:var(--faint);font-size:11px" }); e.textContent = t.toFixed(2); out.push(e);
  }
  rows.forEach((v, k) => {
    const y = top + k * H + H / 2, say = (text, more) => { const e = shape("text", more); e.textContent = text; out.push(e); };
    say(v.name, { x: 0, y: y + 4 });
    say(v.speed, { x: 726, y: y + 4, style: `fill:var(--${v.tone});font-weight:600` });
    say(v.word, { x: 860, y: y + 4, "text-anchor": "end", style: "fill:var(--dim)" });
    out.push(shape("path", { d: `M${left} ${y}h${wide}`, stroke: "var(--rule)" }));
    v.dots.forEach((dots, side) => {
      let row = 0, last = -9;
      for (const [r, t] of dots) {
        const cx = x(r); row = cx - last < 4 ? (row + 1) % 3 : 0; last = cx;
        const c = shape("circle", { class: "hot", cx, cy: y + (side ? 1 : -1) * (4.4 + row * 3.2), r: 2, fill: side ? "var(--accent)" : "transparent", stroke: side ? "none" : "var(--dim)" });
        c.addEventListener("mousemove", (e) => hint(e, `${v.name}, ${side ? V.product : V.baseline}\n${t} in one link order, ${r.toFixed(3)} of the mean`));
        c.addEventListener("mouseleave", () => hint(null, ""));
        out.push(c);
      }
    });
    const [a, b] = v.interval.map(x), m = x(v.ratio), d = `M${a} ${y - 5}v10M${b} ${y - 5}v10M${a} ${y}H${b}`;
    out.push(shape("path", { d, stroke: "var(--ground)", "stroke-width": 4.5 }), shape("path", { d, stroke: "var(--head)", "stroke-width": 1.5 }),
      shape("path", { d: `M${m} ${y - 16}L${m + 2} ${y}L${m} ${y + 17}L${m - 2} ${y}Z`, fill: `var(--${v.tone})`, stroke: "var(--ground)", "stroke-width": 1 }));
  });
  s.setAttribute("viewBox", `0 0 862 ${top + rows.length * H + 24}`);
  s.replaceChildren(...out);
}
tabs("layout-tabs", V.layout.tabs, lanesplot);

// -- embed --
let snippet = 0;
tabs("embed-tabs", V.embed.map((e) => e.name), (i) => { snippet = i; $("snippet").textContent = V.embed[i].text; });
$("copy").addEventListener("click", async () => {
  const text = V.embed[snippet].text;
  let ok = true;
  try { await navigator.clipboard.writeText(text); } catch (e) {
    const area = el("textarea", { style: "position:fixed;opacity:0" }); area.value = text; document.body.append(area); area.select();
    ok = document.execCommand("copy"); area.remove();
  }
  $("copy").textContent = ok ? "copied" : "select and copy by hand";
  setTimeout(() => { $("copy").textContent = "copy"; }, 1600);
});
