// The interactive figures. Each mount function builds one figure inside the element it is given, so several
// can share a page. They compute from the exported weights with CT.Model and CT.Walk (core.js).
(() => {
  const NAMES = ["+x", "−x", "+y", "−y", "+z", "−z"];
  const TURNS = ["x +90°", "x −90°", "y +90°", "y −90°", "z +90°", "z −90°"];
  const ROUTES = [
    { name: "Turn about x, then turn back", tokens: [0, 1] },
    { name: "One quarter turn about z", tokens: [4] },
    { name: "Two quarter turns about z", tokens: [4, 4] },
    { name: "Turn about x, then z, then y", tokens: [0, 5, 2] },
  ];
  // The page opens a few turns into a walk, so the difference between the two vectors is visible before any click.
  const OPENING = [4, 0, 3, 4];
  const CSS_OF_LAB = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; // css x = lab x, css y = -lab z (screen down), css z = lab y

  function scaffold(root, heading, title, lede, body) {
    root.classList.add("ct");
    root.innerHTML = `<${heading} class="ct-title"></${heading}><p class="lede"></p>${body}`;
    root.querySelector(".ct-title").textContent = title;
    root.querySelector(".lede").textContent = lede;
    return (name) => root.querySelector(`[data-el="${name}"]`);
  }

  function percent(x) {
    if (x >= 0.995 && x < 1.005) return "100%";
    if (x >= 0.1) return Math.round(x * 100) + "%";
    if (x >= 0.001) return (x * 100).toFixed(1) + "%";
    if (x >= 1e-6) return (x * 100).toPrecision(1).replace(/\.?0+$/, "") + "%";
    return "under 0.0001%";
  }

  // ------------------------------------------------------------------ steering: carried against unchanged
  CT.mountSteering = function (root, DATA, opts = {}) {
    const loops = opts.mode === "loops";
    const q = scaffold(root, opts.heading || "h1",
      loops ? "Four ways home, four different vectors" : "Carry a steering vector, or keep it fixed",
      loops
        ? "Each route turns the cube and brings the marked face back to where it started. As far as its readout can tell, the network ends in the same state every time, but the carried vector does not come back the same. In the last route every turn moves the marked face somewhere new, and none spins it in place. Press a route to watch it."
        : "Turn the cube. An arrow painted on the marked face starts out pointing at +x, and a steering vector was fitted there, aimed at +x. One copy is pushed through the network's own Jacobians as it reads each turn; the other is left alone. The bars show what each copy does to the network's output: one follows the arrow, the other keeps its first aim.",
      `<div class="row tabs" data-el="tabs" role="group" aria-label="Network"></div>
       <p class="blurb" data-el="blurb"></p>
       <div class="grid">
         <section>
           <div class="stage" aria-hidden="true"><div class="scene" data-el="scene"></div><div class="overlay" data-el="overlay"></div></div>
           <div class="legend">
             <span><span class="key answer"></span>marked face points here</span>
             <span><span class="key carried"></span>painted arrow points here</span>
             <span><span class="key unchanged"></span>vector was aimed here</span>
           </div>
           <div class="row" data-el="routes" hidden></div>
           <div class="controls" data-el="turns" role="group" aria-label="Turn the cube"></div>
           <div class="row" data-el="actions"></div>
           <p class="status" data-el="status" aria-live="polite"></p>
         </section>
         <section class="panels">
           <div class="panel" data-el="looptable" hidden></div>
           <div class="pair">
             <div class="panel carried"><h4>Vector carried by the network</h4>
               <div class="bars diverging" data-el="c-bars"></div><div class="ticks" data-el="c-ticks"></div><p class="fact" data-el="c-fact"></p></div>
             <div class="panel unchanged"><h4>Same vector, unchanged</h4>
               <div class="bars diverging" data-el="u-bars"></div><div class="ticks" data-el="u-ticks"></div><p class="fact" data-el="u-fact"></p></div>
           </div>
           <div class="panel" data-el="tracepanel"><h4>Strength of each vector's effect since it was fitted</h4>
             <svg class="trace" data-el="trace" role="img" aria-label="Strength of the carried and unchanged vectors against tokens since fitting"></svg></div>
           <div class="panel"><h4>What the network says</h4>
             <div class="bars" data-el="p-bars"></div><div class="ticks" data-el="p-ticks"></div><p class="fact" data-el="p-fact"></p></div>
         </section>
       </div>
       <p class="note">These are the trained networks from the repository, running in your browser. The cube shows the task; the bars are computed from the network's state. Strength is the vector's squared length in the output Fisher metric, which is twice the KL divergence it causes per unit of scale squared. Bars for the two vectors show the first-order change in each output probability, scaled to the largest.</p>`);

    const models = DATA.models.map((m) => new CT.Model(m));
    let current = Math.max(0, models.findIndex((m) => m.key === "orthogonal"));
    let walk, busy = false;
    const loopResults = ROUTES.map(() => null);
    let activeRoute = null; // the route last played, highlighted on its button and its table row

    // cube
    const size = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--cube")) || 112;
    ["", "rotateY(90deg)", "rotateZ(90deg)"].forEach((t) => {
      const a = document.createElement("div");
      a.className = "axis";
      a.style.transform = t;
      q("scene").appendChild(a);
    });
    const cube = document.createElement("div");
    cube.className = "cube";
    ["translateZ(H)", "rotateY(180deg) translateZ(H)", "rotateY(90deg) translateZ(H)", "rotateY(-90deg) translateZ(H)",
      "rotateX(90deg) translateZ(H)", "rotateX(-90deg) translateZ(H)"].forEach((t, i) => {
      const f = document.createElement("div");
      f.className = "face" + (i === 4 ? " marked" : "");
      f.style.transform = t.replace("H", size / 2 + "px");
      if (i === 4) f.innerHTML = '<svg viewBox="0 0 100 100"><path class="arrow-line" d="M26 50 H66"/><path class="arrow-head" d="M62 32 L88 50 L62 68 Z"/></svg>';
      cube.appendChild(f);
    });
    q("scene").appendChild(cube);
    // Labels sit in a flat layer above the cube, at the projected position of each lab direction, so none is hidden.
    const dirLabels = DATA.task.normals.map((n, i) => {
      const el = document.createElement("div");
      el.className = "dir";
      el.textContent = NAMES[i];
      const [x, y, z] = CT.matVec(CSS_OF_LAB, n).map((v) => v * 128);
      const yaw = (-34 * Math.PI) / 180, pitch = (-24 * Math.PI) / 180;
      const x1 = x * Math.cos(yaw) + z * Math.sin(yaw), z1 = -x * Math.sin(yaw) + z * Math.cos(yaw);
      el.style.left = x1.toFixed(1) + "px";
      el.style.top = (y * Math.cos(pitch) - z1 * Math.sin(pitch)).toFixed(1) + "px";
      q("overlay").appendChild(el);
      return el;
    });
    function showCube() {
      const m = CT.matMul(CT.matMul(CSS_OF_LAB, walk.rot), CT.transpose(CSS_OF_LAB));
      cube.style.transform = `matrix3d(${m[0][0]},${m[1][0]},${m[2][0]},0,${m[0][1]},${m[1][1]},${m[2][1]},0,${m[0][2]},${m[1][2]},${m[2][2]},0,0,0,0,1)`;
      dirLabels.forEach((el, i) => {
        el.classList.toggle("answer", i === walk.answer);
        el.classList.toggle("carried", i === walk.arrow);
        el.classList.toggle("unchanged", i === walk.target);
      });
    }

    // controls
    function button(parent, label, fn) {
      const b = document.createElement("button");
      b.textContent = label;
      b.addEventListener("click", () => { if (!busy) fn(); });
      q(parent).appendChild(b);
      return b;
    }
    models.forEach((m, i) => button("tabs", m.label, () => { current = i; restart(true); }));
    TURNS.forEach((label, tok) => button("turns", label, () => { walk.press(tok); render(); }));
    function play(tokens, done) {
      busy = true;
      root.querySelectorAll("button").forEach((b) => { b.disabled = true; });
      let i = 0;
      const tick = () => {
        if (i < tokens.length) {
          walk.press(tokens[i++]);
          render();
          setTimeout(tick, 520);
        } else {
          busy = false;
          root.querySelectorAll("button").forEach((b) => { b.disabled = false; });
          if (done) done();
        }
      };
      setTimeout(tick, 150);
    }
    if (loops) {
      q("routes").hidden = false;
      q("looptable").hidden = false;
      q("turns").hidden = true; // the routes are the whole experiment here
      q("tracepanel").hidden = true;
      ROUTES.forEach((route, i) => button("routes", route.name, () => { activeRoute = i; renderLoops(); walk.reset(); render(); play(route.tokens); }));
    } else {
      button("actions", "10 random turns", () => play(Array.from({ length: 10 }, () => Math.floor(Math.random() * 6))));
      button("actions", "Fit a new vector here", () => { walk.refit(); render(); });
    }
    button("actions", "Start again", () => restart(false));

    function restart(opening) {
      walk = new CT.Walk(DATA.task, models[current]);
      if (loops) {
        // Run every route once, silently, so the table shows the result before any click.
        activeRoute = null;
        ROUTES.forEach((route, i) => {
          const w = new CT.Walk(DATA.task, models[current]);
          route.tokens.forEach((t) => w.press(t));
          loopResults[i] = w.history[w.history.length - 1];
        });
        renderLoops();
      } else if (opening) {
        OPENING.forEach((t) => walk.press(t));
      }
      render();
    }

    // readouts
    function bars(id, values, diverging, gone) {
      const el = q(id + "-bars");
      el.classList.toggle("gone", !!gone);
      const scale = Math.max(...values.map(Math.abs), 1e-300);
      el.innerHTML = values.map((v) => {
        const h = diverging ? (Math.abs(v) / scale) * 48 : v * 100;
        const pos = diverging ? (v >= 0 ? `bottom:50%;height:${h}%` : `top:50%;height:${h}%`) : `bottom:0;height:${h}%`;
        return `<div class="col"><div class="bar" style="${pos}"></div></div>`;
      }).join("");
    }
    function ticks(id, hit) {
      q(id + "-ticks").innerHTML = NAMES.map((n, i) => `<span class="${i === hit ? "hit" : ""}">${n}</span>`).join("");
    }
    // The carried copy is judged against the painted arrow; the unchanged copy against the output it was first aimed at.
    function vectorFact(id, m, now) {
      const gone = m.strength < 1e-6, arrow = now.shouldPush, aim = now.target;
      bars(id, m.dp, true, gone);
      ticks(id, gone ? -1 : m.pushes);
      let verdict;
      if (gone) verdict = `<span class="miss">Its effect has all but vanished.</span>`;
      else if (id === "c") {
        verdict = m.pushes === arrow ? `<span class="ok">Pushes toward ${NAMES[m.pushes]}, where the painted arrow points.</span>`
          : `<span class="miss">Pushes toward ${NAMES[m.pushes]}. The painted arrow points to ${NAMES[arrow]}.</span>`;
      } else {
        const where = arrow === aim ? "The painted arrow points there too." : `The painted arrow now points to ${NAMES[arrow]}.`;
        verdict = m.pushes === aim ? `<span class="aim">Still pushes toward ${NAMES[aim]}, its first aim.</span> ${where}`
          : `<span class="aim">Its largest effect is now on ${NAMES[m.pushes]}; it was aimed at ${NAMES[aim]}.</span> ${where}`;
      }
      q(id + "-fact").innerHTML = `${verdict}<br>Strength <b>${percent(m.strength)}</b> of when it was fitted. Agreement with the original effect, turned with the cube: <b>${m.match.toFixed(2)}</b>.`;
    }
    function trace() {
      if (loops) return;
      // Drawn at the element's own pixel width, so the labels stay at their set size on a narrow screen.
      const width = Math.max(300, q("trace").clientWidth || 640);
      q("trace").setAttribute("viewBox", `0 0 ${width} 176`);
      const hist = walk.history, n = Math.max(20, hist.length - 1), x1 = width - 84;
      const X = (t) => 64 + (t / n) * (x1 - 64);
      const Y = (s) => 12 + ((2 - Math.max(-8, Math.min(2, Math.log10(Math.max(s, 1e-300))))) / 10) * 130;
      const labels = [[2, "100×"], [0, "100%"], [-2, "1%"], [-4, "0.01%"], [-6, "0.0001%"], [-8, "lower"]];
      let svg = labels.map(([e, text]) => `<line class="gridline" x1="64" x2="${x1}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}"/><text x="58" y="${Y(10 ** e) + 4}" text-anchor="end">${text}</text>`).join("");
      const path = (key) => hist.map((m, t) => `${t ? "L" : "M"}${X(t).toFixed(1)} ${Y(m[key].strength).toFixed(1)}`).join(" ");
      svg += `<path class="u" d="${path("unchanged")}"/><path class="c" d="${path("carried")}"/>`;
      const last = hist[hist.length - 1], t = hist.length - 1;
      let yc = Y(last.carried.strength), yu = Y(last.unchanged.strength);
      if (Math.abs(yc - yu) < 15) { const mid = (yc + yu) / 2, up = yc <= yu; yc = mid + (up ? -8 : 8); yu = mid + (up ? 8 : -8); }
      svg += `<text class="cl" x="${X(t) + 6}" y="${yc + 4}">carried</text><text class="ul" x="${X(t) + 6}" y="${yu + 4}">unchanged</text>`;
      svg += `<text x="64" y="170">0</text><text x="${X(n)}" y="170" text-anchor="end">${n} tokens since fitting</text>`;
      q("trace").innerHTML = svg;
    }
    function renderLoops() {
      const rows = ROUTES.map((route, i) => {
        const r = loopResults[i];
        return `<tr${i === activeRoute ? ' class="sel" aria-current="true"' : ""}><td>${route.name}</td><td><b>${r.carried.strength < 1e-6 ? "nothing: the effect has vanished" : NAMES[r.carried.pushes]}</b></td><td>${percent(r.carried.strength)}</td><td>${NAMES[r.says]}</td></tr>`;
      }).join("");
      q("routes").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === activeRoute));
      q("looptable").innerHTML = `<h4>The carried vector, back at the start</h4><table class="routes"><thead><tr><th>Route</th><th>Now pushes toward</th><th>Strength</th><th>Network says</th></tr></thead><tbody>${rows}</tbody></table>`;
    }
    function render() {
      const m = models[current], now = walk.history[walk.history.length - 1];
      q("tabs").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === current));
      const defect = m.defect < 1e-9 ? "0, to rounding error" : m.defect < 0.001 ? m.defect.toFixed(5) : m.defect.toFixed(m.defect < 0.1 ? 3 : 2);
      q("blurb").textContent = `${m.blurb} Isometry defect δ = ${defect}.`;
      showCube();
      bars("p", now.p, false);
      ticks("p", now.says);
      q("p-fact").innerHTML = now.says === now.answer ? `It says <b>${NAMES[now.says]}</b>, which is where the marked face points.`
        : `<span class="miss">It says ${NAMES[now.says]}, but the marked face points ${NAMES[now.answer]}.</span>`;
      vectorFact("c", now.carried, now);
      vectorFact("u", now.unchanged, now);
      trace();
      const home = now.answer === DATA.task.start && walk.sinceFit > 0;
      q("status").textContent = (loops && activeRoute !== null ? `Route: ${ROUTES[activeRoute].name}. ` : "") +
        `${walk.sinceFit} token${walk.sinceFit === 1 ? "" : "s"} since the vector was fitted.` +
        (home ? ` The marked face is back at ${NAMES[DATA.task.start]}.` : "") +
        (walk.steps > 24 ? " The networks were trained on sequences of 24 tokens; this walk is now longer than that." : "");
    }
    restart(true);
    window.addEventListener("resize", trace);
  };

  // ------------------------------------------------------------------ one step, number by number
  CT.mountStep = function (root, DATA, opts = {}) {
    const q = scaffold(root, opts.heading || "h1", "One step inside the network",
      "Pick a network and a turn. Every cell is one number inside the network: blue is positive, orange is negative, and darker is larger. The top row is the network's own computation. The bottom row sends a nudge through the same step.",
      `<div class="row tabs" data-el="tabs" role="group" aria-label="Network"></div>
       <p class="blurb" data-el="blurb"></p>
       <div class="row" data-el="turns" role="group" aria-label="Turn the cube"><span>Turn</span></div>
       <p class="status" data-el="status" aria-live="polite"></p>
       <h4>The network reads the turn</h4>
       <div class="pipe" data-el="main"></div>
       <h4>A fresh nudge takes this step</h4>
       <div class="pipe" data-el="nudge"></div>
       <p class="note" data-el="note"></p>`);
    const models = DATA.models.map((m) => new CT.Model(m));
    let current = Math.max(0, models.findIndex((m) => m.key === (opts.start || "handbuilt")));
    let walk;

    const fmt = (v) => {
      if (Math.abs(v) < 5e-3) return "0";
      return (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2).replace(/\.?0+$/, "")).replace("-", "−");
    };
    // A block of cells. kind sets the cell width; values are shaded on the block's own scale.
    function cells(values, cols, kind, numbers, mode) {
      const scale = Math.max(...values.map(Math.abs), 1e-12);
      const body = values.map((v) => {
        const pct = Math.round(Math.min(1, Math.abs(v) / scale) * 62);
        const colour = mode === "plain" ? "var(--ink)" : v >= 0 ? "var(--carried)" : "var(--unchanged)";
        return `<i style="background:color-mix(in srgb, ${colour} ${pct}%, var(--tint))">${numbers ? fmt(v) : ""}</i>`;
      }).join("");
      return `<div class="cells ${kind}" style="grid-template-columns:repeat(${cols}, var(--cw))">${body}</div>`;
    }
    const block = (caption, inner) => `<div class="blk"><p class="cap">${caption}</p>${inner}</div>`;
    const op = (text) => `<div class="op">${text}</div>`;

    function show(tok) {
      const m = models[current], d = m.d, numbers = d <= 5;
      const before = walk.h.slice(), faceBefore = walk.answer, target = walk.arrow;
      const nudge = m.fit(before, target);
      const strengthBefore = m.effect(before, nudge).strength;
      walk.press(tok);
      const after = walk.h, nudgeAfter = m.transport(after, tok, nudge);
      const kept = m.effect(after, nudgeAfter).strength / strengthBefore;
      const scores = m.readout(after, true), probs = m.probs(after), says = probs.indexOf(Math.max(...probs));

      const matrix = Array.from({ length: d * d }, (_, i) => m.w[tok * d * d + i]);
      const readout = Array.from({ length: d * 6 }, (_, i) => m.out_w[(i % 6) * d + Math.floor(i / 6)]); // d rows, one column per answer
      root.style.setProperty("--n", d);
      root.classList.toggle("big", numbers);

      // Written in the order of the arithmetic: the matrix multiplies the state, which stands as a column on its right.
      let main = block(`Matrix for ${TURNS[tok]}`, cells(matrix, d, "mat", numbers)) + op("×") + block("State before", cells(before, 1, "vec", numbers));
      if (m.tanh) {
        const bias = Array.from({ length: d }, (_, i) => m.b[tok * d + i]);
        main += op("+") + block("Bias", cells(bias, 1, "vec", numbers)) + op("tanh →");
      } else main += op("=");
      main += block("State after", cells(after, 1, "vec", numbers)) + op("→");
      main += `<div class="blk"><p class="cap">Readout weights</p>${cells(readout, 6, "out", numbers)}
        <p class="cap sub">Scores</p>${cells(scores, 6, "out tall", numbers)}
        <p class="cap sub">Says</p>
        <div class="cells out" style="grid-template-columns:repeat(6, var(--cw))">${probs.map((pk) => `<i class="pb"><b style="height:${(pk * 100).toFixed(1)}%"></b></i>`).join("")}</div>
        <div class="cells out" style="grid-template-columns:repeat(6, var(--cw))">${NAMES.map((n, k) => `<i class="lab${k === says ? " hit" : ""}">${n}</i>`).join("")}</div></div>`;
      q("main").innerHTML = main;

      let row = op("The same matrix ×") + block("Nudge before", cells(nudge, 1, "vec", numbers));
      if (m.tanh) row += op("then, unit by unit, ×") + block("Slope of tanh", cells(after.map((x) => 1 - x * x), 1, "vec", numbers, "plain"));
      row += op("=") + block("Nudge after", cells(nudgeAfter, 1, "vec", numbers));
      const why = !m.tanh ? "A rotation moves the nudge without shrinking it, and the readout sees it just as strongly afterwards."
        : kept < 0.9 ? "Each number of the nudge is multiplied by the slope of tanh at that unit. Slopes below 1 shrink it."
          : "The slopes of tanh are close to 1 here, so little is lost.";
      row += `<div class="blk txt"><p class="cap">Effect of the nudge on the output</p><p class="big-number">100% → ${percent(kept)}</p><p>${why}</p></div>`;
      q("nudge").innerHTML = row;

      q("status").innerHTML = `Step ${walk.steps}. Before the turn the marked face points <b>${NAMES[faceBefore]}</b>. After <b>${TURNS[tok]}</b> it points <b>${NAMES[walk.answer]}</b>, and the network says <b>${NAMES[says]}</b> (${Math.round(probs[says] * 100)}%).`;
      q("tabs").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === current));
      q("blurb").textContent = m.blurb;
      q("note").textContent = (numbers ? "" : "With 32 units the numbers are too many to print, so only the shading is shown. ") +
        "Each block is shaded on its own scale. The readout weights have one column per answer; a score is that column, weighted by the state after and added up, plus a small bias that is not drawn. The nudge is a steering vector fitted at the state before the turn; its effect is its squared length in the output Fisher metric, which is twice the KL divergence it causes per unit of scale squared. Press another turn to take the next step from where this one ended.";
    }
    function restart() {
      walk = new CT.Walk(DATA.task, models[current]);
      show(0);
    }
    models.forEach((m, i) => {
      const b = document.createElement("button");
      b.textContent = m.label;
      b.addEventListener("click", () => { current = i; restart(); });
      q("tabs").appendChild(b);
    });
    TURNS.forEach((label, tok) => {
      const b = document.createElement("button");
      b.textContent = label;
      b.addEventListener("click", () => show(tok));
      q("turns").appendChild(b);
    });
    const again = document.createElement("button");
    again.textContent = "Start again";
    again.addEventListener("click", restart);
    q("turns").appendChild(again);
    restart();
  };

  // ------------------------------------------------------------------ the 80 runs of the tanh sweep
  CT.mountRuns = function (root, DATA, opts = {}) {
    const LAMS = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];
    const AXES = {
      sigma50: { label: "Noise tolerance", title: "Noise per step that halves accuracy at 200 tokens", max: 0.18, ticks: [0, 0.05, 0.1, 0.15] },
      accuracy_at_200_steps: { label: "Accuracy at 200 tokens", title: "Accuracy at 200 tokens, trained on 24", max: 1.05, ticks: [0, 0.25, 0.5, 0.75, 1] },
      tanh_slope_mean: { label: "How linear", title: "Mean slope of tanh at visited states (1 = linear)", max: 1.05, ticks: [0, 0.25, 0.5, 0.75, 1] },
      readout_norm: { label: "Readout size", title: "Norm of the readout weights", max: 10.5, ticks: [0, 2.5, 5, 7.5, 10] },
    };
    const q = scaffold(root, opts.heading || "h1",
      "No run of the tanh network reaches the threshold, and the ones that get close pay for it",
      "Each point is one trained network: 8 penalty strengths, 5 seeds, with the readout free to grow or capped. Left is closer to carrying vectors faithfully. Pick what to plot, then hover, tap or tab to a point to read that run.",
      `<div class="row" data-el="ysel" role="group" aria-label="Vertical axis"><span>Plot</span></div>
       <div class="row" data-el="armsel" role="group" aria-label="Readout"><span>Readout</span></div>
       <p class="axis-caption" data-el="ytitle"></p>
       <svg data-el="plot" role="img" aria-label="Scatter plot of the 80 runs"></svg>
       <p class="axis-caption centre">Isometry defect δ (0 = vectors carried faithfully). <span class="threshold-text">Dashed line: the 0.05 threshold.</span></p>
       <div class="legend" data-el="legend"></div>
       <div class="detail" data-el="detail" aria-live="polite"></div>
       <p class="note">The grey band on the noise-tolerance plot is the range for the five rotation-constrained networks, whose defect is under 0.04. Noise tolerance is the noise added to the state at every step, as a fraction of the distance between neighbouring states, at which accuracy at 200 tokens falls to 50%. It is 0 for runs already under 50% with no noise. Loop error is how far the network's transport round loops of up to 8 tokens is from preserving lengths (0 = preserved).</p>`);
    let ykey = "sigma50", arm = "both";
    let selected = DATA.runs.reduce((best, r, i) => (r.delta < DATA.runs[best].delta ? i : best), 0);
    const X0 = 52, Y0 = 20, XMIN = Math.log10(0.04), XMAX = Math.log10(1.1);
    function choices(parent, items, set) {
      items.forEach(([key, label]) => {
        const b = document.createElement("button");
        b.textContent = label;
        b.dataset.key = key;
        b.addEventListener("click", () => { set(key); draw(); });
        q(parent).appendChild(b);
      });
    }
    choices("ysel", Object.entries(AXES).map(([k, v]) => [k, v.label]), (k) => { ykey = k; });
    choices("armsel", [["both", "Both"], ["free", "Free"], ["capped", "Capped"]], (k) => { arm = k; });
    function draw() {
      q("ysel").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.key === ykey));
      q("armsel").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.key === arm));
      // If the selected run has just been filtered out, select the lowest-defect run that is still shown.
      if (arm !== "both" && DATA.runs[selected].arm !== arm) {
        selected = DATA.runs.reduce((best, r, i) => (r.arm === arm && (best < 0 || r.delta < DATA.runs[best].delta) ? i : best), -1);
      }
      const axis = AXES[ykey];
      // Drawn at its own pixel width, so labels keep their set size on a narrow screen.
      const width = Math.max(300, q("plot").clientWidth || 720), height = Math.round(Math.min(380, Math.max(280, width * 0.55)));
      q("plot").setAttribute("viewBox", `0 0 ${width} ${height}`);
      const X1 = width - 14, Y1 = height - 30;
      const px = (d) => X0 + ((Math.log10(d) - XMIN) / (XMAX - XMIN)) * (X1 - X0);
      const py = (v) => Y1 - (v / axis.max) * (Y1 - Y0);
      q("ytitle").textContent = axis.title;
      let svg = "";
      if (ykey === "sigma50") {
        const [lo, hi] = DATA.orthogonal.sigma50;
        svg += `<rect class="band" x="${X0}" width="${X1 - X0}" y="${py(hi)}" height="${py(lo) - py(hi)}"/><text x="${X1 - 6}" y="${py(hi) - 5}" text-anchor="end">rotation-constrained networks</text>`;
      }
      axis.ticks.forEach((t) => { svg += `<line class="gridline" x1="${X0}" x2="${X1}" y1="${py(t)}" y2="${py(t)}"/><text x="${X0 - 8}" y="${py(t) + 4}" text-anchor="end">${ykey === "accuracy_at_200_steps" ? Math.round(t * 100) + "%" : t}</text>`; });
      [0.05, 0.1, 0.2, 0.5, 1].forEach((t) => { svg += `<text x="${px(t)}" y="${Y1 + 20}" text-anchor="middle">${t}</text>`; });
      svg += `<line class="threshold" x1="${px(0.05)}" x2="${px(0.05)}" y1="${Y0}" y2="${Y1}"/>`;
      DATA.runs.forEach((r, i) => {
        if (arm !== "both" && r.arm !== arm) return;
        const x = px(r.delta).toFixed(1), y = py(r[ykey]).toFixed(1), s = 6;
        const attrs = `class="pt l${LAMS.indexOf(r.lam)}${i === selected ? " sel" : ""}" data-i="${i}" tabindex="0" role="button" aria-label="${r.arm} readout, penalty ${r.lam}, seed ${r.seed}"`;
        svg += r.arm === "free" ? `<circle ${attrs} cx="${x}" cy="${y}" r="${s}"/>` : `<rect ${attrs} x="${x - s + 0.5}" y="${y - s + 0.5}" width="${2 * s - 1}" height="${2 * s - 1}"/>`;
      });
      q("plot").innerHTML = svg;
      const r = DATA.runs[selected];
      q("detail").innerHTML = `<b>${r.arm === "free" ? "Free" : "Capped"} readout, penalty strength ${r.lam}, seed ${r.seed}</b>
        <dl><div><dt>Isometry defect δ</dt><dd>${r.delta.toFixed(3)}</dd></div>
        <div><dt>Accuracy at 24 tokens</dt><dd>${(r.accuracy * 100).toFixed(1)}%</dd></div>
        <div><dt>Accuracy at 200 tokens</dt><dd>${(r.accuracy_at_200_steps * 100).toFixed(1)}%</dd></div>
        <div><dt>Noise tolerance</dt><dd>${r.sigma50.toFixed(3)}</dd></div>
        <div><dt>Mean slope of tanh</dt><dd>${r.tanh_slope_mean.toFixed(2)}</dd></div>
        <div><dt>Readout size</dt><dd>${r.readout_norm.toFixed(2)}</dd></div>
        <div><dt>Loop error</dt><dd>${r.fisher_orthogonality.toFixed(2)}</dd></div></dl>`;
    }
    function pick(e) {
      const i = e.target && e.target.dataset ? e.target.dataset.i : undefined;
      if (i === undefined || Number(i) === selected) return;
      selected = Number(i);
      const focused = document.activeElement && root.contains(document.activeElement) ? document.activeElement.dataset.i : undefined;
      draw();
      if (focused !== undefined) { const el = q("plot").querySelector(`.pt[data-i="${focused}"]`); if (el) el.focus(); }
    }
    ["pointerover", "click", "focusin"].forEach((type) => q("plot").addEventListener(type, pick));
    q("legend").innerHTML = `<span>Penalty strength:</span>` + LAMS.map((l, i) => `<span><svg viewBox="0 0 14 14"><circle class="l${i}" cx="7" cy="7" r="6"/></svg>${l}</span>`).join("") +
      `<span><svg viewBox="0 0 14 14"><circle class="l0" cx="7" cy="7" r="6"/></svg>circle: free readout</span><span><svg viewBox="0 0 14 14"><rect class="l0" x="1.5" y="1.5" width="11" height="11"/></svg>square: capped readout</span>`;
    window.addEventListener("resize", draw);
    draw();
  };

  // ------------------------------------------------------------------ defect against how exact the fit is
  CT.mountPlateau = function (root, DATA, opts = {}) {
    const q = scaffold(root, opts.heading || "h1",
      "The rotation-constrained network carries vectors as faithfully as it fits the task",
      "Each point is one moment during training, for five seeds. The further left, the closer the network's output is to the best possible. The untrained networks, before the first training step, are left out. Hover or tap a point to read it.",
      `<p class="axis-caption">Isometry defect δ</p>
       <svg data-el="plot" role="img" aria-label="Isometry defect against excess training loss, log-log"></svg>
       <p class="axis-caption centre">Excess loss over the best possible (nats)</p>
       <div class="legend">
         <span><svg viewBox="0 0 14 14"><circle class="fit" cx="7" cy="7" r="5"/></svg>five-dimensional solution</span>
         <span><svg viewBox="0 0 14 14"><circle class="plateau" cx="7" cy="7" r="5"/></svg>three-dimensional solution (the plateau)</span>
       </div>
       <div class="detail" data-el="detail" aria-live="polite"></div>`);
    const pts = DATA.plateau.points;
    let selected = pts.reduce((best, p, i) => (p.delta < pts[best].delta ? i : best), 0);
    const exp = (v) => "10" + String(v).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
    function draw() {
      const width = Math.max(300, q("plot").clientWidth || 720), height = Math.round(Math.min(360, Math.max(260, width * 0.5)));
      q("plot").setAttribute("viewBox", `0 0 ${width} ${height}`);
      const X0 = 52, X1 = width - 14, Y0 = 14, Y1 = height - 30, XA = -15.5, XB = 0.5, YA = -8, YB = 0.6;
      const px = (e) => X0 + ((Math.log10(e) - XA) / (XB - XA)) * (X1 - X0);
      const py = (d) => Y1 - ((Math.log10(d) - YA) / (YB - YA)) * (Y1 - Y0);
      let svg = "";
      [-8, -6, -4, -2, 0].forEach((t) => { svg += `<line class="gridline" x1="${X0}" x2="${X1}" y1="${py(10 ** t)}" y2="${py(10 ** t)}"/><text x="${X0 - 8}" y="${py(10 ** t) + 4}" text-anchor="end">${t === 0 ? "1" : exp(t)}</text>`; });
      (width < 480 ? [-15, -10, -5, 0] : [-15, -12, -9, -6, -3, 0]).forEach((t) => { svg += `<text x="${px(10 ** t)}" y="${Y1 + 20}" text-anchor="middle">${t === 0 ? "1" : exp(t)}</text>`; });
      const c = DATA.plateau.ratio;
      svg += `<path class="guide" d="M${px(1e-15)} ${py(c * Math.sqrt(1e-15))} L${px(1e-3)} ${py(c * Math.sqrt(1e-3))}"/>`;
      svg += `<text class="strong" x="${px(1e-10)}" y="${py(c * Math.sqrt(1e-10)) + 26}">δ = ${c.toFixed(1)} × √(excess loss)</text>`;
      pts.forEach((p, i) => {
        svg += `<circle class="pt ${p.r === 5 ? "fit" : "plateau"}${i === selected ? " sel" : ""}" data-i="${i}" cx="${px(p.excess).toFixed(1)}" cy="${py(p.delta).toFixed(1)}" r="${i === selected ? 6 : 4}"/>`;
      });
      q("plot").innerHTML = svg;
      const p = pts[selected];
      q("detail").innerHTML = `<b>Seed ${p.seed}, training step ${p.step.toLocaleString("en-GB")}</b>
        <dl><div><dt>Isometry defect δ</dt><dd>${p.delta < 0.001 ? p.delta.toExponential(1) : p.delta.toFixed(3)}</dd></div>
        <div><dt>Excess loss</dt><dd>${p.excess.toExponential(1)}</dd></div>
        <div><dt>Dimensions used</dt><dd>${p.r}</dd></div></dl>`;
    }
    function pick(e) {
      const i = e.target && e.target.dataset ? e.target.dataset.i : undefined;
      if (i === undefined || Number(i) === selected) return;
      selected = Number(i);
      draw();
    }
    ["pointerover", "click"].forEach((type) => q("plot").addEventListener(type, pick));
    window.addEventListener("resize", draw);
    draw();
  };
})();
