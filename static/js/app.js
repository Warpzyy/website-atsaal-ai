const DIST_FIELDS = {
  binomial: [
    { key: "n", label: "n (percobaan)", val: 10 },
    { key: "p", label: "p (sukses)", val: 0.5 },
    { key: "k", label: "k (target)", val: 2 }
  ],
  hypergeometric: [
    { key: "N", label: "N (populasi)", val: 50 },
    { key: "K", label: "K (sukses pop)", val: 20 },
    { key: "n", label: "n (sampel)", val: 10 },
    { key: "k", label: "k (target)", val: 4 }
  ],
  geometric: [
    { key: "p", label: "p (sukses)", val: 0.3 },
    { key: "k", label: "k (uji ke-)", val: 3 }
  ],
  poisson: [
    { key: "lambda", label: "λ (rata-rata)", val: 4 },
    { key: "k", label: "k (kejadian)", val: 5 }
  ],
  normal: [
    { key: "mu", label: "μ (mean)", val: 0 },
    { key: "sigma", label: "σ (std)", val: 1 },
    { key: "x", label: "x (titik uji)", val: 1 }
  ],
  uniform: [
    { key: "a", label: "a (min)", val: 0 },
    { key: "b", label: "b (max)", val: 10 },
    { key: "x", label: "x (titik uji)", val: 4 }
  ],
  gamma: [
    { key: "alpha", label: "α (shape)", val: 2 },
    { key: "beta", label: "β (scale)", val: 2 },
    { key: "x", label: "x (titik uji)", val: 3 }
  ],
  beta: [
    { key: "alpha", label: "α", val: 2 },
    { key: "beta", label: "β", val: 5 },
    { key: "x", label: "x", val: 0.3 }
  ]
};

let currentDist = "hypergeometric";
let lastCalc = null;
let theoryChart = null;
let simChart = null;
let simTimer = null;

function renderFields(dist) {
  const form = document.getElementById("paramForm");
  form.innerHTML = "";
  (DIST_FIELDS[dist] || []).forEach(f => {
    const div = document.createElement("div");
    div.className = "field";
    div.innerHTML = `<label>${f.label}</label><input type="number" step="any" data-key="${f.key}" value="${f.val}" />`;
    form.appendChild(div);
  });
}

function readParams() {
  const params = {};
  document.querySelectorAll("#paramForm input").forEach(i => {
    params[i.dataset.key] = parseFloat(i.value);
  });
  return params;
}

async function calculateAndRun(autoPlay = true) {
  const sim_n = parseInt(document.getElementById("simN").value || "1000", 10);
  const res = await fetch("/api/calculate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dist_type: currentDist, params: readParams(), sim_n })
  });
  const json = await res.json();
  if (!json.ok) return;

  lastCalc = json.data;
  const { meta, summary, formula_latex, steps } = lastCalc;

  document.getElementById("heroDistName").textContent = meta.name.toUpperCase();
  document.getElementById("distCategory").textContent = meta.category.toUpperCase();
  document.getElementById("distHeading").textContent = `Distribusi ${meta.name}`;

  document.getElementById("kpiPoint").textContent = summary.point_prob;
  document.getElementById("kpiCdf").textContent = summary.cdf;
  document.getElementById("kpiMean").textContent = summary.mean;
  document.getElementById("kpiSimMean").textContent = summary.sim_mean;

  const fBox = document.getElementById("formulaBox");
  fBox.innerHTML = `$$${formula_latex}$$`;
  if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([fBox]);

  const ul = document.getElementById("stepsList");
  ul.innerHTML = "";
  steps.forEach(st => {
    const li = document.createElement("li");
    li.textContent = st;
    ul.appendChild(li);
  });

  drawCharts();
  if (autoPlay) playLiveSimulation();
  await askAI("jawaban_lalu_soal");
}

function drawCharts() {
  if (!lastCalc) return;
  const { meta, chart, simulation } = lastCalc;

  const tCtx = document.getElementById("theoryChart").getContext("2d");
  if (theoryChart) theoryChart.destroy();
  theoryChart = new Chart(tCtx, {
    type: meta.category === "Diskrit" ? "bar" : "line",
    data: {
      labels: chart.x,
      datasets: [{
        label: meta.label_y,
        data: chart.y,
        backgroundColor: "#4da2ff",
        borderColor: "#000000",
        borderWidth: 2,
        fill: meta.category !== "Diskrit",
        tension: 0.3,
        pointRadius: 0
      }]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  const sCtx = document.getElementById("simChart").getContext("2d");
  if (simChart) simChart.destroy();
  const first = simulation.batches[0] || { counts: [] };
  simChart = new Chart(sCtx, {
    type: "bar",
    data: {
      labels: simulation.labels,
      datasets: [{
        label: "Simulasi Berjalan (Kumulatif)",
        data: first.counts,
        backgroundColor: "#55db9c",
        borderColor: "#000000",
        borderWidth: 1.5
      }]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });
}

function playLiveSimulation() {
  if (!lastCalc || !lastCalc.simulation.batches.length) return;
  if (simTimer) clearInterval(simTimer);

  const batches = lastCalc.simulation.batches;
  const theoryMean = lastCalc.summary.mean;
  let i = 0;

  simTimer = setInterval(() => {
    const b = batches[i];
    if (simChart) {
      simChart.data.datasets[0].data = b.counts;
      simChart.update("none");
    }
    const diff = Math.abs(theoryMean - b.sim_mean).toFixed(4);
    document.getElementById("kpiSimMean").textContent = b.sim_mean;
    document.getElementById("kpiBatch").textContent = `${b.step}/${batches.length}`;
    document.getElementById("kpiDiff").textContent = diff;
    document.getElementById("simStatusText").textContent = `Batch ${b.step}/${batches.length} — ${b.n_done} sampel (mean ${b.sim_mean})`;
    i++;
    if (i >= batches.length) clearInterval(simTimer);
  }, 220);
}

async function askAI(action, question = "") {
  if (!lastCalc) return;
  document.getElementById("aiOutput").textContent = "Menyusun jawaban dulu lalu merangkumnya menjadi soal...";
  const res = await fetch("/api/ai-assistant", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, question, calc_result: lastCalc })
  });
  const json = await res.json();
  if (json.ok) {
    document.getElementById("aiOutput").textContent = json.ai.content;
    const badge = document.getElementById("aiModeBadge");
    if (badge) badge.textContent = `AI: ${json.ai.source}`;
  } else {
    document.getElementById("aiOutput").textContent = `Error: ${json.error}`;
  }
}

document.querySelectorAll(".dist-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".dist-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentDist = btn.dataset.dist;
    renderFields(currentDist);
    calculateAndRun(true);
  });
});

document.querySelectorAll(".ai-btns button").forEach(btn => {
  btn.addEventListener("click", () => askAI(btn.dataset.action));
});

document.getElementById("btnCalc").addEventListener("click", () => calculateAndRun(true));
document.getElementById("btnPlay").addEventListener("click", playLiveSimulation);
document.getElementById("btnTopSim").addEventListener("click", playLiveSimulation);
document.getElementById("btnTopAI").addEventListener("click", () => {
  document.getElementById("aiSection").scrollIntoView({ behavior: "smooth" });
  askAI("jawaban_lalu_soal");
});

document.getElementById("aiChatForm").addEventListener("submit", e => {
  e.preventDefault();
  const inp = document.getElementById("aiChatInput");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  askAI("chat", q);
});

renderFields(currentDist);
calculateAndRun(true);
