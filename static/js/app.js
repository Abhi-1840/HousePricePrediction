(() => {
  "use strict";

  const metaEl = document.getElementById("app-metadata");
  const METADATA = metaEl ? JSON.parse(metaEl.textContent) : null;
  if (!METADATA) return;

  const HISTORY_KEY = "homeval_recent_estimates_v1";
  const THEME_KEY = "homeval_theme";

  let modelChart = null;
  let importanceChart = null;
  let scatterChart = null;
  let activeMetric = "r2";
  let lastAnimatedValue = 0;

  // Helpers
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showToast(msg) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.remove("show"), 2600);
  }

  // Theme
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    $$(".range-slider").forEach((slider) => updateSliderTrack(slider));
    if (modelChart || importanceChart || scatterChart) {
      renderCharts();
    }
  }

  const savedTheme = localStorage.getItem(THEME_KEY);
  if (savedTheme === "dark" || savedTheme === "light") {
    applyTheme(savedTheme);
  }

  $("#themeToggle")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // Tabs
  function switchTab(tabId) {
    $$(".nav-tab").forEach((btn) => {
      const isMatch = btn.dataset.tab === tabId;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-selected", String(isMatch));
    });
    $$(".tab-panel").forEach((panel) => {
      const isMatch = panel.id === `tab-${tabId}`;
      panel.classList.toggle("active", isMatch);
      panel.hidden = !isMatch;
    });
    if (tabId === "insights") {
      requestAnimationFrame(() => renderCharts());
    }
  }

  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Sync sliders and numeric inputs
  function updateSliderTrack(slider) {
    const min = parseFloat(slider.min);
    const max = parseFloat(slider.max);
    const val = parseFloat(slider.value);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const fill = isDark ? "#10b981" : "#0d6e52";
    const rest = isDark ? "#1e293b" : "#eef1f5";
    slider.style.background = `linear-gradient(to right, ${fill} 0%, ${fill} ${pct}%, ${rest} ${pct}%, ${rest} 100%)`;
  }

  $$(".range-slider").forEach((slider) => {
    const key = slider.dataset.feature;
    const numInput = $(`#input-${key}`);
    updateSliderTrack(slider);

    slider.addEventListener("input", () => {
      if (numInput) numInput.value = slider.value;
      updateSliderTrack(slider);
      clearActivePreset();
    });

    if (numInput) {
      numInput.addEventListener("input", () => {
        const v = parseFloat(numInput.value);
        if (!Number.isNaN(v)) {
          slider.value = Math.min(Math.max(v, parseFloat(slider.min)), parseFloat(slider.max));
          updateSliderTrack(slider);
        }
        clearActivePreset();
      });
    }
  });

  // CHAS toggle
  const chasToggle = $("#toggle-CHAS");
  const chasHidden = $("#input-CHAS");
  if (chasToggle && chasHidden) {
    chasToggle.checked = chasHidden.value === "1";
    chasToggle.addEventListener("change", () => {
      chasHidden.value = chasToggle.checked ? "1" : "0";
      clearActivePreset();
    });
  }

  function clearActivePreset() {
    $$(".preset-chip").forEach((c) => c.classList.remove("active"));
  }

  function setFormValues(values) {
    METADATA.feature_order.forEach((key) => {
      if (!(key in values)) return;
      const val = values[key];
      const input = $(`#input-${key}`);
      if (input) input.value = val;
      if (key === "CHAS" && chasToggle) {
        chasToggle.checked = Number(val) === 1;
      } else {
        const slider = $(`#range-${key}`);
        if (slider) {
          slider.value = val;
          updateSliderTrack(slider);
        }
      }
    });
  }

  function getFormValues() {
    const values = {};
    METADATA.feature_order.forEach((key) => {
      const el = $(`#input-${key}`);
      values[key] = el ? parseFloat(el.value) : 0;
    });
    return values;
  }

  // Presets
  $$(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const preset = METADATA.presets.find((p) => p.id === chip.dataset.presetId);
      if (!preset) return;
      setFormValues(preset.values);
      clearActivePreset();
      chip.classList.add("active");
      runPrediction({ label: preset.name });
    });
  });

  $("#resetBtn")?.addEventListener("click", () => {
    const defaults = {};
    METADATA.feature_order.forEach((k) => {
      defaults[k] = METADATA.features[k].default;
    });
    setFormValues(defaults);
    clearActivePreset();
    showToast("Reset to dataset median values");
  });

  // Animate price counter
  function animatePrice(targetUsd) {
    const el = $("#priceMain");
    if (!el) return;
    const start = lastAnimatedValue || targetUsd * 0.7;
    const duration = 420;
    const startTime = performance.now();

    function step(now) {
      const progress = Math.min((now - startTime) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = start + (targetUsd - start) * eased;
      el.textContent = "$" + Math.round(current).toLocaleString("en-US");
      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        lastAnimatedValue = targetUsd;
      }
    }
    requestAnimationFrame(step);
  }

  function renderDrivers(drivers) {
    const container = $("#driversList");
    if (!container) return;
    if (!drivers || !drivers.length) {
      container.innerHTML = `<p class="empty-hint">No driver data available.</p>`;
      return;
    }
    const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.impact_k)), 1);
    container.innerHTML = drivers
      .map((d) => {
        const cls = d.impact_k >= 0 ? "pos" : "neg";
        const sign = d.impact_k >= 0 ? "+" : "";
        const width = Math.max(4, Math.min(100, (Math.abs(d.impact_k) / maxAbs) * 100));
        return `
          <div class="driver-row">
            <div class="driver-meta">
              <span class="driver-name">${d.label} <span class="code-tag">${d.feature}</span></span>
              <span class="driver-val mono ${cls}">${sign}${d.impact_k.toFixed(2)}k</span>
            </div>
            <div class="driver-track">
              <div class="driver-bar ${cls}" style="width:${width.toFixed(1)}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function updateValuationUI(data) {
    animatePrice(data.price_usd);

    const statusEl = $("#valuationStatus");
    if (statusEl) {
      statusEl.textContent = data.was_clamped
        ? "Estimated Value (Clamped at $0)"
        : "Estimated Market Value";
    }

    const subEl = $("#priceSub");
    if (subEl) {
      subEl.innerHTML = `${data.prediction.toFixed(2)}k MEDV &bull; ${data.model_name}`;
    }

    const badge = $("#tierBadge");
    if (badge && data.tier) {
      badge.textContent = data.tier.label;
      badge.className = `tier-badge tier-${data.tier.slug}`;
    }

    const rangeText = $("#rangeText");
    if (rangeText) rangeText.textContent = data.formatted_range;

    const fill = $("#marketBarFill");
    const marker = $("#marketBarMarker");
    if (fill) fill.style.width = `${data.market_position_pct}%`;
    if (marker) marker.style.left = `${data.market_position_pct}%`;

    renderDrivers(data.drivers);
  }

  // History (localStorage)
  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function saveHistoryItem(data, label) {
    const items = loadHistory();
    items.unshift({
      price: data.formatted_price,
      tier: data.tier?.label || "",
      rm: data.inputs.RM,
      lstat: data.inputs.LSTAT,
      label: label || "Custom Property",
      inputs: data.inputs,
      ts: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    });
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 6)));
    renderHistory();
  }

  function renderHistory() {
    const container = $("#historyList");
    if (!container) return;
    const items = loadHistory();
    if (!items.length) {
      container.innerHTML = `<p class="empty-hint">Your recent valuations will appear here for easy comparison.</p>`;
      return;
    }
    container.innerHTML = items
      .map(
        (item, idx) => `
        <button type="button" class="history-item" data-idx="${idx}" title="Click to reload these values">
          <div>
            <div class="history-price mono">${item.price}</div>
            <div class="history-meta">${item.label} &bull; ${item.rm} rooms &bull; LSTAT ${item.lstat}%</div>
          </div>
          <span class="history-meta mono">${item.ts}</span>
        </button>`
      )
      .join("");

    container.querySelectorAll(".history-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = items[Number(btn.dataset.idx)];
        if (!entry) return;
        setFormValues(entry.inputs);
        runPrediction({ label: entry.label, skipHistory: true });
        showToast("Reloaded saved property inputs");
      });
    });
  }

  $("#clearHistoryBtn")?.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
    showToast("Estimate history cleared");
  });

  // Prediction API call
  async function runPrediction({ label = "Custom Property", skipHistory = false } = {}) {
    const btn = $("#predictBtn");
    const values = getFormValues();
    btn?.classList.add("loading");
    if (btn) btn.disabled = true;

    try {
      const resp = await fetch("/predict_api", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: values }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const msg = data.details ? data.details[0] : data.error || "Prediction failed";
        showToast(msg);
        return null;
      }
      updateValuationUI(data);
      if (!skipHistory) saveHistoryItem(data, label);
      return data;
    } catch (err) {
      showToast("Network error — please ensure the Flask server is running.");
      return null;
    } finally {
      btn?.classList.remove("loading");
      if (btn) btn.disabled = false;
    }
  }

  $("#predictForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  // API Docs interactive test & copy buttons
  $("#tryApiBtn")?.addEventListener("click", async () => {
    const box = $("#apiResponseBox");
    if (box) box.textContent = "Sending request to POST /predict_api ...";
    const result = await runPrediction({ label: "API Test", skipHistory: true });
    if (box && result) {
      box.textContent = JSON.stringify(result, null, 2);
      showToast("Live API response received");
    }
  });

  $$(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        showToast("Copied to clipboard");
      } catch {
        showToast("Could not copy automatically");
      }
    });
  });

  // Charts (Chart.js, lazy-rendered)
  function getChartColors() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
      text: isDark ? "#cbd5e1" : "#334155",
      grid: isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)",
      brand: isDark ? "#10b981" : "#0d6e52",
      muted: isDark ? "#475569" : "#94a3b8",
      accent: isDark ? "#60a5fa" : "#2563eb",
    };
  }

  function renderCharts() {
    if (typeof Chart === "undefined") return;
    const c = getChartColors();

    // 1. Model comparison
    const ctx1 = document.getElementById("modelComparisonChart");
    if (ctx1) {
      if (modelChart) modelChart.destroy();
      const sorted = [...METADATA.models];
      const labels = sorted.map((m) => m.name);
      const values = sorted.map((m) => m[activeMetric]);
      const bestName = METADATA.best_model.name;

      modelChart = new Chart(ctx1, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: activeMetric === "r2" ? "Test R² Score (higher is better)" : "Test RMSE (lower is better)",
              data: values,
              backgroundColor: labels.map((n) => (n === bestName ? c.brand : c.muted)),
              borderRadius: 8,
              maxBarThickness: 46,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: c.text, font: { family: "Inter", weight: "600" } } },
          },
          scales: {
            x: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
            y: {
              beginAtZero: true,
              max: activeMetric === "r2" ? 1.0 : undefined,
              ticks: { color: c.text },
              grid: { color: c.grid },
            },
          },
        },
      });
    }

    // 2. Feature importance (top 10)
    const ctx2 = document.getElementById("featureImportanceChart");
    if (ctx2) {
      if (importanceChart) importanceChart.destroy();
      const top = METADATA.feature_importances.slice(0, 10).reverse();
      importanceChart = new Chart(ctx2, {
        type: "bar",
        data: {
          labels: top.map((f) => (f.label.includes(`(${f.feature})`) ? f.label : `${f.label} (${f.feature})`)),
          datasets: [
            {
              label: "Importance (%)",
              data: top.map((f) => f.importance),
              backgroundColor: c.brand,
              borderRadius: 6,
              maxBarThickness: 22,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: c.text, callback: (v) => `${v}%` }, grid: { color: c.grid } },
            y: { ticks: { color: c.text, font: { size: 11 } }, grid: { display: false } },
          },
        },
      });
    }

    // 3. Actual vs Predicted Scatter
    const ctx3 = document.getElementById("scatterChart");
    if (ctx3) {
      if (scatterChart) scatterChart.destroy();
      const pts = METADATA.actual_vs_predicted.map((p) => ({ x: p.actual, y: p.predicted }));
      scatterChart = new Chart(ctx3, {
        type: "scatter",
        data: {
          datasets: [
            {
              label: "Test Predictions",
              data: pts,
              backgroundColor: c.brand + "cc",
              pointRadius: 4.5,
              pointHoverRadius: 6.5,
            },
            {
              label: "Ideal Fit (y = x)",
              type: "line",
              data: [{ x: 5, y: 5 }, { x: 50, y: 50 }],
              borderColor: c.accent,
              borderDash: [6, 5],
              borderWidth: 2,
              pointRadius: 0,
              fill: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: c.text, font: { family: "Inter", weight: "600" } } },
          },
          scales: {
            x: {
              title: { display: true, text: "Actual Price ($1,000s)", color: c.text },
              ticks: { color: c.text },
              grid: { color: c.grid },
            },
            y: {
              title: { display: true, text: "Predicted Price ($1,000s)", color: c.text },
              ticks: { color: c.text },
              grid: { color: c.grid },
            },
          },
        },
      });
    }
  }

  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeMetric = btn.dataset.metric;
      renderCharts();
    });
  });

  // Boot
  renderHistory();
  // Auto-run an initial live estimate if server didn't render one already
  const priceMain = $("#priceMain");
  if (priceMain && priceMain.textContent.trim() === "—") {
    runPrediction({ label: "Dataset Median", skipHistory: true });
  }
})();
