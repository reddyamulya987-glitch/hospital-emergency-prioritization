/* ==========================================================================
   MediQueue AI — Frontend Application Logic
   Connects all 6 pages to the Python Flask REST API, Scikit-learn ML model,
   Min-Heap Priority Queue, and SQLite database.
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // Application State
  // ------------------------------------------------------------------------
  const state = {
    admin: null,
    currentPage: "dashboard",
    soundEnabled: true,
    symptomsCatalog: [],
    selectedRegSymptoms: new Set(),
    queueView: "waiting", // waiting | active | all | history
    queuePriority: "All",
    queueStatus: "All",
    queueSearch: "",
    selectedPatientId: null,
    lastRegisteredPatientId: null,
    topCriticalPatientId: null,
    allPatientsCache: [],
    charts: {
      priorityDist: null,
      statusByPriority: null,
      mlProbs: null,
      featureImportance: null,
    },
  };

  const PAGE_META = {
    dashboard: {
      title: "Emergency Triage Dashboard",
      subtitle: "Real-time simulated severity analytics & priority queue overview",
    },
    register: {
      title: "Register New Patient",
      subtitle: "Enter simulated health parameters for automated ML severity classification",
    },
    queue: {
      title: "Patient Priority Queue",
      subtitle: "Min-Heap priority ordering (Critical → Low) with FIFO arrival-time tie-breaking",
    },
    details: {
      title: "Patient Clinical Details",
      subtitle: "Complete simulated vitals, ML classification reasoning, and status updates",
    },
    ml: {
      title: "Machine Learning Prediction & Model Insights",
      subtitle: "Scikit-learn Random Forest simulator, feature importances & synthetic evaluation metrics",
    },
  };

  const DEMO_PRESETS = {
    critical: {
      name: "Devika Rao",
      age: 67,
      gender: "Female",
      symptoms: ["Chest Pain", "Severe Shortness of Breath"],
      temperature: 37.3,
      heart_rate: 146,
      spo2: 83.0,
      systolic_bp: 80,
      diastolic_bp: 50,
      respiratory_rate: 33,
    },
    high: {
      name: "Siddharth Verma",
      age: 46,
      gender: "Male",
      symptoms: ["Persistent High Fever", "Severe Abdominal Pain"],
      temperature: 39.5,
      heart_rate: 120,
      spo2: 92.0,
      systolic_bp: 168,
      diastolic_bp: 102,
      respiratory_rate: 25,
    },
    moderate: {
      name: "Neha Gupta",
      age: 34,
      gender: "Female",
      symptoms: ["Moderate Fever", "Dizziness / Weakness"],
      temperature: 38.3,
      heart_rate: 101,
      spo2: 95.5,
      systolic_bp: 136,
      diastolic_bp: 86,
      respiratory_rate: 20,
    },
    low: {
      name: "Karan Mehta",
      age: 25,
      gender: "Male",
      symptoms: ["Mild Cough / Cold", "Mild Headache"],
      temperature: 36.8,
      heart_rate: 76,
      spo2: 99.0,
      systolic_bp: 118,
      diastolic_bp: 76,
      respiratory_rate: 15,
    },
  };

  // ------------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function statusClass(status) {
    if (status === "Waiting") return "status-Waiting";
    if (status === "Under Treatment") return "status-UnderTreatment";
    return "status-Attended";
  }

  async function api(url, options = {}) {
    const config = {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };
    const res = await fetch(url, config);
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && !url.includes("/api/auth/")) {
      showLoginView();
      showToast("Session expired. Please sign in again.", "error");
      throw new Error(data.error || "Unauthorized");
    }
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function showToast(message, type = "info") {
    const container = $("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(20px)";
      toast.style.transition = "all 0.25s ease";
      setTimeout(() => toast.remove(), 260);
    }, 4200);
  }

  function playCriticalAlertSound() {
    if (!state.soundEnabled) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      [0, 0.22].forEach((offset) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, ctx.currentTime + offset);
        gain.gain.setValueAtTime(0.08, ctx.currentTime + offset);
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + offset + 0.16);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(ctx.currentTime + offset);
        osc.stop(ctx.currentTime + offset + 0.17);
      });
    } catch (_) {
      // Ignore browser autoplay restrictions gracefully
    }
  }

  function getVitalSeverityClass(type, value, extra) {
    if (type === "spo2") {
      if (value < 90) return "abnormal";
      if (value < 94) return "elevated";
      return "normal";
    }
    if (type === "hr") {
      if (value >= 130 || value <= 48) return "abnormal";
      if (value > 105 || value < 55) return "elevated";
      return "normal";
    }
    if (type === "temp") {
      if (value >= 40.0 || value <= 35.2) return "abnormal";
      if (value >= 38.0) return "elevated";
      return "normal";
    }
    if (type === "bp") {
      const sys = value;
      const dia = extra;
      if (sys < 90 || dia < 60 || sys >= 180 || dia >= 110) return "abnormal";
      if (sys >= 145 || dia >= 95) return "elevated";
      return "normal";
    }
    if (type === "rr") {
      if (value >= 28 || value <= 9) return "abnormal";
      if (value >= 22) return "elevated";
      return "normal";
    }
    return "normal";
  }

  function renderProbBars(container, probs) {
    const order = ["Critical", "High", "Moderate", "Low"];
    container.innerHTML = order
      .map((cls) => {
        const val = Number(probs?.[cls] ?? 0).toFixed(1);
        return `
          <div class="prob-row">
            <div class="prob-row-head">
              <span>${cls}</span>
              <span>${val}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill fill-${cls}" style="width: ${Math.min(100, Number(val))}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ------------------------------------------------------------------------
  // Smooth Motion Engine (itmonks-style Staggered Reveals, Counters, Stepper)
  // ------------------------------------------------------------------------
  let revealObserver = null;
  let stepperTimer = null;

  function initScrollRevealObserver() {
    if (typeof IntersectionObserver === "undefined") return;
    revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
    );
  }

  function triggerStaggeredReveals(rootEl) {
    if (!rootEl) return;
    const targets = rootEl.querySelectorAll(
      ".bento-card, .kpi-card, .card, .vital-card, .login-hero-col, .login-form-col"
    );
    targets.forEach((el, idx) => {
      el.classList.add("reveal-up");
      el.classList.remove("is-visible");
      el.style.setProperty("--reveal-delay", `${Math.min(idx, 8) * 60}ms`);
    });

    requestAnimationFrame(() => {
      targets.forEach((el) => {
        const rect = el.getBoundingClientRect();
        if (rect.top < window.innerHeight * 0.96 || !revealObserver) {
          el.classList.add("is-visible");
        } else {
          revealObserver.observe(el);
        }
      });
    });
  }

  function renderRadialGauge(percentVal = 99.4) {
    const group = $("gauge-ticks");
    if (!group) return;
    const pct = Math.max(0, Math.min(100, Number(percentVal) || 0));
    const totalTicks = 40;
    const cx = 110;
    const cy = 108;
    const rOuter = 86;
    const rInner = 74;
    const startAngle = -200;
    const endAngle = 20;
    const activeIdx = Math.round((pct / 100) * (totalTicks - 1));

    let svg = "";
    for (let i = 0; i < totalTicks; i++) {
      const t = i / (totalTicks - 1);
      const deg = startAngle + t * (endAngle - startAngle);
      const rad = (deg * Math.PI) / 180;
      const isNeedle = i === activeIdx;
      const r1 = isNeedle ? rInner - 5 : rInner;
      const r2 = isNeedle ? rOuter + 4 : rOuter;
      const x1 = (cx + Math.cos(rad) * r1).toFixed(1);
      const y1 = (cy + Math.sin(rad) * r1).toFixed(1);
      const x2 = (cx + Math.cos(rad) * r2).toFixed(1);
      const y2 = (cy + Math.sin(rad) * r2).toFixed(1);
      const stroke = isNeedle ? "#1e2024" : i <= activeIdx ? "rgba(30,32,36,0.58)" : "rgba(30,32,36,0.18)";
      const width = isNeedle ? "2.4" : "1.1";
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" />`;
    }
    group.innerHTML = svg;
    const labelEl = $("dash-ml-acc");
    if (labelEl) labelEl.textContent = `${pct.toFixed(1)}%`;
  }

  function animateCounter(el, targetVal) {
    if (!el) return;
    const end = Number(targetVal) || 0;
    const start = Number(el.dataset.lastVal ?? 0);
    el.dataset.lastVal = String(end);
    if (start === end || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      el.textContent = end;
      return;
    }
    const duration = 460;
    const startTime = performance.now();
    function tick(now) {
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = Math.round(start + (end - start) * eased);
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function updateTelemetryTicker(summary) {
    const html = `
      <span>STATUS: <strong class="cobalt-tag">(LEAD OP)</strong></span>
      <span class="ticker-sep">//</span>
      <span>REGISTERED: ${summary.total_patients}</span>
      <span class="ticker-sep">//</span>
      <span>CRITICAL: ${summary.critical}</span>
      <span class="ticker-sep">//</span>
      <span>WAITING QUEUE: ${summary.waiting}</span>
      <span class="ticker-sep">//</span>
      <span>UNDER TREATMENT: ${summary.under_treatment}</span>
      <span class="ticker-sep">//</span>
      <span>ATTENDED: ${summary.attended}</span>
      <span class="ticker-sep">//</span>
      <span>ML: SCIKIT-LEARN RANDOM FOREST</span>
      <span class="ticker-sep">//</span>
      <span>MIN-HEAP PRIORITY + FIFO TIE-BREAK</span>
      <span class="ticker-sep">//</span>
    `;
    const g1 = $("telemetry-ticker-g1");
    const g2 = $("telemetry-ticker-g2");
    if (g1) g1.innerHTML = html;
    if (g2) g2.innerHTML = html;
  }

  function initLoginStepperAndParallax() {
    const stepper = $("login-process-stepper");
    if (stepper) {
      const steps = Array.from(stepper.querySelectorAll(".tech-step"));
      const setActive = (index) => {
        steps.forEach((btn, i) => {
          const active = i === index;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
      };
      steps.forEach((btn, i) => {
        btn.addEventListener("click", () => {
          setActive(i);
          if (stepperTimer) clearInterval(stepperTimer);
        });
      });
      let current = 0;
      stepperTimer = setInterval(() => {
        if ($("login-view").classList.contains("hidden")) return;
        current = (current + 1) % steps.length;
        setActive(current);
      }, 4800);
    }

    // Subtle damped mouse parallax on the glowing silhouette stages
    document.querySelectorAll(".silhouette-stage").forEach((stage) => {
      const img = stage.querySelector(".aura-silhouette-img");
      if (!img || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      stage.addEventListener("mousemove", (e) => {
        const rect = stage.getBoundingClientRect();
        const dx = ((e.clientX - rect.left) / rect.width - 0.5) * 10;
        const dy = ((e.clientY - rect.top) / rect.height - 0.5) * 10;
        img.style.animation = "none";
        img.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
      });
      stage.addEventListener("mouseleave", () => {
        img.style.transform = "";
        img.style.animation = "";
      });
    });
  }

  function initStickyNavScroll() {
    const navBar = document.querySelector(".top-nav-bar");
    if (!navBar) return;
    const onScroll = () => {
      navBar.classList.toggle("is-scrolled", window.scrollY > 18);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ------------------------------------------------------------------------
  // Authentication & View Switching
  // ------------------------------------------------------------------------
  function showLoginView() {
    state.admin = null;
    $("login-view").classList.remove("hidden");
    $("app-shell").classList.add("hidden");
    triggerStaggeredReveals($("login-view"));
  }

  function showAppShell(admin) {
    state.admin = admin;
    $("login-view").classList.add("hidden");
    $("app-shell").classList.remove("hidden");

    const name = admin.full_name || admin.username || "Administrator";
    $("admin-name").textContent = name;
    $("admin-role").textContent = admin.role || "Hospital Administrator";
    const initials = name
      .replace(/^Dr\.\s*/i, "")
      .split(/\s+/)
      .slice(0, 2)
      .map((w) => w[0]?.toUpperCase() || "")
      .join("");
    $("admin-avatar").textContent = initials || "AD";
  }

  async function checkSession() {
    try {
      const res = await api("/api/auth/me");
      if (res.authenticated && res.admin) {
        showAppShell(res.admin);
        await bootstrapAppData();
        navigateTo("dashboard");
      } else {
        showLoginView();
      }
    } catch (_) {
      showLoginView();
    }
  }

  async function bootstrapAppData() {
    await Promise.all([loadSymptomsCatalog(), refreshDashboard(), refreshNextPatientId(), refreshDashboardGauge()]);
  }

  async function refreshDashboardGauge() {
    try {
      const data = await api("/api/ml/metrics");
      renderRadialGauge(data.metrics?.accuracy ?? 99.4);
    } catch (_) {
      renderRadialGauge(99.4);
    }
  }

  function navigateTo(pageName, options = {}) {
    if (!PAGE_META[pageName]) return;
    state.currentPage = pageName;

    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${pageName}`);
    });
    document.querySelectorAll(".top-nav .nav-item[data-page]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageName);
    });

    $("topbar-title").textContent = PAGE_META[pageName].title;
    $("topbar-subtitle").textContent = PAGE_META[pageName].subtitle;
    const subHeader = $("subpage-header");
    if (subHeader) subHeader.classList.toggle("hidden", pageName === "dashboard");
    triggerStaggeredReveals($(`page-${pageName}`));

    if (pageName === "dashboard") {
      refreshDashboard();
    } else if (pageName === "register") {
      refreshNextPatientId();
    } else if (pageName === "queue") {
      refreshPriorityQueue();
    } else if (pageName === "details") {
      openPatientDetails(options.patientId || state.selectedPatientId);
    } else if (pageName === "ml") {
      loadMlInsights();
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 2: DASHBOARD
  // ------------------------------------------------------------------------
  async function refreshDashboard() {
    try {
      const data = await api("/api/dashboard");
      const s = data.summary;

      animateCounter($("kpi-total"), s.total_patients);
      animateCounter($("kpi-critical"), s.critical);
      animateCounter($("kpi-high"), s.high);
      animateCounter($("kpi-moderate"), s.moderate);
      animateCounter($("kpi-low"), s.low);
      animateCounter($("kpi-waiting"), s.waiting);
      $("kpi-under-treatment-note").textContent = `${s.under_treatment} in care`;
      animateCounter($("kpi-attended"), s.attended);
      $("nav-waiting-badge").textContent = s.waiting;
      updateTelemetryTicker(s);

      // Update serene Bento Hero dynamic copy, callout pins & cards
      const activeTotal = (s.waiting || 0) + (s.under_treatment || 0);
      const heroHeadline = $("dash-hero-headline");
      if (heroHeadline) {
        heroHeadline.innerHTML =
          s.critical > 0
            ? `${s.critical} critical case${s.critical > 1 ? "s" : ""}<br />need attention.`
            : `Triage queue is<br />balanced.`;
      }
      const pinCrit = $("pin-critical-stat");
      if (pinCrit) pinCrit.textContent = `${s.critical} critical`;
      const pinWait = $("pin-waiting-stat");
      if (pinWait) pinWait.textContent = `${s.waiting} waiting`;
      animateCounter($("bento-active-stat"), activeTotal);
      const checkNote = $("checklist-waiting-note");
      if (checkNote) checkNote.textContent = s.waiting > 0 ? `${s.waiting} waiting in priority queue` : "All waiting patients attended";

      renderBentoNextUp(data.top_waiting || []);
      renderCriticalAlertBanner(data.critical_alerts || []);
      renderDashboardCharts(data.priority_distribution, data.status_by_priority);
      renderDashboardWaitingPreview(data.top_waiting || []);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderBentoNextUp(waitingList) {
    const container = $("bento-next-list");
    if (!container) return;
    const topItems = waitingList.slice(0, 3);
    if (!topItems.length) {
      container.innerHTML = `<div class="next-item-empty">No waiting patients in queue.</div>`;
      return;
    }
    const dotColor = { Critical: "#c53030", High: "#c05621", Moderate: "#b7860b", Low: "#276749" };
    container.innerHTML = topItems
      .map(
        (p) => `
        <div class="next-item" data-pid="${escapeHtml(p.patient_id)}">
          <div>
            <div class="next-item-meta">
              <span style="width:7px;height:7px;border-radius:50%;background:${dotColor[p.predicted_priority] || "#1e2024"};display:inline-block;"></span>
              <span>#${p.queue_position} &bull; ${escapeHtml(p.predicted_priority)}</span>
            </div>
            <div class="next-item-name">${escapeHtml(p.name)}</div>
            <div class="next-item-sub">SpO2 ${p.spo2}% · HR ${p.heart_rate} · ${escapeHtml(p.patient_id)}</div>
          </div>
          <span style="font-size:0.85rem;color:var(--ink-muted);">&rarr;</span>
        </div>
      `
      )
      .join("");

    container.querySelectorAll(".next-item").forEach((item) => {
      item.addEventListener("click", () => {
        navigateTo("details", { patientId: item.dataset.pid });
      });
    });
  }

  function renderCriticalAlertBanner(criticalAlerts) {
    const banner = $("critical-alert-banner");
    const waitingCritical = criticalAlerts.filter((p) => p.status === "Waiting");
    const activeCritical = waitingCritical.length > 0 ? waitingCritical : criticalAlerts;

    if (!activeCritical.length) {
      banner.classList.add("hidden");
      state.topCriticalPatientId = null;
      return;
    }

    const top = activeCritical[0];
    state.topCriticalPatientId = top.patient_id;
    $("critical-alert-count").textContent = activeCritical.length;
    $("critical-alert-summary").textContent =
      `Top Urgent: ${top.name} (${top.patient_id}) — SpO2 ${top.spo2}%, HR ${top.heart_rate} bpm, BP ${top.blood_pressure} mmHg [${top.status}]`;
    banner.classList.remove("hidden");
  }

  function renderDashboardCharts(priorityDist, statusByPriority) {
    if (typeof Chart === "undefined") return;

    const labels = ["Critical", "High", "Moderate", "Low"];
    const colors = ["#c53030", "#c05621", "#d4a017", "#276749"];
    const counts = labels.map((l) => priorityDist?.[l] || 0);
    const uiFont = { family: "'Plus Jakarta Sans', system-ui, sans-serif", size: 11 };

    // Chart 1: Soft pastel doughnut inside Sage Bento card
    const ctx1 = $("chart-priority-dist").getContext("2d");
    if (state.charts.priorityDist) state.charts.priorityDist.destroy();
    state.charts.priorityDist = new Chart(ctx1, {
      type: "doughnut",
      data: {
        labels,
        datasets: [
          {
            data: counts,
            backgroundColor: colors,
            borderColor: "#d9e8dc",
            borderWidth: 2,
            hoverOffset: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "right",
            labels: { padding: 8, usePointStyle: true, boxWidth: 7, color: "#1e2024", font: uiFont },
          },
        },
      },
    });

    // Chart 2: Soft rounded bars inside Warm Golden Amber Bento card
    const ctx2 = $("chart-status-priority").getContext("2d");
    if (state.charts.statusByPriority) state.charts.statusByPriority.destroy();
    state.charts.statusByPriority = new Chart(ctx2, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Waiting",
            data: labels.map((l) => statusByPriority?.[l]?.Waiting || 0),
            backgroundColor: "#544180",
            borderRadius: 6,
          },
          {
            label: "Under Treatment",
            data: labels.map((l) => statusByPriority?.[l]?.["Under Treatment"] || 0),
            backgroundColor: "#b7791f",
            borderRadius: 6,
          },
          {
            label: "Attended",
            data: labels.map((l) => statusByPriority?.[l]?.Attended || 0),
            backgroundColor: "#276749",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true, grid: { display: false }, ticks: { color: "#1e2024", font: uiFont } },
          y: { stacked: true, beginAtZero: true, grid: { color: "rgba(30,32,36,0.08)" }, ticks: { precision: 0, color: "#4a4e57", font: uiFont } },
        },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { padding: 10, usePointStyle: true, boxWidth: 7, color: "#1e2024", font: uiFont },
          },
        },
      },
    });
  }

  function renderDashboardWaitingPreview(waitingList) {
    const tbody = $("dash-waiting-tbody");
    if (!waitingList.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No patients currently waiting in the Priority Queue.</td></tr>`;
      return;
    }

    tbody.innerHTML = waitingList
      .map((p) => {
        const rankClass = p.queue_position === 1 ? "rank-1" : "";
        const rowClass = p.predicted_priority === "Critical" ? "clickable-row row-critical" : "clickable-row";
        return `
          <tr class="${rowClass}" data-patient-id="${escapeHtml(p.patient_id)}">
            <td><span class="queue-rank-badge ${rankClass}">#${p.queue_position}</span></td>
            <td>
              <strong>${escapeHtml(p.name)}</strong>${p.is_demo ? '<span class="demo-chip">DEMO</span>' : ""}
              <div style="font-size:0.76rem;color:var(--text-muted)">${escapeHtml(p.patient_id)} &bull; ${p.age} yrs, ${escapeHtml(p.gender)}</div>
            </td>
            <td>
              <div class="vitals-mini-grid">
                <span class="vital-pill ${getVitalSeverityClass("spo2", p.spo2)}">SpO2 ${p.spo2}%</span>
                <span class="vital-pill ${getVitalSeverityClass("hr", p.heart_rate)}">HR ${p.heart_rate}</span>
                <span class="vital-pill ${getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp)}">BP ${escapeHtml(p.blood_pressure)}</span>
                <span class="vital-pill ${getVitalSeverityClass("temp", p.temperature)}">${p.temperature}°C</span>
              </div>
            </td>
            <td style="max-width:210px;">${escapeHtml(p.symptoms)}</td>
            <td>
              <span class="priority-badge priority-${escapeHtml(p.predicted_priority)}">${escapeHtml(p.predicted_priority)}</span>
              <div style="font-size:0.72rem;color:var(--text-muted);margin-top:3px;">${p.confidence}% conf.</div>
            </td>
            <td style="white-space:nowrap;font-size:0.8rem;">${escapeHtml(p.arrival_time)}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm open-detail-trigger" data-pid="${escapeHtml(p.patient_id)}">Inspect</button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr.clickable-row").forEach((row) => {
      row.addEventListener("click", () => {
        navigateTo("details", { patientId: row.dataset.patientId });
      });
    });
  }

  // ------------------------------------------------------------------------
  // PAGE 3: REGISTER NEW PATIENT
  // ------------------------------------------------------------------------
  async function loadSymptomsCatalog() {
    try {
      const data = await api("/api/symptoms");
      state.symptomsCatalog = data.symptoms || [];
      renderSymptomChips();
      renderMlQuickChips();
    } catch (_) {
      // Fallback empty
    }
  }

  function renderSymptomChips() {
    const container = $("reg-symptom-chips");
    container.innerHTML = state.symptomsCatalog
      .map((sym) => {
        const selected = state.selectedRegSymptoms.has(sym.name) ? "selected" : "";
        return `
          <button type="button" class="symptom-chip tier-${escapeHtml(sym.tier)} ${selected}" data-symptom="${escapeHtml(sym.name)}">
            ${escapeHtml(sym.name)}
          </button>
        `;
      })
      .join("");

    container.querySelectorAll(".symptom-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const name = chip.dataset.symptom;
        if (state.selectedRegSymptoms.has(name)) {
          state.selectedRegSymptoms.delete(name);
          chip.classList.remove("selected");
        } else {
          state.selectedRegSymptoms.add(name);
          chip.classList.add("selected");
        }
      });
    });
  }

  async function refreshNextPatientId() {
    try {
      const data = await api("/api/patients/next-id");
      $("reg-patient-id").value = data.patient_id;
      $("reg-patient-id-display").textContent = data.patient_id;
    } catch (_) {}
  }

  function applyRegistrationPreset(presetKey) {
    const p = DEMO_PRESETS[presetKey];
    if (!p) return;
    $("reg-name").value = p.name;
    $("reg-age").value = p.age;
    $("reg-gender").value = p.gender;
    $("reg-temp").value = p.temperature;
    $("reg-hr").value = p.heart_rate;
    $("reg-spo2").value = p.spo2;
    $("reg-sys-bp").value = p.systolic_bp;
    $("reg-dia-bp").value = p.diastolic_bp;
    $("reg-rr").value = p.respiratory_rate;
    $("reg-custom-symptoms").value = "";
    state.selectedRegSymptoms = new Set(p.symptoms);
    renderSymptomChips();
    $("register-error").classList.add("hidden");
  }

  function resetRegistrationForm() {
    $("register-patient-form").reset();
    state.selectedRegSymptoms.clear();
    renderSymptomChips();
    $("register-error").classList.add("hidden");
    refreshNextPatientId();
  }

  async function handleRegisterSubmit(e) {
    e.preventDefault();
    const errBox = $("register-error");
    errBox.classList.add("hidden");

    const symptomsArr = Array.from(state.selectedRegSymptoms);
    const customSym = $("reg-custom-symptoms").value.trim();
    if (customSym) symptomsArr.push(customSym);
    const symptomsStr = symptomsArr.join(", ");

    const payload = {
      name: $("reg-name").value.trim(),
      age: $("reg-age").value,
      gender: $("reg-gender").value,
      symptoms: symptomsStr,
      temperature: $("reg-temp").value,
      heart_rate: $("reg-hr").value,
      spo2: $("reg-spo2").value,
      systolic_bp: $("reg-sys-bp").value,
      diastolic_bp: $("reg-dia-bp").value,
      respiratory_rate: $("reg-rr").value,
    };

    const submitBtn = $("register-submit-btn");
    submitBtn.disabled = true;
    submitBtn.textContent = "Running ML Classification...";

    try {
      const res = await api("/api/patients", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      const pred = res.prediction;
      const patient = res.patient;
      state.lastRegisteredPatientId = patient.patient_id;

      // Update Prediction Result Side Card
      $("reg-result-placeholder").classList.add("hidden");
      $("reg-result-output").classList.remove("hidden");

      const banner = $("reg-result-banner");
      banner.className = `severity-banner banner-${pred.predicted_priority}`;
      $("reg-result-priority").textContent = pred.predicted_priority;
      $("reg-result-confidence").textContent = `${pred.confidence}% Model Confidence`;
      $("reg-res-pid").textContent = patient.patient_id;
      $("reg-res-rank").textContent = `#${res.queue_position} of ${res.waiting_total} waiting`;
      $("reg-res-reason").textContent = pred.reason;
      renderProbBars($("reg-res-probs"), pred.probabilities);

      // Update next auto-generated ID and dashboard counters
      $("reg-patient-id").value = res.next_patient_id;
      $("reg-patient-id-display").textContent = res.next_patient_id;
      await refreshDashboard();

      if (pred.predicted_priority === "Critical") {
        playCriticalAlertSound();
        showToast(
          `CRITICAL EMERGENCY: ${patient.name} (${patient.patient_id}) placed at Queue #${res.queue_position}!`,
          "critical"
        );
      } else {
        showToast(
          `${patient.name} classified as ${pred.predicted_priority} (Queue #${res.queue_position}).`,
          "success"
        );
      }
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Submit Patient & Predict Severity";
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 4: PATIENT PRIORITY QUEUE
  // ------------------------------------------------------------------------
  async function refreshPriorityQueue() {
    const params = new URLSearchParams({
      view: state.queueView,
      priority: state.queuePriority,
      status: state.queueStatus,
      search: state.queueSearch,
    });

    try {
      const data = await api(`/api/patients?${params.toString()}`);
      const list = data.patients || [];
      $("nav-waiting-badge").textContent = data.waiting_count ?? 0;
      $("queue-count-label").textContent = `Showing ${list.length} patient(s) in Priority Queue order`;

      const tbody = $("queue-tbody");
      if (!list.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No patients match the selected queue view and filters.</td></tr>`;
        return;
      }

      tbody.innerHTML = list
        .map((p) => {
          const isCritActive = p.predicted_priority === "Critical" && p.status !== "Attended";
          const rowClass = isCritActive ? "clickable-row row-critical" : "clickable-row";
          const rankNum = state.queueView === "waiting" ? p.waiting_position : p.queue_position;
          const rankClass = rankNum === 1 && p.status === "Waiting" ? "rank-1" : "";
          return `
            <tr class="${rowClass}" data-patient-id="${escapeHtml(p.patient_id)}">
              <td><span class="queue-rank-badge ${rankClass}">#${rankNum}</span></td>
              <td style="white-space:nowrap;"><strong>${escapeHtml(p.patient_id)}</strong></td>
              <td>
                <strong>${escapeHtml(p.name)}</strong>${p.is_demo ? '<span class="demo-chip">DEMO</span>' : ""}
                <div style="font-size:0.76rem;color:var(--text-muted)">${p.age} yrs &bull; ${escapeHtml(p.gender)}</div>
              </td>
              <td style="max-width:210px;">${escapeHtml(p.symptoms)}</td>
              <td>
                <div class="vitals-mini-grid">
                  <span class="vital-pill ${getVitalSeverityClass("temp", p.temperature)}">T: ${p.temperature}°C</span>
                  <span class="vital-pill ${getVitalSeverityClass("hr", p.heart_rate)}">HR: ${p.heart_rate}</span>
                  <span class="vital-pill ${getVitalSeverityClass("spo2", p.spo2)}">SpO2: ${p.spo2}%</span>
                  <span class="vital-pill ${getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp)}">BP: ${escapeHtml(p.blood_pressure)}</span>
                  <span class="vital-pill ${getVitalSeverityClass("rr", p.respiratory_rate)}">RR: ${p.respiratory_rate}</span>
                </div>
              </td>
              <td>
                <span class="priority-badge priority-${escapeHtml(p.predicted_priority)}">${escapeHtml(p.predicted_priority)}</span>
                <div style="font-size:0.72rem;color:var(--text-muted);margin-top:3px;">${p.confidence}% conf.</div>
              </td>
              <td style="white-space:nowrap;font-size:0.8rem;">${escapeHtml(p.arrival_time)}</td>
              <td><span class="status-badge ${statusClass(p.status)}">${escapeHtml(p.status)}</span></td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("tr.clickable-row").forEach((row) => {
        row.addEventListener("click", () => {
          navigateTo("details", { patientId: row.dataset.patientId });
        });
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleAttendNextPatient() {
    try {
      const res = await api("/api/queue/attend-next", { method: "POST" });
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") {
        await refreshPriorityQueue();
      }
      navigateTo("details", { patientId: res.patient.patient_id });
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 5: PATIENT DETAILS
  // ------------------------------------------------------------------------
  async function openPatientDetails(targetPatientId = null) {
    try {
      const allData = await api("/api/patients?view=all");
      const allPatients = allData.patients || [];
      state.allPatientsCache = allPatients;

      const select = $("details-patient-select");
      if (!allPatients.length) {
        select.innerHTML = `<option value="">No patients</option>`;
        $("details-empty").classList.remove("hidden");
        $("details-content").classList.add("hidden");
        $("details-delete-btn").classList.add("hidden");
        return;
      }

      $("details-empty").classList.add("hidden");
      $("details-content").classList.remove("hidden");
      $("details-delete-btn").classList.remove("hidden");

      select.innerHTML = allPatients
        .map(
          (p) =>
            `<option value="${escapeHtml(p.patient_id)}">${escapeHtml(p.patient_id)} — ${escapeHtml(p.name)} (${escapeHtml(p.predicted_priority)} · ${escapeHtml(p.status)})</option>`
        )
        .join("");

      const chosenId =
        targetPatientId && allPatients.some((p) => p.patient_id === targetPatientId)
          ? targetPatientId
          : allPatients[0].patient_id;

      state.selectedPatientId = chosenId;
      select.value = chosenId;

      const detailRes = await api(`/api/patients/${encodeURIComponent(chosenId)}`);
      renderPatientDetailView(detailRes.patient);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderPatientDetailView(p) {
    $("det-name").textContent = p.name;
    $("det-id").textContent = p.patient_id;
    $("det-age-gender").textContent = `${p.age} years / ${p.gender}`;
    $("det-arrival").textContent = p.arrival_time;
    $("det-queue-pos").textContent = p.waiting_position ? `#${p.waiting_position} in Waiting Queue` : `Not waiting (${p.status})`;
    $("det-confidence").textContent = `${p.confidence}%`;

    const prioBadge = $("det-priority-badge");
    prioBadge.className = `priority-badge priority-${p.predicted_priority}`;
    prioBadge.textContent = p.predicted_priority;

    const stBadge = $("det-status-badge");
    stBadge.className = `status-badge ${statusClass(p.status)}`;
    stBadge.textContent = p.status;

    // Highlight active status update button
    document.querySelectorAll(".status-action-btn").forEach((btn) => {
      btn.classList.toggle("active-status", btn.dataset.status === p.status);
    });

    // Vitals cards
    const vitals = [
      {
        title: "Oxygen Saturation (SpO2)",
        val: `${p.spo2}%`,
        ref: "Normal: 95% – 100%",
        level: getVitalSeverityClass("spo2", p.spo2),
      },
      {
        title: "Heart Rate",
        val: `${p.heart_rate} bpm`,
        ref: "Normal: 60 – 100 bpm",
        level: getVitalSeverityClass("hr", p.heart_rate),
      },
      {
        title: "Blood Pressure",
        val: `${p.blood_pressure} mmHg`,
        ref: "Normal: 90/60 – 120/80 mmHg",
        level: getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp),
      },
      {
        title: "Body Temperature",
        val: `${p.temperature} °C`,
        ref: "Normal: 36.1 – 37.2 °C",
        level: getVitalSeverityClass("temp", p.temperature),
      },
      {
        title: "Respiratory Rate",
        val: `${p.respiratory_rate} /min`,
        ref: "Normal: 12 – 20 breaths/min",
        level: getVitalSeverityClass("rr", p.respiratory_rate),
      },
    ];

    const stateMap = {
      abnormal: { cls: "state-critical", pill: "state-pill-critical", text: "Critical Range" },
      elevated: { cls: "state-elevated", pill: "state-pill-elevated", text: "Abnormal / Elevated" },
      normal: { cls: "state-normal", pill: "state-pill-normal", text: "Normal Range" },
    };

    $("det-vitals-grid").innerHTML = vitals
      .map((v) => {
        const meta = stateMap[v.level] || stateMap.normal;
        return `
          <div class="vital-card ${meta.cls}">
            <div class="vital-card-title">${v.title}</div>
            <div class="vital-card-val">${escapeHtml(v.val)}</div>
            <div class="vital-card-ref">${v.ref}</div>
            <span class="vital-state-pill ${meta.pill}">${meta.text}</span>
          </div>
        `;
      })
      .join("");

    // Symptoms tags
    const symList = (p.symptoms || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    $("det-symptoms-list").innerHTML = symList
      .map((s) => `<span class="symptom-tag">${escapeHtml(s)}</span>`)
      .join("");

    // Reason & probabilities
    $("det-reason").textContent = p.classification_reason;
    renderProbBars($("det-probs"), p.probabilities);

    // Audit History timeline
    const history = p.history || [];
    $("det-history-timeline").innerHTML = history.length
      ? history
          .map(
            (h) => `
            <div class="history-item">
              <div class="history-item-head">
                <span>${h.previous_status ? `${escapeHtml(h.previous_status)} → ` : "Registered → "}${escapeHtml(h.new_status)}</span>
                <span class="history-time">${escapeHtml(h.changed_at)}</span>
              </div>
              <div class="history-note">${escapeHtml(h.note || "")}</div>
              <div class="history-actor">Recorded by: ${escapeHtml(h.changed_by)}</div>
            </div>
          `
          )
          .join("")
      : `<div style="color:var(--text-muted);font-size:0.85rem;">No history events recorded.</div>`;
  }

  async function handleUpdatePatientStatus(newStatus) {
    if (!state.selectedPatientId) return;
    const note = $("det-status-note").value.trim();
    try {
      const res = await api(`/api/patients/${encodeURIComponent(state.selectedPatientId)}/status`, {
        method: "PATCH",
        body: JSON.stringify({ status: newStatus, note }),
      });
      $("det-status-note").value = "";
      renderPatientDetailView(res.patient);
      await refreshDashboard();
      showToast(res.message, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleDeleteCurrentPatient() {
    if (!state.selectedPatientId) return;
    const confirmed = window.confirm(
      `Permanently remove patient ${state.selectedPatientId} from the database?`
    );
    if (!confirmed) return;
    try {
      const res = await api(`/api/patients/${encodeURIComponent(state.selectedPatientId)}`, {
        method: "DELETE",
      });
      showToast(res.message, "success");
      state.selectedPatientId = null;
      await refreshDashboard();
      navigateTo("queue");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 6: MACHINE LEARNING PREDICTION & MODEL INSIGHTS
  // ------------------------------------------------------------------------
  function renderMlQuickChips() {
    const quick = [
      "Chest Pain",
      "Severe Shortness of Breath",
      "Persistent High Fever",
      "Head Injury / Trauma",
      "Moderate Fever",
      "Mild Cough / Cold",
    ];
    $("ml-symptom-quick-chips").innerHTML = quick
      .map((s) => `<button type="button" class="mini-chip" data-ml-sym="${escapeHtml(s)}">+ ${escapeHtml(s)}</button>`)
      .join("");

    $("ml-symptom-quick-chips")
      .querySelectorAll(".mini-chip")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const input = $("ml-symptoms");
          const current = input.value
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean);
          if (!current.includes(btn.dataset.mlSym)) {
            current.push(btn.dataset.mlSym);
            input.value = current.join(", ");
          }
        });
      });
  }

  function applyMlPreset(key) {
    const p = DEMO_PRESETS[key];
    if (!p) return;
    $("ml-age").value = p.age;
    $("ml-temp").value = p.temperature;
    $("ml-hr").value = p.heart_rate;
    $("ml-spo2").value = p.spo2;
    $("ml-sys-bp").value = p.systolic_bp;
    $("ml-dia-bp").value = p.diastolic_bp;
    $("ml-rr").value = p.respiratory_rate;
    $("ml-symptoms").value = p.symptoms.join(", ");
    runMlSimulatorPrediction();
  }

  async function loadMlInsights() {
    try {
      const data = await api("/api/ml/metrics");
      renderMlMetrics(data.metrics);
      // Run an initial live prediction so Page 6 immediately showcases output!
      await runMlSimulatorPrediction();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderMlMetrics(m) {
    $("ml-dataset-size-inline").textContent = m.dataset_size.toLocaleString();
    $("ml-metric-algo").textContent = "Random Forest";
    $("ml-metric-acc").textContent = `${m.accuracy}%`;
    $("ml-metric-cv").textContent = `5-Fold CV: ${m.cv_accuracy_mean}% (±${m.cv_accuracy_std}%)`;
    $("ml-metric-f1").textContent = `${m.macro_f1}%`;
    $("ml-metric-size").textContent = m.dataset_size.toLocaleString();
    $("ml-metric-trained").textContent = `Trained: ${m.trained_at}`;

    // Feature importance horizontal bar chart (sharp monochrome ink)
    if (typeof Chart !== "undefined") {
      const ctx = $("chart-feature-importance").getContext("2d");
      if (state.charts.featureImportance) state.charts.featureImportance.destroy();
      const features = m.feature_importances || [];
      const monoFont = { family: "'IBM Plex Mono', Consolas, monospace", size: 10.5 };
      state.charts.featureImportance = new Chart(ctx, {
        type: "bar",
        data: {
          labels: features.map((f) => f.label),
          datasets: [
            {
              label: "Importance (%)",
              data: features.map((f) => f.importance),
              backgroundColor: "#141517",
              borderRadius: 0,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { beginAtZero: true, grid: { color: "#c9cdd1" }, ticks: { color: "#555a60", font: monoFont }, title: { display: true, text: "IMPORTANCE (%)", color: "#141517", font: monoFont } },
            y: { grid: { display: false }, ticks: { color: "#141517", font: monoFont } },
          },
          plugins: { legend: { display: false } },
        },
      });
    }

    // Confusion Matrix table
    const classes = m.classes || ["Critical", "High", "Moderate", "Low"];
    const cm = m.confusion_matrix || [];
    let cmHtml = `
      <thead>
        <tr>
          <th>Actual \\ Predicted</th>
          ${classes.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}
        </tr>
      </thead>
      <tbody>
    `;
    cm.forEach((row, rIdx) => {
      cmHtml += `<tr><th>${escapeHtml(classes[rIdx])}</th>`;
      row.forEach((val, cIdx) => {
        cmHtml += `<td class="${rIdx === cIdx ? "matrix-diag" : ""}">${val}</td>`;
      });
      cmHtml += `</tr>`;
    });
    cmHtml += `</tbody>`;
    $("ml-confusion-table").innerHTML = cmHtml;

    // Per-class report table
    const perClass = m.per_class || {};
    $("ml-class-report-table").innerHTML = `
      <thead>
        <tr>
          <th>Severity Class</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1-Score</th>
          <th>Test Support</th>
        </tr>
      </thead>
      <tbody>
        ${classes
          .map((cls) => {
            const c = perClass[cls] || {};
            return `
              <tr>
                <td><span class="priority-badge priority-${cls}">${cls}</span></td>
                <td>${c.precision ?? 0}%</td>
                <td>${c.recall ?? 0}%</td>
                <td><strong>${c.f1_score ?? 0}%</strong></td>
                <td>${c.support ?? 0}</td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    `;
  }

  async function runMlSimulatorPrediction(e) {
    if (e) e.preventDefault();
    const errBox = $("ml-sim-error");
    errBox.classList.add("hidden");

    const payload = {
      age: $("ml-age").value,
      temperature: $("ml-temp").value,
      heart_rate: $("ml-hr").value,
      spo2: $("ml-spo2").value,
      systolic_bp: $("ml-sys-bp").value,
      diastolic_bp: $("ml-dia-bp").value,
      respiratory_rate: $("ml-rr").value,
      symptoms: $("ml-symptoms").value.trim(),
    };

    try {
      const res = await api("/api/ml/predict", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const pred = res.prediction;

      const banner = $("ml-output-banner");
      banner.className = `severity-banner banner-${pred.predicted_priority}`;
      $("ml-output-priority").textContent = pred.predicted_priority;
      $("ml-output-confidence").textContent = `${pred.confidence}% Model Confidence`;
      $("ml-output-reason").textContent = pred.reason;

      if (typeof Chart !== "undefined") {
        const ctx = $("chart-ml-probs").getContext("2d");
        if (state.charts.mlProbs) state.charts.mlProbs.destroy();
        const labels = ["Critical", "High", "Moderate", "Low"];
        const monoFont = { family: "'IBM Plex Mono', Consolas, monospace", size: 10.5 };
        state.charts.mlProbs = new Chart(ctx, {
          type: "bar",
          data: {
            labels,
            datasets: [
              {
                label: "Probability (%)",
                data: labels.map((l) => pred.probabilities[l] || 0),
                backgroundColor: ["#c81e1e", "#c24e0c", "#946c04", "#166534"],
                borderRadius: 0,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              y: { beginAtZero: true, max: 100, grid: { color: "#c9cdd1" }, ticks: { callback: (v) => `${v}%`, color: "#555a60", font: monoFont } },
              x: { grid: { display: false }, ticks: { color: "#141517", font: monoFont } },
            },
            plugins: { legend: { display: false } },
          },
        });
      }
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  }

  async function handleRetrainModel() {
    const btn = $("ml-retrain-btn");
    btn.disabled = true;
    btn.textContent = "Retraining...";
    try {
      const res = await api("/api/ml/retrain", { method: "POST" });
      renderMlMetrics(res.metrics);
      await runMlSimulatorPrediction();
      showToast("Scikit-learn Random Forest retrained successfully!", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Retrain Model";
    }
  }

  // ------------------------------------------------------------------------
  // Data Management Tools (CSV Export, Seed Demo, Clear Demo Modal)
  // ------------------------------------------------------------------------
  function triggerCsvDownload() {
    window.location.href = "/api/patients/export/csv";
    showToast("Downloading patient records CSV...", "info");
  }

  async function handleSeedDemoData() {
    try {
      const res = await api("/api/patients/seed-demo", { method: "POST" });
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") await refreshPriorityQueue();
      if (state.currentPage === "details") await openPatientDetails();
      if (state.currentPage === "register") await refreshNextPatientId();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleClearData(mode) {
    try {
      const res = await api("/api/patients/clear-demo", {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      $("clear-modal").classList.add("hidden");
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") await refreshPriorityQueue();
      if (state.currentPage === "details") await openPatientDetails();
      if (state.currentPage === "register") await refreshNextPatientId();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // Event Binding
  // ------------------------------------------------------------------------
  function bindEvents() {
    // Login Page
    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = $("login-error");
      errEl.classList.add("hidden");
      const btn = $("login-submit-btn");
      btn.disabled = true;
      btn.textContent = "Signing In...";
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            username: $("login-username").value.trim(),
            password: $("login-password").value,
          }),
        });
        showAppShell(res.admin);
        await bootstrapAppData();
        navigateTo("dashboard");
        showToast(`Welcome back, ${res.admin.full_name}!`, "success");
      } catch (err) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.textContent = "Sign In to Emergency Portal";
      }
    });

    $("toggle-password-btn").addEventListener("click", () => {
      const input = $("login-password");
      const showing = input.type === "password";
      input.type = showing ? "text" : "password";
      $("toggle-password-btn").textContent = showing ? "HIDE" : "SHOW";
    });

    document.querySelectorAll(".cred-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("login-username").value = chip.dataset.user;
        $("login-password").value = chip.dataset.pass;
        $("login-error").classList.add("hidden");
      });
    });

    // Logout
    $("logout-btn").addEventListener("click", async () => {
      try {
        await api("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      showLoginView();
      showToast("Signed out successfully.", "info");
    });

    // Top horizontal navigation
    document.querySelectorAll(".top-nav .nav-item[data-page]").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.page));
    });

    // Topbar actions
    $("topbar-register-btn").addEventListener("click", () => navigateTo("register"));
    $("sound-toggle-btn").addEventListener("click", () => {
      state.soundEnabled = !state.soundEnabled;
      $("sound-toggle-label").textContent = state.soundEnabled ? "ALERTS: ON" : "ALERTS: OFF";
    });

    $("global-search-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        state.queueSearch = e.target.value.trim();
        state.queueView = "all";
        $("queue-search-input").value = state.queueSearch;
        document.querySelectorAll(".queue-tabs .tab-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.view === "all");
        });
        navigateTo("queue");
      }
    });

    // Critical Banner actions
    $("critical-alert-inspect-btn").addEventListener("click", () => {
      if (state.topCriticalPatientId) {
        navigateTo("details", { patientId: state.topCriticalPatientId });
      }
    });
    $("critical-alert-queue-btn").addEventListener("click", () => {
      state.queueView = "active";
      state.queuePriority = "Critical";
      syncQueueFilterUi();
      navigateTo("queue");
    });

    // Dashboard actions
    $("dash-attend-next-btn").addEventListener("click", handleAttendNextPatient);
    $("dash-view-queue-btn").addEventListener("click", () => navigateTo("queue"));
    if ($("dash-hero-register-btn")) {
      $("dash-hero-register-btn").addEventListener("click", () => navigateTo("register"));
    }
    if ($("dash-table-queue-btn")) {
      $("dash-table-queue-btn").addEventListener("click", () => navigateTo("queue"));
    }
    if ($("bento-goto-ml-btn")) {
      $("bento-goto-ml-btn").addEventListener("click", () => navigateTo("ml"));
    }

    // Registration Page
    document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyRegistrationPreset(btn.dataset.preset));
    });
    $("reg-reset-btn").addEventListener("click", resetRegistrationForm);
    $("register-patient-form").addEventListener("submit", handleRegisterSubmit);
    $("reg-view-detail-btn").addEventListener("click", () => {
      if (state.lastRegisteredPatientId) {
        navigateTo("details", { patientId: state.lastRegisteredPatientId });
      }
    });
    $("reg-view-queue-btn").addEventListener("click", () => {
      state.queueView = "waiting";
      syncQueueFilterUi();
      navigateTo("queue");
    });

    // Priority Queue Page
    $("queue-attend-next-btn").addEventListener("click", handleAttendNextPatient);
    $("queue-export-btn").addEventListener("click", triggerCsvDownload);

    document.querySelectorAll(".queue-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.queueView = btn.dataset.view;
        state.queueStatus = "All";
        $("queue-status-filter").value = "All";
        syncQueueFilterUi();
        refreshPriorityQueue();
      });
    });

    document.querySelectorAll("#queue-priority-filters .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.queuePriority = pill.dataset.priority;
        syncQueueFilterUi();
        refreshPriorityQueue();
      });
    });

    $("queue-status-filter").addEventListener("change", (e) => {
      state.queueStatus = e.target.value;
      refreshPriorityQueue();
    });

    let searchTimer = null;
    $("queue-search-input").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.queueSearch = e.target.value.trim();
        refreshPriorityQueue();
      }, 180);
    });

    // Patient Details Page
    $("details-back-btn").addEventListener("click", () => navigateTo("queue"));
    $("details-patient-select").addEventListener("change", (e) => {
      if (e.target.value) openPatientDetails(e.target.value);
    });
    $("details-delete-btn").addEventListener("click", handleDeleteCurrentPatient);
    $("details-goto-register").addEventListener("click", () => navigateTo("register"));
    $("details-load-demo").addEventListener("click", handleSeedDemoData);

    document.querySelectorAll(".status-action-btn").forEach((btn) => {
      btn.addEventListener("click", () => handleUpdatePatientStatus(btn.dataset.status));
    });

    // ML Page
    document.querySelectorAll(".preset-btn[data-ml-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyMlPreset(btn.dataset.mlPreset));
    });
    $("ml-sim-form").addEventListener("submit", runMlSimulatorPrediction);
    $("ml-retrain-btn").addEventListener("click", handleRetrainModel);

    // Sidebar Data & Tools
    $("sidebar-export-csv").addEventListener("click", triggerCsvDownload);
    $("sidebar-seed-demo").addEventListener("click", handleSeedDemoData);
    $("sidebar-clear-demo").addEventListener("click", () => {
      $("clear-modal").classList.remove("hidden");
    });

    // Clear Data Modal
    $("clear-modal-close").addEventListener("click", () => $("clear-modal").classList.add("hidden"));
    $("cancel-clear-btn").addEventListener("click", () => $("clear-modal").classList.add("hidden"));
    $("confirm-clear-demo-btn").addEventListener("click", () => handleClearData("demo"));
    $("confirm-clear-all-btn").addEventListener("click", () => handleClearData("all"));
    $("clear-modal").addEventListener("click", (e) => {
      if (e.target.id === "clear-modal") $("clear-modal").classList.add("hidden");
    });
  }

  function syncQueueFilterUi() {
    document.querySelectorAll(".queue-tabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === state.queueView);
    });
    document.querySelectorAll("#queue-priority-filters .filter-pill").forEach((p) => {
      p.classList.toggle("active", p.dataset.priority === state.queuePriority);
    });
  }

  // ------------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    initScrollRevealObserver();
    initLoginStepperAndParallax();
    initStickyNavScroll();
    bindEvents();
    checkSession();
  });
})();
