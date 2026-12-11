/* ==========================================================================
   Output-Space Descent Shaping — Interactive Simulators & Utilities
   1) CanyonLab: Exact 2x2 two-sample valley (Propositions 1 & 2)
   2) SylvesterLab: Exact 2x2 Sylvester solver & (epsilon, delta) control plane
   ========================================================================== */

(() => {
  "use strict";

  const COLORS = {
    exactYho: "#1f7a4c",
    fastYho: "#7b4c7a",
    muon: "#c63637",
    sgd: "#2a6d8f",
    sign: "#b85a1f",
    singular: "#d97706",
    ink: "#14202b",
    muted: "#687686",
    grid: "#e6eaef",
  };

  /* ------------------------------------------------------------------------
     Utility: HiDPI Canvas Helper
     ------------------------------------------------------------------------ */
  function setupHiDPI(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(logicalW * dpr);
    canvas.height = Math.round(logicalH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  /* ------------------------------------------------------------------------
     Utility: 2x2 Matrix Helpers
     ------------------------------------------------------------------------ */
  function matMul2(A, B) {
    return [
      [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
      [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
    ];
  }

  function matT2(A) {
    return [
      [A[0][0], A[1][0]],
      [A[0][1], A[1][1]],
    ];
  }

  function frob2(A) {
    return Math.sqrt(
      A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[1][0] * A[1][0] + A[1][1] * A[1][1]
    );
  }

  function scale2(A, s) {
    return [
      [A[0][0] * s, A[0][1] * s],
      [A[1][0] * s, A[1][1] * s],
    ];
  }

  function sym2(A) {
    const off = 0.5 * (A[0][1] + A[1][0]);
    return [
      [A[0][0], off],
      [off, A[1][1]],
    ];
  }

  function inv2(A) {
    const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    return [
      [A[1][1] / det, -A[0][1] / det],
      [-A[1][0] / det, A[0][0] / det],
    ];
  }

  // Exact symmetric 2x2 eigendecomposition: A = Q diag(l1, l2) Q^T, l1 >= l2
  function eigSym2(A) {
    const a = A[0][0];
    const b = 0.5 * (A[0][1] + A[1][0]);
    const d = A[1][1];
    const tr = a + d;
    const diff = a - d;
    const disc = Math.sqrt(diff * diff + 4 * b * b);
    const l1 = 0.5 * (tr + disc);
    const l2 = 0.5 * (tr - disc);
    let c, s;
    if (Math.abs(b) < 1e-14) {
      if (a >= d) {
        c = 1;
        s = 0;
      } else {
        c = 0;
        s = 1;
      }
    } else {
      const theta = 0.5 * Math.atan2(2 * b, diff);
      c = Math.cos(theta);
      s = Math.sin(theta);
    }
    const Q = [
      [c, -s],
      [s, c],
    ];
    return { l1, l2, Q };
  }

  function symFunc2(A, fn) {
    const { l1, l2, Q } = eigSym2(A);
    const f1 = fn(Math.max(l1, 0));
    const f2 = fn(Math.max(l2, 0));
    const D = [
      [f1, 0],
      [0, f2],
    ];
    return matMul2(matMul2(Q, D), matT2(Q));
  }

  // Exact Z_YH(U) = min eigenvalue of T^{-1/2} sym(U G^T) T^{-1/2}
  function computeZYH(U, G, T) {
    const M = sym2(matMul2(U, matT2(G)));
    const { l1: m1, l2: m2 } = eigSym2(M);
    if (m2 < -1e-10) return 0;
    const TinvHalf = symFunc2(T, (lam) => (lam > 1e-14 ? 1 / Math.sqrt(lam) : 0));
    const W = sym2(matMul2(matMul2(TinvHalf, M), TinvHalf));
    const { l2: zMin } = eigSym2(W);
    return Math.max(0, zMin);
  }

  /* ========================================================================
     LAB 1: Two-Sample Valley & Rotating Singular Basis (Propositions 1 & 2)
     Exact 2x2 dynamics: W = [[u, v], [z, 0]], L(W) = 0.5*kappa*(u^2+v^2) + b*z
     ======================================================================== */
  function initCanyonLab() {
    const trajCanvas = document.getElementById("canyon-traj-canvas");
    const lossCanvas = document.getElementById("canyon-loss-canvas");
    if (!trajCanvas || !lossCanvas) return;

    const slKappa = document.getElementById("sl-kappa");
    const slB = document.getElementById("sl-b");
    const slEta = document.getElementById("sl-eta");
    const slTheta = document.getElementById("sl-theta");
    const stepSlider = document.getElementById("canyon-step-slider");

    const valKappa = document.getElementById("val-kappa");
    const valB = document.getElementById("val-b");
    const valEta = document.getElementById("val-eta");
    const valTheta = document.getElementById("val-theta");

    const playBtn = document.getElementById("canyon-play-btn");
    const stepBtn = document.getElementById("canyon-step-btn");
    const resetBtn = document.getElementById("canyon-reset-btn");
    const presetBtns = document.querySelectorAll("[data-canyon-preset]");

    const state = {
      kappa: 1.0,
      b: 0.25,
      eta: Math.SQRT2,
      thetaDeg: 49.1066,
      radiusScale: 1.0,
      maxSteps: 16,
      step: 6,
      playing: false,
      timer: null,
      preset: "prop2",
    };

    function simulate() {
      const { kappa, b, eta, thetaDeg, radiusScale, maxSteps } = state;
      const c = b / kappa;
      const d = eta / Math.SQRT2;
      const a2 = Math.max((eta * eta) / 4 - c * c, 1e-6);
      const r0 = Math.sqrt(a2) * radiusScale;
      const th = (thetaDeg * Math.PI) / 180;
      const u0 = r0 * Math.cos(th);
      const v0 = r0 * Math.sin(th);

      function loss(u, v, z) {
        return 0.5 * kappa * (u * u + v * v) + b * z;
      }

      function singularAngleDeg(u, v) {
        // Leading left singular vector angle with transverse axis (1, 0)
        // K = kappa^2 [[u^2+v^2, c*u], [c*u, c^2]]
        const psiRad = 0.5 * Math.atan2(2 * c * u, u * u + v * v - c * c);
        return (psiRad * 180) / Math.PI;
      }

      const sgd = [{ u: u0, v: v0, z: 0, L: loss(u0, v0, 0), ang: singularAngleDeg(u0, v0) }];
      const muon = [{ u: u0, v: v0, z: 0, L: loss(u0, v0, 0), ang: singularAngleDeg(u0, v0) }];

      let su = u0, sv = v0, sz = 0;
      let mu = u0, mv = v0, mz = 0;

      for (let t = 0; t < maxSteps; t++) {
        // Normalized SGD step
        const gnorm = Math.sqrt(su * su + sv * sv + c * c);
        if (gnorm > 1e-12) {
          su -= (eta * su) / gnorm;
          sv -= (eta * sv) / gnorm;
          sz -= (eta * c) / gnorm;
        }
        sgd.push({ u: su, v: sv, z: sz, L: loss(su, sv, sz), ang: singularAngleDeg(su, sv) });

        // Exact Muon polar step on G = kappa [[mu, mv], [c, 0]]
        if (Math.abs(mv) > 1e-12) {
          const sgnV = mv >= 0 ? 1 : -1;
          const absV = Math.abs(mv);
          const R = Math.sqrt(mu * mu + (absV + c) * (absV + c));
          const o11 = mu / R;
          const o12 = (sgnV * (absV + c)) / R;
          const o21 = (absV + c) / R;
          mu -= d * o11;
          mv -= d * o12;
          mz -= d * o21;
        } else {
          // Rank-1 fallback when v == 0: polar == normalized gradient
          const g1 = Math.sqrt(mu * mu + c * c);
          if (g1 > 1e-12) {
            mu -= (eta * mu) / g1;
            mz -= (eta * c) / g1;
          }
        }
        muon.push({ u: mu, v: mv, z: mz, L: loss(mu, mv, mz), ang: singularAngleDeg(mu, mv) });
      }
      return { sgd, muon };
    }

    function signedTransverse(pt) {
      const mag = Math.sqrt(pt.u * pt.u + pt.v * pt.v);
      const sgn = Math.abs(pt.v) > 1e-9 ? Math.sign(pt.v) : Math.sign(pt.u || 1);
      return sgn * mag;
    }

    function draw() {
      const { sgd, muon } = simulate();
      const k = Math.min(state.step, state.maxSteps);

      // Update numeric controls & readouts
      valKappa.textContent = state.kappa.toFixed(1);
      valB.textContent = state.b.toFixed(3);
      valEta.textContent = state.eta.toFixed(3);
      valTheta.textContent = state.thetaDeg.toFixed(1) + "°";
      document.getElementById("canyon-step-readout").textContent = `Step ${k} / ${state.maxSteps}`;

      const pathLen = k * state.eta;
      const sgdDrop = sgd[0].L - sgd[k].L;
      const muonDrop = muon[0].L - muon[k].L;
      document.getElementById("r-sgd-path").textContent = pathLen.toFixed(4);
      document.getElementById("r-muon-path").textContent = pathLen.toFixed(4);
      document.getElementById("r-sgd-z").textContent = (-sgd[k].z).toFixed(4);
      document.getElementById("r-muon-z").textContent = (-muon[k].z).toFixed(4);
      document.getElementById("r-sgd-drop").textContent = sgdDrop.toFixed(5);
      document.getElementById("r-muon-drop").textContent = muonDrop.toFixed(5);

      const ratioEl = document.getElementById("r-ratio");
      if (k === 0) {
        ratioEl.textContent = "—";
      } else if (Math.abs(sgdDrop) < 1e-9) {
        ratioEl.textContent = "∞";
      } else {
        const r = muonDrop / sgdDrop;
        ratioEl.textContent = `${r.toFixed(3)}×`;
      }

      const angDeg = muon[k].ang;
      const isOblique = Math.abs(muon[0].u) > 1e-6;
      const formatAng = (deg) => {
        const sign = deg >= 0 ? "+" : "";
        if (Math.abs(deg) > 0 && Math.abs(deg) < 0.05) {
          return `${sign}${deg.toExponential(1)}°`;
        }
        return `${sign}${deg.toFixed(1)}°`;
      };
      if (isOblique) {
        const prevNote =
          k > 0
            ? ` (Δ = ${Math.abs(angDeg - muon[k - 1].ang).toFixed(1)}° from t=${k - 1})`
            : ` (t=0 → t=1 turns ${Math.abs(muon[1].ang - muon[0].ang).toFixed(1)}°)`;
        document.getElementById("canyon-angle-readout").textContent =
          `Muon singular axis: ${formatAng(angDeg)}${prevNote}`;
      } else {
        document.getElementById("canyon-angle-readout").textContent =
          `Aligned singular axes (0.0° — Prop. 1 slice)`;
      }

      /* ---------- Left Canvas: Canyon Cross-Section + Rotating Frame Inset ---------- */
      const W = 560, H = 350;
      const ctx = setupHiDPI(trajCanvas, W, H);
      ctx.clearRect(0, 0, W, H);

      const pad = { l: 54, r: 22, t: 22, b: 42 };
      const plotW = W - pad.l - pad.r;
      const plotH = H - pad.t - pad.b;

      const allZ = [...sgd.map((p) => -p.z), ...muon.map((p) => -p.z)];
      const maxZ = Math.max(...allZ, state.eta * 2) * 1.08;
      const allT = [...sgd.map(signedTransverse), ...muon.map(signedTransverse)];
      const maxT = Math.max(...allT.map(Math.abs), state.eta * 0.55) * 1.25;

      const sx = (negZ) => pad.l + (negZ / maxZ) * plotW;
      const sy = (tVal) => pad.t + plotH * 0.5 - (tVal / maxT) * (plotH * 0.48);

      // Warm-walls-to-cool-valley background gradient
      const bgGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + plotH);
      bgGrad.addColorStop(0.0, "rgba(212, 101, 82, 0.24)");
      bgGrad.addColorStop(0.22, "rgba(236, 201, 150, 0.18)");
      bgGrad.addColorStop(0.5, "rgba(79, 129, 161, 0.10)");
      bgGrad.addColorStop(0.78, "rgba(236, 201, 150, 0.18)");
      bgGrad.addColorStop(1.0, "rgba(212, 101, 82, 0.24)");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(pad.l, pad.t, plotW, plotH);

      // Grid lines
      ctx.strokeStyle = "rgba(20, 32, 43, 0.08)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gx = pad.l + (plotW * i) / 4;
        ctx.beginPath();
        ctx.moveTo(gx, pad.t);
        ctx.lineTo(gx, pad.t + plotH);
        ctx.stroke();
      }
      // Valley floor center line
      ctx.strokeStyle = "rgba(79, 129, 161, 0.55)";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, sy(0));
      ctx.lineTo(pad.l + plotW, sy(0));
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw SGD path
      ctx.strokeStyle = COLORS.sgd;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      for (let i = 0; i <= k; i++) {
        const px = sx(-sgd[i].z);
        const py = sy(signedTransverse(sgd[i]));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw Muon path
      ctx.strokeStyle = COLORS.muon;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i <= k; i++) {
        const px = sx(-muon[i].z);
        const py = sy(signedTransverse(muon[i]));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Points along paths
      for (let i = 0; i <= k; i++) {
        const isLast = i === k;
        // SGD dot
        ctx.fillStyle = isLast ? COLORS.sgd : "rgba(42, 109, 143, 0.55)";
        ctx.beginPath();
        ctx.arc(sx(-sgd[i].z), sy(signedTransverse(sgd[i])), isLast ? 5.5 : 2.8, 0, Math.PI * 2);
        ctx.fill();
        if (isLast) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
        // Muon dot
        ctx.fillStyle = isLast ? COLORS.muon : "rgba(198, 54, 55, 0.55)";
        ctx.beginPath();
        ctx.arc(sx(-muon[i].z), sy(signedTransverse(muon[i])), isLast ? 5.5 : 2.8, 0, Math.PI * 2);
        ctx.fill();
        if (isLast) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }

      // Start marker
      ctx.fillStyle = COLORS.ink;
      ctx.beginPath();
      ctx.arc(sx(0), sy(signedTransverse(sgd[0])), 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Axes border & labels
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad.l, pad.t, plotW, plotH);

      ctx.fillStyle = COLORS.muted;
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      for (let i = 0; i <= 4; i++) {
        const val = (maxZ * i) / 4;
        ctx.fillText(val.toFixed(maxZ < 0.3 ? 3 : 1), pad.l + (plotW * i) / 4, pad.t + plotH + 16);
      }
      ctx.textAlign = "right";
      ctx.fillText("+" + maxT.toFixed(maxT < 0.2 ? 3 : 2), pad.l - 6, pad.t + 10);
      ctx.fillText("0", pad.l - 6, sy(0) + 4);
      ctx.fillText("-" + maxT.toFixed(maxT < 0.2 ? 3 : 2), pad.l - 6, pad.t + plotH - 2);

      ctx.fillStyle = COLORS.ink;
      ctx.font = "600 11.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Downhill progress (−z)", pad.l + plotW / 2, H - 8);
      ctx.save();
      ctx.translate(14, pad.t + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Across valley (transverse)", 0, 0);
      ctx.restore();

      // Rotating Singular Basis Inset (top-right inside plot)
      const inSize = 92;
      const ix = pad.l + plotW - inSize - 10;
      const iy = pad.t + 10;
      ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
      ctx.strokeStyle = "#d5dce4";
      ctx.lineWidth = 1;
      ctx.fillRect(ix, iy, inSize, inSize);
      ctx.strokeRect(ix, iy, inSize, inSize);

      const cx = ix + inSize / 2;
      const cy = iy + inSize / 2 + 4;
      const rad = 30;

      // Physical axes (horizontal = transverse h_perp, vertical = downhill h_parallel)
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - rad, cy);
      ctx.lineTo(cx + rad, cy);
      ctx.stroke();

      ctx.strokeStyle = COLORS.exactYho;
      ctx.setLineDash([3, 2]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy - rad);
      ctx.lineTo(cx, cy + rad);
      ctx.stroke();
      ctx.setLineDash([]);

      // Previous step ghost left singular axis (when k > 0) to visualize rotation
      if (k > 0 && isOblique) {
        const prevPsi = (muon[k - 1].ang * Math.PI) / 180;
        const pux = Math.cos(prevPsi), puy = -Math.sin(prevPsi);
        ctx.strokeStyle = "rgba(217, 119, 6, 0.28)";
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx - rad * pux, cy - rad * puy);
        ctx.lineTo(cx + rad * pux, cy + rad * puy);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Rotating left singular basis of G_k^{Muon}
      const psi = (angDeg * Math.PI) / 180;
      const ux = Math.cos(psi), uy = -Math.sin(psi);
      ctx.strokeStyle = COLORS.singular;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(cx - rad * ux, cy - rad * uy);
      ctx.lineTo(cx + rad * ux, cy + rad * uy);
      ctx.stroke();

      // Secondary left singular axis (orthogonal)
      ctx.strokeStyle = "rgba(217, 119, 6, 0.55)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx + rad * uy, cy - rad * ux);
      ctx.lineTo(cx - rad * uy, cy + rad * ux);
      ctx.stroke();

      ctx.fillStyle = COLORS.ink;
      ctx.font = "600 9.5px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText(`Basis ${formatAng(angDeg)}`, cx, iy + 12);

      /* ---------- Right Canvas: Loss Trajectory ---------- */
      const LW = 460, LH = 205;
      const lctx = setupHiDPI(lossCanvas, LW, LH);
      lctx.clearRect(0, 0, LW, LH);

      const lpad = { l: 52, r: 16, t: 16, b: 32 };
      const lpW = LW - lpad.l - lpad.r;
      const lpH = LH - lpad.t - lpad.b;

      const allL = [...sgd.map((p) => p.L), ...muon.map((p) => p.L)];
      const minL = Math.min(...allL);
      const maxL = Math.max(...allL);
      const spanL = Math.max(maxL - minL, 1e-4);
      const loL = minL - spanL * 0.1;
      const hiL = maxL + spanL * 0.1;

      const lx = (t) => lpad.l + (t / state.maxSteps) * lpW;
      const ly = (val) => lpad.t + ((hiL - val) / (hiL - loL)) * lpH;

      // Grid
      lctx.strokeStyle = COLORS.grid;
      lctx.lineWidth = 1;
      for (let i = 0; i <= 3; i++) {
        const y = lpad.t + (lpH * i) / 3;
        lctx.beginPath();
        lctx.moveTo(lpad.l, y);
        lctx.lineTo(lpad.l + lpW, y);
        lctx.stroke();
      }

      // Vertical current-step cursor
      lctx.strokeStyle = "rgba(20, 32, 43, 0.25)";
      lctx.setLineDash([4, 3]);
      lctx.beginPath();
      lctx.moveTo(lx(k), lpad.t);
      lctx.lineTo(lx(k), lpad.t + lpH);
      lctx.stroke();
      lctx.setLineDash([]);

      // Full faint previews
      function strokeCurve(arr, color, dashed, upTo, alpha, lw) {
        lctx.save();
        lctx.globalAlpha = alpha;
        lctx.strokeStyle = color;
        lctx.lineWidth = lw;
        if (dashed) lctx.setLineDash([5, 3]);
        lctx.beginPath();
        for (let i = 0; i <= upTo; i++) {
          const x = lx(i), y = ly(arr[i].L);
          if (i === 0) lctx.moveTo(x, y);
          else lctx.lineTo(x, y);
        }
        lctx.stroke();
        lctx.restore();
      }

      strokeCurve(sgd, COLORS.sgd, true, state.maxSteps, 0.25, 1.5);
      strokeCurve(muon, COLORS.muon, false, state.maxSteps, 0.25, 1.5);
      strokeCurve(sgd, COLORS.sgd, true, k, 1.0, 2.2);
      strokeCurve(muon, COLORS.muon, false, k, 1.0, 2.4);

      // Current dots
      [
        { arr: sgd, col: COLORS.sgd },
        { arr: muon, col: COLORS.muon },
      ].forEach(({ arr, col }) => {
        lctx.fillStyle = col;
        lctx.beginPath();
        lctx.arc(lx(k), ly(arr[k].L), 4.5, 0, Math.PI * 2);
        lctx.fill();
        lctx.strokeStyle = "#fff";
        lctx.lineWidth = 1.5;
        lctx.stroke();
      });

      lctx.strokeStyle = "#cbd5e1";
      lctx.strokeRect(lpad.l, lpad.t, lpW, lpH);

      lctx.fillStyle = COLORS.muted;
      lctx.font = "10.5px JetBrains Mono, monospace";
      lctx.textAlign = "right";
      for (let i = 0; i <= 3; i++) {
        const val = hiL - ((hiL - loL) * i) / 3;
        lctx.fillText(val.toFixed(val < 1 && val > -1 ? 2 : 1), lpad.l - 6, lpad.t + (lpH * i) / 3 + 3.5);
      }
      lctx.textAlign = "center";
      for (let t = 0; t <= state.maxSteps; t += 4) {
        lctx.fillText(String(t), lx(t), lpad.t + lpH + 14);
      }
      lctx.fillStyle = COLORS.ink;
      lctx.font = "600 11px Inter, sans-serif";
      lctx.fillText("Update step t", lpad.l + lpW / 2, LH - 4);
    }

    function applyPreset(name) {
      stopPlay();
      state.preset = name;
      presetBtns.forEach((btn) =>
        btn.classList.toggle("active", btn.dataset.canyonPreset === name)
      );
      if (name === "prop2") {
        state.kappa = 1.0;
        state.b = 0.25;
        state.eta = Math.SQRT2;
        state.thetaDeg = (Math.atan2(0.5, Math.sqrt(3) / 4) * 180) / Math.PI;
        state.radiusScale = 1.0;
        state.step = 1;
      } else if (name === "prop1") {
        state.kappa = 80.0;
        state.b = 1 / Math.sqrt(8);
        state.eta = 0.05;
        state.thetaDeg = 90.0;
        state.radiusScale = 1.0;
        state.step = 2;
      } else if (name === "reversal") {
        state.kappa = 40.0;
        state.b = 0.12;
        state.eta = 0.12;
        state.thetaDeg = 90.0;
        state.radiusScale = 2.95; // x0 ~ 1.475 * eta -> SGD wins step 1, Muon wins later!
        state.step = 1;
      }
      slKappa.value = state.kappa;
      slB.value = state.b;
      slEta.value = state.eta;
      slTheta.value = state.thetaDeg;
      stepSlider.value = state.step;
      draw();
    }

    function stopPlay() {
      state.playing = false;
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
      playBtn.classList.remove("running");
      playBtn.innerHTML = "&#9654; Play";
    }

    function togglePlay() {
      if (state.playing) {
        stopPlay();
        return;
      }
      if (state.step >= state.maxSteps) state.step = 0;
      state.playing = true;
      playBtn.classList.add("running");
      playBtn.innerHTML = "&#10074;&#10074; Pause";
      state.timer = setInterval(() => {
        state.step += 1;
        stepSlider.value = state.step;
        draw();
        if (state.step >= state.maxSteps) stopPlay();
      }, 420);
    }

    presetBtns.forEach((btn) =>
      btn.addEventListener("click", () => applyPreset(btn.dataset.canyonPreset))
    );
    playBtn.addEventListener("click", togglePlay);
    stepBtn.addEventListener("click", () => {
      stopPlay();
      state.step = (state.step + 1) % (state.maxSteps + 1);
      stepSlider.value = state.step;
      draw();
    });
    resetBtn.addEventListener("click", () => {
      stopPlay();
      state.step = 0;
      stepSlider.value = 0;
      draw();
    });
    stepSlider.addEventListener("input", (e) => {
      stopPlay();
      state.step = Number(e.target.value);
      draw();
    });

    function onSliderChange() {
      stopPlay();
      state.kappa = Number(slKappa.value);
      state.b = Number(slB.value);
      state.eta = Number(slEta.value);
      state.thetaDeg = Number(slTheta.value);
      state.radiusScale = state.preset === "reversal" ? 2.95 : 1.0;
      presetBtns.forEach((b) => b.classList.remove("active"));
      draw();
    }

    [slKappa, slB, slEta, slTheta].forEach((el) => el.addEventListener("input", onSliderChange));
    applyPreset("prop2");
  }

  /* ========================================================================
     LAB 2: Exact 2x2 Sylvester Solver & Control Plane (Theorem 1 & Fig. 2)
     ======================================================================== */
  function initSylvesterLab() {
    const polarCanvas = document.getElementById("polar-canvas");
    const planeCanvas = document.getElementById("plane-canvas");
    if (!polarCanvas || !planeCanvas) return;

    const slAniso = document.getElementById("sl-aniso");
    const slRot = document.getElementById("sl-rot");
    const slSRatio = document.getElementById("sl-sratio");
    const valAniso = document.getElementById("val-aniso");
    const valRot = document.getElementById("val-rot");
    const valSRatio = document.getElementById("val-sratio");
    const presetBtns = document.querySelectorAll("[data-sylv-preset]");

    const state = {
      oneMinusEps: 0.95, // x in [0, 1] -> epsilon = 1 - x
      delta: 0.0,        // >= 0
      aniso: 12.0,       // lambda1 / lambda2 of Sigma_x
      rotDeg: 28,        // rotation of Sigma_x eigenbasis
      sRatio: 6.0,       // s1 / s2 of gradient G
      reversalMode: false,
    };

    // Map delta <-> y in [0, 1] smoothly (0 = bottom, infinity = top)
    const DELTA_MID = 0.65;
    function deltaToY(d) {
      return d / (d + DELTA_MID);
    }
    function yToDelta(y) {
      if (y <= 0.015) return 0;
      if (y >= 0.985) return 50.0;
      return (DELTA_MID * y) / (1 - y);
    }

    function solveSystem() {
      let G, SigmaInv, delta;
      if (state.reversalMode) {
        // Exact full-rank square reversal from Appendix B.4:
        // G = S = diag(16, 1), T = [[32, 4], [4, 2]], Sigma^{-1} = S^{-1} T^2 S^{-1}
        G = [
          [16, 0],
          [0, 1],
        ];
        const Tmat = [
          [32, 4],
          [4, 2],
        ];
        const Sinv = [
          [1 / 16, 0],
          [0, 1],
        ];
        SigmaInv = matMul2(matMul2(Sinv, matMul2(Tmat, Tmat)), Sinv);
        delta = 0.0;
      } else {
        G = [
          [state.sRatio, 0],
          [0, 1],
        ];
        const eps = Math.max(1e-4, 1 - state.oneMinusEps);
        const a = (state.rotDeg * Math.PI) / 180;
        const c = Math.cos(a), s = Math.sin(a);
        const R = [
          [c, -s],
          [s, c],
        ];
        const lam1 = state.aniso;
        const lam2 = 1.0;
        const Sx = matMul2(
          matMul2(R, [
            [lam1, 0],
            [0, lam2],
          ]),
          matT2(R)
        );
        const fSx = frob2(Sx);
        const w1 = 1 - eps;
        const w2 = eps / Math.SQRT2;
        const Sigma = [
          [(w1 * Sx[0][0]) / fSx + w2, (w1 * Sx[0][1]) / fSx],
          [(w1 * Sx[1][0]) / fSx, (w1 * Sx[1][1]) / fSx + w2],
        ];
        SigmaInv = inv2(Sigma);
        delta = state.delta;
      }

      const C = sym2(matMul2(matMul2(G, SigmaInv), matT2(G)));
      const { l1: c1, l2: c2, Q: Qc } = eigSym2(C);
      const d2 = delta * delta;

      // Template T_delta = C (C + delta^2 I)^{-1/2}
      const T = matMul2(
        matMul2(Qc, [
          [c1 / Math.sqrt(c1 + d2), 0],
          [0, c2 / Math.sqrt(c2 + d2)],
        ]),
        matT2(Qc)
      );

      // Shared reference V_delta = (C + delta^2 I)^{-1/2} G Sigma^{-1}
      const CregInvHalf = matMul2(
        matMul2(Qc, [
          [1 / Math.sqrt(c1 + d2), 0],
          [0, 1 / Math.sqrt(c2 + d2)],
        ]),
        matT2(Qc)
      );
      const Vdelta = matMul2(CregInvHalf, matMul2(G, SigmaInv));
      const Ufast = scale2(Vdelta, 1 / frob2(Vdelta));

      // Exact Sylvester solution: (YH + HY)/2 = T with H = GG^T = diag(s1^2, s2^2)
      const h1 = G[0][0] * G[0][0];
      const h2 = G[1][1] * G[1][1];
      const Y = [
        [T[0][0] / h1, (2 * T[0][1]) / (h1 + h2)],
        [(2 * T[1][0]) / (h1 + h2), T[1][1] / h2],
      ];
      const YG = matMul2(Y, G);
      const Uexact = scale2(YG, 1 / frob2(YG));

      // Exact Muon & Normalized SGD
      const Umuon = [
        [1 / Math.SQRT2, 0],
        [0, 1 / Math.SQRT2],
      ];
      const Usgd = scale2(G, 1 / frob2(G));

      return {
        G,
        T,
        Uexact,
        Ufast,
        Umuon,
        Usgd,
        zExact: computeZYH(Uexact, G, T),
        zFast: computeZYH(Ufast, G, T),
        zMuon: computeZYH(Umuon, G, T),
        zSgd: computeZYH(Usgd, G, T),
      };
    }

    function drawPolar(sol) {
      const W = 540, H = 370;
      const ctx = setupHiDPI(polarCanvas, W, H);
      ctx.clearRect(0, 0, W, H);

      const cx = W / 2 - 14;
      const cy = H / 2 + 6;
      const maxR = Math.min(W, H) * 0.35;

      const N = 360;
      const methods = [
        { key: "sgd", U: sol.Usgd, col: COLORS.sgd, lw: 2.0, dash: [5, 3] },
        { key: "muon", U: sol.Umuon, col: COLORS.muon, lw: 2.2, dash: [] },
        { key: "fast", U: sol.Ufast, col: COLORS.fastYho, lw: 2.3, dash: [7, 3] },
        { key: "exact", U: sol.Uexact, col: COLORS.exactYho, lw: 2.8, dash: [] },
      ];

      // Precompute angular ratio rho(phi) = (h^T U G^T h) / (h^T T h)
      const curves = methods.map((m) => {
        const M = sym2(matMul2(m.U, matT2(sol.G)));
        const vals = new Float64Array(N);
        let peak = 0;
        for (let i = 0; i < N; i++) {
          const phi = (i * 2 * Math.PI) / N;
          const hx = Math.cos(phi), hy = Math.sin(phi);
          const num = hx * (M[0][0] * hx + M[0][1] * hy) + hy * (M[1][0] * hx + M[1][1] * hy);
          const den = hx * (sol.T[0][0] * hx + sol.T[0][1] * hy) + hy * (sol.T[1][0] * hx + sol.T[1][1] * hy);
          const r = den > 1e-14 ? Math.max(0, num / den) : 0;
          vals[i] = r;
          if (r > peak) peak = r;
        }
        return { ...m, vals, peak };
      });

      const scaleMax = Math.max(...curves.map((c) => c.peak), sol.zExact * 1.15) * 1.08;

      // Concentric reference rings
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      for (let ring = 1; ring <= 4; ring++) {
        const rr = (maxR * ring) / 4;
        ctx.beginPath();
        ctx.arc(cx, cy, rr, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Angular spokes (every 45 deg)
      for (let deg = 0; deg < 360; deg += 45) {
        const rad = (deg * Math.PI) / 180;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + maxR * Math.cos(rad), cy - maxR * Math.sin(rad));
        ctx.stroke();
      }

      // Shaded guaranteed floor disk of Exact YHO
      const rExactFloor = (sol.zExact / scaleMax) * maxR;
      ctx.fillStyle = "rgba(31, 122, 76, 0.08)";
      ctx.beginPath();
      ctx.arc(cx, cy, rExactFloor, 0, Math.PI * 2);
      ctx.fill();

      // Draw each curve
      curves.forEach((c) => {
        ctx.save();
        ctx.strokeStyle = c.col;
        ctx.lineWidth = c.lw;
        if (c.dash.length) ctx.setLineDash(c.dash);
        ctx.beginPath();
        for (let i = 0; i <= N; i++) {
          const idx = i % N;
          const phi = (idx * 2 * Math.PI) / N;
          const r = (c.vals[idx] / scaleMax) * maxR;
          const px = cx + r * Math.cos(phi);
          const py = cy - r * Math.sin(phi);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      });

      // Axis labels
      ctx.fillStyle = COLORS.muted;
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "left";
      ctx.fillText("Strong h₁ (0°)", cx + maxR + 8, cy + 4);
      ctx.textAlign = "center";
      ctx.fillText("Weak axis h₂ (90°)", cx, cy - maxR - 12);
      ctx.textAlign = "left";
      ctx.fillText("45° oblique", cx + maxR * 0.74 + 6, cy - maxR * 0.74);
    }

    function drawPlane() {
      const W = 440, H = 200;
      const ctx = setupHiDPI(planeCanvas, W, H);
      ctx.clearRect(0, 0, W, H);

      const pad = { l: 44, r: 20, t: 18, b: 34 };
      const pW = W - pad.l - pad.r;
      const pH = H - pad.t - pad.b;

      // Subtle shaded plane matching Figure 2
      const grad = ctx.createLinearGradient(pad.l, pad.t + pH, pad.l + pW, pad.t);
      grad.addColorStop(0, "rgba(198, 54, 55, 0.07)");
      grad.addColorStop(0.55, "rgba(123, 76, 122, 0.08)");
      grad.addColorStop(1, "rgba(31, 122, 76, 0.10)");
      ctx.fillStyle = grad;
      ctx.fillRect(pad.l, pad.t, pW, pH);

      // Highlight isotropic edge (left boundary, 1-eps = 0)
      ctx.strokeStyle = "rgba(20, 32, 43, 0.28)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(pad.l, pad.t);
      ctx.lineTo(pad.l, pad.t + pH);
      ctx.stroke();

      // Box
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad.l, pad.t, pW, pH);

      // Corner & region labels
      ctx.font = "600 11px Inter, sans-serif";
      ctx.fillStyle = COLORS.sgd;
      ctx.textAlign = "left";
      ctx.fillText("Normalized SGD (δ → ∞)", pad.l + 8, pad.t + 16);

      ctx.fillStyle = COLORS.muon;
      ctx.fillText("Exact Muon (δ = 0)", pad.l + 8, pad.t + pH - 8);

      ctx.fillStyle = COLORS.exactYho;
      ctx.textAlign = "right";
      ctx.fillText("YHO / Fast YHO", pad.l + pW - 10, pad.t + pH * 0.52);

      // Axes ticks & titles
      ctx.fillStyle = COLORS.muted;
      ctx.font = "10.5px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText("0", pad.l, pad.t + pH + 15);
      ctx.fillText("1 − ε  (input geometry weight)", pad.l + pW / 2, H - 6);
      ctx.fillText("1", pad.l + pW, pad.t + pH + 15);

      ctx.textAlign = "right";
      ctx.fillText("∞", pad.l - 7, pad.t + 8);
      ctx.fillText("δ", pad.l - 10, pad.t + pH / 2 + 4);
      ctx.fillText("0", pad.l - 7, pad.t + pH + 3);

      // Active cursor
      const cx = pad.l + state.oneMinusEps * pW;
      const cy = pad.t + (1 - deltaToY(state.delta)) * pH;

      // Crosshairs
      ctx.strokeStyle = "rgba(20, 32, 43, 0.2)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, pad.t);
      ctx.lineTo(cx, pad.t + pH);
      ctx.moveTo(pad.l, cy);
      ctx.lineTo(pad.l + pW, cy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Cursor handle
      ctx.fillStyle = state.reversalMode ? COLORS.sign : COLORS.exactYho;
      ctx.beginPath();
      ctx.arc(cx, cy, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.2;
      ctx.stroke();

      return { pad, pW, pH };
    }

    function updateAll() {
      valAniso.textContent = state.aniso.toFixed(1) + "×";
      valRot.textContent = Math.round(state.rotDeg) + "°";
      valSRatio.textContent = state.sRatio.toFixed(1) + "×";

      const deltaText = state.delta >= 40 ? "∞" : state.delta.toFixed(2);
      document.getElementById("plane-readout").textContent = state.reversalMode
        ? "App. B.4 full-rank counterexample"
        : `1−ε = ${state.oneMinusEps.toFixed(2)}, δ = ${deltaText}`;

      const sol = solveSystem();
      drawPolar(sol);
      drawPlane();

      const maxZ = Math.max(sol.zExact, 1e-9);
      const setScore = (idVal, idBar, z) => {
        document.getElementById(idVal).textContent = z.toFixed(4);
        document.getElementById(idBar).style.width = `${Math.min(100, (z / maxZ) * 100).toFixed(1)}%`;
      };
      setScore("z-exact", "bar-exact", sol.zExact);
      setScore("z-fast", "bar-fast", sol.zFast);
      setScore("z-muon", "bar-muon", sol.zMuon);
      setScore("z-sgd", "bar-sgd", sol.zSgd);

      const ret = (sol.zFast / maxZ) * 100;
      document.getElementById("fast-retention").textContent = `Fast / Exact = ${ret.toFixed(1)}%`;

      const pill = document.getElementById("eq10-status");
      const diffFastMuon = sol.zFast - sol.zMuon;
      if (Math.abs(diffFastMuon) < 1e-4) {
        pill.className = "status-pill";
        pill.textContent =
          "Isotropic edge: Exact YHO, Fast YHO, and Exact Muon coincide (or δ → ∞ recovers Normalized SGD).";
      } else if (diffFastMuon > 0) {
        const gain = ((sol.zFast / Math.max(sol.zMuon, 1e-9) - 1) * 100).toFixed(1);
        pill.className = "status-pill pass";
        pill.textContent = `Eq. (10) holds: Fast YHO raises the worst-axis floor by +${gain}% over Exact Muon (Exact YHO: +${((sol.zExact / Math.max(sol.zMuon, 1e-9) - 1) * 100).toFixed(1)}%).`;
      } else {
        const drop = ((1 - sol.zFast / Math.max(sol.zMuon, 1e-9)) * 100).toFixed(1);
        pill.className = "status-pill warn";
        pill.textContent = `Reversal (App. B.4): Fast YHO's floor is ${drop}% below Exact Muon here, while Exact YHO (Sylvester) still strictly leads all candidates.`;
      }
    }

    function applyPreset(name) {
      state.reversalMode = false;
      presetBtns.forEach((btn) =>
        btn.classList.toggle("active", btn.dataset.sylvPreset === name)
      );
      if (name === "aniso") {
        state.oneMinusEps = 0.95;
        state.delta = 0.0;
        state.aniso = 12.0;
        state.rotDeg = 28;
        state.sRatio = 6.0;
      } else if (name === "muon") {
        state.oneMinusEps = 0.0;
        state.delta = 0.0;
        state.aniso = 12.0;
        state.rotDeg = 28;
        state.sRatio = 6.0;
      } else if (name === "sgd") {
        state.oneMinusEps = 0.0;
        state.delta = 50.0;
        state.aniso = 12.0;
        state.rotDeg = 28;
        state.sRatio = 6.0;
      } else if (name === "posdelta") {
        state.oneMinusEps = 0.65;
        state.delta = 0.4;
        state.aniso = 10.0;
        state.rotDeg = 35;
        state.sRatio = 5.0;
      } else if (name === "reversal") {
        state.reversalMode = true;
        state.oneMinusEps = 1.0;
        state.delta = 0.0;
        state.sRatio = 16.0;
      }
      slAniso.value = state.aniso;
      slRot.value = state.rotDeg;
      slSRatio.value = state.sRatio;
      updateAll();
    }

    // Pointer interaction on control plane
    let dragging = false;
    function setFromPointer(evt) {
      const rect = planeCanvas.getBoundingClientRect();
      const pad = { l: 44, r: 20, t: 18, b: 34 };
      const W = 440, H = 200;
      const pW = W - pad.l - pad.r;
      const pH = H - pad.t - pad.b;
      const x = ((evt.clientX - rect.left) / rect.width) * W;
      const y = ((evt.clientY - rect.top) / rect.height) * H;
      const nx = Math.max(0, Math.min(1, (x - pad.l) / pW));
      const ny = Math.max(0, Math.min(1, 1 - (y - pad.t) / pH));
      state.reversalMode = false;
      state.oneMinusEps = nx;
      state.delta = yToDelta(ny);
      presetBtns.forEach((b) => b.classList.remove("active"));
      updateAll();
    }

    planeCanvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      planeCanvas.setPointerCapture(e.pointerId);
      setFromPointer(e);
    });
    planeCanvas.addEventListener("pointermove", (e) => {
      if (dragging) setFromPointer(e);
    });
    planeCanvas.addEventListener("pointerup", () => {
      dragging = false;
    });
    planeCanvas.addEventListener("pointercancel", () => {
      dragging = false;
    });

    presetBtns.forEach((btn) =>
      btn.addEventListener("click", () => applyPreset(btn.dataset.sylvPreset))
    );

    function onSlider() {
      state.reversalMode = false;
      state.aniso = Number(slAniso.value);
      state.rotDeg = Number(slRot.value);
      state.sRatio = Number(slSRatio.value);
      presetBtns.forEach((b) => b.classList.remove("active"));
      updateAll();
    }
    [slAniso, slRot, slSRatio].forEach((el) => el.addEventListener("input", onSlider));

    applyPreset("aniso");
  }

  /* ========================================================================
     Copy Buttons & KaTeX Init
     ======================================================================== */
  function initCopyButtons() {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (!target) return;
        const text = target.innerText;
        try {
          await navigator.clipboard.writeText(text);
          const prev = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = prev), 1500);
        } catch {
          btn.textContent = "Select & Copy";
        }
      });
    });
  }

  function renderMath() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initCanyonLab();
    initSylvesterLab();
    initCopyButtons();
    renderMath();
    // Fallback if KaTeX defer script finishes slightly after DOMContentLoaded
    window.addEventListener("load", renderMath);
  });
})();
