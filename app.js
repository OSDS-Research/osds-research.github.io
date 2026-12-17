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
      const a2 = (eta * eta) / 4 - c * c;
      // Outside the two-cycle construction, use an explicit custom start.
      const r0 = (a2>0 ? Math.sqrt(a2) : eta/2) * radiusScale;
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

      const regime=document.getElementById('regime');
      const trial = state.preset === "reversal" && (k === 1 || k === 2);
      document.getElementById("two-step-trial").hidden = !trial;
      regime.hidden = trial;
      const cycle=state.eta*state.kappa>2*state.b;
      if(state.preset==='prop2'){
        regime.textContent='Rotating axes · Proposition 2 · The first two steps give a 1.943× loss drop relative to SGD.';
      } else if(state.thetaDeg===90 && cycle && state.radiusScale===1){
        const ratio=state.eta*state.kappa/(2*Math.SQRT2*state.b);
        regime.textContent='Aligned cycle · Proposition 1 · Two-step ratio '+ratio.toFixed(3)+'× · '+(Math.abs(ratio-1)<1e-10?'Equal drops':ratio>1?'Muon leads':'SGD leads');
      } else {
        const start=Math.hypot(muon[0].u,muon[0].v);
        regime.textContent=(state.preset==='reversal'?'Reversal example':'Custom valley')+' · Initial transverse radius '+start.toPrecision(4)+(cycle?'':' (half the step length, outside the two-cycle range)');
      }
      const pathLen = k * state.eta;
      const sgdDrop = sgd[0].L - sgd[k].L;
      const muonDrop = muon[0].L - muon[k].L;
      if (trial) {
        document.getElementById("trial-title").textContent = k === 1
          ? "Loss reduction after one step" : "Total loss reduction after two steps";
        document.getElementById("trial-sgd").textContent = sgdDrop.toFixed(5);
        document.getElementById("trial-muon").textContent = muonDrop.toFixed(5);
        document.getElementById("trial-next").textContent = k === 1
          ? "Take the second step →" : "← Return to step one";
      }
      document.getElementById("r-sgd-path").textContent = pathLen.toFixed(4);
      document.getElementById("r-muon-path").textContent = pathLen.toFixed(4);
      document.getElementById("r-sgd-z").textContent = (-sgd[k].z).toFixed(4);
      document.getElementById("r-muon-z").textContent = (-muon[k].z).toFixed(4);
      document.getElementById("r-sgd-drop").textContent = sgdDrop.toFixed(5);
      document.getElementById("r-muon-drop").textContent = muonDrop.toFixed(5);

      const ratioEl = document.getElementById("r-ratio");
      if (k === 0) {
        ratioEl.textContent = "—";
      } else if (sgdDrop <= 0 || muonDrop < 0) {
        ratioEl.textContent = "No common loss drop";
      } else {
        const r = muonDrop / sgdDrop;
        ratioEl.textContent = `${r.toFixed(3)}×`;
      }

      const angDeg = muon[k].ang;
      const isOblique = state.thetaDeg!==90 && state.thetaDeg!==0;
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
          state.thetaDeg===0 ? "Rank one · Identical updates" : "Aligned singular axes";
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
        state.step = 2;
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

    function onSliderChange(event) {
      stopPlay();
      // A preset can contain irrational values. Preserve unedited parameters.
      const fields = new Map([[slKappa,"kappa"],[slB,"b"],[slEta,"eta"],[slTheta,"thetaDeg"]]);
      state[fields.get(event.target)] = Number(event.target.value);
      state.preset="custom";
      presetBtns.forEach((b) => b.classList.remove("active"));
      draw();
    }

    [slKappa, slB, slEta, slTheta].forEach((el) => el.addEventListener("input", onSliderChange));
    document.getElementById("trial-next").onclick = () => {
      stopPlay();
      state.step = state.step === 1 ? 2 : 1;
      stepSlider.value = state.step;
      draw();
    };
    const initial = new URLSearchParams(location.search).get("canyon");
    applyPreset(["prop1","prop2"].includes(initial) ? initial : "reversal");
  }

  /* ========================================================================
     LAB 2: Exact 2x2 Sylvester Solver & Control Plane (Theorem 1 & Fig. 2)
     ======================================================================== */
  function initSylvesterLab() {
    const get = (id) => document.getElementById(id);
    const chart = get("floor-canvas");
    const plane = get("plane-canvas");
    if (!chart || !plane) return;

    const generation = { eps: 0.05, delta: 0 };
    const scoring = { eps: 0.05, delta: 0 };
    const controls = {
      aniso: get("sl-aniso"), rotation: get("sl-rot"), singularRatio: get("sl-sratio"),
    };
    const generationInputs = { eps: get("gen-eps"), delta: get("gen-delta") };
    const scoringInputs = { eps: get("score-eps"), delta: get("score-delta") };
    const follow = get("follow-score");
    const lock = get("lock-score");
    let locked = false;
    const presetButtons = document.querySelectorAll("[data-sylv-preset]");
    const inspector = get("inspect-angle");
    const methods = [
      { key: "exact", label: "Exact YHO", color: COLORS.exactYho, dash: [] },
      { key: "fast", label: "Fast YHO", color: COLORS.fastYho, dash: [7, 3] },
      { key: "muon", label: "Exact Muon", color: COLORS.muon, dash: [3, 3] },
      { key: "sgd", label: "Normalized SGD", color: COLORS.sgd, dash: [10, 3, 2, 3] },
    ];
    const presets = {
      aniso: [0.05, 0], muon: [1, 0], sgd: [1, 50], posdelta: [0.35, 0.4],
    };
    const planeSize = { width: 440, height: 175, left: 40, top: 15, plotWidth: 379, plotHeight: 127 };
    const deltaMax = 50;
    const deltaMid = 0.65;
    const deltaSpan = deltaMax / (deltaMax + deltaMid);
    let reversal = false;
    let selectedAngle = 90;
    let results;

    function inputMoment() {
      const radians = Number(controls.rotation.value) * Math.PI / 180;
      const c = Math.cos(radians), s = Math.sin(radians);
      const basis = [[c, -s], [s, c]];
      return matMul2(matMul2(basis, [[Number(controls.aniso.value), 0], [0, 1]]), matT2(basis));
    }

    function inverseMetric(moment, eps) {
      const metric = scale2(moment, (1 - eps) / frob2(moment));
      metric[0][0] += eps / Math.SQRT2;
      metric[1][1] += eps / Math.SQRT2;
      return inv2(metric);
    }

    function reference(G, inverse, delta) {
      const M = matMul2(G, inverse);
      const C = sym2(matMul2(M, matT2(G)));
      const F = symFunc2(C, (value) => 1 / Math.sqrt(value + delta * delta));
      const V = matMul2(F, M);
      return { V, T: sym2(matMul2(V, matT2(G))) };
    }

    function response(matrix, degrees) {
      const radians = degrees * Math.PI / 180;
      const x = Math.cos(radians), y = Math.sin(radians);
      return x * (matrix[0][0] * x + matrix[0][1] * y) + y * (matrix[1][0] * x + matrix[1][1] * y);
    }

    function solveSystem() {
      const G = [[reversal ? 16 : Number(controls.singularRatio.value), 0], [0, 1]];
      const moment = inputMoment();
      // In the Appendix B.4 example, Sigma^{-1} = G^{-1} T_0^2 G^{-1}.
      const exampleInverse = [[4.0625, 8.5], [8.5, 20]];
      const generatingInverse = reversal ? exampleInverse : inverseMetric(moment, generation.eps);
      const scoringInverse = reversal ? exampleInverse : inverseMetric(moment, scoring.eps);
      const generating = reference(G, generatingInverse, reversal ? 0 : generation.delta);
      const { T } = reference(G, scoringInverse, reversal ? 0 : scoring.delta);
      const h1 = G[0][0] ** 2;
      const template = generating.T;
      const off = 2 * template[0][1] / (h1 + 1);
      const Y = [[template[0][0] / h1, off], [off, template[1][1]]];
      const unit = (U) => scale2(U, 1 / frob2(U));
      const updates = {
        exact: unit(matMul2(Y, G)), fast: unit(generating.V),
        muon: unit([[1, 0], [0, 1]]), sgd: unit(G),
      };

      const invRoot = symFunc2(T, (value) => 1 / Math.sqrt(value));
      const scores = methods.map((method) => {
        const M = sym2(matMul2(updates[method.key], matT2(G)));
        const { l1, l2, Q } = eigSym2(matMul2(matMul2(invRoot, M), invRoot));
        const equal = Math.abs(l1 - l2) <= 1e-9 * Math.max(1, Math.abs(l1));
        const x = invRoot[0][0] * Q[0][1] + invRoot[0][1] * Q[1][1];
        const y = invRoot[1][0] * Q[0][1] + invRoot[1][1] * Q[1][1];
        const degrees = (Math.atan2(y, x) * 180 / Math.PI + 180) % 180;
        return { ...method, M, floor: Math.max(0, l2), angle: equal ? null : degrees };
      });
      return { T, scores };
    }

    function chartLayout() {
      const width = Math.max(320, Math.round(chart.getBoundingClientRect().width || 720));
      return { width, height: 260, left: 52, right: width - 18, top: 16, bottom: 220 };
    }

    function drawChart() {
      const { width, height, left, right, top, bottom } = chartLayout();
      const ctx = setupHiDPI(chart, width, height);
      const { T, scores } = results;
      const curves = scores.map((score) =>
        Array.from({ length: 181 }, (_, angle) => response(score.M, angle) / response(T, angle))
      );
      const limit = Math.max(...curves.flat());
      const roughTick = limit / 5;
      const magnitude = 10 ** Math.floor(Math.log10(roughTick));
      const tick = Math.ceil(roughTick / magnitude) * magnitude;
      const intervals = Math.ceil(limit / tick);
      const y = (value) => bottom - value / (tick * intervals * 1.06) * (bottom - top);
      const x = (degrees) => left + (right - left) * degrees / 180;
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      for (let i = 0; i <= intervals; i++) {
        const value = i * tick;
        ctx.strokeStyle = COLORS.grid;
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
        ctx.fillStyle = COLORS.muted;
        ctx.fillText(String(Number(value.toPrecision(3))), left - 8, y(value) + 4);
      }
      ctx.textAlign = "center";
      for (let angle = 0; angle <= 180; angle += 30) {
        ctx.fillText(angle + "°", x(angle), bottom + 17);
      }
      ctx.fillText("Output-axis angle", (left + right) / 2, height - 5);

      ctx.strokeStyle = COLORS.muted;
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(x(selectedAngle), top);
      ctx.lineTo(x(selectedAngle), bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      scores.forEach((score, index) => {
        ctx.strokeStyle = score.color;
        ctx.lineWidth = 2;
        ctx.setLineDash(score.dash);
        ctx.beginPath();
        curves[index].forEach((value, angle) => {
          if (angle === 0) ctx.moveTo(x(angle), y(value));
          else ctx.lineTo(x(angle), y(value));
        });
        ctx.stroke();
      });
      ctx.setLineDash([]);
      scores.forEach((score) => {
        if (score.angle === null) return;
        ctx.fillStyle = score.color;
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x(score.angle), y(score.floor), 4.5, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      });
    }

    function drawPlane() {
      const { width, height, left, top, plotWidth, plotHeight } = planeSize;
      const ctx = setupHiDPI(plane, width, height);
      ctx.fillStyle = "#f4f6f8";
      ctx.fillRect(left, top, plotWidth, plotHeight);
      ctx.strokeStyle = COLORS.grid;
      ctx.strokeRect(left, top, plotWidth, plotHeight);
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = "right";
      for (const delta of [0, 1, 50]) {
        const v = delta / (delta + deltaMid) / deltaSpan;
        const y = top + (1 - v) * plotHeight;
        ctx.fillText(String(delta), left - 7, y + 4);
      }
      ctx.fillText("δ", left - 23, top + plotHeight / 2);
      ctx.textAlign = "center";
      ctx.fillText("0", left, top + plotHeight + 17);
      ctx.fillText("1", left + plotWidth, top + plotHeight + 17);
      ctx.fillText("1 − ε  (input geometry weight)", left + plotWidth / 2, height - 6);
      if (reversal) return;
      const x = left + (1 - generation.eps) * plotWidth;
      const v = generation.delta / (generation.delta + deltaMid) / deltaSpan;
      const y = top + (1 - v) * plotHeight;
      ctx.strokeStyle = COLORS.exactYho;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotWidth, y);
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + plotHeight);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.exactYho;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fill();
    }

    function refreshInspector() {
      inspector.value = selectedAngle;
      get("angle-readout").textContent = selectedAngle.toFixed(1) + "°";
      const den = response(results.T, selectedAngle);
      results.scores.forEach((score) => {
        const row = get("floor-row-" + score.key);
        const num = response(score.M, selectedAngle);
        const [actual, target, relative, , floor] = row.querySelectorAll("td");
        actual.textContent = num.toFixed(4);
        target.textContent = den.toFixed(4);
        relative.textContent = (num / den).toFixed(4);
        floor.textContent = score.floor.toFixed(4);
        const button = row.querySelector("button");
        button.disabled = score.angle === null;
        button.textContent = score.angle === null ? "All angles" : score.angle.toFixed(1) + "°";
      });
      drawChart();
    }

    function update() {
      if (!locked) Object.assign(scoring, generation);
      get("reversal-note").hidden = !reversal;
      Object.values(controls).forEach((input) => { input.disabled = reversal || locked; });
      for (const [values, fields] of [[generation, generationInputs], [scoring, scoringInputs]]) {
        for (const key of Object.keys(fields)) {
          fields[key].disabled = reversal || (values === scoring && !locked);
          fields[key].value = reversal ? "" : values[key];
        }
      }
      for (const button of [follow,lock]) {
        const active = (button === lock) === locked;
        button.classList.toggle("active",active);
        button.setAttribute("aria-pressed", String(active));
        button.disabled = reversal;
      }
      // This example replaces both G and the metric, so it cannot share a locked template.
      const example = document.querySelector('[data-sylv-preset="reversal"]');
      example.disabled = locked;
      example.title = locked ? "Choose Follow generation to load the example’s gradient and metric." : "";
      get("mode-help").textContent = reversal
        ? "This example uses its own fixed gradient and template."
        : locked
          ? "Generation changes leave the scores on one scale. Edit the scoring fields below to set a new scale. Follow generation unlocks the input and gradient controls."
          : "All four rows share the current generation template. Lock it to keep the same scoring scale across presets.";
      get("val-aniso").textContent = reversal ? "Appendix B.4" : Number(controls.aniso.value).toFixed(1) + "×";
      get("val-rot").textContent = reversal ? "Appendix B.4" : controls.rotation.value + "°";
      get("val-sratio").textContent = reversal ? "16.0×" : Number(controls.singularRatio.value).toFixed(1) + "×";
      const settings = ({ eps, delta }) => "ε = " + Number(eps.toPrecision(3)) + ", δ = " + Number(delta.toPrecision(3));
      get("plane-readout").textContent = reversal ? "Appendix B.4 · δ = 0" : settings(generation);
      get("score-readout").textContent = reversal ? "Appendix B.4 · δ = 0" : settings(scoring);
      results = solveSystem();
      results.scores.forEach((score) => {
        get("floor-overview-" + score.key).value = score.floor.toFixed(4);
      });
      const [, fast, muon] = results.scores;
      const diff = fast.floor - muon.floor;
      get("floor-summary").textContent = !reversal && generation.eps === 1 && generation.delta === 0 &&
        scoring.eps === 1 && scoring.delta === 0
        ? "Exact Muon, YHO and Fast YHO coincide. Their relative score is " + muon.floor.toFixed(4) + " on every output axis."
        : Math.abs(diff) <= 1e-9
        ? "Fast YHO and Muon tie under the selected scoring template."
        : "Under the selected template, the Fast YHO floor is "
          + (100 * Math.abs(diff) / muon.floor).toFixed(1) + "% " + (diff > 0 ? "above" : "below") + " Muon.";
      drawPlane();
      refreshInspector();
    }

    function markPreset(name) {
      presetButtons.forEach((button) => {
        const active = button.dataset.sylvPreset === name;
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", String(active));
      });
    }

    const table = get("floor-scores");
    methods.forEach((method, index) => {
      const row = table.insertRow();
      row.id = "floor-row-" + method.key;
      row.innerHTML = '<th scope="row"><span class="legend-swatch floor-' + method.key + '"></span>'
        + method.label + '</th><td></td><td></td><td></td><td><button type="button" class="floor-angle-button" aria-label="Inspect the worst axis for '
        + method.label + '"></button></td><td></td>';
      row.querySelector("button").addEventListener("click", () => {
        selectedAngle = results.scores[index].angle;
        refreshInspector();
      });
    });

    presetButtons.forEach((button) => button.addEventListener("click", () => {
      const name = button.dataset.sylvPreset;
      reversal = name === "reversal";
      if (!reversal) [generation.eps, generation.delta] = presets[name];
      markPreset(name);
      update();
    }));
    for (const [values, fields] of [[generation, generationInputs], [scoring, scoringInputs]]) {
      for (const [key, field] of Object.entries(fields)) {
        field.addEventListener("change", () => {
          if (Number.isFinite(field.valueAsNumber)) {
            values[key] = Math.max(0, Math.min(Number(field.max), field.valueAsNumber));
            if (values === generation) markPreset(null);
          }
          update();
        });
      }
    }
    Object.values(controls).forEach((input) => input.addEventListener("input", update));
    follow.onclick = () => { locked = false; update(); };
    lock.onclick = () => { locked = true; update(); };
    function loadMuonExample() {
      locked = false;
      document.querySelector('[data-sylv-preset="muon"]').click();
    }
    get("try-muon").onclick = loadMuonExample;
    inspector.addEventListener("input", () => { selectedAngle = Number(inspector.value); refreshInspector(); });
    chart.addEventListener("click", (event) => {
      const { left, right } = chartLayout();
      const x = event.clientX - chart.getBoundingClientRect().left;
      selectedAngle = Math.max(0, Math.min(180, 180 * (x - left) / (right - left)));
      refreshInspector();
    });
    window.addEventListener("resize", drawChart);

    function pointGeneration(event) {
      const rect = plane.getBoundingClientRect();
      const { width, height, left, top, plotWidth, plotHeight } = planeSize;
      const x = (event.clientX - rect.left) / rect.width * width;
      const y = (event.clientY - rect.top) / rect.height * height;
      const t = Math.max(0, Math.min(1, 1 - (y - top) / plotHeight)) * deltaSpan;
      reversal = false;
      const eps = 1 - Math.max(0, Math.min(1, (x - left) / plotWidth));
      const delta = Math.min(deltaMax, deltaMid * t / (1 - t));
      generation.eps = Number(eps.toFixed(3));
      generation.delta = Number(delta.toFixed(3));
      markPreset(null);
      update();
    }
    plane.addEventListener("pointerdown", (event) => {
      plane.setPointerCapture(event.pointerId);
      pointGeneration(event);
    });
    plane.addEventListener("pointermove", (event) => {
      if (plane.hasPointerCapture(event.pointerId)) pointGeneration(event);
    });

    if (new URLSearchParams(location.search).get("floor") === "muon") loadMuonExample();
    else update();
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
