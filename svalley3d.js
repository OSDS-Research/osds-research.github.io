/* ==========================================================================
   Interactive 3D S-Shaped Valley Explorer (Appendix E.1)
   - Runs the exact 5-optimizer simulation (Exact YHO, Fast YHO, Muon, SGD, Sign)
   - Renders a 360-degree rotatable, zoomable 3D warm-walls-to-cool-valley
     surface with back-to-front depth-sorted translucent contour bands
   - Synchronized 2D overhead trajectories (with Target disk inset) + log loss
   ========================================================================== */

(() => {
  "use strict";

  const RULES = [
    { key: "exact_yho", label: "Exact YHO", color: "#1f7a4c", shape: "circle", visible: true },
    { key: "fast_yho", label: "Fast YHO", color: "#7b4c7a", shape: "square", visible: true },
    { key: "muon", label: "Muon", color: "#c63637", shape: "triUp", visible: true },
    { key: "sgd", label: "SGD", color: "#2a6d8f", shape: "diamond", visible: true },
    { key: "sign", label: "Sign", color: "#b85a1f", shape: "triDown", visible: true },
  ];

  // Warm-red steep walls -> cream -> cool ice-blue valley floor (matches repo GIF 1:1)
  const BAND_COLORS = [
    { maxZ: 0.08, rgb: [69, 117, 180] },
    { maxZ: 0.16, rgb: [106, 159, 203] },
    { maxZ: 0.26, rgb: [152, 200, 224] },
    { maxZ: 0.38, rgb: [204, 229, 240] },
    { maxZ: 0.50, rgb: [248, 236, 193] },
    { maxZ: 0.64, rgb: [252, 198, 130] },
    { maxZ: 0.78, rgb: [244, 132, 86] },
    { maxZ: 0.90, rgb: [224, 83, 62] },
    { maxZ: 1.05, rgb: [198, 48, 47] },
  ];

  function bandRGB(z) {
    for (let i = 0; i < BAND_COLORS.length; i++) {
      if (z <= BAND_COLORS[i].maxZ) return BAND_COLORS[i].rgb;
    }
    return BAND_COLORS[BAND_COLORS.length - 1].rgb;
  }

  function valleyCenterY(x) {
    return 0.7 * Math.sin((Math.PI * x) / 1.5);
  }

  function sampleLoss(x, y) {
    const r = y - valleyCenterY(x);
    return 40.0 * r * r + 0.015 * (x - 1.5) * (x - 1.5);
  }

  /* ------------------------------------------------------------------------
     Exact 2x2 Linear Algebra for S-Valley Simulation
     ------------------------------------------------------------------------ */
  function mm2(A, B) {
    return [
      [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
      [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
    ];
  }

  function mt2(A) {
    return [
      [A[0][0], A[1][0]],
      [A[0][1], A[1][1]],
    ];
  }

  function frob(A) {
    return Math.sqrt(
      A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[1][0] * A[1][0] + A[1][1] * A[1][1]
    );
  }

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
    if (Math.abs(b) < 1e-15) {
      if (a >= d) {
        c = 1;
        s = 0;
      } else {
        c = 0;
        s = 1;
      }
    } else {
      const th = 0.5 * Math.atan2(2 * b, diff);
      c = Math.cos(th);
      s = Math.sin(th);
    }
    return {
      l1,
      l2,
      Q: [
        [c, -s],
        [s, c],
      ],
    };
  }

  // Exact polar factor of 2x2 matrix A via A = P S R^T -> polar(A) = (A A^T)^{-1/2} A
  // Uses exact 2x2 closed-form orthogonal polar formula when det != 0 for crisp numerical stability
  function polar2(A) {
    const a = A[0][0], b = A[0][1], c = A[1][0], d = A[1][1];
    const det = a * d - b * c;
    if (Math.abs(det) > 1e-14) {
      const s = det >= 0 ? 1 : -1;
      // A + s * adj(A)^T = [[a + s*d, b - s*c], [c - s*b, d + s*a]] is proportional to orthogonal polar!
      const p00 = a + s * d;
      const p01 = b - s * c;
      const p10 = c - s * b;
      const p11 = d + s * a;
      const nrm = Math.hypot(p00, p01);
      if (nrm > 1e-14) {
        return [
          [p00 / nrm, p01 / nrm],
          [p10 / nrm, p11 / nrm],
        ];
      }
    }
    // Rank-1 fallback
    const n = frob(A);
    return n > 1e-15
      ? [
          [a / n, b / n],
          [c / n, d / n],
        ]
      : [
          [0, 0],
          [0, 0],
        ];
  }

  function runSValleySimulation(totalSteps) {
    const invSqrt5 = 1 / Math.sqrt(5);
    const X = [
      [2 * invSqrt5, -1 * invSqrt5],
      [-1 * invSqrt5, 2 * invSqrt5],
    ];
    const XT = mt2(X);
    // X^{-1} = (sqrt(5)/3) * [[2, 1], [1, 2]]
    const fInv = Math.sqrt(5) / 3;
    const Xinv = [
      [2 * fInv, 1 * fInv],
      [1 * fInv, 2 * fInv],
    ];

    // Sigma_x = X X^T / 2 = (1/10)[[5, -4], [-4, 5]]
    const Sigma = [
      [0.5, -0.4],
      [-0.4, 0.5],
    ];
    const { l1: s1, l2: s2, Q: Qs } = eigSym2(Sigma);
    const L = mm2(
      mm2(Qs, [
        [1 / Math.sqrt(s1), 0],
        [0, 1 / Math.sqrt(s2)],
      ]),
      mt2(Qs)
    );
    const SigmaInv = mm2(L, mt2(L));

    // Initial two sample positions from Appendix E.1
    const Y0 = [
      [-1.136, -1.012],
      [-0.456, -0.609],
    ];
    const W0 = mm2(Y0, Xinv);
    const eta = 0.003125 * 2.0; // Applied RMS 0.003125 on 2x2 matrix -> Frob norm = 0.00625

    const out = {};

    RULES.forEach((rule) => {
      let W = [
        [W0[0][0], W0[0][1]],
        [W0[1][0], W0[1][1]],
      ];
      let M = [
        [0, 0],
        [0, 0],
      ];

      const x1 = new Float32Array(totalSteps + 1);
      const y1 = new Float32Array(totalSteps + 1);
      const z1 = new Float32Array(totalSteps + 1);
      const x2 = new Float32Array(totalSteps + 1);
      const y2 = new Float32Array(totalSteps + 1);
      const z2 = new Float32Array(totalSteps + 1);
      const loss = new Float32Array(totalSteps + 1);
      const lossMA = new Float32Array(totalSteps + 1);

      function record(t) {
        const Y = mm2(W, X);
        const a1 = Y[0][0], b1 = Y[1][0];
        const a2 = Y[0][1], b2 = Y[1][1];
        const l1 = sampleLoss(a1, b1);
        const l2 = sampleLoss(a2, b2);
        x1[t] = a1;
        y1[t] = b1;
        z1[t] = l1;
        x2[t] = a2;
        y2[t] = b2;
        z2[t] = l2;
        loss[t] = l1 + l2;
      }

      record(0);

      for (let t = 1; t <= totalSteps; t++) {
        const Y = mm2(W, X);
        const gx0 =
          -80 *
            (Y[1][0] - valleyCenterY(Y[0][0])) *
            (0.7 * (Math.PI / 1.5) * Math.cos((Math.PI * Y[0][0]) / 1.5)) +
          0.03 * (Y[0][0] - 1.5);
        const gy0 = 80 * (Y[1][0] - valleyCenterY(Y[0][0]));

        const gx1 =
          -80 *
            (Y[1][1] - valleyCenterY(Y[0][1])) *
            (0.7 * (Math.PI / 1.5) * Math.cos((Math.PI * Y[0][1]) / 1.5)) +
          0.03 * (Y[0][1] - 1.5);
        const gy1 = 80 * (Y[1][1] - valleyCenterY(Y[0][1]));

        const gY = [
          [gx0, gx1],
          [gy0, gy1],
        ];
        const G = mm2(gY, XT);

        // Gradient EMA 0.9
        M[0][0] = 0.9 * M[0][0] + 0.1 * G[0][0];
        M[0][1] = 0.9 * M[0][1] + 0.1 * G[0][1];
        M[1][0] = 0.9 * M[1][0] + 0.1 * G[1][0];
        M[1][1] = 0.9 * M[1][1] + 0.1 * G[1][1];

        let U;
        if (rule.key === "sgd") {
          U = M;
        } else if (rule.key === "sign") {
          U = [
            [Math.sign(M[0][0]), Math.sign(M[0][1])],
            [Math.sign(M[1][0]), Math.sign(M[1][1])],
          ];
        } else if (rule.key === "muon") {
          U = polar2(M);
        } else if (rule.key === "fast_yho") {
          const P = polar2(mm2(M, L));
          U = mm2(P, mt2(L));
        } else {
          // Exact YHO via Sylvester equation (YH + HY)/2 = T0 = (M Sigma^{-1} M^T)^{1/2}
          const C = mm2(mm2(M, SigmaInv), mt2(M));
          const { l1: c1, l2: c2, Q: Qc } = eigSym2(C);
          const T0 = mm2(
            mm2(Qc, [
              [Math.sqrt(Math.max(c1, 0)), 0],
              [0, Math.sqrt(Math.max(c2, 0))],
            ]),
            mt2(Qc)
          );
          const H = mm2(M, mt2(M));
          const { l1: h1, l2: h2, Q: Qh } = eigSym2(H);
          const Th = mm2(mm2(mt2(Qh), T0), Qh);
          const Yh = [
            [Th[0][0] / (h1 + 1e-18), (2 * Th[0][1]) / (h1 + h2 + 1e-18)],
            [(2 * Th[1][0]) / (h1 + h2 + 1e-18), Th[1][1] / (h2 + 1e-18)],
          ];
          const Ymat = mm2(mm2(Qh, Yh), mt2(Qh));
          U = mm2(Ymat, M);
        }

        const nrm = frob(U);
        if (nrm > 1e-16) {
          const s = eta / nrm;
          W[0][0] -= s * U[0][0];
          W[0][1] -= s * U[0][1];
          W[1][0] -= s * U[1][0];
          W[1][1] -= s * U[1][1];
        }
        record(t);
      }

      // 21-step trailing mean for smooth bold loss line (matching Figure 9)
      let running = 0;
      const win = 21;
      for (let t = 0; t <= totalSteps; t++) {
        running += loss[t];
        if (t >= win) running -= loss[t - win];
        lossMA[t] = running / Math.min(t + 1, win);
      }

      out[rule.key] = { x1, y1, z1, x2, y2, z2, loss, lossMA };
    });

    return out;
  }

  /* ------------------------------------------------------------------------
     Build Parametric S-Valley Ribbon Mesh in Valley-Following Coordinates
     ------------------------------------------------------------------------ */
  function buildValleyMesh() {
    const nx = 84;
    const nu = 16;
    const xMin = -1.25;
    const xMax = 1.62;
    const zCap = 1.0;

    // Precompute grid vertices [ix][iu] -> { x, y, z }
    const grid = [];
    for (let ix = 0; ix <= nx; ix++) {
      const x = xMin + (xMax - xMin) * (ix / nx);
      const yc = valleyCenterY(x);
      const baseZ = 0.015 * (x - 1.5) * (x - 1.5);
      const maxDy = Math.sqrt(Math.max(0, zCap - baseZ) / 40.0);
      const row = [];
      for (let iu = 0; iu <= nu; iu++) {
        // Non-uniform spacing denser near valley floor for crisp curvature
        const s = (2 * iu) / nu - 1; // [-1, 1]
        const dy = Math.sign(s) * Math.pow(Math.abs(s), 0.88) * maxDy;
        const y = yc + dy;
        const z = Math.min(zCap, baseZ + 40.0 * dy * dy);
        row.push({ x, y, z });
      }
      grid.push(row);
    }

    const quads = [];
    for (let ix = 0; ix < nx; ix++) {
      for (let iu = 0; iu < nu; iu++) {
        const p00 = grid[ix][iu];
        const p10 = grid[ix + 1][iu];
        const p11 = grid[ix + 1][iu + 1];
        const p01 = grid[ix][iu + 1];
        const cx = 0.25 * (p00.x + p10.x + p11.x + p01.x);
        const cy = 0.25 * (p00.y + p10.y + p11.y + p01.y);
        const cz = 0.25 * (p00.z + p10.z + p11.z + p01.z);

        // Compute outward normal for gentle directional shading
        const ux = p10.x - p00.x, uy = p10.y - p00.y, uz = p10.z - p00.z;
        const vx = p01.x - p00.x, vy = p01.y - p00.y, vz = p01.z - p00.z;
        let nxv = uy * vz - uz * vy;
        let nyv = uz * vx - ux * vz;
        let nzv = ux * vy - uy * vx;
        const nl = Math.hypot(nxv, nyv, nzv) || 1;
        nxv /= nl;
        nyv /= nl;
        nzv /= nl;

        quads.push({
          pts: [p00, p10, p11, p01],
          cx,
          cy,
          cz,
          nx: nxv,
          ny: nyv,
          nz: nzv,
          rgb: bandRGB(cz),
        });
      }
    }

    // Centerline spine along valley floor
    const spine = [];
    for (let ix = 0; ix <= nx; ix++) {
      const x = xMin + (xMax - xMin) * (ix / nx);
      const y = valleyCenterY(x);
      spine.push({ x, y, z: sampleLoss(x, y) });
    }

    return { quads, spine, xMin, xMax };
  }

  /* ------------------------------------------------------------------------
     Marker Drawing Helper (matches repo GIF shapes 1:1)
     ------------------------------------------------------------------------ */
  function drawMarker(ctx, x, y, shape, color, filled, radius) {
    ctx.save();
    ctx.beginPath();
    if (shape === "circle") {
      ctx.arc(x, y, radius, 0, Math.PI * 2);
    } else if (shape === "square") {
      ctx.rect(x - radius * 0.9, y - radius * 0.9, radius * 1.8, radius * 1.8);
    } else if (shape === "diamond") {
      const r = radius * 1.18;
      ctx.moveTo(x, y - r);
      ctx.lineTo(x + r, y);
      ctx.lineTo(x, y + r);
      ctx.lineTo(x - r, y);
      ctx.closePath();
    } else if (shape === "triUp") {
      const r = radius * 1.18;
      ctx.moveTo(x, y - r);
      ctx.lineTo(x + r * 0.95, y + r * 0.78);
      ctx.lineTo(x - r * 0.95, y + r * 0.78);
      ctx.closePath();
    } else if (shape === "triDown") {
      const r = radius * 1.18;
      ctx.moveTo(x, y + r);
      ctx.lineTo(x + r * 0.95, y - r * 0.78);
      ctx.lineTo(x - r * 0.95, y - r * 0.78);
      ctx.closePath();
    }
    ctx.fillStyle = filled ? color : "#ffffff";
    ctx.fill();
    ctx.lineWidth = filled ? 1.5 : 2.1;
    ctx.strokeStyle = filled ? "#ffffff" : color;
    ctx.stroke();
    ctx.restore();
  }

  function drawStar(ctx, x, y, outerR, innerR) {
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? outerR : innerR;
      const ang = -Math.PI / 2 + (i * Math.PI) / 5;
      const px = x + r * Math.cos(ang);
      const py = y + r * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = "#14202b";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.restore();
  }

  function setupHiDPI(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(logicalW * dpr);
    canvas.height = Math.round(logicalH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  /* ------------------------------------------------------------------------
     Main Interactive 3D S-Valley Controller
     ------------------------------------------------------------------------ */
  function initSValley3D() {
    const canvas3d = document.getElementById("svalley-3d-canvas");
    const canvas2d = document.getElementById("svalley-2d-canvas");
    const canvasLoss = document.getElementById("svalley-loss-canvas");
    if (!canvas3d || !canvas2d || !canvasLoss) return;

    const MAX_STEPS = 2560;
    const sim = runSValleySimulation(MAX_STEPS);
    const mesh = buildValleyMesh();

    // Box bounds for 3D normalization
    const BOX = {
      xMin: -1.3,
      xMax: 1.65,
      yMin: -0.92,
      yMax: 0.92,
      zMin: 0.0,
      zMax: 1.05,
    };

    const state = {
      step: 1960,
      az: -68,     // degrees (matches screenshot perspective!)
      el: 26,      // degrees
      zoom: 1.0,
      targetX: 0.175,
      targetY: 0.0,
      targetZ: 0.38,
      wallAlpha: 0.78,
      showMesh: true,
      playing: false,
      rafId: null,
      lastTime: 0,
      camPreset: "paper",
      mode: "3d",
    };

    // Camera transition smoothing
    const animCam = { active: false, goal: null };

    // Normalize data coords -> centered 3D scene coords (aspect matches matplotlib 3D box)
    function toNorm(x, y, z) {
      const nx = ((x - state.targetX) / (BOX.xMax - BOX.xMin)) * 2.55;
      const ny = ((y - state.targetY) / (BOX.yMax - BOX.yMin)) * 1.72;
      const nz = ((z - state.targetZ) / (BOX.zMax - BOX.zMin)) * 1.25;
      return [nx, ny, nz];
    }

    function makeProjector(W, H) {
      const az = (state.az * Math.PI) / 180;
      const el = (state.el * Math.PI) / 180;
      const ca = Math.cos(az), sa = Math.sin(az);
      const ce = Math.cos(el), se = Math.sin(el);

      // Camera basis in right-handed Z-up world
      // View direction from camera toward origin:
      const camDist = 6.2;
      const scale = Math.min(W, H) * 0.36 * state.zoom;
      const cx = W * 0.435;
      const cy = H * 0.505;

      function project(x, y, z) {
        const [px, py, pz] = toNorm(x, y, z);
        // Rotate around Z by az, then tilt by el
        const rx = -sa * px + ca * py;
        const ry = ca * px + sa * py;
        const camX = rx;
        const camY = -se * ry + ce * pz;
        const camZ = ce * ry + se * pz; // depth toward camera (larger = closer)
        const persp = camDist / (camDist - camZ);
        return {
          sx: cx + camX * scale * persp,
          sy: cy - camY * scale * persp,
          depth: camZ,
        };
      }

      // Camera unit vector (pointing FROM origin TO camera)
      const camDir = [ce * ca, ce * sa, se];
      return { project, camDir };
    }

    function draw3D() {
      const W = 640, H = 470;
      const ctx = setupHiDPI(canvas3d, W, H);
      ctx.clearRect(0, 0, W, H);

      const { project, camDir } = makeProjector(W, H);
      const tCur = Math.floor(state.step);

      /* ---------- 1. Dynamic Back-Facing 3D Bounding Box & Grid ---------- */
      const backX = camDir[0] >= 0 ? BOX.xMin : BOX.xMax;
      const backY = camDir[1] >= 0 ? BOX.yMin : BOX.yMax;
      const backZ = camDir[2] >= 0 ? BOX.zMin : BOX.zMax;
      const frontX = backX === BOX.xMin ? BOX.xMax : BOX.xMin;
      const frontY = backY === BOX.yMin ? BOX.yMax : BOX.yMin;
      const frontZ = backZ === BOX.zMin ? BOX.zMax : BOX.zMin;

      const xTicks = [-1.0, 0.0, 1.0, 1.5];
      const yTicks = [-0.7, 0.0, 0.7];
      const zTicks = [0.0, 0.5, 1.0];

      function drawLine3D(a, b, stroke, width, dash) {
        const pa = project(a[0], a[1], a[2]);
        const pb = project(b[0], b[1], b[2]);
        ctx.save();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = width;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.stroke();
        ctx.restore();
      }

      function fillPane(pts, fill) {
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const p = project(pt[0], pt[1], pt[2]);
          if (idx === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        });
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }

      // Subtle tinted back panes
      fillPane(
        [
          [BOX.xMin, BOX.yMin, backZ],
          [BOX.xMax, BOX.yMin, backZ],
          [BOX.xMax, BOX.yMax, backZ],
          [BOX.xMin, BOX.yMax, backZ],
        ],
        "rgba(244, 246, 249, 0.55)"
      );
      fillPane(
        [
          [backX, BOX.yMin, BOX.zMin],
          [backX, BOX.yMax, BOX.zMin],
          [backX, BOX.yMax, BOX.zMax],
          [backX, BOX.yMin, BOX.zMax],
        ],
        "rgba(248, 249, 251, 0.45)"
      );
      fillPane(
        [
          [BOX.xMin, backY, BOX.zMin],
          [BOX.xMax, backY, BOX.zMin],
          [BOX.xMax, backY, BOX.zMax],
          [BOX.xMin, backY, BOX.zMax],
        ],
        "rgba(248, 249, 251, 0.45)"
      );

      // Grid lines on the three back panes
      const gridCol = "rgba(148, 163, 184, 0.28)";
      xTicks.forEach((xv) => {
        drawLine3D([xv, BOX.yMin, backZ], [xv, BOX.yMax, backZ], gridCol, 1);
        drawLine3D([xv, backY, BOX.zMin], [xv, backY, BOX.zMax], gridCol, 1);
      });
      yTicks.forEach((yv) => {
        drawLine3D([BOX.xMin, yv, backZ], [BOX.xMax, yv, backZ], gridCol, 1);
        drawLine3D([backX, yv, BOX.zMin], [backX, yv, BOX.zMax], gridCol, 1);
      });
      zTicks.forEach((zv) => {
        drawLine3D([BOX.xMin, backY, zv], [BOX.xMax, backY, zv], gridCol, 1);
        drawLine3D([backX, BOX.yMin, zv], [backX, BOX.yMax, zv], gridCol, 1);
      });

      // Outer back box edges
      const edgeCol = "rgba(148, 163, 184, 0.65)";
      const backEdges = [
        [[BOX.xMin, BOX.yMin, backZ], [BOX.xMax, BOX.yMin, backZ]],
        [[BOX.xMax, BOX.yMin, backZ], [BOX.xMax, BOX.yMax, backZ]],
        [[BOX.xMax, BOX.yMax, backZ], [BOX.xMin, BOX.yMax, backZ]],
        [[BOX.xMin, BOX.yMax, backZ], [BOX.xMin, BOX.yMin, backZ]],
        [[backX, backY, BOX.zMin], [backX, backY, BOX.zMax]],
        [[frontX, backY, BOX.zMin], [frontX, backY, BOX.zMax]],
        [[backX, frontY, BOX.zMin], [backX, frontY, BOX.zMax]],
        [[BOX.xMin, backY, frontZ], [BOX.xMax, backY, frontZ]],
        [[backX, BOX.yMin, frontZ], [backX, BOX.yMax, frontZ]],
      ];
      backEdges.forEach(([a, b]) => drawLine3D(a, b, edgeCol, 1.05));

      /* ---------- 2. Collect & Depth-Sort All 3D Primitives ---------- */
      const renderItems = [];

      // Surface quads
      const lightDir = [0.35, -0.45, 0.82];
      const lightLen = Math.hypot(lightDir[0], lightDir[1], lightDir[2]);
      const lx = lightDir[0] / lightLen, ly = lightDir[1] / lightLen, lz = lightDir[2] / lightLen;

      for (let i = 0; i < mesh.quads.length; i++) {
        const q = mesh.quads[i];
        const pCenter = project(q.cx, q.cy, q.cz);
        const p0 = project(q.pts[0].x, q.pts[0].y, q.pts[0].z);
        const p1 = project(q.pts[1].x, q.pts[1].y, q.pts[1].z);
        const p2 = project(q.pts[2].x, q.pts[2].y, q.pts[2].z);
        const p3 = project(q.pts[3].x, q.pts[3].y, q.pts[3].z);
        const ndl = Math.abs(q.nx * lx + q.ny * ly + q.nz * lz);
        const shade = 0.86 + 0.16 * ndl;
        renderItems.push({
          type: "quad",
          depth: pCenter.depth,
          p0,
          p1,
          p2,
          p3,
          rgb: q.rgb,
          shade,
        });
      }

      // Valley floor dashed centerline segments
      for (let i = 0; i < mesh.spine.length - 1; i++) {
        const a = mesh.spine[i], b = mesh.spine[i + 1];
        const pa = project(a.x, a.y, a.z + 0.004);
        const pb = project(b.x, b.y, b.z + 0.004);
        renderItems.push({
          type: "line",
          depth: 0.5 * (pa.depth + pb.depth) + 0.008,
          pa,
          pb,
          color: "rgba(38, 66, 94, 0.58)",
          width: 1.3,
          dash: [4, 3],
        });
      }

      // Optimizer 3D trajectories (subsampled stride for crisp smooth curves)
      const stride = Math.max(1, Math.floor(tCur / 160));
      RULES.forEach((rule) => {
        if (!rule.visible) return;
        const d = sim[rule.key];
        for (let sampleIdx = 0; sampleIdx < 2; sampleIdx++) {
          const xs = sampleIdx === 0 ? d.x1 : d.x2;
          const ys = sampleIdx === 0 ? d.y1 : d.y2;
          const zs = sampleIdx === 0 ? d.z1 : d.z2;
          let prev = project(xs[0], ys[0], Math.min(1.0, zs[0]) + 0.006);
          for (let t = stride; t <= tCur; t += stride) {
            const idx = Math.min(t, tCur);
            const cur = project(xs[idx], ys[idx], Math.min(1.0, zs[idx]) + 0.006);
            renderItems.push({
              type: "line",
              depth: 0.5 * (prev.depth + cur.depth) + 0.015,
              pa: prev,
              pb: cur,
              color: rule.color,
              width: sampleIdx === 0 ? 2.2 : 1.7,
              dash: sampleIdx === 1 ? [3, 2] : null,
            });
            prev = cur;
          }
          if (tCur > 0 && tCur % stride !== 0) {
            const cur = project(xs[tCur], ys[tCur], Math.min(1.0, zs[tCur]) + 0.006);
            renderItems.push({
              type: "line",
              depth: 0.5 * (prev.depth + cur.depth) + 0.015,
              pa: prev,
              pb: cur,
              color: rule.color,
              width: sampleIdx === 0 ? 2.2 : 1.7,
              dash: sampleIdx === 1 ? [3, 2] : null,
            });
          }
        }

        // Live markers (slight depth bias so markers float crisply on surface)
        const p1 = project(d.x1[tCur], d.y1[tCur], Math.min(1.0, d.z1[tCur]) + 0.012);
        const p2 = project(d.x2[tCur], d.y2[tCur], Math.min(1.0, d.z2[tCur]) + 0.012);
        renderItems.push({
          type: "marker",
          depth: p1.depth + 0.045,
          p: p1,
          shape: rule.shape,
          color: rule.color,
          filled: true,
        });
        renderItems.push({
          type: "marker",
          depth: p2.depth + 0.045,
          p: p2,
          shape: rule.shape,
          color: rule.color,
          filled: false,
        });
      });

      // Global minimum Star at (1.5, 0, 0)
      const pStar = project(1.5, 0, 0.012);
      renderItems.push({ type: "star", depth: pStar.depth + 0.055, p: pStar });

      // Painter's sort: farthest (smallest depth) first
      renderItems.sort((a, b) => a.depth - b.depth);

      // Render sorted primitives
      for (let i = 0; i < renderItems.length; i++) {
        const it = renderItems[i];
        if (it.type === "quad") {
          ctx.beginPath();
          ctx.moveTo(it.p0.sx, it.p0.sy);
          ctx.lineTo(it.p1.sx, it.p1.sy);
          ctx.lineTo(it.p2.sx, it.p2.sy);
          ctx.lineTo(it.p3.sx, it.p3.sy);
          ctx.closePath();
          const r = Math.min(255, Math.round(it.rgb[0] * it.shade));
          const g = Math.min(255, Math.round(it.rgb[1] * it.shade));
          const b = Math.min(255, Math.round(it.rgb[2] * it.shade));
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${state.wallAlpha})`;
          ctx.fill();
          if (state.showMesh) {
            ctx.strokeStyle = `rgba(255, 255, 255, ${0.19 * state.wallAlpha})`;
            ctx.lineWidth = 0.55;
            ctx.stroke();
          }
        } else if (it.type === "line") {
          ctx.save();
          ctx.strokeStyle = it.color;
          ctx.lineWidth = it.width;
          if (it.dash) ctx.setLineDash(it.dash);
          ctx.beginPath();
          ctx.moveTo(it.pa.sx, it.pa.sy);
          ctx.lineTo(it.pb.sx, it.pb.sy);
          ctx.stroke();
          ctx.restore();
        } else if (it.type === "marker") {
          drawMarker(ctx, it.p.sx, it.p.sy, it.shape, it.color, it.filled, 5.4);
        } else if (it.type === "star") {
          drawStar(ctx, it.p.sx, it.p.sy, 8.2, 3.6);
        }
      }

      /* ---------- 3. Crisp 3D Axis Ticks & Labels ---------- */
      ctx.font = "10.5px JetBrains Mono, monospace";
      ctx.fillStyle = "#52606d";

      // Feature x ticks along front bottom edge
      xTicks.forEach((xv) => {
        const p = project(xv, frontY, backZ);
        const pIn = project(xv, backY, backZ);
        const dx = p.sx - pIn.sx, dy = p.sy - pIn.sy;
        const len = Math.hypot(dx, dy) || 1;
        const ox = (dx / len) * 14, oy = (dy / len) * 14;
        ctx.textAlign = "center";
        ctx.fillText(xv.toFixed(1), p.sx + ox, p.sy + oy + 3);
      });
      const xMid = project(0.18, frontY, backZ);
      const xIn = project(0.18, backY, backZ);
      {
        const dx = xMid.sx - xIn.sx, dy = xMid.sy - xIn.sy;
        const len = Math.hypot(dx, dy) || 1;
        ctx.font = "600 11.5px Inter, sans-serif";
        ctx.fillStyle = "#14202b";
        ctx.textAlign = "center";
        ctx.fillText("Feature x", xMid.sx + (dx / len) * 32, xMid.sy + (dy / len) * 32 + 4);
      }

      // Feature y ticks along front-right bottom edge
      ctx.font = "10.5px JetBrains Mono, monospace";
      ctx.fillStyle = "#52606d";
      yTicks.forEach((yv) => {
        const p = project(frontX, yv, backZ);
        const pIn = project(backX, yv, backZ);
        const dx = p.sx - pIn.sx, dy = p.sy - pIn.sy;
        const len = Math.hypot(dx, dy) || 1;
        ctx.textAlign = "center";
        ctx.fillText(yv.toFixed(1), p.sx + (dx / len) * 16, p.sy + (dy / len) * 16 + 3);
      });
      const yMid = project(frontX, 0.0, backZ);
      const yIn = project(backX, 0.0, backZ);
      const yA = project(frontX, BOX.yMin, backZ);
      const yB = project(frontX, BOX.yMax, backZ);
      {
        const dx = yMid.sx - yIn.sx, dy = yMid.sy - yIn.sy;
        const len = Math.hypot(dx, dy) || 1;
        let ang = Math.atan2(yB.sy - yA.sy, yB.sx - yA.sx);
        if (ang > Math.PI / 2) ang -= Math.PI;
        if (ang < -Math.PI / 2) ang += Math.PI;
        ctx.save();
        ctx.translate(yMid.sx + (dx / len) * 34, yMid.sy + (dy / len) * 34);
        ctx.rotate(ang);
        ctx.font = "600 11.5px Inter, sans-serif";
        ctx.fillStyle = "#14202b";
        ctx.textAlign = "center";
        ctx.fillText("Feature y", 0, 4);
        ctx.restore();
      }

      // Per-sample loss (z) ticks along the outermost vertical edge
      const zEdgeCandidates = [
        [frontX, backY],
        [backX, frontY],
      ];
      let zEdge = zEdgeCandidates[0];
      if (
        project(zEdgeCandidates[1][0], zEdgeCandidates[1][1], 0.5).sx >
        project(zEdgeCandidates[0][0], zEdgeCandidates[0][1], 0.5).sx
      ) {
        zEdge = zEdgeCandidates[1];
      }
      ctx.font = "10.5px JetBrains Mono, monospace";
      ctx.fillStyle = "#52606d";
      zTicks.forEach((zv) => {
        const p = project(zEdge[0], zEdge[1], zv);
        ctx.textAlign = "left";
        ctx.fillText(zv.toFixed(1), p.sx + 9, p.sy + 3.5);
      });
      const zMid = project(zEdge[0], zEdge[1], 0.52);
      ctx.save();
      ctx.translate(zMid.sx + 36, zMid.sy);
      ctx.rotate(-Math.PI / 2);
      ctx.font = "600 11.5px Inter, sans-serif";
      ctx.fillStyle = "#14202b";
      ctx.textAlign = "center";
      ctx.fillText("Per-sample loss", 0, 0);
      ctx.restore();

      // Subtle interactive camera badge in top-left (never collides with bottom axis ticks)
      const camText = `az ${Math.round(state.az)}° · el ${Math.round(state.el)}° · zoom ${state.zoom.toFixed(2)}×`;
      ctx.font = "10px JetBrains Mono, monospace";
      const tw = ctx.measureText(camText).width;
      ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
      ctx.fillRect(8, 6, tw + 12, 18);
      ctx.fillStyle = "rgba(82, 96, 109, 0.85)";
      ctx.textAlign = "left";
      ctx.fillText(camText, 14, 18);
    }

    /* ------------------------------------------------------------------------
       Top-Right Panel: 2D Overhead Trajectories + Target Disk Inset
       ------------------------------------------------------------------------ */
    function drawOverhead() {
      const W = 400, H = 225;
      const ctx = setupHiDPI(canvas2d, W, H);
      ctx.clearRect(0, 0, W, H);

      const tCur = Math.floor(state.step);
      const pad = { l: 42, r: 14, t: 14, b: 34 };
      const pW = W - pad.l - pad.r;
      const pH = H - pad.t - pad.b;

      const xMin = -1.32, xMax = 1.66;
      const yMin = -0.95, yMax = 0.95;
      const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pW;
      const sy = (y) => pad.t + ((yMax - y) / (yMax - yMin)) * pH;

      // Contour bands of the S-shaped valley in overhead projection
      const levels = [0.95, 0.70, 0.45, 0.25, 0.10, 0.03];
      const fills = [
        "rgba(224, 83, 62, 0.20)",
        "rgba(252, 175, 110, 0.22)",
        "rgba(248, 236, 193, 0.35)",
        "rgba(180, 215, 234, 0.35)",
        "rgba(116, 173, 209, 0.35)",
        "rgba(69, 117, 180, 0.30)",
      ];

      levels.forEach((lv, li) => {
        const dy = Math.sqrt(lv / 40.0);
        ctx.beginPath();
        const steps = 80;
        for (let i = 0; i <= steps; i++) {
          const x = xMin + (xMax - xMin) * (i / steps);
          const y = valleyCenterY(x) + dy;
          if (i === 0) ctx.moveTo(sx(x), sy(y));
          else ctx.lineTo(sx(x), sy(y));
        }
        for (let i = steps; i >= 0; i--) {
          const x = xMin + (xMax - xMin) * (i / steps);
          const y = valleyCenterY(x) - dy;
          ctx.lineTo(sx(x), sy(y));
        }
        ctx.closePath();
        ctx.fillStyle = fills[li];
        ctx.fill();
        if (li === 0) {
          ctx.strokeStyle = "rgba(215, 76, 56, 0.45)";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }
      });

      // Centerline
      ctx.strokeStyle = "rgba(42, 74, 102, 0.55)";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i <= 80; i++) {
        const x = xMin + (xMax - xMin) * (i / 80);
        const y = valleyCenterY(x);
        if (i === 0) ctx.moveTo(sx(x), sy(y));
        else ctx.lineTo(sx(x), sy(y));
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Trajectories + markers
      const stride = Math.max(1, Math.floor(tCur / 140));
      RULES.forEach((rule) => {
        if (!rule.visible) return;
        const d = sim[rule.key];
        ctx.strokeStyle = rule.color;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let t = 0; t <= tCur; t += stride) {
          if (t === 0) ctx.moveTo(sx(d.x1[0]), sy(d.y1[0]));
          else ctx.lineTo(sx(d.x1[t]), sy(d.y1[t]));
        }
        ctx.lineTo(sx(d.x1[tCur]), sy(d.y1[tCur]));
        ctx.stroke();

        drawMarker(ctx, sx(d.x1[tCur]), sy(d.y1[tCur]), rule.shape, rule.color, true, 4.3);
        drawMarker(ctx, sx(d.x2[tCur]), sy(d.y2[tCur]), rule.shape, rule.color, false, 4.3);
      });

      drawStar(ctx, sx(1.5), sy(0), 6.5, 2.8);

      // Target Disk Magnified Inset (top-left inside plot, matching GIF)
      const ins = 68;
      const ix = pad.l + 14;
      const iy = pad.t + 14;
      ctx.fillStyle = "rgba(255, 255, 255, 0.95)";
      ctx.strokeStyle = "#d0d7e0";
      ctx.lineWidth = 1;
      ctx.fillRect(ix, iy, ins, ins);
      ctx.strokeRect(ix, iy, ins, ins);

      const icx = ix + ins / 2;
      const icy = iy + ins / 2;
      const insetSpan = 0.024; // half-width in feature coords
      const diskR = (0.01 / insetSpan) * (ins * 0.44);

      ctx.strokeStyle = "#475569";
      ctx.setLineDash([3, 2]);
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(icx, icy, diskR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      drawStar(ctx, icx, icy, 4.2, 1.9);

      // Plot any visible samples inside inset bounds
      RULES.forEach((rule) => {
        if (!rule.visible) return;
        const d = sim[rule.key];
        [
          [d.x1[tCur], d.y1[tCur], true],
          [d.x2[tCur], d.y2[tCur], false],
        ].forEach(([px, py, filled]) => {
          const dx = px - 1.5;
          const dy = py - 0.0;
          if (Math.abs(dx) <= insetSpan && Math.abs(dy) <= insetSpan) {
            const mx = icx + (dx / insetSpan) * (ins * 0.44);
            const my = icy - (dy / insetSpan) * (ins * 0.44);
            drawMarker(ctx, mx, my, rule.shape, rule.color, filled, 3.6);
          }
        });
      });

      ctx.fillStyle = "#475569";
      ctx.font = "600 9.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Target (r = 0.01)", icx, iy - 4);

      // Axes border & ticks
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad.l, pad.t, pW, pH);

      ctx.fillStyle = "#687686";
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      [-1.0, 0.0, 1.0, 1.5].forEach((xv) => {
        ctx.fillText(xv.toFixed(1), sx(xv), pad.t + pH + 13);
      });
      ctx.textAlign = "right";
      [-0.7, 0.0, 0.7].forEach((yv) => {
        ctx.fillText(yv.toFixed(1), pad.l - 5, sy(yv) + 3.5);
      });
      ctx.fillStyle = "#14202b";
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Feature x", pad.l + pW / 2, H - 5);
    }

    /* ------------------------------------------------------------------------
       Bottom-Right Panel: Total Loss (Log Scale) with Vertical Cursor
       ------------------------------------------------------------------------ */
    function drawLoss() {
      const W = 400, H = 200;
      const ctx = setupHiDPI(canvasLoss, W, H);
      ctx.clearRect(0, 0, W, H);

      const tCur = Math.floor(state.step);
      const pad = { l: 46, r: 14, t: 12, b: 32 };
      const pW = W - pad.l - pad.r;
      const pH = H - pad.t - pad.b;

      const minLog = -5;
      const maxLog = 0;
      const lx = (t) => pad.l + (t / MAX_STEPS) * pW;
      const ly = (val) => {
        const lg = Math.max(minLog, Math.min(maxLog, Math.log10(Math.max(val, 1e-6))));
        return pad.t + ((maxLog - lg) / (maxLog - minLog)) * pH;
      };

      // Grid
      ctx.strokeStyle = "#e8ecf1";
      ctx.lineWidth = 1;
      for (let e = minLog; e <= maxLog; e++) {
        const y = ly(Math.pow(10, e));
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pW, y);
        ctx.stroke();
      }

      // Reference milestone ticks (1,960 and 2,546)
      [1960].forEach((ms) => {
        ctx.strokeStyle = "rgba(31, 122, 76, 0.25)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(lx(ms), pad.t);
        ctx.lineTo(lx(ms), pad.t + pH);
        ctx.stroke();
        ctx.setLineDash([]);
      });

      // Faint full preview curves + bold curves up to tCur
      const stride = 6;
      RULES.forEach((rule) => {
        if (!rule.visible) return;
        const d = sim[rule.key];

        // Full preview (faint)
        ctx.save();
        ctx.globalAlpha = 0.22;
        ctx.strokeStyle = rule.color;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (let t = 0; t <= MAX_STEPS; t += stride) {
          const x = lx(t), y = ly(d.lossMA[t]);
          if (t === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();

        // Active bold trace up to tCur
        ctx.strokeStyle = rule.color;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        for (let t = 0; t <= tCur; t += stride) {
          const x = lx(t), y = ly(d.lossMA[t]);
          if (t === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineTo(lx(tCur), ly(d.lossMA[tCur]));
        ctx.stroke();

        // Current point dot
        ctx.fillStyle = rule.color;
        ctx.beginPath();
        ctx.arc(lx(tCur), ly(d.lossMA[tCur]), 3.5, 0, Math.PI * 2);
        ctx.fill();
      });

      // Vertical time cursor
      ctx.strokeStyle = "rgba(20, 32, 43, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(lx(tCur), pad.t);
      ctx.lineTo(lx(tCur), pad.t + pH);
      ctx.stroke();

      // Border & ticks
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(pad.l, pad.t, pW, pH);

      ctx.fillStyle = "#687686";
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      [0, -1, -2, -3, -4, -5].forEach((e) => {
        const y = ly(Math.pow(10, e));
        const sup = e === 0 ? "⁰" : e === -1 ? "⁻¹" : e === -2 ? "⁻²" : e === -3 ? "⁻³" : e === -4 ? "⁻⁴" : "⁻⁵";
        ctx.fillText(`10${sup}`, pad.l - 5, y + 3.5);
      });
      ctx.textAlign = "center";
      [0, 500, 1000, 1500, 2000, 2500].forEach((t) => {
        ctx.fillText(t.toLocaleString(), lx(t), pad.t + pH + 13);
      });
      ctx.fillStyle = "#14202b";
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.fillText("Updates", pad.l + pW / 2, H - 4);
    }

    function renderAll() {
      const badge = document.getElementById("svalley-update-badge");
      if (badge) {
        badge.textContent = `Update ${Math.floor(state.step).toLocaleString()} / ${MAX_STEPS.toLocaleString()}`;
      }
      const scrub = document.getElementById("svalley-step-slider");
      if (scrub) scrub.value = Math.floor(state.step);
      draw3D();
      drawOverhead();
      drawLoss();
    }

    /* ------------------------------------------------------------------------
       Smooth Camera Preset Animation + Orbit & Zoom Pointer Controls
       ------------------------------------------------------------------------ */
    const CAM_PRESETS = {
      paper: { az: -68, el: 26, zoom: 1.0, targetX: 0.175, targetY: 0.0, targetZ: 0.38 },
      top: { az: -90, el: 88, zoom: 1.18, targetX: 0.175, targetY: 0.0, targetZ: 0.30 },
      canyon: { az: -146, el: 12, zoom: 1.45, targetX: 0.05, targetY: -0.05, targetZ: 0.28 },
      target: { az: -46, el: 32, zoom: 2.25, targetX: 1.25, targetY: 0.05, targetZ: 0.18 },
    };

    function animateCameraTo(presetName) {
      const goal = CAM_PRESETS[presetName];
      if (!goal) return;
      state.camPreset = presetName;
      document.querySelectorAll("[data-cam-preset]").forEach((btn) =>
        btn.classList.toggle("active", btn.dataset.camPreset === presetName)
      );
      animCam.goal = goal;
      if (!animCam.active) {
        animCam.active = true;
        requestAnimationFrame(stepCameraAnim);
      }
    }

    function stepCameraAnim() {
      if (!animCam.active || !animCam.goal) return;
      const g = animCam.goal;
      const k = 0.18;
      state.az += (g.az - state.az) * k;
      state.el += (g.el - state.el) * k;
      state.zoom += (g.zoom - state.zoom) * k;
      state.targetX += (g.targetX - state.targetX) * k;
      state.targetY += (g.targetY - state.targetY) * k;
      state.targetZ += (g.targetZ - state.targetZ) * k;

      const done =
        Math.abs(g.az - state.az) < 0.15 &&
        Math.abs(g.el - state.el) < 0.15 &&
        Math.abs(g.zoom - state.zoom) < 0.005 &&
        Math.abs(g.targetX - state.targetX) < 0.005;

      if (done) {
        Object.assign(state, g);
        animCam.active = false;
      }
      draw3D();
      if (animCam.active) requestAnimationFrame(stepCameraAnim);
    }

    // Orbit dragging on 3D canvas
    let dragging = false;
    let lastX = 0, lastY = 0;

    canvas3d.addEventListener("pointerdown", (e) => {
      dragging = true;
      animCam.active = false;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas3d.setPointerCapture(e.pointerId);
      canvas3d.style.cursor = "grabbing";
    });

    canvas3d.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      state.az -= dx * 0.45;
      state.el = Math.max(-8, Math.min(89, state.el + dy * 0.38));
      document.querySelectorAll("[data-cam-preset]").forEach((b) => b.classList.remove("active"));
      draw3D();
    });

    function endDrag() {
      dragging = false;
      canvas3d.style.cursor = "grab";
    }
    canvas3d.addEventListener("pointerup", endDrag);
    canvas3d.addEventListener("pointercancel", endDrag);

    // Wheel zoom on 3D canvas
    canvas3d.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        animCam.active = false;
        const factor = Math.exp(-e.deltaY * 0.0012);
        state.zoom = Math.max(0.65, Math.min(3.2, state.zoom * factor));
        draw3D();
      },
      { passive: false }
    );

    // Double click to reset camera
    canvas3d.addEventListener("dblclick", () => animateCameraTo("paper"));

    /* ------------------------------------------------------------------------
       Playback, Timeline, Legend Toggles & Mode Switcher
       ------------------------------------------------------------------------ */
    const playBtn = document.getElementById("svalley-play-btn");
    const stepSlider = document.getElementById("svalley-step-slider");
    const alphaSlider = document.getElementById("svalley-alpha-slider");

    function stopPlay() {
      state.playing = false;
      if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = null;
      }
      if (playBtn) {
        playBtn.classList.remove("running");
        playBtn.innerHTML = "&#9654; Play";
      }
    }

    function playLoop(ts) {
      if (!state.playing) return;
      if (!state.lastTime) state.lastTime = ts;
      const dt = Math.min(0.05, (ts - state.lastTime) / 1000);
      state.lastTime = ts;
      state.step += dt * 360; // ~7s for full 2,560-update traversal
      if (state.step >= MAX_STEPS) {
        state.step = MAX_STEPS;
        renderAll();
        stopPlay();
        return;
      }
      renderAll();
      state.rafId = requestAnimationFrame(playLoop);
    }

    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (state.playing) {
          stopPlay();
          return;
        }
        if (state.step >= MAX_STEPS - 5) state.step = 0;
        state.playing = true;
        state.lastTime = 0;
        playBtn.classList.add("running");
        playBtn.innerHTML = "&#10074;&#10074; Pause";
        state.rafId = requestAnimationFrame(playLoop);
      });
    }

    if (stepSlider) {
      stepSlider.addEventListener("input", (e) => {
        stopPlay();
        state.step = Number(e.target.value);
        renderAll();
      });
    }

    if (alphaSlider) {
      alphaSlider.addEventListener("input", (e) => {
        state.wallAlpha = Number(e.target.value);
        draw3D();
      });
    }

    document.querySelectorAll("[data-cam-preset]").forEach((btn) =>
      btn.addEventListener("click", () => animateCameraTo(btn.dataset.camPreset))
    );

    document.querySelectorAll("[data-jump-step]").forEach((btn) =>
      btn.addEventListener("click", () => {
        stopPlay();
        state.step = Number(btn.dataset.jumpStep);
        renderAll();
      })
    );

    // Clickable optimizer legend pills
    document.querySelectorAll("[data-rule-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.ruleToggle;
        const rule = RULES.find((r) => r.key === key);
        if (!rule) return;
        rule.visible = !rule.visible;
        btn.classList.toggle("muted", !rule.visible);
        renderAll();
      });
    });

    // Mode switch: Interactive 3D <-> Original GIF
    const pane3d = document.getElementById("hero-pane-3d");
    const paneGif = document.getElementById("hero-pane-gif");
    document.querySelectorAll("[data-hero-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.dataset.heroMode;
        state.mode = m;
        document.querySelectorAll("[data-hero-mode]").forEach((b) =>
          b.classList.toggle("active", b.dataset.heroMode === m)
        );
        if (pane3d && paneGif) {
          pane3d.style.display = m === "3d" ? "block" : "none";
          paneGif.style.display = m === "gif" ? "block" : "none";
        }
        if (m === "3d") renderAll();
      });
    });

    renderAll();
  }

  document.addEventListener("DOMContentLoaded", initSValley3D);
})();
