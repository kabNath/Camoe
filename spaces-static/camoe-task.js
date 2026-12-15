// The CAMoE classification task, ported from camoe/data.py so the page can
// generate the same inputs the models were trained on and know the true label
// of any point — including one the visitor clicks.
//
//   4 Gaussian clusters, centres on a circle of radius 3, spread 0.55
//   label = 2k + ((local_x > 0) XOR (local_y > 0))      -> 8 classes
//
// The XOR split is what makes the task need nonlinear specialists: a linear
// local fallback can tell which cluster a point is in but not which of the two
// interleaved sub-classes, so it tops out near 50% inside a cluster.

'use strict';

(function (global) {

  const N_CLUSTERS = 4, SPREAD = 0.55, RADIUS = 3.0;

  const CENTRES = Array.from({length: N_CLUSTERS}, (_, k) => [
    RADIUS * Math.cos(2 * Math.PI * k / N_CLUSTERS),
    RADIUS * Math.sin(2 * Math.PI * k / N_CLUSTERS),
  ]);

  /** Which cluster a point belongs to, and its true class. */
  function trueLabel(x, y) {
    let best = 0, bd = Infinity;
    for (let k = 0; k < N_CLUSTERS; k++) {
      const d = (x - CENTRES[k][0]) ** 2 + (y - CENTRES[k][1]) ** 2;
      if (d < bd) { bd = d; best = k; }
    }
    const lx = x - CENTRES[best][0], ly = y - CENTRES[best][1];
    const sub = ((lx > 0) !== (ly > 0)) ? 1 : 0;
    return {cluster: best, sub, label: best * 2 + sub,
            distance: Math.sqrt(bd), local: [lx, ly]};
  }

  /**
   * How far outside the training distribution a point sits, in standard
   * deviations of its nearest cluster. Past ~3 the models have essentially
   * never seen anything there, and the page says so rather than presenting the
   * prediction as meaningful.
   */
  function sigmaFromCentre(x, y) {
    return trueLabel(x, y).distance / SPREAD;
  }

  function rng32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Draw `n` points from the training distribution. */
  function sample(n, seed) {
    const u = rng32(seed);
    let spare = null;
    const normal = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let a = 0; while (a === 0) a = u();
      const b = u(), r = Math.sqrt(-2 * Math.log(a));
      spare = r * Math.sin(2 * Math.PI * b);
      return r * Math.cos(2 * Math.PI * b);
    };
    const X = new Float32Array(2 * n), yv = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const k = Math.floor(u() * N_CLUSTERS) % N_CLUSTERS;
      const lx = normal() * SPREAD, ly = normal() * SPREAD;
      X[2 * i] = CENTRES[k][0] + lx;
      X[2 * i + 1] = CENTRES[k][1] + ly;
      yv[i] = k * 2 + (((lx > 0) !== (ly > 0)) ? 1 : 0);
    }
    return {X, y: yv, n};
  }

  /** A grid over the plane, for routing and decision maps. */
  function grid(res, extent) {
    const X = new Float32Array(2 * res * res);
    for (let j = 0; j < res; j++) {
      for (let i = 0; i < res; i++) {
        X[2 * (j * res + i)] = -extent + 2 * extent * (i + 0.5) / res;
        X[2 * (j * res + i) + 1] = extent - 2 * extent * (j + 0.5) / res;
      }
    }
    return X;
  }

  global.CamoeTask = {N_CLUSTERS, SPREAD, RADIUS, CENTRES,
                     trueLabel, sigmaFromCentre, sample, grid, rng32};

})(window);
