// Runs the trained Quantum SVM (4 qubits, ZZ or Z feature map, 1 repetition) in the browser.
// Each sensor value becomes one qubit angle. The circuit is Hadamards plus phase gates only,
// so the exact state gives each of the 16 basis states z amplitude e^{i phi(z)} / 4, and the
// kernel is the overlap |<psi(a)|psi(b)>|^2. The ZZ map's linked pairs add the entangling phase.

function qubitAngles(M, x) {
  return x.map((v, i) => (v - M.min[i]) / (M.max[i] - M.min[i]) * M.top);
}

function phases(M, x) {
  const out = [];
  for (let z = 0; z < 16; z++) {
    const bit = i => (z >> (3 - i)) & 1;
    let phi = 0;
    for (let i = 0; i < 4; i++) phi += 2 * x[i] * bit(i);
    if (M.map === "ZZ")
      for (let i = 0; i < 3; i++) phi += 2 * (Math.PI - x[i]) * (Math.PI - x[i + 1]) * (bit(i) ^ bit(i + 1));
    out.push(phi);
  }
  return out;
}

function kernel(pa, pb) {
  let re = 0, im = 0;
  for (let z = 0; z < 16; z++) { re += Math.cos(pa[z] - pb[z]); im += Math.sin(pa[z] - pb[z]); }
  return (re * re + im * im) / 256;
}

// Same one-vs-one voting as scikit-learn's SVC.predict.
function classify(M, x) {
  const z = qubitAngles(M, x);
  M.svPhases ??= M.sv.map(s => phases(M, s));
  const pz = phases(M, z), K = M.svPhases.map(ps => kernel(pz, ps));
  const start = [0];
  M.nSupport.forEach((n, i) => start.push(start[i] + n));
  const sum = (cls, row) => {
    let t = 0;
    for (let s = start[cls]; s < start[cls + 1]; s++) t += M.dual[row][s] * K[s];
    return t;
  };
  const votes = M.states.map(() => 0), duels = [];
  let p = 0;
  for (let i = 0; i < M.states.length; i++) {
    for (let j = i + 1; j < M.states.length; j++) {
      const d = sum(i, j - 1) + sum(j, i) + M.intercept[p++];
      const win = d > 0 ? i : j;
      votes[win]++;
      duels.push({ a: i, b: j, win, margin: Math.abs(d) });
    }
  }
  let state = 0;
  votes.forEach((v, i) => { if (v > votes[state]) state = i; });
  return { state, votes, duels, angles: z };
}

if (typeof module !== "undefined") module.exports = { classify, qubitAngles };
