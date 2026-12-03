// Nonogram solver: exact line DP propagation, belief propagation to guide decisions, and conflict-driven clause
// learning over cell variables (line explanations computed lazily and minimised). Deterministic: no clock, no
// randomness; the only budget counts work.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const M = 72;

// cell values: 1 filled, 2 empty, 3 unknown. Literal 2x+v-1 means "cell x has value v".
// work counts line DP passes over the whole run. solve is a generator: it pauses (yields) whenever work passes
// `until`, so a scheduler can hand out work to several puzzles in turn; it returns the grid text (null: none found).
let work = 0, until = 0;
function* solve(text) {
  const ls = text.trim().split('\n');
  const [w, h] = ls[0].split(' ').map(Number);
  const N = w * h, NL = h + w;
  const clue = [], cells = [], T0 = [], T1 = [];
  for (let l = 0; l < NL; l++) {
    const t = ls[1 + l].trim();
    const c = t === '0' ? [] : t.split(/\s+/).map(Number);
    clue.push(c);
    const a = [];
    if (l < h) for (let x = 0; x < w; x++) a.push(l * w + x);
    else for (let y = 0; y < h; y++) a.push(y * w + l - h);
    cells.push(a);
    // line automaton: pattern of 1s (block cells) and 0s (one separator between blocks); state = cells matched
    const P = [];
    c.forEach((b, j) => { if (j) P.push(0); for (let i = 0; i < b; i++) P.push(1); });
    // next state on an empty (t0) or filled (t1) cell; n+1 is the dead state
    const n = P.length, t0 = new Int16Array(n + 2), t1 = new Int16Array(n + 2);
    for (let s = 0; s <= n; s++) {
      t0[s] = s === 0 || s === n || P[s - 1] === 0 ? s : P[s] === 0 ? s + 1 : n + 1;
      t1[s] = s < n && P[s] === 1 ? s + 1 : n + 1;
    }
    T0.push(t0); T1.push(t1);
  }
  const g = new Uint8Array(N).fill(3), lvl = new Int32Array(N), rsn = new Int32Array(N), pos = new Int32Array(N);
  const trail = new Int32Array(N), lim = [0];
  let tp = 0, qhead = 0;
  const q = new Int32Array(NL), inq = new Uint8Array(NL);
  let qh = 0, qn = 0, qc = 0;
  const F = new Uint8Array(M * M), B = new Uint8Array(M * M), ce = new Uint8Array(M), cf = new Int32Array(M + 1), pe = new Int32Array(M + 1), pf = new Int32Array(M + 1), v = new Uint8Array(M);

  function push(l) { if (!inq[l]) { inq[l] = 1; q[qn] = l; qn = qn + 1 === NL ? 0 : qn + 1; qc++; } }
  function clearq() { while (qc) { inq[q[qh]] = 0; qh = qh + 1 === NL ? 0 : qh + 1; qc--; } }
  function assign(x, val, r) {
    g[x] = val; lvl[x] = lim.length - 1; rsn[x] = r; pos[x] = tp; trail[tp++] = x;
    const y = (x / w) | 0;
    if (r !== y) push(y);
    if (r !== h + x % w) push(h + x % w);
  }
  function undo(t) { while (tp > t) g[trail[--tp]] = 3; if (qhead > t) qhead = t; }

  // forward DP over v[0..L) for line l: F[j*S+i] = blocks 0..j-1 fit in [0,i). Answers whether the line is feasible.
  function fwd(l, L) {
    const c = clue[l], k = c.length, S = L + 1;
    for (let i = 0; i < L; i++) {
      pe[i + 1] = pe[i] + (v[i] === 2 ? 1 : 0);
      pf[i + 1] = pf[i] + (v[i] === 1 ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) F[i] = pf[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const n = c[j - 1], o = j * S, p = o - S;
      F[o] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = F[o + i - 1] && v[i - 1] !== 1;
        const s = i - n;
        if (!ok && s >= 0 && pe[i] === pe[s]) ok = j === 1 ? F[s] : s > 0 && v[s - 1] !== 1 && F[p + s - 1];
        F[o + i] = ok ? 1 : 0;
      }
    }
    work++;
    return F[k * S + L] === 1;
  }
  // exact line solve of line l; answers false on contradiction, assigns the cells it settles (reason: the line)
  function line(l) {
    const c = clue[l], k = c.length, ix = cells[l], L = ix.length, S = L + 1;
    for (let i = 0; i < L; i++) v[i] = g[ix[i]];
    if (!fwd(l, L)) return false;
    const kS = k * S;
    for (let i = 0; i <= L; i++) B[kS + i] = pf[L] === pf[i] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const n = c[j], o = j * S, p = o + S;
      B[o + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = B[o + i + 1] && v[i] !== 1;
        const e = i + n;
        if (!ok && e <= L && pe[e] === pe[i]) ok = j === k - 1 ? B[p + e] : e < L && v[e] !== 1 && B[p + e + 1];
        B[o + i] = ok ? 1 : 0;
      }
    }
    cf.fill(0, 0, L + 1);
    for (let i = 0; i < L; i++) {
      ce[i] = 0;
      if (v[i] !== 1) for (let j = 0; j <= k; j++) if (F[j * S + i] && B[j * S + i + 1]) { ce[i] = 1; break; }
    }
    for (let j = 0; j < k; j++) {
      const n = c[j];
      for (let s = 0, e = n; e <= L; s++, e++) {
        if (pe[e] !== pe[s]) continue;
        if (j === 0 ? !F[s] : !(s > 0 && v[s - 1] !== 1 && F[j * S + s - 1])) continue;
        if (j === k - 1 ? !B[k * S + e] : !(e < L && v[e] !== 1 && B[(j + 1) * S + e + 1])) continue;
        cf[s]++; cf[e]--;
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += cf[i];
      const nv = (run > 0 ? 1 : 0) | (ce[i] ? 2 : 0);
      if (!nv) return false;
      if (nv !== v[i]) assign(ix[i], nv, l);
    }
    return true;
  }

  // learned clauses: lits[c] the literals (one must hold), watched on their first two
  const lits = [], watch = Array.from({ length: 2 * N }, () => []);
  // propagate clauses and lines to a fixed point; answers -1, or the conflict: a line l, or NL + clause index
  function propagate() {
    for (;;) {
      while (qhead < tp) {
        const x = trail[qhead++], fl = 2 * x + 2 - g[x], ws = watch[fl];
        let j = 0;
        for (let i = 0; i < ws.length; i++) {
          const ci = ws[i], cl = lits[ci];
          if (cl[0] === fl) { cl[0] = cl[1]; cl[1] = fl; }
          const o = cl[0], ov = g[o >> 1];
          if (ov === (o & 1) + 1) { ws[j++] = ci; continue; }
          let k = 2;
          for (; k < cl.length; k++) { const m = cl[k], mv = g[m >> 1]; if (mv === 3 || mv === (m & 1) + 1) break; }
          if (k < cl.length) { cl[1] = cl[k]; cl[k] = fl; watch[cl[1]].push(ci); continue; }
          ws[j++] = ci;
          if (ov === 3) assign(o >> 1, (o & 1) + 1, NL + ci);
          else { while (++i < ws.length) ws[j++] = ws[i]; ws.length = j; clearq(); return NL + ci; }
        }
        ws.length = j;
      }
      if (!qc) return -1;
      const l = q[qh];
      inq[l] = 0; qh = qh + 1 === NL ? 0 : qh + 1; qc--;
      if (!line(l)) { clearq(); return l; }
    }
  }

  // why line l forces cell x (x < 0: why line l is infeasible): a small set of the line's cells assigned before x
  // whose values alone leave the line infeasible with x the other way. Greedy deletion, later cells dropped first.
  const ex = [];
  function explain(l, x) {
    const ix = cells[l], L = ix.length, lim2 = x < 0 ? tp : pos[x];
    let at = -1;
    ex.length = 0;
    for (let i = 0; i < L; i++) {
      const y = ix[i];
      if (y === x) { at = i; v[i] = 3 - g[y]; } else if (g[y] !== 3 && pos[y] < lim2) { v[i] = g[y]; ex.push(i); } else v[i] = 3;
    }
    ex.sort((a, b) => pos[ix[b]] - pos[ix[a]]);
    // Same result as dropping one cell at a time, with fewer DP passes: drop a run of k cells at once (k doubling
    // while that works); when a run leaves the line feasible, restore it and retry with half the run. A single cell
    // that cannot be dropped is part of the explanation. Exact, since blanking more cells only relaxes the line.
    const out = [], n = ex.length;
    for (let i = 0, k = 1; i < n;) {
      const c = k < n - i ? k : n - i;
      for (let j = i; j < i + c; j++) v[ex[j]] = 3;
      if (!fwd(l, L)) { i += c; k *= 2; continue; }
      for (let j = i; j < i + c; j++) v[ex[j]] = g[ix[ex[j]]];
      if (c === 1) { out.push(ix[ex[i]]); i++; } else k = c >> 1;
    }
    return out;
  }

  // Belief propagation: msg[l*M+i] = P(cell i of line l filled) as line l sees it from its own clue (extrinsic).
  // Rows of A (forward) and Z (backward) hold only the band of states reachable at that position, plus a spare slot
  // n+1 that stays 0 and that the automaton's dead transitions point to, so the inner loops need no branches.
  const msg = new Float64Array(NL * M).fill(0.5), A = new Float64Array(M * (M + 2)), Z = new Float64Array(M * (M + 2)), w1 = new Float64Array(M);
  function bpLine(l, damp) {
    const ix = cells[l], L = ix.length, t0 = T0[l], t1 = T1[l], n = t0.length - 2, S = n + 2, D = L - n, ml = l * M, mb = l < h ? h * M + l : l - h;
    let u = 0;
    for (let i = 0; i < L; i++) {
      const gv = g[ix[i]];
      w1[i] = gv === 1 ? 1 : gv === 2 ? 0 : (u++, msg[mb + i * M]);
    }
    if (!u) return; // a solved line sends nothing useful
    A[0] = 1;
    for (let i = 0; i < L; i++) {
      const p1 = w1[i], p0 = 1 - p1, o = i * S, o2 = o + S, lo = i - D > 0 ? i - D : 0, hi = i < n ? i : n;
      for (let st = lo; st <= hi + 1; st++) A[o2 + st] = 0;
      A[o2 + n + 1] = 0;
      for (let st = lo; st <= hi; st++) {
        const a = A[o + st];
        A[o2 + t0[st]] += a * p0;
        A[o2 + t1[st]] += a * p1;
      }
      const lo2 = i + 1 - D > 0 ? i + 1 - D : 0, hi2 = i + 1 < n ? i + 1 : n;
      let s = 0;
      for (let st = lo2; st <= hi2; st++) s += A[o2 + st];
      if (s === 0) return;
      s = 1 / s;
      for (let st = lo2; st <= hi2; st++) A[o2 + st] *= s;
    }
    let o = L * S;
    Z[o + n] = 1; Z[o + n + 1] = 0;
    if (n > 0) Z[o + n - 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      const p1 = w1[i], p0 = 1 - p1, o2 = o, lo = i - D > 0 ? i - D : 0, hi = i < n ? i : n;
      o = i * S;
      let e0 = 0, e1 = 0, s = 0;
      for (let st = lo; st <= hi; st++) {
        const b0 = Z[o2 + t0[st]], b1 = Z[o2 + t1[st]], a = A[o + st];
        e0 += a * b0; e1 += a * b1;
        const z = p0 * b0 + p1 * b1;
        Z[o + st] = z; s += z;
      }
      Z[o + n + 1] = 0;
      if (lo > 0) Z[o + lo - 1] = 0;
      if (s > 0) { s = 1 / s; for (let st = lo; st <= hi; st++) Z[o + st] *= s; }
      let m = e0 + e1 > 0 ? e1 / (e0 + e1) : 0.5;
      m = m < 1e-9 ? 1e-9 : m > 1 - 1e-9 ? 1 - 1e-9 : m;
      msg[ml + i] = damp * msg[ml + i] + (1 - damp) * m;
    }
    work += 2;
  }
  function belief(x) {
    const a = msg[((x / w) | 0) * M + x % w], b = msg[(h + x % w) * M + ((x / w) | 0)];
    const p = a * b;
    return p / (p + (1 - a) * (1 - b));
  }

  // 1UIP conflict analysis: answers the learned clause's cells (the UIP first) and backjumps
  const seen = new Uint8Array(N);
  function analyze(confl) {
    const dl = lim.length - 1, learnt = [-1];
    let cnt = 0, idx = tp - 1, p = -1;
    let why = confl < NL ? explain(confl, -1) : lits[confl - NL].map((m) => m >> 1);
    for (;;) {
      for (const y of why) {
        if (y === p || seen[y] || lvl[y] === 0) continue;
        seen[y] = 1;
        if (lvl[y] === dl) cnt++; else learnt.push(y);
      }
      while (!seen[trail[idx]]) idx--;
      p = trail[idx--];
      seen[p] = 0;
      if (--cnt === 0) break;
      const r = rsn[p];
      why = r < NL ? explain(r, p) : lits[r - NL].map((m) => m >> 1);
    }
    learnt[0] = p;
    let bl = 0, bi = 1;
    for (let i = 1; i < learnt.length; i++) { seen[learnt[i]] = 0; if (lvl[learnt[i]] > bl) { bl = lvl[learnt[i]]; bi = i; } }
    if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[bi]; learnt[bi] = t; }
    // clause: every learnt cell takes the other value than now
    const cl = learnt.map((y) => 2 * y + 2 - g[y]);
    undo(lim[bl + 1]);
    lim.length = bl + 1;
    const ci = lits.length;
    lits.push(cl);
    if (cl.length > 1) { watch[cl[0]].push(ci); watch[cl[1]].push(ci); }
    assign(p, (cl[0] & 1) + 1, NL + ci);
  }

  for (let l = 0; l < NL; l++) push(l);
  if (propagate() >= 0) return null;
  const conf = new Float64Array(N), cand = [];
  // restarts after 15 x Luby(i) conflicts (learned clauses kept, BP messages kept)
  const luby = (i) => { let k = 1; while ((1 << k) - 1 < i) k++; return (1 << k) - 1 === i ? 1 << (k - 1) : luby(i - (1 << (k - 1)) + 1); };
  let ci = 0, nbp = 0, rc = 0, nres = 1;
  for (;;) {
    const confl = propagate();
    if (confl >= 0) {
      if (lim.length === 1) return null;
      analyze(confl);
      if (++rc >= 15 * luby(nres)) { rc = 0; nres++; undo(lim[1]); lim.length = 1; cand.length = 0; ci = 0; }
      continue;
    }
    if (tp === N) break;
    while (work > until) yield;
    while (ci < cand.length && g[cand[ci]] !== 3) ci++;
    if (ci >= cand.length) {
      for (let s = nbp++ ? 2 : 8; s > 0; s--) for (let l = 0; l < NL; l++) bpLine(l, 0.5);
      let best = -1, bc = -1;
      cand.length = 0; ci = 0;
      for (let x = 0; x < N; x++) {
        if (g[x] !== 3) continue;
        const b = belief(x), d = b > 0.5 ? b - 0.5 : 0.5 - b;
        conf[x] = b;
        if (d > bc) { bc = d; best = x; }
        if (d >= 0.4999) cand.push(x);
      }
      if (cand.length > 80) {
        cand.sort((a, b) => Math.abs(conf[b] - 0.5) - Math.abs(conf[a] - 0.5) || a - b);
        cand.length = 80;
      }
      if (!cand.length) cand.push(best);
    }
    const x = cand[ci++];
    lim.push(tp);
    assign(x, conf[x] > 0.5 ? 1 : 2, -1);
  }
  let s = '';
  for (let y = 0; y < h; y++) { for (let x = 0; x < w; x++) s += g[y * w + x] === 1 ? '#' : '.'; s += '\n'; }
  return s;
}

// The whole set shares TOTAL work. Unsolved puzzles take turns, each turn a slice of work that doubles every round,
// so easy puzzles finish in their first slice and the hard ones share all that is left. An unsolved puzzle is still
// answered, with an empty grid of its size.
const TOTAL = 2e6; // about 20 s on Node 22, one core of the dev machine, when every unit is spent
function run(texts, done) {
  const gens = texts.map(solve);
  let open = texts.map((_, i) => i);
  for (let slice = 5e4; open.length && work < TOTAL; slice *= 2) {
    open = open.filter((i) => {
      until = Math.min(work + slice, TOTAL);
      const r = gens[i].next();
      if (!r.done) return true;
      done(i, r.value);
      return false;
    });
  }
  for (const i of open) done(i, null);
}
const grid = (text, s) => s ?? (([w, h]) => ('.'.repeat(w) + '\n').repeat(h))(text.split('\n')[0].split(' ').map(Number));

if (process.argv[2]) {
  const t = readFileSync(process.argv[2], 'utf8');
  run([t], (i, s) => process.stdout.write(grid(t, s)));
} else {
  const ids = readdirSync(IN).sort(), texts = ids.map((id) => readFileSync(`${IN}/${id}/puzzle.txt`, 'utf8'));
  run(texts, (i, s) => {
    mkdirSync(`${OUT}/${ids[i]}`, { recursive: true });
    writeFileSync(`${OUT}/${ids[i]}/solution.txt`, grid(texts[i], s));
  });
}
