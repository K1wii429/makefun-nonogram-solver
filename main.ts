// Nonogram solver.
//
// Approach (written from scratch):
//  - Exact line solving by dynamic programming: for each row/column, forward
//    and backward feasibility tables over (position, blocks placed) decide,
//    for every cell, whether it can be filled / can be empty in some placement
//    consistent with the cells already known.  Cells forced in all placements
//    are fixed, and lines are re-solved to a fixed point (constraint
//    propagation).
//  - When propagation stalls, search: pick the line (row or column) with the
//    fewest consistent placements (counted by a capped DP).  If that number
//    is small, branch over all of its placements; otherwise branch on a
//    single unknown cell of that line, trying first the value whose
//    placements are more numerous.  Every branch is propagated again.
//  - Deterministic: no clock, no randomness, no environment-dependent
//    ordering.  The same input always yields the same output bytes.  The
//    search is bounded by a fixed amount of work per puzzle (a node budget),
//    never by the clock, so a puzzle that is too hard for the budget yields
//    a formatted (if incorrect) grid instead of endangering the other
//    puzzles' time budget.
//
// Only Node built-in modules are used.  Erasable TypeScript only.

import * as fs from "node:fs";
import * as path from "node:path";

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const first = lines[0].trim().split(/\s+/).map(Number);
  const width = first[0];
  const height = first[1];
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) {
    const parts = lines[1 + r].trim().split(/\s+/).map(Number);
    rows.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  for (let c = 0; c < width; c++) {
    const parts = lines[1 + height + c].trim().split(/\s+/).map(Number);
    cols.push(parts.length === 1 && parts[0] === 0 ? [] : parts);
  }
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------
//
// known[i]: -1 unknown, 0 empty, 1 filled.  clues: block lengths.
// A "boundary" position p means the next block may start at p (cell p-1 is
// empty or p == 0).  Placing a block of length L at p consumes p..p+L-1 and,
// unless p+L == n, the separator cell p+L (which must not be filled).

function blockFits(
  clues: number[],
  b: number,
  pos: number,
  known: Int8Array,
  n: number,
): number {
  // Returns the next boundary position after placing block b at pos, or -1.
  const len = clues[b];
  if (pos + len > n) return -1;
  for (let t = pos; t < pos + len; t++) {
    if (known[t] === 0) return -1;
  }
  if (pos + len === n) return n;
  if (known[pos + len] === 1) return -1;
  return pos + len + 1;
}

// Count consistent placements of a line, capped at cap+1 (anything above cap
// is reported as cap+1).  Uses this.cnt and this.pref as scratch.
// Enumerate every placement of a line consistent with `known`, in a fixed
// deterministic order (block placed as early as possible first).  Each
// placement is a full Int8Array of 0/1 of length n.  Caller must only call
// this when the count is known to be small.
function enumeratePlacements(
  clues: number[],
  known: Int8Array,
  n: number,
  out: Int8Array[],
): void {
  const k = clues.length;
  const cur = new Int8Array(n);
  const rec = (pos: number, b: number): void => {
    if (b === k) {
      for (let t = pos; t < n; t++) {
        if (known[t] === 1) return;
        cur[t] = 0;
      }
      out.push(cur.slice());
      return;
    }
    if (pos >= n) return;
    // Place block b at pos.
    const nxt = blockFits(clues, b, pos, known, n);
    if (nxt >= 0) {
      const len = clues[b];
      for (let t = pos; t < pos + len; t++) cur[t] = 1;
      if (pos + len < n) cur[pos + len] = 0;
      rec(nxt, b + 1);
      for (let t = pos; t < pos + len; t++) cur[t] = 0;
    }
    // Leave pos empty.
    if (known[pos] !== 1) {
      cur[pos] = 0;
      rec(pos + 1, b);
    }
  };
  rec(0, 0);
}

// ---------------------------------------------------------------------------
// Grid propagation + search
// ---------------------------------------------------------------------------

const MAX_N = 128;
const MAX_STRIDE = 40;

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  nodes: number = 0;
  aborted: boolean = false;
  maxNodes: number;
  // Scratch buffers, reused across all line solves (sequential use only).
  known: Int8Array = new Int8Array(MAX_N);
  forced: Int8Array = new Int8Array(MAX_N);
  fwd: Uint8Array = new Uint8Array(MAX_N * MAX_STRIDE);
  bwd: Uint8Array = new Uint8Array(MAX_N * MAX_STRIDE);
  cnt: Float64Array = new Float64Array(MAX_N * MAX_STRIDE);
  pref: Int32Array = new Int32Array(MAX_N + 1);
  diff: Int32Array = new Int32Array(MAX_N + 1);
  canFillArr: Uint8Array = new Uint8Array(MAX_N);
  canEmptyArr: Uint8Array = new Uint8Array(MAX_N);
  rowStart: Int32Array = new Int32Array(MAX_N + 1);
  blockOk: Int16Array = new Int16Array(MAX_N * MAX_STRIDE);
  inQueue: Uint8Array = new Uint8Array(256);
  rowSlack: number[] = [];
  colSlack: number[] = [];

  constructor(p: Puzzle, maxNodes: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxNodes = maxNodes;
    const slack = (clues: number[], n: number): number => {
      let sum = 0;
      for (const v of clues) sum += v;
      return n - sum - (clues.length > 0 ? clues.length - 1 : 0);
    };
    for (let r = 0; r < p.height; r++) this.rowSlack.push(slack(p.rows[r], p.width));
    for (let c = 0; c < p.width; c++) this.colSlack.push(slack(p.cols[c], p.height));
  }

  // Fill pref (empty-cell prefix sums over `known`) and blockOk[pos][b]
  // (next boundary after placing block b at pos, or -1) for a line.
  private computeBlockOk(clues: number[], known: Int8Array, n: number): void {
    const k = clues.length;
    const stride = k + 1;
    const pref = this.pref;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (known[i] === 0 ? 1 : 0);
    const blockOk = this.blockOk;
    for (let pos = 0; pos < n; pos++) {
      for (let b = 0; b < k; b++) {
        const len = clues[b];
        let nxt = -1;
        if (pos + len <= n && pref[pos + len] - pref[pos] === 0) {
          if (pos + len === n) nxt = n;
          else if (known[pos + len] !== 1) nxt = pos + len + 1;
        }
        blockOk[pos * stride + b] = nxt;
      }
    }
  }

  private countPlacements(clues: number[], known: Int8Array, n: number, cap: number): number {
    const k = clues.length;
    const stride = k + 1;
    const cnt = this.cnt;
    cnt.fill(0, 0, (n + 1) * stride);
    this.computeBlockOk(clues, known, n);
    const blockOk = this.blockOk;
    cnt[n * stride + k] = 1;
    for (let pos = n - 1; pos >= 0; pos--) {
      for (let b = 0; b <= k; b++) {
        let v = 0;
        if (b === k) {
          if (known[pos] !== 1) v = cnt[(pos + 1) * stride + k];
        } else {
          if (known[pos] !== 1) v += cnt[(pos + 1) * stride + b];
          const nxt = blockOk[pos * stride + b];
          if (nxt >= 0) v += cnt[nxt * stride + (b + 1)];
        }
        cnt[pos * stride + b] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[0 * stride + 0];
  }


  private extractKnown(grid: Int8Array, isRow: boolean, idx: number, n: number): void {
    if (isRow) {
      const base = idx * this.width;
      for (let c = 0; c < n; c++) this.known[c] = grid[base + c];
    } else {
      for (let r = 0; r < n; r++) this.known[r] = grid[r * this.width + idx];
    }
  }

  // Solve one line: `known` is in this.known.  On success writes the forced
  // values (-1 unknown, 0/1 forced) into this.forced and returns true;
  // returns false when no placement is consistent with `known`.
  private solveLine(clues: number[], n: number): boolean {
    const k = clues.length;
    const stride = k + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const known = this.known;
    this.computeBlockOk(clues, known, n);
    const blockOk = this.blockOk;
    fwd.fill(0, 0, (n + 1) * stride);
    bwd.fill(0, 0, (n + 1) * stride);
    fwd[0] = 1;
    for (let pos = 0; pos < n; pos++) {
      for (let b = 0; b <= k; b++) {
        if (fwd[pos * stride + b] === 0) continue;
        if (known[pos] !== 1) fwd[(pos + 1) * stride + b] = 1;
        if (b < k) {
          const nxt = blockOk[pos * stride + b];
          if (nxt >= 0) fwd[nxt * stride + (b + 1)] = 1;
        }
      }
    }
    bwd[n * stride + k] = 1;
    for (let pos = n - 1; pos >= 0; pos--) {
      for (let b = 0; b <= k; b++) {
        let ok = 0;
        if (b === k) {
          if (known[pos] !== 1 && bwd[(pos + 1) * stride + k] === 1) ok = 1;
        } else {
          if (known[pos] !== 1 && bwd[(pos + 1) * stride + b] === 1) ok = 1;
          if (ok === 0) {
            const nxt = blockOk[pos * stride + b];
            if (nxt >= 0 && bwd[nxt * stride + (b + 1)] === 1) ok = 1;
          }
        }
        bwd[pos * stride + b] = ok;
      }
    }
    if (bwd[0] === 0) return false;
    // Forced cells, in O(n*k): a cell can be filled iff some block covers
    // it in a feasible placement; it can be empty iff it lies in a gap
    // between blocks, or is the mandatory separator after a block.
    const forced = this.forced;
    const canFillArr = this.canFillArr;
    const canEmptyArr = this.canEmptyArr;
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    canFillArr.fill(0, 0, n);
    canEmptyArr.fill(0, 0, n);
    for (let b = 0; b < k; b++) {
      const len = clues[b];
      for (let st = 0; st + len <= n; st++) {
        if (fwd[st * stride + b] === 0) continue;
        const nxt = blockOk[st * stride + b];
        if (nxt < 0 || bwd[nxt * stride + (b + 1)] === 0) continue;
        diff[st]++;
        diff[st + len]--;
        if (st + len < n) canEmptyArr[st + len] = 1; // separator cell
      }
    }
    {
      let acc = 0;
      for (let i = 0; i < n; i++) {
        acc += diff[i];
        canFillArr[i] = acc > 0 ? 1 : 0;
      }
    }
    for (let i = 0; i < n; i++) {
      if (known[i] === 1) continue;
      for (let b = 0; b <= k; b++) {
        if (fwd[i * stride + b] === 1 && bwd[(i + 1) * stride + b] === 1) {
          canEmptyArr[i] = 1;
          break;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      const cf = canFillArr[i];
      const ce = canEmptyArr[i];
      if (cf === 0 && ce === 0) return false;
      forced[i] = cf === 1 && ce === 0 ? 1 : ce === 1 && cf === 0 ? 0 : -1;
    }
    return true;
  }

  // Propagate to a fixed point.  Mutates grid.  Returns false on contradiction.
  propagate(grid: Int8Array): boolean {
    const w = this.width;
    const h = this.height;
    const total = h + w;
    const queue: number[] = [];
    const inQueue = this.inQueue;
    inQueue.fill(0, 0, total);
    for (let i = 0; i < total; i++) {
      queue.push(i);
      inQueue[i] = 1;
    }
    let head = 0;
    while (head < queue.length) {
      const li = queue[head++];
      inQueue[li] = 0;
      const isRow = li < h;
      const idx = isRow ? li : li - h;
      const clues = isRow ? this.rows[idx] : this.cols[idx];
      const n = isRow ? w : h;
      this.extractKnown(grid, isRow, idx, n);
      let hasUnknown = false;
      for (let t = 0; t < n; t++) if (this.known[t] === -1) { hasUnknown = true; break; }
      if (!hasUnknown) {
        // Cheap feasibility check: the line's runs must equal its clues.
        let run = 0;
        let bi = 0;
        let okLine = true;
        for (let t = 0; t <= n; t++) {
          const v = t < n ? this.known[t] : 0;
          if (v === 1) run++;
          else if (run > 0) {
            if (bi >= clues.length || clues[bi] !== run) { okLine = false; break; }
            bi++;
            run = 0;
          }
        }
        if (!okLine || bi !== clues.length) return false;
        continue;
      }
      if (!this.solveLine(clues, n)) return false;
      const forced = this.forced;
      for (let t = 0; t < n; t++) {
        const v = forced[t];
        if (v === -1) continue;
        if (isRow) {
          const p = idx * w + t;
          if (grid[p] === -1) {
            grid[p] = v;
            const cross = h + t;
            if (inQueue[cross] === 0) {
              queue.push(cross);
              inQueue[cross] = 1;
            }
          }
        } else {
          const p = t * w + idx;
          if (grid[p] === -1) {
            grid[p] = v;
            if (inQueue[t] === 0) {
              queue.push(t);
              inQueue[t] = 1;
            }
          }
        }
      }
    }
    return true;
  }

  private isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
    return true;
  }

  search(grid: Int8Array): Int8Array | null {
    if (this.aborted) return null;
    this.nodes++;
    if (this.nodes > this.maxNodes) {
      this.aborted = true;
      return null;
    }
    const g = grid.slice();
    if (!this.propagate(g)) return null;
    if (this.isSolved(g)) return g;

    const w = this.width;
    const h = this.height;

    // Choose the line with the fewest consistent placements (> 1).
    // Counting is the expensive step, so first shortlist the lines with
    // the fewest unknown cells (and smallest slack), then count only those.
    let bestIsRow = true;
    let bestIdx = 0;
    let bestCount = Number.POSITIVE_INFINITY;
    const CAP = 1000000000000;
    type Cand = { isRow: boolean; idx: number; unk: number; slack: number };
    const cands: Cand[] = [];
    const consider = (isRow: boolean, idx: number, unk: number, slack: number): void => {
      cands.push({ isRow, idx, unk, slack });
      cands.sort((a, b) => (a.unk - b.unk) || (a.slack - b.slack));
      if (cands.length > 8) cands.pop();
    };
    for (let r = 0; r < h; r++) {
      this.extractKnown(g, true, r, w);
      let unk = 0;
      for (let t = 0; t < w; t++) if (this.known[t] === -1) unk++;
      if (unk === 0) continue;
      consider(true, r, unk, this.rowSlack[r]);
    }
    for (let cIdx = 0; cIdx < w; cIdx++) {
      this.extractKnown(g, false, cIdx, h);
      let unk = 0;
      for (let t = 0; t < h; t++) if (this.known[t] === -1) unk++;
      if (unk === 0) continue;
      consider(false, cIdx, unk, this.colSlack[cIdx]);
    }
    for (const cand of cands) {
      if (cand.isRow) this.extractKnown(g, true, cand.idx, w);
      else this.extractKnown(g, false, cand.idx, h);
      const clues = cand.isRow ? this.rows[cand.idx] : this.cols[cand.idx];
      const n = cand.isRow ? w : h;
      const c = this.countPlacements(clues, this.known, n, CAP);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestIsRow = cand.isRow;
        bestIdx = cand.idx;
        if (c === 2) break;
      }
    }
    if (bestCount === Number.POSITIVE_INFINITY) {
      // No candidate line had >1 placements: fall back to the first
      // unknown cell in reading order.
      for (let i = 0; i < g.length; i++) {
        if (g[i] === -1) {
          const child = g.slice();
          child[i] = 1;
          const r1 = this.search(child);
          if (r1 !== null) return r1;
          if (this.aborted) return null;
          const child2 = g.slice();
          child2[i] = 0;
          return this.search(child2);
        }
      }
      return g;
    }

    // Re-extract the chosen line's known cells (scratch was reused above).
    const bestKnown = new Int8Array(bestIsRow ? w : h);
    if (bestIsRow) {
      const base = bestIdx * w;
      for (let t = 0; t < w; t++) bestKnown[t] = g[base + t];
    } else {
      for (let t = 0; t < h; t++) bestKnown[t] = g[t * w + bestIdx];
    }

    // Branch over the placements of the most constrained line when there
    // are few of them; otherwise branch on one of its unknown cells.
    if (bestCount <= 24) {
      const clues = bestIsRow ? this.rows[bestIdx] : this.cols[bestIdx];
      const n = bestIsRow ? w : h;
      const placements: Int8Array[] = [];
      enumeratePlacements(clues, bestKnown, n, placements);
      for (const pl of placements) {
        const child = g.slice();
        if (bestIsRow) {
          const base = bestIdx * w;
          for (let t = 0; t < n; t++) child[base + t] = pl[t];
        } else {
          for (let t = 0; t < n; t++) child[t * w + bestIdx] = pl[t];
        }
        const res = this.search(child);
        if (res !== null) return res;
        if (this.aborted) return null;
      }
      return null;
    }

    // Single-cell branch on the most constrained line (or, if no line was
    // scored, the first unknown cell in reading order).
    let cell = -1;
    let cellPos = -1;
    for (let t = 0; t < bestKnown.length; t++) {
      if (bestKnown[t] === -1) {
        cellPos = t;
        cell = bestIsRow ? bestIdx * w + t : t * w + bestIdx;
        break;
      }
    }
    if (cell === -1) {
      for (let i = 0; i < g.length; i++) {
        if (g[i] === -1) { cell = i; break; }
      }
    }
    if (cell === -1) return g;
    // Try first the value that leaves more placements on the line.
    let order: number[] = [1, 0];
    if (cellPos >= 0) {
      const clues = bestIsRow ? this.rows[bestIdx] : this.cols[bestIdx];
      const n = bestKnown.length;
      const trial = bestKnown.slice();
      trial[cellPos] = 1;
      const c1 = this.countPlacements(clues, trial, n, CAP);
      trial[cellPos] = 0;
      const c0 = this.countPlacements(clues, trial, n, CAP);
      if (c0 > c1) order = [0, 1];
    }
    for (const v of order) {
      const child = g.slice();
      child[cell] = v;
      const res = this.search(child);
      if (res !== null) return res;
      if (this.aborted) return null;
    }
    return null;
  }

  solveFrom(initial: Int8Array): Int8Array | null {
    const res = this.search(initial);
    if (res !== null) return res;
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height).fill(-1);
    const res = this.search(grid);
    if (res !== null) return res;
    // Fallback (puzzle unsolved within the work budget, or no solution
    // found): return the propagated partial grid with unknowns left empty,
    // so the output file is still in the required format.
    const partial = grid.slice();
    this.propagate(partial);
    for (let i = 0; i < partial.length; i++) if (partial[i] === -1) partial[i] = 0;
    return partial;
  }
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const checkLine = (clues: number[], cells: number[]): boolean => {
    const blocks: number[] = [];
    let run = 0;
    for (const v of cells) {
      if (v === 1) run++;
      else if (run > 0) { blocks.push(run); run = 0; }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clues.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clues[i]) return false;
    return true;
  };
  for (let r = 0; r < p.height; r++) {
    const cells: number[] = [];
    for (let c = 0; c < p.width; c++) cells.push(grid[r * p.width + c]);
    if (!checkLine(p.rows[r], cells)) return false;
  }
  for (let c = 0; c < p.width; c++) {
    const cells: number[] = [];
    for (let r = 0; r < p.height; r++) cells.push(grid[r * p.width + c]);
    if (!checkLine(p.cols[c], cells)) return false;
  }
  return true;
}


// ---------------------------------------------------------------------------
// Belief propagation + decimation
// ---------------------------------------------------------------------------
//
// A second, independent solver used first: loopy belief propagation over
// the factor graph whose factors are the row/column clue constraints and
// whose variables are the cells.  For a line, the factor-to-variable
// messages are the exact marginals of that line's constraint, computed by
// a weighted forward-backward DP in which each cell's weight is the
// probability the *other* line assigns to it being filled.  Messages are
// updated in log-odds space with damping.  After each block of iterations
// the most polarised cells are fixed (decimation) and BP is re-run; the
// remaining, much smaller, partial puzzle is then finished by the exact
// search above.  Everything is deterministic: fixed iteration counts and
// batch sizes, no clock, no randomness.

function logit(p: number): number {
  const q = Math.min(0.999999, Math.max(0.000001, p));
  return Math.log(q / (1 - q));
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

class BeliefPropagation {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  fixed: Int8Array;
  lastBeliefs: Float64Array;
  batches: number[][] = [];
  private R: Float64Array;
  private C: Float64Array;
  private alpha: Float64Array = new Float64Array(MAX_N * MAX_STRIDE);
  private beta: Float64Array = new Float64Array(MAX_N * MAX_STRIDE);
  private q: Float64Array = new Float64Array(MAX_N);
  private bel: Float64Array = new Float64Array(MAX_N);

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.fixed = new Int8Array(p.width * p.height).fill(-1);
    this.lastBeliefs = new Float64Array(p.width * p.height).fill(0.5);
    this.R = new Float64Array(p.width * p.height).fill(0.5);
    this.C = new Float64Array(p.width * p.height).fill(0.5);
  }

  // Weighted line marginals: q[i] is the incoming probability that cell i
  // is filled.  Writes the resulting beliefs into this.bel and returns
  // false when no placement has positive weight (fixed cells contradict
  // the clue).
  private lineBeliefs(clues: number[], q: Float64Array, n: number): boolean {
    const k = clues.length;
    const stride = k + 1;
    const alpha = this.alpha;
    const beta = this.beta;
    alpha.fill(0, 0, (n + 1) * stride);
    beta.fill(0, 0, (n + 1) * stride);
    alpha[0] = 1;
    const blockWeight = (pos: number, b: number): number => {
      let wgt = 1;
      const len = clues[b];
      for (let t = pos; t < pos + len; t++) wgt *= q[t];
      if (pos + len < n) wgt *= 1 - q[pos + len];
      return wgt;
    };
    const nextOf = (pos: number, b: number): number => {
      const len = clues[b];
      if (pos + len > n) return -1;
      return pos + len === n ? n : pos + len + 1;
    };
    for (let pos = 0; pos < n; pos++) {
      for (let b = 0; b <= k; b++) {
        const v = alpha[pos * stride + b];
        if (v === 0) continue;
        alpha[(pos + 1) * stride + b] += v * (1 - q[pos]);
        if (b < k) {
          const nx = nextOf(pos, b);
          if (nx >= 0) alpha[nx * stride + (b + 1)] += v * blockWeight(pos, b);
        }
      }
    }
    beta[n * stride + k] = 1;
    for (let pos = n - 1; pos >= 0; pos--) {
      for (let b = 0; b <= k; b++) {
        let v = 0;
        if (b === k) {
          v = (1 - q[pos]) * beta[(pos + 1) * stride + k];
        } else {
          v = (1 - q[pos]) * beta[(pos + 1) * stride + b];
          const nx = nextOf(pos, b);
          if (nx >= 0) v += blockWeight(pos, b) * beta[nx * stride + (b + 1)];
        }
        beta[pos * stride + b] = v;
      }
    }
    const total = beta[0];
    if (total <= 0 || !Number.isFinite(total)) return false;
    const bel = this.bel;
    for (let i = 0; i < n; i++) {
      let filled = 0;
      for (let b = 0; b < k; b++) {
        const len = clues[b];
        const sMin = Math.max(0, i - len + 1);
        const sMax = Math.min(i, n - len);
        for (let st = sMin; st <= sMax; st++) {
          const nx = nextOf(st, b);
          if (nx < 0) continue;
          filled += alpha[st * stride + b] * blockWeight(st, b) * beta[nx * stride + (b + 1)];
        }
      }
      bel[i] = filled / total;
    }
    return true;
  }

  // Run `count` BP iterations.  Returns false if a line becomes
  // infeasible under the currently fixed cells.
  private iterate(count: number): boolean {
    const w = this.width;
    const h = this.height;
    for (let it = 0; it < count; it++) {
      for (let r = 0; r < h; r++) {
        const q = this.q;
        for (let c = 0; c < w; c++) {
          const f = this.fixed[r * w + c];
          q[c] = f >= 0 ? f : this.C[r * w + c];
        }
        if (!this.lineBeliefs(this.rows[r], q, w)) return false;
        for (let c = 0; c < w; c++) {
          const idx = r * w + c;
          const f = this.fixed[idx];
          if (f >= 0) {
            this.R[idx] = f === 1 ? 0.999999 : 0.000001;
            continue;
          }
          const lg = logit(this.bel[c]) - logit(q[c]);
          this.R[idx] = sigmoid(0.5 * logit(this.R[idx]) + 0.5 * lg);
        }
      }
      for (let c = 0; c < w; c++) {
        const q = this.q;
        for (let r = 0; r < h; r++) {
          const f = this.fixed[r * w + c];
          q[r] = f >= 0 ? f : this.R[r * w + c];
        }
        if (!this.lineBeliefs(this.cols[c], q, h)) return false;
        for (let r = 0; r < h; r++) {
          const idx = r * w + c;
          const f = this.fixed[idx];
          if (f >= 0) {
            this.C[idx] = f === 1 ? 0.999999 : 0.000001;
            continue;
          }
          const lg = logit(this.bel[r]) - logit(q[r]);
          this.C[idx] = sigmoid(0.5 * logit(this.C[idx]) + 0.5 * lg);
        }
      }
    }
    return true;
  }

  private computeBeliefs(): void {
    const n = this.width * this.height;
    for (let i = 0; i < n; i++) {
      const f = this.fixed[i];
      this.lastBeliefs[i] = f >= 0 ? f : sigmoid(logit(this.R[i]) + logit(this.C[i]));
    }
  }

  // Decimate until at most `stopAt` cells are unfixed, or the round limit
  // is reached.  Returns false only if BP was already infeasible before
  // any cell was fixed in the failing round (in which case `fixed` is left
  // at the state before that round's batch).
  decimate(maxRounds: number, stopAt: number): boolean {
    for (let round = 0; round < maxRounds; round++) {
      const snapshot = this.fixed.slice();
      if (!this.iterate(12)) {
        this.fixed.set(snapshot);
        return true;
      }
      this.computeBeliefs();
      let unfixed = 0;
      for (let i = 0; i < this.fixed.length; i++) if (this.fixed[i] === -1) unfixed++;
      if (unfixed === 0) return true;
      if (unfixed <= stopAt) return true;
      // Most polarised unfixed cells first.
      const cands: number[] = [];
      for (let i = 0; i < this.fixed.length; i++) {
        if (this.fixed[i] === -1) cands.push(i);
      }
      cands.sort((a, b) => Math.abs(this.lastBeliefs[b] - 0.5) - Math.abs(this.lastBeliefs[a] - 0.5));
      let batch: number[] = [];
      for (const i of cands) {
        if (Math.abs(this.lastBeliefs[i] - 0.5) > 0.47) batch.push(i);
      }
      if (batch.length === 0) batch = [cands[0]];
      const maxBatch = Math.max(1, Math.min(400, Math.floor(unfixed * 0.15)));
      if (batch.length > maxBatch) batch = batch.slice(0, maxBatch);
      for (const i of batch) this.fixed[i] = this.lastBeliefs[i] >= 0.5 ? 1 : 0;
      this.batches.push(batch);
    }
    return true;
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  const bp = new BeliefPropagation(p);
  bp.decimate(60, 500);
  const partial = bp.fixed;
  // Try the exact search on the decimated grid.  If it proves the grid
  // infeasible (a decimation mistake), undo the most recent decimation
  // batch and try again; those cells were the least certain when fixed.
  for (let attempt = 0; attempt <= 10; attempt++) {
    let unfixed = 0;
    for (let i = 0; i < partial.length; i++) if (partial[i] === -1) unfixed++;
    if (unfixed === 0) {
      if (verify(p, partial)) return partial;
    } else {
      const solver = new Solver(p, 20000);
      const res = solver.solveFrom(partial);
      if (res !== null && verify(p, res)) return res;
      if (solver.aborted) break;
    }
    if (bp.batches.length === 0) break;
    const last = bp.batches.pop() as number[];
    for (const i of last) partial[i] = -1;
  }
  // Best effort: BP beliefs, rounded, for the cells left unfixed.
  const out = partial.slice();
  for (let i = 0; i < out.length; i++) {
    if (out[i] === -1) out[i] = bp.lastBeliefs[i] >= 0.5 ? 1 : 0;
  }
  return out;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (const id of ids) {
    const text = fs.readFileSync(path.join(inputDir, id, "puzzle.txt"), "utf8");
    const puzzle = parsePuzzle(text);
    const grid = solvePuzzle(puzzle);
    if (!verify(puzzle, grid)) {
      // Deterministic fallback is already in solve(); a verification
      // failure here would mean a bug, but still write a formatted grid.
    }
    const lines: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let s = "";
      for (let c = 0; c < puzzle.width; c++) {
        s += grid[r * puzzle.width + c] === 1 ? "#" : ".";
      }
      lines.push(s);
    }
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), lines.join("\n") + "\n", "utf8");
  }
}

main();
