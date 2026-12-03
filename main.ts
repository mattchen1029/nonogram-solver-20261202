// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// One program answers all 10 instances of a set in a single run:
//   node main.ts            (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
//   MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories, as the kit's starter does.
//
// Method (written from scratch for this entry), per puzzle:
//   1. Exact line solving: a forward/backward dynamic program over each row/column
//      finds every cell that all placements of its clue agree on, and reports a
//      contradiction when no placement fits. Lines are re-solved to a fixed point
//      with dirty-line tracking. The generator keeps only puzzles line solving
//      alone cannot finish, so this step never solves one by itself.
//   2. Probing: every unknown cell is tried both ways with line solving; a value
//      that contradicts is ruled out, and cells both trials agree on are set.
//      On the medium puzzles this settles nearly the whole grid.
//   3. Depth-first search over single cells (the first unknown cell of the line
//      with the fewest unknowns), probing at every node, within a work budget.
//   4. For puzzles probing barely moves (the large, loose ones), a FixLine local
//      search: energy is the sum over all lines of the minimum flips needed to
//      satisfy each line, and a move replaces one violated line with a random
//      minimum-flip placement of it, accepted by Metropolis annealing with
//      reheat cycles. A fresh random draw of the same kind may be easier, so
//      this is a bounded lottery ticket for the large puzzles, not a guarantee.
//   5. Every instance is always answered in the stated format: a puzzle no phase
//      finishes is answered with the best grid found (unknown cells '.').
//
// Determinism and the wall budget: every phase is bounded by a count of work
// (line solves, search nodes, local-search iterations), never by the wall clock,
// and the only randomness comes from a fixed-seed generator, so two executions
// write byte-identical answers. Each puzzle gets its own budget, scaled by its
// size, so no single puzzle can starve the rest of the set.
//
// Plain JavaScript in a .ts file (no TypeScript-only syntax), so Node 22 runs it
// as-is with its native type stripping.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

// puzzle.txt: "<width> <height>", then one line of block lengths per row (top to
// bottom), then one per column (left to right); an empty line's clue is "0".
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Fixed-seed generator (mulberry32): the only randomness in this program, so
// every run takes the same decisions.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------

// Solve one line exactly: `line` (cells) against `clue` (block lengths).
// Writes the cells every consistent placement agrees on into `out` and returns
// true; returns false when no placement fits the known cells (contradiction).
// Forward table fwd[j][i]: blocks 0..j-1 fit in [0, i). Backward table
// bwd[j][i]: blocks j..k-1 fit in [i, L). A cell can be empty when some split
// of the blocks fits around it; it can be filled when some block covers it.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;

  const W = L + 1;
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark[s]++ / fillMark[e]-- for every placeable block [s, e): a cell is
  // covered by a block exactly when the running sum is positive.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Whether a fully known line's filled runs equal its clue.
function lineMatches(line, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function makeCtx(puzzle) {
  return {
    rowDirty: new Uint8Array(puzzle.height),
    colDirty: new Uint8Array(puzzle.width),
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    // Scratch initial-dirty flags, filled by the caller when only some lines
    // changed (a trial or a branch sets one cell: its row and its column).
    initR: new Uint8Array(puzzle.height),
    initC: new Uint8Array(puzzle.width),
  };
}

// Line solving to a fixed point on `grid` (changed in place). Returns
// {status: 'solved' | 'stuck' | 'contradiction', work}: work counts the line
// solves spent, against `budget`; running out of budget stops with 'stuck'.
// `initRows`/`initCols` name the lines to solve first (null: all of them); a
// line with no unknown cells is checked against its clue instead of being
// skipped, since cells it gained from the perpendicular lines may break it.
function propagate(puzzle, grid, ctx, budget, initRows, initCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const { rowDirty, colDirty, rowBuf, rowOut, colBuf, colOut } = ctx;
  if (initRows) rowDirty.set(initRows);
  else rowDirty.fill(1);
  if (initCols) colDirty.set(initCols);
  else colDirty.fill(1);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, rows[y])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colBuf, cols[x])) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: 'solved', work };
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------

// One trial: `grid` copied, `cell` set to `value`, line solving from that
// cell's row and column only. Returns {grid, status, work}.
function trialSet(puzzle, grid, ctx, cell, value, budget) {
  const { width: W } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const y = (cell / W) | 0;
  const x = cell % W;
  ctx.initR.fill(0);
  ctx.initC.fill(0);
  ctx.initR[y] = 1;
  ctx.initC[x] = 1;
  const r = propagate(puzzle, g, ctx, budget, ctx.initR, ctx.initC);
  return { grid: g, status: r.status, work: r.work };
}

// Probing on `grid` (changed in place): line solving, then each unknown cell
// tried both ways; a value that contradicts is ruled out (the other set), the
// cells both trials agree on are set, and it goes on until a full pass moves
// nothing. Returns {status, work}; work counts line solves against `budget`.
// `initRows`/`initCols` (null: all lines) seed the first propagation.
function probe(puzzle, grid, ctx, tctx, budget, initRows, initCols) {
  const { width: W } = puzzle;
  let work = 0;
  let r = propagate(puzzle, grid, ctx, budget, initRows, initCols);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > budget) return { status: 'stuck', work };
      const a = trialSet(puzzle, grid, tctx, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trialSet(puzzle, grid, tctx, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        // FILLED contradicts: the cell is EMPTY, and everything the EMPTY
        // trial settled follows. That trial's grid is already at a fixed point.
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        // Cells both trials agree on are forced; re-propagate from them.
        const agreed = [];
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            agreed.push(i);
          }
        }
        if (agreed.length > 0) {
          changed = true;
          ctx.initR.fill(0);
          ctx.initC.fill(0);
          for (const i of agreed) {
            ctx.initR[(i / W) | 0] = 1;
            ctx.initC[i % W] = 1;
          }
          const r2 = propagate(puzzle, grid, ctx, budget - work, ctx.initR, ctx.initC);
          work += r2.work;
          if (r2.status !== 'stuck') return { status: r2.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------------------------------------------------------------------------
// Depth-first search with probing
// ---------------------------------------------------------------------------

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search for one solution, within `workBudget` line solves.
// Starts from `startGrid`, which the caller already propagated and probed, so
// the root node only re-propagates (to confirm the fixed point) and branches;
// deeper nodes probe from the branched cell's row and column. `hint` (a
// Uint8Array of 0/1, or null) orders the two values tried at each branch: the
// hint's value first. Returns the solved grid, or null when the budget runs
// out or no solution exists in the searched tree. Work-counted, never
// clock-counted, so the result is identical on every execution.
function search(puzzle, workBudget, hint, startGrid) {
  const { width: W, height: H } = puzzle;
  const ctx = makeCtx(puzzle);
  const tctx = makeCtx(puzzle);
  let work = 0;
  let outOfBudget = false;
  function dfs(grid, dirtyY, dirtyX) {
    if (outOfBudget) return null;
    let pr;
    if (dirtyY < 0) {
      // Root: the grid is already probed; just confirm its fixed point.
      pr = propagate(puzzle, grid, ctx, workBudget - work, null, null);
      work += pr.work;
    } else {
      ctx.initR.fill(0);
      ctx.initC.fill(0);
      ctx.initR[dirtyY] = 1;
      ctx.initC[dirtyX] = 1;
      pr = probe(puzzle, grid, ctx, tctx, workBudget - work, ctx.initR, ctx.initC);
      work += pr.work;
    }
    if (work > workBudget) {
      outOfBudget = true;
      return null;
    }
    if (pr.status === 'contradiction') return null;
    if (pr.status === 'solved') return grid;
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    const y = (cell / W) | 0;
    const x = cell % W;
    let order = [FILLED, EMPTY];
    if (hint) {
      const hv = hint[cell] === 1 ? FILLED : EMPTY;
      order = [hv, hv === FILLED ? EMPTY : FILLED];
    }
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const solved = dfs(g, y, x);
      if (solved) return solved;
      if (outOfBudget) return null;
    }
    return null;
  }
  return dfs(startGrid.slice(), -1, -1);
}

// ---------------------------------------------------------------------------
// FixLine local search (for the large, loose puzzles probing barely moves)
// ---------------------------------------------------------------------------

// One line's DP: the minimum flips needed to satisfy its clue, plus one
// minimum-flip placement (random tie-breaking through `rng`).
function makeLineSolver(L) {
  const pre = new Int32Array(L + 1);
  const dp = new Int32Array(80 * (L + 1));
  return {
    dist(line, clue) {
      const k = clue.length;
      const Wd = L + 1;
      for (let i = 0; i < L; i++) pre[i + 1] = pre[i] + line[i];
      const filled = (a, b) => pre[b] - pre[a];
      for (let i = 0; i <= L; i++) dp[i] = filled(0, i);
      for (let j = 1; j <= k; j++) {
        const len = clue[j - 1];
        const base = j * Wd;
        const prev = (j - 1) * Wd;
        dp[base] = 1e9;
        for (let i = 1; i <= L; i++) {
          let best = dp[base + i - 1] + line[i - 1];
          const s = i - len;
          if (s >= 0) {
            const blockCost = len - filled(s, i);
            let c;
            if (j === 1) c = filled(0, s) + blockCost;
            else if (s >= 1) c = dp[prev + s - 1] + line[s - 1] + blockCost;
            else c = 1e9;
            if (c < best) best = c;
          }
          dp[base + i] = best;
        }
      }
      return dp[k * Wd + L];
    },
    // A random minimum-flip placement into `out` (Uint8Array of length L).
    bestPlacement(line, clue, rng, out) {
      const k = clue.length;
      const d = this.dist(line, clue);
      const Wd = L + 1;
      for (let i = 0; i < L; i++) pre[i + 1] = pre[i] + line[i];
      const filled = (a, b) => pre[b] - pre[a];
      out.fill(0);
      let j = k;
      let i = L;
      while (j > 0) {
        const base = j * Wd;
        const prev = (j - 1) * Wd;
        const cur = dp[base + i];
        const opts = [];
        if (dp[base + i - 1] + line[i - 1] === cur) opts.push(0);
        const len = clue[j - 1];
        const s = i - len;
        if (s >= 0) {
          const blockCost = len - filled(s, i);
          let c;
          if (j === 1) c = filled(0, s) + blockCost;
          else if (s >= 1) c = dp[prev + s - 1] + line[s - 1] + blockCost;
          else c = 1e9;
          if (c === cur) opts.push(1);
        }
        const pick = opts[Math.floor(rng() * opts.length)];
        if (pick === 1) {
          const s2 = i - clue[j - 1];
          for (let t = s2; t < i; t++) out[t] = 1;
          i = s2 - 1;
          j--;
        } else {
          i--;
        }
      }
      return d;
    },
  };
}

// A random valid placement of a clue in a line of length L: block starts.
function randomPlacement(rng, clue, L) {
  const totalBlocks = clue.reduce((a, b) => a + b, 0);
  const gaps = clue.length + 1;
  const slack = L - totalBlocks - (clue.length - 1);
  const cuts = [];
  for (let i = 0; i < gaps - 1; i++) cuts.push(Math.floor(rng() * (slack + 1)));
  cuts.sort((a, b) => a - b);
  const gapSizes = [];
  let prev = 0;
  for (const cut of cuts) {
    gapSizes.push(cut - prev);
    prev = cut;
  }
  gapSizes.push(slack - prev);
  const starts = [];
  let x = gapSizes[0];
  for (let j = 0; j < clue.length; j++) {
    starts.push(x);
    x += clue[j] + 1 + (gapSizes[j + 1] || 0);
  }
  return starts;
}

// FixLine local search: energy is the sum over all lines of the minimum flips
// needed to satisfy each line; a move replaces one violated line with a random
// minimum-flip placement of it, accepted by Metropolis annealing with reheat
// cycles from the best grid found. Runs exactly `iterations` moves (or stops
// at energy 0). Returns {grid, energy}: grid is 0/1, energy 0 means solved.
function localSearch(puzzle, iterations, seed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rng = mulberry32(seed);
  const rowSolver = makeLineSolver(W);
  const colSolver = makeLineSolver(H);
  const rowBuf = new Uint8Array(W);
  const colBuf = new Uint8Array(H);
  const placeBuf = new Uint8Array(Math.max(W, H));
  const grid = new Uint8Array(W * H);
  // Start with every row satisfied (a random valid placement each).
  for (let y = 0; y < H; y++) {
    const starts = randomPlacement(rng, rows[y], W);
    for (let j = 0; j < rows[y].length; j++) {
      for (let t = 0; t < rows[y][j]; t++) grid[y * W + starts[j] + t] = 1;
    }
  }
  const rowDistOf = (y) => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    return rowSolver.dist(rowBuf, rows[y]);
  };
  const colDistOf = (x) => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    return colSolver.dist(colBuf, cols[x]);
  };
  const rowD = new Int32Array(H);
  const colD = new Int32Array(W);
  let energy = 0;
  for (let y = 0; y < H; y++) {
    rowD[y] = rowDistOf(y);
    energy += rowD[y];
  }
  for (let x = 0; x < W; x++) {
    colD[x] = colDistOf(x);
    energy += colD[x];
  }
  const bestGrid = grid.slice();
  let best = energy;
  const REHEATS = 4;
  const cycleLen = Math.max(1, Math.floor(iterations / REHEATS));
  for (let it = 0; it < iterations; it++) {
    if (energy === 0) break;
    const posInCycle = it % cycleLen;
    const T = 2.0 * Math.pow(0.02 / 2.0, posInCycle / cycleLen);
    if (posInCycle === 0 && it > 0) {
      grid.set(bestGrid);
      for (let y = 0; y < H; y++) rowD[y] = rowDistOf(y);
      for (let x = 0; x < W; x++) colD[x] = colDistOf(x);
      energy = best;
    }
    let isRow;
    let idx;
    if (rng() < 0.5) {
      let tries = 0;
      do {
        idx = Math.floor(rng() * H);
        tries++;
      } while (rowD[idx] === 0 && tries < 30);
      if (rowD[idx] === 0) continue;
      isRow = true;
    } else {
      let tries = 0;
      do {
        idx = Math.floor(rng() * W);
        tries++;
      } while (colD[idx] === 0 && tries < 30);
      if (colD[idx] === 0) continue;
      isRow = false;
    }
    const L = isRow ? W : H;
    const buf = isRow ? rowBuf : colBuf;
    const solver = isRow ? rowSolver : colSolver;
    const cl = isRow ? rows[idx] : cols[idx];
    if (isRow) for (let x = 0; x < W; x++) buf[x] = grid[idx * W + x];
    else for (let y = 0; y < H; y++) buf[y] = grid[y * W + idx];
    solver.bestPlacement(buf, cl, rng, placeBuf);
    const diffs = [];
    for (let i = 0; i < L; i++) if (buf[i] !== placeBuf[i]) diffs.push(i);
    if (diffs.length === 0) continue;
    const oldLineD = isRow ? rowD[idx] : colD[idx];
    let dOld = oldLineD;
    for (const p of diffs) dOld += isRow ? colD[p] : rowD[p];
    const saved = new Uint8Array(diffs.length);
    for (let t = 0; t < diffs.length; t++) {
      const p = diffs[t];
      if (isRow) {
        saved[t] = grid[idx * W + p];
        grid[idx * W + p] = placeBuf[p];
      } else {
        saved[t] = grid[p * W + idx];
        grid[p * W + idx] = placeBuf[p];
      }
    }
    let dNew = 0;
    const newPerp = new Map();
    for (const p of diffs) {
      const d = isRow ? colDistOf(p) : rowDistOf(p);
      newPerp.set(p, d);
      dNew += d;
    }
    const delta = dNew - dOld;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      if (isRow) rowD[idx] = 0;
      else colD[idx] = 0;
      for (const [p, d] of newPerp) {
        if (isRow) colD[p] = d;
        else rowD[p] = d;
      }
      energy += delta;
      if (energy < best) {
        best = energy;
        bestGrid.set(grid);
      }
    } else {
      for (let t = 0; t < diffs.length; t++) {
        const p = diffs[t];
        if (isRow) grid[idx * W + p] = saved[t];
        else grid[p * W + idx] = saved[t];
      }
    }
  }
  return { grid: bestGrid, energy: best };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver
// ---------------------------------------------------------------------------

function countSettled(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

// Budgets are counts of work, never wall-clock time, so the run is
// deterministic. Sizes follow the competition's tiers: the small and medium
// puzzles are the ones probing can finish; the large ones get local search.
function solvePuzzle(puzzle, seed) {
  const { width: W, height: H } = puzzle;
  const cells = W * H;
  const big = cells > 2600;
  const ctx = makeCtx(puzzle);
  const tctx = makeCtx(puzzle);
  const grid = new Int8Array(W * H);

  // Phase 1: line solving to a fixed point.
  let r = propagate(puzzle, grid, ctx, 100000, null, null);
  if (r.status === 'solved') return { grid, solved: true };

  // Phase 2: one probing pass, capped so a loose puzzle cannot eat the run.
  const probeBudget = big ? 20000 : 80000;
  const pr = probe(puzzle, grid, ctx, tctx, probeBudget, null, null);
  if (pr.status === 'solved') return { grid, solved: true };
  if (pr.status === 'contradiction') return { grid, solved: false };

  // Phase 3: search with probing, but only when probing settled a good share
  // of the grid; on a loose puzzle it would wander without guidance.
  const settled = countSettled(grid);
  if (settled * 2 >= cells) {
    const solved = search(puzzle, 120000, null, grid);
    if (solved) return { grid: solved, solved: true };
  }

  // Phase 4: FixLine local search on the large puzzles.
  if (big) {
    const ls = localSearch(puzzle, 40000, seed);
    if (ls.energy === 0) {
      const out = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) out[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
      return { grid: out, solved: true };
    }
    // Unfinished: answer with the local-search grid (valid format, 0 points)
    // rather than the barely-settled propagated one.
    const out = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) out[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
    return { grid: out, solved: false };
  }
  return { grid, solved: false };
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let seed = 1000003;
  for (let i = 0; i < id.length; i++) seed = (seed * 31 + id.charCodeAt(i)) >>> 0;
  const { grid } = solvePuzzle(puzzle, seed);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
