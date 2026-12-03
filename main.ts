// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Approach: exact line propagation (a counting placement DP per row/column) plus
// belief-guided backtracking search. The placement DP counts, for every line, how
// many clue-consistent placements fill each cell; combining the row and column
// counts gives a per-cell belief that steers branching on the large, sparse
// puzzles where plain propagation settles almost nothing. Large puzzles first
// run a v3 phase (halving decimation raced over BP dampings, cheap refutation
// screens, capped solve attempts) and fall back to the v2 decimation + repair
// pipeline when it does not finish them. All budgets are counted in work units
// (line analyses), never in wall time, so two runs of this program on the same
// input write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
}

// ---------- parsing ----------

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const w = head[0]!;
  const h = head[1]!;
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === "0" || t === "") return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < h; y++) rowClues.push(clue(lines[1 + y]!));
  const colClues: number[][] = [];
  for (let x = 0; x < w; x++) colClues.push(clue(lines[1 + h + x]!));
  return { w, h, rowClues, colClues };
}

// ---------- line analysis: counting placement DP ----------
//
// A line's placements are paths through a small automaton. States:
//   gap[j]    (j = 0..k): blocks 0..j-1 are placed and the previous cell is
//             empty (or the line has not started); block j comes next.
//   run[j][r] (r = 1..len_j): we are inside block j with r filled cells in a
//             row, the last cell filled.
// Reading one cell either keeps/starts a gap (cell empty) or starts/extends a
// run (cell filled). A finished block must be followed by an empty cell, which
// is the run[len_j] --empty--> gap[j+1] step. Forward and backward passes count
// the placements through every state; combining them yields, per cell, how many
// placements fill it and how many leave it empty. A cell no placement fills is
// forced empty, and vice versa; a line with no placement at all contradicts.

class LineDp {
  // Scratch, sized for the longest line and clue we will meet.
  fwd: Float64Array;
  bwd: Float64Array;
  lineBuf: Int8Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  fillShare: Float64Array;

  constructor(maxLen: number, maxStates: number) {
    const cells = (maxLen + 1) * maxStates;
    this.fwd = new Float64Array(cells);
    this.bwd = new Float64Array(cells);
    this.lineBuf = new Int8Array(maxLen);
    this.canFill = new Uint8Array(maxLen);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillShare = new Float64Array(maxLen);
  }

  // Analyse one line. `cells` holds UNKNOWN/FILLED/EMPTY per position.
  // `runBase`/`states` describe the clue's automaton layout (see lineLayout).
  // `wf`/`we`, when given, weight filled/empty placements per position (the
  // belief-propagation passes use them; both must stay positive, so the
  // zero/non-zero pattern — and therefore every forced cell — is unchanged).
  // Returns false on contradiction. On success canFill/canEmpty/fillShare are
  // set for every position; fillShare is the fraction of placements filling it.
  run(
    cells: Int8Array,
    clue: number[],
    runBase: number[],
    states: number,
    wf: Float64Array | null,
    we: Float64Array | null,
  ): boolean {
    const L = cells.length;
    const k = clue.length;
    const S = states;
    const fwd = this.fwd;
    const bwd = this.bwd;
    fwd.fill(0, 0, (L + 1) * S);
    bwd.fill(0, 0, (L + 1) * S);
    fwd[0] = 1; // gap[0] before the first cell
    // Forward pass; each layer is rescaled so counts stay in a sane range
    // (only ratios and zero/non-zero matter downstream).
    for (let i = 0; i < L; i++) {
      const cur = cells[i]!;
      const off = i * S;
      const nxt = (i + 1) * S;
      let peak = 0;
      if (cur !== FILLED) {
        // Empty cell: gap[j] -> gap[j]; run[j][len_j] -> gap[j+1].
        const wgt = we ? we[i]! : 1;
        for (let j = 0; j <= k; j++) {
          let v = fwd[off + j]!;
          if (j > 0) v += fwd[off + runBase[j - 1]! + clue[j - 1]! - 1]!;
          if (v > 0) {
            v *= wgt;
            fwd[nxt + j] = v;
            if (v > peak) peak = v;
          }
        }
      }
      if (cur !== EMPTY) {
        // Filled cell: gap[j] -> run[j][1]; run[j][r] -> run[j][r+1].
        const wgt = wf ? wf[i]! : 1;
        for (let j = 0; j < k; j++) {
          const base = runBase[j]!;
          const len = clue[j]!;
          let v = fwd[off + j]!;
          if (v > 0) {
            v *= wgt;
            fwd[nxt + base] = v;
            if (v > peak) peak = v;
          }
          for (let r = 1; r < len; r++) {
            const w = fwd[off + base + r - 1]!;
            if (w > 0) {
              const nv = w * wgt;
              fwd[nxt + base + r] = nv;
              if (nv > peak) peak = nv;
            }
          }
        }
      }
      if (peak > 0 && (peak > 1e12 || peak < 1e-12)) {
        const inv = 1 / peak;
        for (let s = 0; s < S; s++) fwd[nxt + s]! *= inv;
      }
    }
    // Accepting states after the last cell: gap[k], or the last block ending
    // flush with the line's end.
    const endOff = L * S;
    let total = fwd[endOff + k]!;
    if (k > 0) total += fwd[endOff + runBase[k - 1]! + clue[k - 1]! - 1]!;
    if (total <= 0) return false;
    bwd[endOff + k] = 1;
    if (k > 0) bwd[endOff + runBase[k - 1]! + clue[k - 1]! - 1] = 1;
    // Backward pass (mirror image of the forward one).
    for (let i = L - 1; i >= 0; i--) {
      const cur = cells[i]!;
      const off = i * S;
      const nxt = (i + 1) * S;
      let peak = 0;
      if (cur !== FILLED) {
        const wgt = we ? we[i]! : 1;
        for (let j = 0; j <= k; j++) {
          const v = bwd[nxt + j]! * wgt;
          if (v > 0) {
            bwd[off + j] = v;
            if (v > peak) peak = v;
          }
        }
        // run[j][len_j] --empty--> gap[j+1]
        for (let j = 0; j < k; j++) {
          const v = bwd[nxt + j + 1]! * wgt;
          if (v > 0) {
            bwd[off + runBase[j]! + clue[j]! - 1] = v;
            if (v > peak) peak = v;
          }
        }
      }
      if (cur !== EMPTY) {
        const wgt = wf ? wf[i]! : 1;
        for (let j = 0; j < k; j++) {
          const base = runBase[j]!;
          const len = clue[j]!;
          // gap[j] --filled--> run[j][1]
          const v0 = bwd[nxt + base]! * wgt;
          if (v0 > 0) {
            bwd[off + j] = bwd[off + j]! + v0;
            if (v0 > peak) peak = v0;
          }
          for (let r = 1; r < len; r++) {
            const v = bwd[nxt + base + r]! * wgt;
            if (v > 0) {
              bwd[off + base + r - 1] = v;
              if (v > peak) peak = v;
            }
          }
          if (len === 1) {
            // run[j][1] is the block's only state; covered by the loop above
            // when len > 1 and by the gap step when len === 1 (base + 0).
          }
        }
      }
      if (peak > 0 && (peak > 1e12 || peak < 1e-12)) {
        const inv = 1 / peak;
        for (let s = 0; s < S; s++) bwd[off + s]! *= inv;
      }
    }
    // Per-cell outcomes: a cell can be filled iff some filled transition at
    // this position lies on a complete path, and likewise for empty.
    for (let i = 0; i < L; i++) {
      const cur = cells[i]!;
      const off = i * S;
      const nxt = (i + 1) * S;
      let fillWays = 0;
      let emptyWays = 0;
      if (cur !== EMPTY) {
        for (let j = 0; j < k; j++) {
          const base = runBase[j]!;
          const len = clue[j]!;
          fillWays += fwd[off + j]! * bwd[nxt + base]!;
          for (let r = 1; r < len; r++) {
            fillWays += fwd[off + base + r - 1]! * bwd[nxt + base + r]!;
          }
        }
      }
      if (cur !== FILLED) {
        for (let j = 0; j <= k; j++) {
          emptyWays += fwd[off + j]! * bwd[nxt + j]!;
          if (j > 0) {
            emptyWays +=
              fwd[off + runBase[j - 1]! + clue[j - 1]! - 1]! * bwd[nxt + j]!;
          }
        }
      }
      if (wf) fillWays *= wf[i]!;
      if (we) emptyWays *= we[i]!;
      this.canFill[i] = fillWays > 0 ? 1 : 0;
      this.canEmpty[i] = emptyWays > 0 ? 1 : 0;
      const both = fillWays + emptyWays;
      this.fillShare[i] = both > 0 ? fillWays / both : 0;
      if (this.canFill[i] === 0 && this.canEmpty[i] === 0) return false;
    }
    return true;
  }
}

// ---------- propagation over the whole grid ----------
//
// A Solver owns one puzzle's working state. propagate() re-analyses only the
// rows and columns touched since the last pass (a dirty-line queue), forcing
// every cell that all placements of its row or its column agree on. It stops
// at a fixed point, at a contradiction, or when the work budget runs out.

interface Work {
  used: number;
  cap: number;
}

interface LineInfo {
  clue: number[];
  runBase: number[];
  states: number;
}

// The automaton layout of one clue: gap[j] sits at index j (0..k); block j's
// run states follow at runBase[j] + (r - 1) for r = 1..len_j.
function lineLayout(clue: number[]): LineInfo {
  const runBase: number[] = new Array(clue.length);
  let states = clue.length + 1;
  for (let j = 0; j < clue.length; j++) {
    runBase[j] = states;
    states += clue[j]!;
  }
  return { clue, runBase, states };
}

class Solver {
  p: Puzzle;
  dp: LineDp;
  grid: Int8Array;
  unknowns: number;
  rowInfo: LineInfo[];
  colInfo: LineInfo[];
  wfBuf: Float64Array;

  constructor(p: Puzzle) {
    this.p = p;
    const maxLen = Math.max(p.w, p.h);
    this.rowInfo = p.rowClues.map(lineLayout);
    this.colInfo = p.colClues.map(lineLayout);
    let maxStates = maxLen + 2;
    for (const info of [...this.rowInfo, ...this.colInfo]) {
      if (info.states > maxStates) maxStates = info.states;
    }
    this.dp = new LineDp(maxLen, maxStates);
    this.wfBuf = new Float64Array(maxLen);
    this.grid = new Int8Array(p.w * p.h);
    this.unknowns = p.w * p.h;
  }

  cloneGrid(): Int8Array {
    return this.grid.slice();
  }

  setGrid(g: Int8Array): void {
    this.grid = g;
    let n = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) n++;
    this.unknowns = n;
  }

  // Propagate from the given dirty rows/columns (all of them when omitted).
  // Returns "solved" | "stuck" | "contradiction" | "budget".
  propagate(
    work: Work,
    dirtyRows?: Uint8Array,
    dirtyCols?: Uint8Array,
  ): string {
    const { w, h } = this.p;
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const inRow = new Uint8Array(h);
    const inCol = new Uint8Array(w);
    for (let y = 0; y < h; y++)
      if (!dirtyRows || dirtyRows[y]) {
        rowQ.push(y);
        inRow[y] = 1;
      }
    for (let x = 0; x < w; x++)
      if (!dirtyCols || dirtyCols[x]) {
        colQ.push(x);
        inCol[x] = 1;
      }
    const buf = this.dp.lineBuf;
    let head = 0;
    // Rows and columns share one loop; process rows first each round so the
    // order (and therefore the result) is fixed.
    while (head < rowQ.length || colQ.length > 0) {
      while (head < rowQ.length) {
        const y = rowQ[head++]!;
        inRow[y] = 0;
        if (++work.used > work.cap) return "budget";
        for (let x = 0; x < w; x++) buf[x] = this.grid[y * w + x]!;
        const ri = this.rowInfo[y]!;
        if (!this.dp.run(buf.subarray(0, w), ri.clue, ri.runBase, ri.states, null, null)) {
          return "contradiction";
        }
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          const cur = this.grid[i]!;
          if (cur !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (this.dp.canFill[x] === 1 && this.dp.canEmpty[x] === 0) v = FILLED;
          else if (this.dp.canEmpty[x] === 1 && this.dp.canFill[x] === 0)
            v = EMPTY;
          if (v !== UNKNOWN) {
            this.grid[i] = v;
            this.unknowns--;
            if (!inCol[x]) {
              colQ.push(x);
              inCol[x] = 1;
            }
          }
        }
      }
      if (colQ.length > 0) {
        const x = colQ.shift()!;
        inCol[x] = 0;
        if (++work.used > work.cap) return "budget";
        for (let y = 0; y < h; y++) buf[y] = this.grid[y * w + x]!;
        const ci = this.colInfo[x]!;
        if (!this.dp.run(buf.subarray(0, h), ci.clue, ci.runBase, ci.states, null, null)) {
          return "contradiction";
        }
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          const cur = this.grid[i]!;
          if (cur !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (this.dp.canFill[y] === 1 && this.dp.canEmpty[y] === 0) v = FILLED;
          else if (this.dp.canEmpty[y] === 1 && this.dp.canFill[y] === 0)
            v = EMPTY;
          if (v !== UNKNOWN) {
            this.grid[i] = v;
            this.unknowns--;
            if (!inRow[y]) {
              rowQ.push(y);
              inRow[y] = 1;
            }
          }
        }
      }
    }
    if (this.unknowns === 0) {
      return this.verify() ? "solved" : "contradiction";
    }
    return "stuck";
  }

  verify(): boolean {
    const { w, h } = this.p;
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    const line = new Int8Array(Math.max(w, h));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) line[x] = this.grid[y * w + x]!;
      if (!same(clueOf(line.subarray(0, w)), this.p.rowClues[y]!)) return false;
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) line[y] = this.grid[y * w + x]!;
      if (!same(clueOf(line.subarray(0, h)), this.p.colClues[x]!)) return false;
    }
    return true;
  }

  // Beliefs by belief propagation over the line factors. Each row pass runs
  // the counting DP with the column messages as per-cell weights (and vice
  // versa), so a line's placements are counted in proportion to how well they
  // agree with the crossing lines; the two messages of a cell combine in odds
  // form. Iterated with damping until the beliefs settle. Returns per-cell
  // fill probabilities, or null on contradiction / budget exhaustion.
  beliefs(work: Work, iters: number, dampNew = 0.7): Float64Array | null {
    const { w, h } = this.p;
    const n = w * h;
    const rowMsg = new Float64Array(n).fill(0.5);
    const colMsg = new Float64Array(n).fill(0.5);
    const out = new Float64Array(n).fill(0.5);
    const buf = this.dp.lineBuf;
    const wf = this.wfBuf;
    const odds = (p: number): number => {
      const c = Math.min(0.99, Math.max(0.01, p));
      return c / (1 - c);
    };
    // The message a line sends about a cell must not reuse that cell's own
    // incoming message (it would count the same evidence twice and sharpen
    // spuriously). The weighted DP's fill share includes the cell's weight
    // once, so dividing it back out gives the cavity message.
    const cavity = (share: number, wgt: number): number => {
      if (share <= 0) return 0;
      if (share >= 1) return 1;
      const f = share / wgt;
      return f / (f + (1 - share));
    };
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < h; y++) {
        if (++work.used > work.cap) return null;
        for (let x = 0; x < w; x++) {
          buf[x] = this.grid[y * w + x]!;
          wf[x] = odds(colMsg[y * w + x]!);
        }
        const ri = this.rowInfo[y]!;
        if (!this.dp.run(buf.subarray(0, w), ri.clue, ri.runBase, ri.states, wf, null)) return null;
        for (let x = 0; x < w; x++) {
          rowMsg[y * w + x] = cavity(this.dp.fillShare[x]!, wf[x]!);
        }
      }
      for (let x = 0; x < w; x++) {
        if (++work.used > work.cap) return null;
        for (let y = 0; y < h; y++) {
          buf[y] = this.grid[y * w + x]!;
          wf[y] = odds(rowMsg[y * w + x]!);
        }
        const ci = this.colInfo[x]!;
        if (!this.dp.run(buf.subarray(0, h), ci.clue, ci.runBase, ci.states, wf, null)) return null;
        for (let y = 0; y < h; y++) {
          colMsg[y * w + x] = cavity(this.dp.fillShare[y]!, wf[y]!);
        }
      }
      let delta = 0;
      for (let i = 0; i < n; i++) {
        if (this.grid[i] === FILLED) {
          out[i] = 1;
          continue;
        }
        if (this.grid[i] === EMPTY) {
          out[i] = 0;
          continue;
        }
        const o = odds(rowMsg[i]!) * odds(colMsg[i]!);
        const p = o / (1 + o);
        // Light damping steadies the iteration.
        const prev = out[i]!;
        const np = (1 - dampNew) * prev + dampNew * p;
        out[i] = np;
        const d = Math.abs(np - prev);
        if (d > delta) delta = d;
      }
      if (it >= 2 && delta < 0.01) break;
    }
    return out;
  }
}

// ---------- probing ----------
//
// Try both values of an unknown cell on copies of the grid. A value whose copy
// contradicts is impossible; the cells both surviving copies agree on are
// forced. Returns "solved" | "stuck" | "contradiction" | "budget"; the solver's
// grid is updated in place with everything the round proves.

function trialGrid(
  s: Solver,
  base: Int8Array,
  cell: number,
  value: number,
  work: Work,
): { grid: Int8Array; status: string } {
  const g = base.slice();
  g[cell] = value;
  const dr = new Uint8Array(s.p.h);
  const dc = new Uint8Array(s.p.w);
  dr[(cell / s.p.w) | 0] = 1;
  dc[cell % s.p.w] = 1;
  const keep = s.grid;
  s.grid = g;
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) n++;
  s.unknowns = n;
  const status = s.propagate(work, dr, dc);
  const out = { grid: s.grid, status };
  s.grid = keep;
  let m = 0;
  for (let i = 0; i < keep.length; i++) if (keep[i] === UNKNOWN) m++;
  s.unknowns = m;
  return out;
}

function probeRound(
  s: Solver,
  work: Work,
  maxCells: number,
): string {
  // Full probing passes until a pass changes nothing. Cells are tried in a
  // fixed order (index order); a value whose trial contradicts is ruled out
  // and the surviving trial's grid is adopted on the spot, and the cells two
  // surviving trials agree on are merged in — both effects compound within
  // the pass, which is what makes probing strong on these puzzles.
  void maxCells;
  for (let pass = 0; pass < 60; pass++) {
    let moved = false;
    for (let cell = 0; cell < s.grid.length; cell++) {
      if (s.grid[cell] !== UNKNOWN) continue;
      if (work.used > work.cap) return "budget";
      const a = trialGrid(s, s.grid, cell, FILLED, work);
      if (a.status === "solved") {
        s.setGrid(a.grid);
        return "solved";
      }
      if (a.status === "budget") return "budget";
      const b = trialGrid(s, s.grid, cell, EMPTY, work);
      if (b.status === "budget") return "budget";
      if (b.status === "solved" && a.status === "contradiction") {
        s.setGrid(b.grid);
        return "solved";
      }
      if (a.status === "contradiction" && b.status === "contradiction") {
        return "contradiction";
      }
      if (a.status === "contradiction") {
        s.setGrid(b.grid);
        moved = true;
        continue;
      }
      if (b.status === "contradiction") {
        s.setGrid(a.grid);
        moved = true;
        continue;
      }
      // Neither side contradicts: merge cells both trials settle alike.
      let changed = false;
      for (let i = 0; i < s.grid.length; i++) {
        if (
          s.grid[i] === UNKNOWN &&
          a.grid[i] !== UNKNOWN &&
          a.grid[i] === b.grid[i]
        ) {
          s.grid[i] = a.grid[i]!;
          changed = true;
        }
      }
      if (changed) {
        s.setGrid(s.grid);
        const r = s.propagate(work);
        if (r !== "stuck") return r;
        moved = true;
      }
    }
    if (!moved) break;
  }
  return s.unknowns === 0 ? "solved" : "stuck";
}

// ---------- decimation search guided by beliefs ----------
//
// At every node: propagate exactly, then ask belief propagation for per-cell
// fill probabilities. Cells BP is nearly certain about are fixed as a batch
// (decimation) — on the random large puzzles this collapses most of the grid
// in a handful of rounds. If a batch leads to a contradiction the search falls
// back to ordinary single-cell branching at the same node, beliefs ordering
// both the cell and the value, so the search stays complete: the batch is a
// fast path, never a commitment. When no cell is confident, probing (exact
// both-ways trials on the most constrained cells) runs before branching.

interface SearchCfg {
  probeCells: number; // retained for signature compatibility; probing is full
}

function search(
  s: Solver,
  work: Work,
  cfg: SearchCfg,
  depth: number,
): string {
  void cfg;
  void depth;
  const st = s.propagate(work);
  if (st !== "stuck") return st;
  const pr = probeRound(s, work, 0);
  if (pr !== "stuck") return pr;
  // Branch on the first unknown cell of the line (row or column) with the
  // fewest unknowns left — the most constrained line decides first.
  const { w, h } = s.p;
  let cell = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (s.grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      cell = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (s.grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      cell = first;
    }
  }
  if (cell < 0) return s.verify() ? "solved" : "contradiction";
  const base = s.cloneGrid();
  for (const v of [FILLED, EMPTY]) {
    if (work.used > work.cap) return "budget";
    const g = base.slice();
    g[cell] = v;
    s.setGrid(g);
    const r = search(s, work, cfg, depth + 1);
    if (r === "solved") return "solved";
    if (r === "budget") {
      s.setGrid(base);
      return "budget";
    }
  }
  s.setGrid(base);
  return "contradiction";
}

// ---------- decimation: fix BP's most confident cells in tranches ----------
//
// Belief propagation is nearly certain about most cells of these random
// puzzles — and wrong about a few. So decimation commits only a tranche of
// the most confident cells at a time: a tranche that propagates cleanly is
// kept and the tranche grows; a tranche that contradicts is rolled back and
// halved. At tranche size 1 a contradiction is a proof: the cell's believed
// value is impossible, so the opposite value is forced for good. If beliefs
// ever run dry (no confident cell left), decimation stops and the complete
// search below takes over on the grid decimation reached.

interface RoundSnapshot {
  grid: Int8Array; // the grid before the round
  cells: number[]; // the cells the round committed
  values: number[]; // the values it committed them to
}

function decimate(
  s: Solver,
  work: Work,
  bpIters: number,
  thresholds: number[] = [0.998, 0.99, 0.98, 0.95, 0.9],
  snapshots?: RoundSnapshot[],
  damp = 0.7,
): string {
  // Each round: propagate, ask BP for beliefs, commit every cell BP is
  // confident about (strictest non-empty threshold first), propagate again.
  // Conditioning on the committed cells collapses BP's solution mixture, so
  // a few rounds settle nearly the whole grid. If a round contradicts, the
  // pre-round grid is restored and decimation stops — the exact search then
  // works from that consistent state. If BP runs dry (nothing confident),
  // decimation also stops and leaves the residual core to the search.
  let st = s.propagate(work);
  if (st !== "stuck") return st;
  for (let round = 0; round < 200; round++) {
    const belief = s.beliefs(work, bpIters, damp);
    if (belief === null) {
      return work.used > work.cap ? "budget" : "contradiction";
    }
    let fixed = 0;
    for (const th of thresholds) {
      let n = 0;
      for (let i = 0; i < s.grid.length; i++) {
        if (
          s.grid[i] === UNKNOWN &&
          Math.abs(belief[i]! - 0.5) * 2 >= th
        ) {
          n++;
        }
      }
      if (n > 0) {
        const snapshot = s.cloneGrid();
        // In the tail (few unknowns left) commit only the most confident
        // handful of cells: small rounds are less likely to smuggle in a
        // wrong cell, and a wrong one is cheaper to locate and flip.
        let chosen: number[] = [];
        for (let i = 0; i < s.grid.length; i++) {
          if (
            s.grid[i] === UNKNOWN &&
            Math.abs(belief[i]! - 0.5) * 2 >= th
          ) {
            chosen.push(i);
          }
        }
        // In the tail (few unknowns left) commit only the most confident
        // handful of cells: small rounds are less likely to smuggle in a
        // wrong cell, and a wrong one is cheaper to locate and flip.
        const capCells = s.unknowns <= 900 ? 48 : Infinity;
        if (chosen.length > capCells) {
          chosen.sort((a, b) => {
            const ca = Math.abs(belief[a]! - 0.5);
            const cb = Math.abs(belief[b]! - 0.5);
            return cb - ca || a - b;
          });
          chosen = chosen.slice(0, capCells);
        }
        const committed: number[] = [];
        const committedValues: number[] = [];
        for (const i of chosen) {
          const v = belief[i]! >= 0.5 ? FILLED : EMPTY;
          s.grid[i] = v;
          committed.push(i);
          committedValues.push(v);
          fixed++;
        }
        s.setGrid(s.grid);
        // Record the round before its outcome is known: a round whose
        // propagation contradicts is a decision the repair loop can flip,
        // exactly like a round that merely turns out wrong later.
        if (snapshots) {
          snapshots.push({
            grid: snapshot,
            cells: committed,
            values: committedValues,
          });
        }
        st = s.propagate(work);
        if (st === "contradiction") {
          s.setGrid(snapshot);
          return "stuck";
        }
        if (st !== "stuck") return st;
        break;
      }
    }
    if (fixed === 0) return "stuck";
  }
  return "stuck";
}

// ---------- halving decimation (v3) ----------
//
// The v2 decimation aborts a whole puzzle when one tranche's propagation
// contradicts (the pre-round grid is restored and decimation stops), which
// on the hard large draws wastes every config: several end at the empty
// grid, and the rest carry poison the repair loop cannot locate. The
// halving variant instead rolls a contradicting tranche back and retries
// its most confident half; a single cell whose believed value contradicts
// is flipped on the spot (that value is proven impossible in this context),
// and only when both values of a cell contradict — proof the error sits in
// an earlier round — does decimation stop, keeping the last consistent
// grid for the search phases. Rounds therefore never abort early, end
// states are far smaller (a few hundred unknowns instead of thousands),
// and their refutations, when they are poisoned, come back almost free.

function decimateH(
  s: Solver,
  work: Work,
  bpIters: number,
  damp: number,
): string {
  let st = s.propagate(work);
  if (st !== "stuck") return st;
  const thresholds = [0.998, 0.99, 0.98, 0.95, 0.9];
  for (let round = 0; round < 400; round++) {
    const belief = s.beliefs(work, bpIters, damp);
    if (belief === null) {
      return work.used > work.cap ? "budget" : "contradiction";
    }
    let chosen: number[] | null = null;
    for (const th of thresholds) {
      const cand: number[] = [];
      for (let i = 0; i < s.grid.length; i++) {
        if (s.grid[i] === UNKNOWN && Math.abs(belief[i]! - 0.5) * 2 >= th) {
          cand.push(i);
        }
      }
      if (cand.length > 0) {
        cand.sort(
          (a, b) =>
            Math.abs(belief[b]! - 0.5) - Math.abs(belief[a]! - 0.5) || a - b,
        );
        chosen = cand;
        break;
      }
    }
    if (!chosen) return "stuck";
    if (s.unknowns <= 900 && chosen.length > 48) chosen = chosen.slice(0, 48);
    let tranche = chosen;
    let progressed = false;
    while (tranche.length > 0) {
      const snapshot = s.cloneGrid();
      for (const i of tranche) s.grid[i] = belief[i]! >= 0.5 ? FILLED : EMPTY;
      s.setGrid(s.grid);
      st = s.propagate(work);
      if (st === "solved") return "solved";
      if (st === "budget") return "budget";
      if (st === "contradiction") {
        s.setGrid(snapshot);
        if (tranche.length === 1) {
          const cell = tranche[0]!;
          s.grid[cell] = belief[cell]! >= 0.5 ? EMPTY : FILLED;
          s.setGrid(s.grid);
          st = s.propagate(work);
          if (st === "solved") return "solved";
          if (st === "contradiction") {
            // Both values contradict: an earlier round holds the error.
            s.setGrid(snapshot);
            return "stuck";
          }
          if (st === "budget") return "budget";
          progressed = true;
          break;
        }
        tranche = tranche.slice(0, Math.ceil(tranche.length / 2));
        continue;
      }
      progressed = true;
      break;
    }
    if (!progressed) return "stuck";
  }
  return "stuck";
}

// Decimation + exact search, with repair: if the exact search proves the
// decimated state unsatisfiable, some committed round contained an error.
// Roll back to the most recent round, flip its least confident committed
// cell (the likeliest error), and run the pipeline again from there.
function solveLegacy(
  s: Solver,
  work: Work,
  bpIters: number,
  cfg: SearchCfg,
): string {
  // Several BP configurations, tried in a fixed order on fresh grids: a
  // decimation path that poisons itself under one damping often stays clean
  // under another. Inside a configuration, decimation rounds are repaired by
  // rolling back to the most recent round and flipping its least confident
  // committed cell; the exact search only runs on small residuals, where it
  // is strong, instead of burning the budget on a near-empty grid.
  const configs = [
    { damp: 0.7, iters: bpIters },
    { damp: 0.5, iters: bpIters },
    { damp: 0.85, iters: bpIters + 8 },
  ];
  // v2 restructure: race the decimation phase of every config first
  // (10–50k work each — cheap), then spend the search + repair budget on
  // the states in order of fewest unknowns. In v1 the phases were
  // interleaved per config, and one config's repair churn (a single
  // attempt measured at +104k work, with the residual growing) could
  // spend the whole cap before the winning damping ever ran: alpha's
  // i010 is won by the third config (80 unknowns vs 308/361), which v1
  // never reached. Ties in the race keep config order, so a puzzle whose
  // configs all decimate alike (practice i008: 152/152/155) follows the
  // same path v1 took. Repair attempts are capped at 12 per state (the
  // observed winning run needed 4) so a hopeless state cannot eat the
  // budget the next state needs.
  interface RacedState {
    conf: { damp: number; iters: number };
    snapshots: RoundSnapshot[];
    grid: Int8Array;
    unknowns: number;
  }
  const raced: RacedState[] = [];
  for (const conf of configs) {
    if (work.used > work.cap) break;
    s.setGrid(new Int8Array(s.p.w * s.p.h));
    const snapshots: RoundSnapshot[] = [];
    const r0 = decimate(s, work, conf.iters, undefined, snapshots, conf.damp);
    if (r0 === "solved") return "solved";
    raced.push({
      conf,
      snapshots,
      grid: s.cloneGrid(),
      unknowns: s.unknowns,
    });
    // A small residual is already a winning state: stop the race here so
    // the shared set budget is not spent re-decimating a puzzle that is
    // effectively decided (practice i008's first config leaves 152).
    if (s.unknowns <= 180) break;
  }
  raced.sort((a, b) => a.unknowns - b.unknowns);
  let lastGrid: Int8Array | null = null;
  let lastUnknowns = Infinity;
  for (const state of raced) {
    if (work.used > work.cap) break;
    const conf = state.conf;
    const snapshots = state.snapshots;
    s.setGrid(state.grid);
    let r = "stuck";
    for (let attempt = 0; attempt < 12; attempt++) {
      if (r === "solved") return "solved";
      if (r === "budget" || work.used > work.cap) {
        if (s.unknowns < lastUnknowns) {
          lastUnknowns = s.unknowns;
          lastGrid = s.cloneGrid();
        }
        r = "budget";
        break;
      }
      if (s.unknowns <= 700) {
        r = search(s, work, cfg, 0);
        if (r === "solved") return "solved";
        if (r === "budget") break;
        // "contradiction" (or a dry stuck): fall through to repair.
      }
      // Repair. The decimated state is unsatisfiable, so some round
      // committed a wrong cell. Cheap refutation tests on the states after
      // the last few rounds locate the earliest poisoned round we can see;
      // flip that round's least confident committed cell and re-decimate
      // from just before it. (If no tested state refutes, the poison is in
      // the final round, which is flipped the same way.)
      let repaired = false;
      if (snapshots.length > 0) {
        const finalGrid = s.cloneGrid();
        let poisonRound = snapshots.length - 1;
        for (
          let j = snapshots.length - 2;
          j >= Math.max(0, snapshots.length - 4);
          j--
        ) {
          if (work.used > work.cap) break;
          const testCap = Math.min(12000, work.cap - work.used);
          if (testCap <= 0) break;
          const sub: Work = { used: 0, cap: testCap };
          s.setGrid(snapshots[j + 1]!.grid.slice());
          const tr = search(s, sub, cfg, 0);
          work.used += sub.used;
          if (tr === "solved") return "solved";
          if (tr === "contradiction") {
            poisonRound = j;
            break;
          }
          poisonRound = j + 1;
          if (j === snapshots.length - 2) break;
        }
        s.setGrid(finalGrid);
        // Flip the least confident committed cell of the poisoned round.
        while (!repaired && poisonRound >= 0) {
          const snap = snapshots[poisonRound]!;
          s.setGrid(snap.grid);
          const belief = s.beliefs(work, conf.iters, conf.damp);
          if (belief === null) {
            if (work.used > work.cap) break;
            poisonRound--;
            continue;
          }
          let cell = -1;
          let worst = Infinity;
          for (const i of snap.cells) {
            const c = Math.abs(belief[i]! - 0.5);
            if (c < worst) {
              worst = c;
              cell = i;
            }
          }
          if (cell < 0) {
            poisonRound--;
            continue;
          }
          const was = snap.values[snap.cells.indexOf(cell)]!;
          s.grid[cell] = was === FILLED ? EMPTY : FILLED;
          s.setGrid(s.grid);
          const st = s.propagate(work);
          if (st === "contradiction") {
            poisonRound--;
            continue;
          }
          if (st === "solved") return "solved";
          if (st === "budget") {
            r = "budget";
            break;
          }
          snapshots.length = poisonRound;
          repaired = true;
        }
      }
      if (r === "budget" || work.used > work.cap) break;
      if (!repaired) break;
      r = decimate(s, work, conf.iters, undefined, snapshots, conf.damp);
    }
    if (s.unknowns < lastUnknowns) {
      lastUnknowns = s.unknowns;
      lastGrid = s.cloneGrid();
    }
    if (r === "solved") return "solved";
  }
  if (lastGrid && lastUnknowns < s.unknowns) s.setGrid(lastGrid);
  return work.used > work.cap ? "budget" : "stuck";
}

// All sizes use the v1 pipeline (solveLegacy) with the v2 restructure
// inside it: decimation raced across configs, search + repair spent on
// the best residual first, repair attempts capped per state.
function solveBig(
  s: Solver,
  work: Work,
  bpIters: number,
  cfg: SearchCfg,
): string {
  return solveLegacy(s, work, bpIters, cfg);
}

// ---------- v3 large-puzzle phase: halving-decimation race + screening ----------
//
// On the hard large draws the v2 pipeline solves nothing: its decimation
// either aborts at the empty grid or ends poisoned, and repair cannot
// locate the poison (measured: it sits in the first rounds, spread over
// dozens of commits and their propagation fallout). The v3 phase races
// halving decimation over five BP dampings; each end state is screened by
// a cheap probing search (poisoned states refute in a few hundred units
// after halving, so screens are nearly free), refuted states are dropped,
// and the surviving candidates get full solve attempts, fewest unknowns
// first. Measured on the seven validation sets this phase alone solves
// every large the v2 pipeline solves except practice i008 (which the v2
// fallback below still wins) plus three larges v2 never solved. The race
// stops once 230k work is spent so a hopeless puzzle cannot eat the set's
// v3 pool; attempts are capped (210k for the best candidate, 80k for the
// rest, 440k for the whole phase) for the same reason. All limits are
// work counters, never clocks.

function solveLargeV3(s: Solver, work: Work, cfg: SearchCfg): string {
  const configs = [
    { damp: 0.85, iters: 28 },
    { damp: 0.8, iters: 20 },
    { damp: 0.7, iters: 20 },
    { damp: 0.5, iters: 20 },
    { damp: 0.9, iters: 20 },
  ];
  interface Cand {
    grid: Int8Array;
    unknowns: number;
  }
  const cands: Cand[] = [];
  let bestGrid: Int8Array | null = null;
  let bestUnknowns = Infinity;
  for (const conf of configs) {
    if (work.used > work.cap) break;
    if (work.used > 230000 && cands.length > 0) break;
    s.setGrid(new Int8Array(s.p.w * s.p.h));
    const r = decimateH(s, work, conf.iters, conf.damp);
    if (r === "solved") return "solved";
    if (s.unknowns < bestUnknowns) {
      bestUnknowns = s.unknowns;
      bestGrid = s.cloneGrid();
    }
    if (r === "budget" || work.used > work.cap) break;
    const stateGrid = s.cloneGrid();
    const stateUnknowns = s.unknowns;
    const sub: Work = {
      used: 0,
      cap: Math.min(30000, work.cap - work.used),
    };
    if (sub.cap <= 0) break;
    const sr = search(s, sub, cfg, 0);
    work.used += sub.used;
    if (sr === "solved") return "solved";
    if (sr === "contradiction") continue;
    cands.push({ grid: stateGrid, unknowns: stateUnknowns });
    if (stateUnknowns <= 180) break;
  }
  cands.sort((a, b) => a.unknowns - b.unknowns);
  let attempt = 0;
  for (const c of cands) {
    if (work.used > work.cap) break;
    s.setGrid(c.grid.slice());
    const sub: Work = {
      used: 0,
      cap: Math.min(attempt === 0 ? 210000 : 80000, work.cap - work.used),
    };
    if (sub.cap <= 0) break;
    attempt++;
    const sr = search(s, sub, cfg, 0);
    work.used += sub.used;
    if (sr === "solved") return "solved";
    if (s.unknowns < bestUnknowns) {
      bestUnknowns = s.unknowns;
      bestGrid = s.cloneGrid();
    }
  }
  if (bestGrid && bestUnknowns < s.unknowns) s.setGrid(bestGrid);
  return work.used > work.cap ? "budget" : "stuck";
}

// (Earlier v2 drafts tried a belief-guided backtracking search with BP
// recomputed at every node, per-config budget slices, and a probing-free
// DFS pre-step; each regressed practice or blew the wall budget — see
// BUILD-REPORT-V2. The surviving v2 change is the decimation race +
// best-state-first budget spend inside solveLegacy.)

// ---------- per-puzzle driver ----------

function solvePuzzle(p: Puzzle, capLimit: number): { grid: Int8Array; used: number } {
  const s = new Solver(p);
  const cells = p.w * p.h;
  // Work caps scale with grid size; they are counters, never clocks. The
  // caller also passes a share of the whole set's budget, so a pathological
  // set degrades to best-effort answers instead of one long timeout.
  const tierCap =
    cells <= 900 ? 40000 : cells <= 2500 ? 200000 : 240000;
  const cap = Math.min(tierCap, capLimit);
  const work: Work = { used: 0, cap };
  const cfg: SearchCfg = { probeCells: 0 };
  let r: string;
  if (cells <= 900) {
    // Small puzzles: propagation plus probing search is already decisive.
    r = search(s, work, cfg, 0);
  } else if (cells <= 2500) {
    r = solveBig(s, work, 16, cfg);
  } else {
    // Large puzzles: the v3 phase first (its own work pool, kept apart
    // from the shared set budget below), then the v2 pipeline as fallback
    // with the standard large tier budget — it still wins the repair-
    // friendly draws (practice i008) that the v3 phase leaves behind.
    const w3: Work = {
      used: 0,
      cap: Math.min(440000, Math.max(20000, v3PoolLeft)),
    };
    r = solveLargeV3(s, w3, cfg);
    v3PoolLeft -= w3.used;
    if (r !== "solved" && s.unknowns <= 350) {
      // The v2 repair loop only wins on small residuals (its observed
      // wins leave 80–360 unknowns); on a larger v3 residual it has never
      // won and would only burn the wall budget, so it is skipped there.
      const v3Grid = s.cloneGrid();
      const v3Unknowns = s.unknowns;
      r = solveLegacy(s, work, 20, cfg);
      if (r !== "solved" && v3Unknowns < s.unknowns) s.setGrid(v3Grid);
    }
  }
  if (r !== "solved") {
    // Best effort: propagate once more from scratch and keep whatever is
    // forced; the answer stays format-valid even when the search ran out.
    const fresh = new Solver(p);
    const w2: Work = { used: 0, cap: 100000 };
    fresh.propagate(w2);
    if (s.unknowns <= fresh.unknowns) return { grid: s.grid, used: work.used };
    return { grid: fresh.grid, used: work.used };
  }
  return { grid: s.grid, used: work.used };
}

// ---------- main ----------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// One work budget for the whole set (see solvePuzzle): puzzles are solved in
// order and each draws down the shared counter, deterministically.
let setBudgetLeft = 430000;

// A separate pool for the v3 large-puzzle phase, so its extra spend on the
// hard draws cannot starve the v2 budgets the other tiers rely on. Sized
// from the validation sets: the phase's total spend there was ~0.6–0.9M
// on the hardest sets and ~0.25M on typical ones.
let v3PoolLeft = 900000;

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8");
  const puzzle = parsePuzzle(text);
  const { grid, used } = solvePuzzle(puzzle, Math.max(20000, setBudgetLeft));
  setBudgetLeft -= used;
  const rows: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = "";
    for (let x = 0; x < puzzle.w; x++) {
      row += grid[y * puzzle.w + x] === FILLED ? "#" : ".";
    }
    rows.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), rows.join("\n") + "\n");
}


