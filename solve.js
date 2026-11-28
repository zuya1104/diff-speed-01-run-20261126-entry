// Fast exact drop-in for makefun-diff 1.0.0: run(input) returns exactly
// makefun-diff 1.0.0's patch of { old, new }, as one string, but faster.
// Same rule, same tie-break: lines cut after every '\n'; common prefix,
// then common suffix; between them Myers's greedy search that keeps, on
// each diagonal, the path furthest into the old text, deletion winning a
// tie, never moving past either text's end, following every run of equal
// lines as far as it goes; the first path to reach both ends is the script.
// The patch groups change runs into hunks with 3 kept lines of context,
// two runs at most 6 kept lines apart sharing a hunk.
//
// Speed comes from interning every line to a small integer (one Map lookup
// per line, integer compares in the hot loops) and from running Myers on
// typed arrays with a flat triangular trace, instead of the reference's
// per-step path objects and linked lists.

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  return diffPatch(input.old, input.new);
}

/**
 * The edit runs of the middle slices aIds[aLo .. aLo+Np) into
 * bIds[bLo .. bLo+Mp), as [kinds, counts] in forward order, kinds 0/1/2.
 * Exact forward greedy Myers with the reference's tie-break, plus a full
 * V trace so the path is walked back from the end.
 */

// One scratch trace buffer reused across calls. It holds no answers, only
// the search's working trace, rewritten from level 0 on every call; reusing
// it keeps the multi-megabyte trace out of the garbage collector's way.
let vPool = new Int32Array(1 << 24);
let vPoolCap = 1 << 24;

function myersRuns(aIds, bIds, aLo, bLo, Np, Mp) {
  // V trace: level d occupies indices [d*d, d*d + 2d]; -1 means unreachable.
  let V = vPool;
  let cap = vPoolCap;
  const ensure = (need) => {
    if (need <= cap) return;
    let nc = cap;
    while (nc < need) nc *= 2;
    const nV = new Int32Array(nc);
    nV.set(V);
    V = nV;
    cap = nc;
    vPool = V;
    vPoolCap = cap;
  };
  // Zero-copy views of the middle slices, so the hot loops index from 0.
  const aSub = aIds.subarray(aLo, aLo + Np);
  const bSub = bIds.subarray(bLo, bLo + Mp);

  // d = 0: the snake from the first lines.
  let x = 0;
  let y = 0;
  while (x < Np && y < Mp && aSub[x] === bSub[y]) {
    x++;
    y++;
  }
  V[0] = x;
  let D = 0;
  if (x !== Np || y !== Mp) {
    outer: for (let d = 1; d <= Np + Mp; d++) {
      ensure((d + 1) * (d + 1));
      const base = d * d;
      const co = base + d; // V[co + k] is level d, diagonal k
      const prev = (d - 1) * (d - 1);
      const po = prev + (d - 1); // V[po + k] is level d-1, diagonal k
      // Diagonals two at a time (k, k+2): both read only level d-1 and
      // write distinct slots, so the pair is independent; unrolling halves
      // the loop overhead and gives the compiler more to schedule.
      let iDel = po - d - 1; // V index of level d-1, diagonal k-1
      let iW = co - d; // V index of level d, diagonal k
      for (let k = -d; k <= d; k += 4, iDel += 4, iW += 4) {
        // --- diagonal k ---
        let xd = -1;
        if (k >= 2 - d) {
          const xp = V[iDel];
          if (xp >= 0 && xp < Np) xd = xp + 1;
        }
        let xi = -1;
        if (k <= d - 2) {
          const xp = V[iDel + 2];
          if (xp >= 0 && xp - k <= Mp) xi = xp;
        }
        // Deletion wins ties (and either candidate alone wins); -1 loses.
        let xx = xd >= xi ? xd : xi;
        if (xx >= 0) {
          let yy = xx - k;
          while (xx < Np && yy < Mp && aSub[xx] === bSub[yy]) {
            xx++;
            yy++;
          }
          V[iW] = xx;
          if (xx === Np && yy === Mp) {
            D = d;
            break outer;
          }
        } else {
          V[iW] = -1;
        }
        // --- diagonal k+2 (unless k was the last one) ---
        if (k + 2 > d) break;
        const k2 = k + 2;
        let xd2 = -1;
        if (k2 >= 2 - d) {
          const xp = V[iDel + 2];
          if (xp >= 0 && xp < Np) xd2 = xp + 1;
        }
        let xi2 = -1;
        if (k2 <= d - 2) {
          const xp = V[iDel + 4];
          if (xp >= 0 && xp - k2 <= Mp) xi2 = xp;
        }
        let xx2 = xd2 >= xi2 ? xd2 : xi2;
        if (xx2 >= 0) {
          let yy2 = xx2 - k2;
          while (xx2 < Np && yy2 < Mp && aSub[xx2] === bSub[yy2]) {
            xx2++;
            yy2++;
          }
          V[iW + 2] = xx2;
          if (xx2 === Np && yy2 === Mp) {
            D = d;
            break outer;
          }
        } else {
          V[iW + 2] = -1;
        }
      }
    }
  }

  // Walk the winning path back from (Np, Mp), collecting runs in reverse.
  // The snake length at each level comes from the trace itself (the
  // pre-snake point the forward move started from), never from walking
  // back while lines are equal: a previous snake can stop at a text's end
  // with equal lines just before it, and walking back would overrun it.
  const rk = [];
  const rc = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const n = rk.length;
    if (n > 0 && rk[n - 1] === kind) rc[n - 1] += count;
    else {
      rk.push(kind);
      rc.push(count);
    }
  };
  let cx = Np;
  let cy = Mp;
  let ck = Np - Mp;
  for (let d = D; d >= 1; d--) {
    // The edit at level d, decided exactly as the forward search did.
    const prev = (d - 1) * (d - 1);
    const po = prev + (d - 1);
    let del = false;
    let preX = -1;
    if (ck >= 2 - d) {
      const xp = V[po + ck - 1];
      if (xp >= 0 && xp < Np) {
        let ins = -1;
        if (ck <= d - 2) {
          const xq = V[po + ck + 1];
          if (xq >= 0 && xq - ck <= Mp) ins = xq;
        }
        if (ins < 0 || xp + 1 >= ins) {
          del = true;
          preX = xp + 1;
        }
      }
    }
    if (!del) {
      preX = V[po + ck + 1];
    }
    // The snake at level d ran from (preX, preX - ck) to (cx, cy).
    pushRun(KEEP, cx - preX);
    if (del) {
      pushRun(DELETE, 1);
      cx = preX - 1;
      cy = preX - ck;
      ck--;
    } else {
      pushRun(INSERT, 1);
      cx = preX;
      cy = preX - ck - 1;
      ck++;
    }
  }
  // The d = 0 snake ran from (0, 0) to (cx, cy).
  pushRun(KEEP, cx);

  // Reverse the runs into forward order.
  const n = rk.length;
  const kinds = new Array(n);
  const counts = new Array(n);
  for (let i = 0, j = n - 1; j >= 0; i++, j--) {
    kinds[i] = rk[j];
    counts[i] = rc[j];
  }
  return [kinds, counts];
}

/** make.fun's own patch of oldText into newText. */
function diffPatch(oldText, newText) {
  const aParts = oldText.split('\n');
  const bParts = newText.split('\n');
  const aLast = aParts.length - 1;
  const bLast = bParts.length - 1;
  const aN = aLast + (aParts[aLast] !== '' ? 1 : 0);
  const bN = bLast + (bParts[bLast] !== '' ? 1 : 0);

  // Intern lines to integer ids. A line ending in '\n' and the same text as
  // a final line without one are different lines, so they intern apart.
  const mapT = new Map();
  const mapU = new Map();
  let nextId = 0;
  const aIds = new Int32Array(aN);
  for (let i = 0; i < aLast; i++) {
    const s = aParts[i];
    let id = mapT.get(s);
    if (id === undefined) {
      id = nextId++;
      mapT.set(s, id);
    }
    aIds[i] = id;
  }
  if (aParts[aLast] !== '') {
    const s = aParts[aLast];
    let id = mapU.get(s);
    if (id === undefined) {
      id = nextId++;
      mapU.set(s, id);
    }
    aIds[aLast] = id;
  }
  const bIds = new Int32Array(bN);
  for (let i = 0; i < bLast; i++) {
    const s = bParts[i];
    let id = mapT.get(s);
    if (id === undefined) {
      id = nextId++;
      mapT.set(s, id);
    }
    bIds[i] = id;
  }
  if (bParts[bLast] !== '') {
    const s = bParts[bLast];
    let id = mapU.get(s);
    if (id === undefined) {
      id = nextId++;
      mapU.set(s, id);
    }
    bIds[bLast] = id;
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < aN && prefix < bN && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < aN - prefix && suffix < bN - prefix && aIds[aN - 1 - suffix] === bIds[bN - 1 - suffix]) suffix++;

  const aLo = prefix;
  const bLo = prefix;
  const Np = aN - prefix - suffix;
  const Mp = bN - prefix - suffix;
  let kinds;
  let counts;
  if (Np === 0 && Mp === 0) {
    kinds = [];
    counts = [];
  } else {
    [kinds, counts] = myersRuns(aIds, bIds, aLo, bLo, Np, Mp);
  }
  if (prefix > 0) {
    kinds.unshift(KEEP);
    counts.unshift(prefix);
  }
  if (suffix > 0) {
    kinds.push(KEEP);
    counts.push(suffix);
  }

  // The change runs: each a stretch of deletions and insertions between
  // two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < kinds.length; r++) {
    const kind = kinds[r];
    const count = counts[r];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${aN} new=${bN} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, aN - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push('=' + aParts[at] + (at < aLast ? '\n' : '\n%\n'));
      for (let i = 0; i < c.dels; i++) {
        const li = c.o + i;
        out.push('-' + aParts[li] + (li < aLast ? '\n' : '\n%\n'));
      }
      for (let i = 0; i < c.ins; i++) {
        const li = c.p + i;
        out.push('+' + bParts[li] + (li < bLast ? '\n' : '\n%\n'));
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push('=' + aParts[at] + (at < aLast ? '\n' : '\n%\n'));
  }
  return out.join('');
}
