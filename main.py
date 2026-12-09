#!/usr/bin/env python3
"""0/1 Knapsack Blitz — exact solver (Python 3.13, stdlib only).

Reads a batch of 0/1 knapsack instances from stdin, or from the
first .in file in $MAKEFUN_INPUT_DIR when stdin is empty, and
writes the answers to stdout and, in file mode, to the matching
.out file in $MAKEFUN_OUTPUT_DIR (the server reads only that file):
    T
    N W
    w1 v1
    ...
    wN vN
    (repeated T times)
and writes one line per case: the maximum achievable total value
within capacity W. Every answer is exact.

Method is picked per case (after dropping useless items and taking
free value):
  * n <= 40            -> meet-in-the-middle (Pareto-pruned halves)
  * n*W small          -> classic capacity DP (tight backward loop)
  * n*V small          -> value DP (min weight per value)
  * otherwise          -> branch-and-bound (Dantzig bound), falling
                          back to sparse Pareto-frontier DP if the
                          node budget runs out
All methods are exact; the choice is only about speed.
"""
import os
import sys
from bisect import bisect_right

# ---- method thresholds (tuned so each path stays fast on 1 CPU) ----
MITM_MAX_N = 40
DP_MAX_OPS = 8_000_000


def _prune(items, cap):
    """Drop useless items and take free value.

    items: iterable of (weight, value). Returns (base, pruned list)
    where base is value taken unconditionally (weight <= 0, value > 0).

    NOTE: no dominance deletion here. Deleting an item because another
    single item is lighter and at least as valuable is UNSOUND for 0/1
    knapsack: both items can be taken together (e.g. (5,9) and (5,5)
    with capacity 10 have optimum 14, which needs the "dominated"
    item). Dominance is only sound between partial SOLUTION states,
    which _merge_frontier already exploits.
    """
    base = 0
    kept = []
    for w, v in items:
        if v <= 0:
            continue
        if w <= 0:
            base += v
            continue
        if w > cap:
            continue
        kept.append((w, v))
    return base, kept


def _merge_frontier(ws, vs, nws, nvs):
    """Merge two weight-sorted Pareto frontiers, keep Pareto-optimal."""
    mws = []
    mvs = []
    ap = mws.append
    bp = mvs.append
    i = j = 0
    n1 = len(ws)
    n2 = len(nws)
    best = -1
    while i < n1 or j < n2:
        if j >= n2 or (i < n1 and ws[i] <= nws[j]):
            w = ws[i]
            v = vs[i]
            i += 1
        else:
            w = nws[j]
            v = nvs[j]
            j += 1
        if v > best:
            ap(w)
            bp(v)
            best = v
    return mws, mvs


def _enum_pareto(part, cap):
    """All subset (weight, value) pairs of part, Pareto-pruned."""
    ws = [0]
    vs = [0]
    for wi, vi in part:
        nws = []
        nvs = []
        for w, v in zip(ws, vs):
            nw = w + wi
            if nw <= cap:
                nws.append(nw)
                nvs.append(v + vi)
        if nws:
            ws, vs = _merge_frontier(ws, vs, nws, nvs)
    return ws, vs


def _mitm(items, cap):
    n = len(items)
    h = n // 2
    aws, avs = _enum_pareto(items[:h], cap)
    bws, bvs = _enum_pareto(items[h:], cap)
    best = 0
    for w, v in zip(aws, avs):
        i = bisect_right(bws, cap - w) - 1
        if i >= 0:
            tot = v + bvs[i]
            if tot > best:
                best = tot
    return best


def _cap_dp(items, cap):
    dp = [0] * (cap + 1)
    for wi, vi in items:
        d = dp
        # backward so each item is used at most once
        for c in range(cap, wi - 1, -1):
            nv = d[c - wi] + vi
            if nv > d[c]:
                d[c] = nv
    return dp[cap]


def _val_dp(items, cap, total_v):
    inf = float("inf")
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for wi, vi in items:
        d = dp
        for v in range(total_v, vi - 1, -1):
            nw = d[v - vi] + wi
            if nw < d[v]:
                d[v] = nw
    for v in range(total_v, -1, -1):
        if dp[v] <= cap:
            return v
    return 0


def _bnb(items, cap, node_budget=2_000_000):
    """Exact branch-and-bound with Dantzig (fractional) bound.

    Returns (best_value, completed). If the node budget runs out,
    completed is False and the caller must fall back to an exact
    method (Pareto DP) — the best value found so far is NOT proven.
    """
    s = sorted(items, key=lambda t: (t[1] / t[0], t[1]), reverse=True)
    n = len(s)
    ws = [w for w, _ in s]
    vs = [v for _, v in s]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    # Greedy incumbent, then fill any leftover slack.
    taken = [False] * n
    w_used = 0
    best = 0
    for i in range(n):
        if w_used + ws[i] <= cap:
            taken[i] = True
            w_used += ws[i]
            best += vs[i]
    for i in range(n):
        if not taken[i] and w_used + ws[i] <= cap:
            taken[i] = True
            w_used += ws[i]
            best += vs[i]
    stack = [(0, 0, 0)]
    nodes = 0
    while stack:
        idx, wu, val = stack.pop()
        nodes += 1
        if nodes > node_budget:
            return best, False
        rem = cap - wu
        # largest k with pw[k] - pw[idx] <= rem (fractional fill point)
        k = bisect_right(pw, pw[idx] + rem, idx, n + 1) - 1
        if k == n:
            tot = val + (pv[n] - pv[idx])
            if tot > best:
                best = tot
            continue
        frac = 0.0
        r2 = rem - (pw[k] - pw[idx])
        if r2 > 0:
            frac = r2 * vs[k] / ws[k]
        bound = val + (pv[k] - pv[idx]) + frac
        if bound + 1e-9 * (abs(bound) + 1.0) <= best:
            continue
        wi = ws[idx]
        stack.append((idx + 1, wu, val))
        if wu + wi <= cap:
            stack.append((idx + 1, wu + wi, val + vs[idx]))
    return best, True


def _pareto_dp(items, cap):
    ws = [0]
    vs = [0]
    for wi, vi in items:
        nws = []
        nvs = []
        for w, v in zip(ws, vs):
            nw = w + wi
            if nw <= cap:
                nws.append(nw)
                nvs.append(v + vi)
        if nws:
            ws, vs = _merge_frontier(ws, vs, nws, nvs)
    return vs[-1]


def solve_one(items, cap):
    base, items = _prune(items, cap)
    n = len(items)
    if n == 0:
        return base
    if n == 1:
        return base + items[0][1]
    if n <= MITM_MAX_N:
        return base + _mitm(items, cap)
    total_v = 0
    for _, v in items:
        total_v += v
    if n * cap <= DP_MAX_OPS:
        return base + _cap_dp(items, cap)
    if n * total_v <= DP_MAX_OPS:
        return base + _val_dp(items, cap, total_v)
    best, done = _bnb(items, cap)
    if done:
        return base + best
    return base + _pareto_dp(items, cap)


def _read_input():
    """Read the batch, returning (tokens, source_path).

    Tokens come from stdin when it has data; otherwise from the first
    .in file in the input dir. The server closes stdin and mounts the
    case as /input/<id>.in, so source_path is that file's path (None
    when stdin was used) — the caller writes the answers to the
    matching /output/<id>.out.
    """
    data = sys.stdin.buffer.read().split()
    if data:
        return data, None
    d = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return data, None
    for name in names:
        if name.endswith(".in"):
            path = os.path.join(d, name)
            try:
                with open(path, "rb") as f:
                    return f.read().split(), path
            except OSError:
                continue
    return data, None


def solve():
    tokens, in_path = _read_input()
    nums = list(map(int, tokens))
    if not nums:
        return
    t = nums[0]
    idx = 1
    out = []
    total = len(nums)
    for _ in range(t):
        if idx + 1 >= total:
            break
        n = nums[idx]
        cap = nums[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            if idx + 1 >= total:
                break
            items.append((nums[idx], nums[idx + 1]))
            idx += 2
        out.append(str(solve_one(items, cap)))
    text = "\n".join(out)
    if out:
        text += "\n"
    sys.stdout.write(text)
    if in_path is not None:
        # File mode (the server's contract): mirror the answers to
        # /output/<same stem>.out. Stdout is not read by the server.
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        stem = os.path.splitext(os.path.basename(in_path))[0]
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, stem + ".out"), "w") as f:
                f.write(text)
        except OSError:
            pass


if __name__ == "__main__":
    solve()
