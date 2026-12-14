"""Exact minimum vertex cover size for batches of small graphs (N <= 40).

Strategy per graph:
  * split into connected components (bitmask BFS) and solve each apart;
  * a sparse component that turns out bipartite is answered by Koenig's
    theorem: the size of a maximum matching (augmenting paths);
  * otherwise the answer is N minus the size of a maximum independent set,
    found as a maximum clique of the complement graph with a Tomita-style
    branch and bound: greedy colouring of the candidate set gives the
    pruning bound, and a degree-order greedy independent set seeds the
    incumbent.
Adjacency is kept in Python ints used as bitmasks throughout.
"""
import os

BIT = [1 << i for i in range(40)]


def matching_size(adj, comp):
    """Maximum matching size if the component is bipartite, else -1."""
    start = comp & -comp
    black = start
    white = 0
    seen = start
    frontier = start
    while frontier:
        nxt = 0
        f = frontier
        while f:
            b = f & -f
            nxt |= adj[b.bit_length() - 1]
            f ^= b
        nxt &= comp
        if frontier & black:
            if nxt & black:
                return -1
            white |= nxt
        else:
            if nxt & white:
                return -1
            black |= nxt
        frontier = nxt & ~seen
        seen |= nxt
    if black.bit_count() > white.bit_count():
        black, white = white, black
    matched_to = {}

    def augment(v, visited):
        nb = adj[v] & white
        while nb:
            b = nb & -nb
            w = b.bit_length() - 1
            nb ^= b
            if w in visited:
                continue
            visited.add(w)
            partner = matched_to.get(w)
            if partner is None or augment(partner, visited):
                matched_to[w] = v
                return True
        return False

    size = 0
    m = black
    while m:
        b = m & -m
        if augment(b.bit_length() - 1, set()):
            size += 1
        m ^= b
    return size


def clique_cover_bound_search(k, adj):
    """Minimum vertex cover of a k-vertex graph given by adjacency masks."""
    full = (1 << k) - 1
    cadj = [full & ~adj[v] & ~(1 << v) for v in range(k)]
    # Incumbent: greedy independent set taking low-degree vertices first.
    blocked = 0
    best = 0
    for v in sorted(range(k), key=lambda x: adj[x].bit_count()):
        if not (blocked >> v) & 1:
            best += 1
            blocked |= adj[v] | (1 << v)

    def expand(cand, depth):
        nonlocal best
        order = []
        colors = []
        p = cand
        color = 0
        while p:
            color += 1
            q = p
            while q:
                b = q & -q
                v = b.bit_length() - 1
                q ^= b
                p ^= b
                order.append(v)
                colors.append(color)
                q &= ~cadj[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = order[i]
            new_cand = cand & cadj[v]
            if new_cand:
                expand(new_cand, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand &= ~(1 << v)

    expand(full, 0)
    return k - best


def cover_size(n, adj):
    if n == 1:
        return 0
    nz = 0
    for v in range(n):
        if adj[v]:
            nz |= 1 << v
    if not nz:
        return 0
    full = (1 << n) - 1
    total = 0
    rest = nz
    while rest:
        # One connected component, grown frontier by frontier.
        comp = 0
        frontier = rest & -rest
        while frontier:
            comp |= frontier
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & ~comp
        rest &= ~comp
        k = comp.bit_count()
        if k == 1:
            continue
        if comp == full:
            sub = adj
        else:
            verts = []
            m = comp
            while m:
                b = m & -m
                verts.append(b.bit_length() - 1)
                m ^= b
            pos = {v: i for i, v in enumerate(verts)}
            sub = [0] * k
            for i, v in enumerate(verts):
                nb = adj[v] & comp
                mask = 0
                while nb:
                    b = nb & -nb
                    mask |= 1 << pos[b.bit_length() - 1]
                    nb ^= b
                sub[i] = mask
        degree_sum = 0
        for a in sub:
            degree_sum += a.bit_count()
        if degree_sum <= 9 * k:
            matched = matching_size(sub, (1 << k) - 1)
            if matched >= 0:
                total += matched
                continue
        total += clique_cover_bound_search(k, sub)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    idx = 1
    for _ in range(nums[0]):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        seg = nums[idx:idx + 2 * m]
        idx += 2 * m
        for u, v in zip(seg[::2], seg[1::2]):
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        answers.append(str(cover_size(n, adj)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
