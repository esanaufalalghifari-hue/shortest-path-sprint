import os
from heapq import heappush, heappop

INF = 10 ** 30


def solve_heapq(n, adj, by_src, out):
    """Dijkstra with a binary heap, one run per distinct source, packed-int
    heap keys (key = dist * n + node) so the heap compares plain ints."""
    pop = heappop
    push = heappush
    nn = n
    for s, tgts in by_src.items():
        if not adj[s]:
            continue
        dist = [INF] * nn
        dist[s] = 0
        heap = [s]
        rem = len(tgts)
        tpop = tgts.pop
        while heap:
            d, u = divmod(pop(heap), nn)
            if d != dist[u]:
                continue
            lst = tpop(u, None)
            if lst is not None:
                for qi in lst:
                    out[qi] = d
                rem -= 1
                if rem == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, nd * nn + v)


def solve_dial(n, adj, by_src, out, cmax):
    """Dial's bucket Dijkstra for tiny integer weights (0..cmax).
    Unsettled distances always lie in [cur, cur + cmax], so cmax + 1
    circular buckets suffice; no heap, no log factor."""
    nb = cmax + 1
    for s, tgts in by_src.items():
        if not adj[s]:
            continue
        dist = [INF] * n
        buckets = [[] for _ in range(nb)]
        dist[s] = 0
        buckets[0].append(s)
        cur = 0
        rem = len(tgts)
        pending = 1
        tpop = tgts.pop
        while rem > 0 and pending > 0:
            while not buckets[cur % nb]:
                cur += 1
            b = buckets[cur % nb]
            while b:
                u = b.pop()
                pending -= 1
                if dist[u] != cur:
                    continue
                lst = tpop(u, None)
                if lst is not None:
                    for qi in lst:
                        out[qi] = cur
                    rem -= 1
                    if rem == 0:
                        break
                for v, w in adj[u]:
                    nd = cur + w
                    if nd < dist[v]:
                        dist[v] = nd
                        buckets[nd % nb].append(v)
                        pending += 1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    fname = names[0]
    for nm in names:
        if nm.endswith(".in"):
            fname = nm
            break
    stem = fname[:-3] if fname.endswith(".in") else fname
    with open(os.path.join(in_dir, fname), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))

    n = nums[0]
    m = nums[1]
    q = nums[2]

    adj = [[] for _ in range(n)]
    idx = 3
    max_w = 0
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        if w > max_w:
            max_w = w
        adj[u].append((v, w))

    out = [-1] * q
    # Group queries by source; dedupe targets per source.
    by_src = {}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        if s == t:
            out[qi] = 0
        else:
            d = by_src.get(s)
            if d is None:
                by_src[s] = {t: [qi]}
            else:
                lst = d.get(t)
                if lst is None:
                    d[t] = [qi]
                else:
                    lst.append(qi)

    if max_w <= 2:
        solve_dial(n, adj, by_src, out, max_w)
    else:
        solve_heapq(n, adj, by_src, out)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(map(str, out)))
        f.write("\n")


main()
