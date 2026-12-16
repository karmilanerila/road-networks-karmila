"""Fastest multi-source shortest paths over up to 32 road networks.

Reads the single input file from MAKEFUN_INPUT_DIR (fallback /input),
writes one "count sum" line per map to MAKEFUN_OUTPUT_DIR (fallback
/output).  Design, measured against the alternatives locally:

- All integers parsed in one C-level pass: list(map(int, data.split())).
- Roads stored as packed ints (dest << 20 | weight) in adjacency lists;
  heap entries packed too (dist << 13 | node), so comparisons and
  pushes move single ints instead of tuples.
- The C _heapq module is imported directly, skipping heapq.py's
  compile time on every run in the read-only sandbox.
- Maps whose road lengths are tiny (sampled) use a bucket-by-distance
  queue (dict of buckets + heap of live distance keys), which beats a
  per-improvement heap push when distances collide constantly, as on
  zero-length-road maps.  Both queues are exact Dijkstra for any
  non-negative weights; the sample only picks the faster one.
- One Dijkstra run per map seeded with every hub at distance 0;
  reachable count and distance sum are accumulated as nodes settle,
  and the run stops once every node has settled.
"""

import os
from _heapq import heappop, heappush, heapify

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    push = heappush
    pop = heappop
    answers = []
    p = 1
    for _ in range(nums[0]):
        n = nums[p]
        m = nums[p + 1]
        s = nums[p + 2]
        p += 3
        hubs = nums[p:p + s]
        p += s
        adj = [[] for _ in range(n)]
        end = p + 3 * m
        weights = nums[p + 2:end:3]
        for u, v, w in zip(nums[p:end:3], nums[p + 1:end:3], weights):
            adj[u].append((v << 20) | w)
        p = end

        dist = [INF] * n
        for hub in hubs:
            dist[hub] = 0
        settled = 0
        total = 0

        if m > 200 and max(weights[:64]) <= 8:
            # Bucket-by-distance Dijkstra for tiny road lengths.
            buckets = {0: list(hubs)}
            keys = [0]
            while keys:
                d = pop(keys)
                for u in buckets.pop(d):
                    if d != dist[u]:
                        continue
                    settled += 1
                    total += d
                    for edge in adj[u]:
                        v = edge >> 20
                        nd = d + (edge & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            bucket = buckets.get(nd)
                            if bucket is None:
                                buckets[nd] = [v]
                                push(keys, nd)
                            else:
                                bucket.append(v)
                if settled == n:
                    break
        else:
            heap = list(hubs)
            heapify(heap)
            while heap:
                entry = pop(heap)
                d = entry >> 13
                u = entry & 8191
                if d != dist[u]:
                    continue
                settled += 1
                total += d
                if settled == n:
                    break
                for edge in adj[u]:
                    v = edge >> 20
                    nd = d + (edge & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)

        answers.append(str(settled) + " " + str(total))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as handle:
        data = handle.read()
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    text = "\n".join(solve(data)) + "\n"
    try:
        handle = open(out_dir + "/" + out_name, "wb")
    except FileNotFoundError:
        os.makedirs(out_dir, exist_ok=True)
        handle = open(out_dir + "/" + out_name, "wb")
    with handle:
        handle.write(text.encode())


main()
