import sys

t = int(sys.stdin.readline())
for _ in range(t):
    n, s, k = map(int, sys.stdin.readline().split())
    closed = list(map(int, sys.stdin.readline().split()))
    closed_set = set(closed)
    if s not in closed_set:
        print(0)
        continue
    candidates = set()
    for a in closed:
        candidates.add(a-1)
        candidates.add(a+1)
    candidates.add(s-1)
    candidates.add(s+1)
    min_dist = float('inf')
    for candidate in candidates:
        if 1 <= candidate <= n and candidate not in closed_set:
            dist = abs(candidate - s)
            if dist < min_dist:
                min, dist = dist, min_dist
    print(min_dist)