n = int(input())
red = []
for _ in range(n):
    a, b = map(int, input().split())
    red.append((a, b))
blue = []
for _ in range(n):
    c, d = map(int, input().split())
    blue.append((c, d))

adj = [[] for _ in range(n)]
for i in range(n):
    a_i, b_i = red[i]
    for j in range(n):
        c_j, d_j = blue[j]
        if a_i < c_j and b_i < d_j:
            adj[i].append(j)

match_to = [-1] * n

def bpm(u, visited):
    for v in adj[u]:
        if not visited[v]:
            visited[v] = True
            if match_to[v] == -1 or bpm(match_to[v], visited):
                match_to[v] = u
                return True
    return False

result = 0
for u in range(n):
    visited = [False] * n
    if bpm(u, visited):
        result += 1

print(result)