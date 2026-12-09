import sys

def main():
    n, m = map(int, sys.stdin.readline().split())
    grid = [sys.stdin.readline().strip() for _ in range(n)]

    max_moves = 0
    possible = True

    for row in grid:
        g_pos = row.find('G')
        s_pos = row.find('S')
        if g_pos >= s_pos:
            possible = False
            break
        distance = s_pos - g_pos
        max_moves = max(max_moves, distance)

    if not possible:
        print(-1)
    else:
        print(max_moves - 1 if max_moves > 0 else 0)

if __name__ == '__main__':
    main()