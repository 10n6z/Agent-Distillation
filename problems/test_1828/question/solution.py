import sys

def main():
    n = int(sys.stdin.readline())
    points = [tuple(map(int, sys.stdin.readline().split())) for _ in range(n + 1)]

    directions = []
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        directions.append((dx, dy))

    count = 0
    for i in range(n):
        if i < n - 1:
            prev = directions[i]
            curr = directions[i + 1]
        else:
            prev = directions[i]
            curr = directions[0]
        cross = prev[0] * curr[1] - prev[1] * curr[0]
        if cross > 0:
            count += 1

    print(count)

if __name__ == '__main__':
    main()
