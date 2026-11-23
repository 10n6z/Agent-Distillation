import sys
from collections import defaultdict

def compute_doy(m, d):
    months_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    doy = 0
    for i in range(m - 1):
        doy += months_days[i]
    doy += d
    return doy

def main():
    n = int(sys.stdin.readline())
    daily_sums = defaultdict(int)
    for _ in range(n):
        m, d, p, t = map(int, sys.stdin.readline().split())
        doy = compute_doy(m, d)
        D = doy - 1
        start_day = D - t
        end_day = D - 1
        for day in range(start_day, end_day + 1):
            daily_sums[day] += p
    print(max(daily_sums.values()))

if __name__ == "__main__":
    main()