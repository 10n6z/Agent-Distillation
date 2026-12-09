import sys

MOD = 10**9 + 7

def main():
    n = int(sys.stdin.readline())
    sum_x = 0
    for _ in range(n):
        l, r, x = map(int, sys.stdin.readline().split())
        sum_x = (sum_x + x) % 2
    if sum_x == 0:
        print(pow(2, n-1, MOD))
    else:
        print(0)

if __name__ == '__main__':
    main()