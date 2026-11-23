import sys

def main():
    import sys
    input_line = sys.stdin.read().strip()
    n, p_str, t = input_line.split()
    n = int(n)
    t = int(t)
    p = float(p_str)

    dp = [0.0] * n
    dp[0] = 1.0
    for k in range(1, n):
        dp[k] = dp[k-1] * (1.0 - (1.0 - p)**k )

    expected = 0.0
    for i in range(1, n+1):
        if i > t:
            continue
        exponent = t - i + 1
        term = dp[i-1] * (1.0 - (1.0 - p)**exponent )
        expected += term

    print("{0:.10f}".format(expected))

if __name__ == "__main__":
    main()