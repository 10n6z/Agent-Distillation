import sys
import itertools

def main():
    g = []
    for _ in range(5):
        row = list(map(int, sys.stdin.readline().split()))
        g.append(row)
    
    max_total = 0
    for perm in itertools.permutations([1,2,3,4,5]):
        current_total = 0
        for i in range(6):  # i from 0 to 5
            line = perm[i:]
            n = len(line)
            for k in range(n // 2):
                a = line[2*k]
                b = line[2*k + 1]
                current_total += g[a-1][b-1] + g[b-1][a-1]
        if current_total > max_total:
            max_total = current_total
    print(max_total)

if __name__ == "__main__":
    main()