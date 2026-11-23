import math

a, b, x, y = map(int, input().split())

g = math.gcd(x, y)
x_reduced = x // g
y_reduced = y // g

max_k = min(a // x_reduced, b // y_reduced)

print(max_k)