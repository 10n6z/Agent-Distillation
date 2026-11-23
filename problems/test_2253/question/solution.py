t = int(input())

for _ in range(t):
    s = input().strip()
    if s.endswith('mnida'):
        print('KOREAN')
    elif s.endswith('desu') or s.endswith('masu'):
        print('JAPANESE')
    elif s.endswith('po'):
        print('FILIPINO')