import sys
from collections import defaultdict

t = int(sys.stdin.readline())
for _ in range(t):
    n, m = map(int, sys.stdin.readline().split())
    grid = []
    for _ in range(n):
        line = sys.stdin.readline().strip()
        grid.append(list(line))
    
    letters = defaultdict(list)
    for i in range(n):
        for j in range(m):
            c = grid[i][j]
            if c != '.':
                letters[c].append((i, j))
    
    valid = True
    letter_snakes = dict()
    for c in letters:
        positions = letters[c]
        rows = set(p[0] for p in positions)
        cols = set(p[1] for p in positions)
        if len(rows) == 1:
            r = positions[0][0]
            c_min = min(p[1] for p in positions)
            c_max = max(p[1] for p in positions)
            letter_snakes[c] = ('horizontal', r, c_min, c_max)
        elif len(cols) == 1:
            c_val = positions[0][1]
            r_min = min(p[0] for p in positions)
            r_max = max(p[0] for p in positions)
            letter_snakes[c] = ('vertical', c_val, r_min, r_max)
        else:
            valid = False
            break
    
    if not valid:
        print("NO")
        continue
    
    sorted_letters = sorted(letters.keys())
    
    for i in range(len(sorted_letters)):
        x = sorted_letters[i]
        x_snake = letter_snakes[x]
        x_cells = []
        if x_snake[0] == 'horizontal':
            r = x_snake[1]
            c_min = x_snake[2]
            c_max = x_snake[3]
            for c in range(c_min, c_max + 1):
                x_cells.append((r, c))
        else:
            c_val = x_snake[1]
            r_min = x_snake[2]
            r_max = x_snake[3]
            for r in range(r_min, r_max + 1):
                x_cells.append((r, c_val))
        
        for j in range(i + 1, len(sorted_letters)):
            y = sorted_letters[j]
            y_snake = letter_snakes[y]
            if y_snake[0] == 'horizontal':
                y_r = y_snake[1]
                y_c_min = y_snake[2]
                y_c_max = y_snake[3]
                for (r, c) in x_cells:
                    if r == y_r and y_c_min <= c <= y_c_max:
                        valid = False
                        break
                if not valid:
                    break
            else:
                y_c = y_snake[1]
                y_r_min = y_snake[2]
                y_r_max = y_snake[3]
                for (r, c) in x_cells:
                    if c == y_c and y_r_min <= r <= y_r_max:
                        valid = False
                        break
                if not valid:
                    break
        if not valid:
            break
    
    if not valid:
        print("NO")
        continue
    
    print("YES")
    k = len(sorted_letters)
    print(k)
    for c in sorted_letters:
        snake = letter_snakes[c]
        if snake[0] == 'horizontal':
            r = snake[1]
            c_min = snake[2]
            c_max = snake[3]
            start_r = r + 1
            start_c = c_min + 1
            end_r = r + 1
            end_c = c_max + 1
            print(start_r, start_c, end_r, end_c)
        else:
            c_val = snake[1]
            r_min = snake[2]
            r_max = snake[3]
            start_r = r_min + 1
            start_c = c_val + 1
            end_r = r_max + 1
            end_c = c_val + 1
            print(start_r, start_c, end_r, end_c)