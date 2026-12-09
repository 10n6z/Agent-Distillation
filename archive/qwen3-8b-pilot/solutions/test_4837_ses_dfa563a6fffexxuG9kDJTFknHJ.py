R = int(input())
sven = input().strip()
N = int(input())
friends = [input().strip() for _ in range(N)]

actual = 0
for r in range(R):
    sven_move = sven[r]
    for friend in range(N):
        friend_move = friends[friend][r]
        if sven_move == friend_move:
            actual += 1
        else:
            if (sven_move == 'S' and friend_move == 'P') or (sven_move == 'P' and friend_move == 'R') or (sven_move == 'R' and friend_move == 'S'):
                actual += 2

max_total = 0
for r in range(R):
    friend_moves = [friends[friend][r] for friend in range(N)]
    max_points = 0
    for s in ['S', 'P', 'R']:
        points = 0
        for fm in friend_moves:
            if s == fm:
                points += 1
            else:
                if (s == 'S' and fm == 'P') or (s == 'P' and fm == 'R') or (s == 'R' and fm == 'S'):
                    points += 2
        if points > max_points:
            max_points = points
    max_total += max_points

print(actual)
print(max_total)