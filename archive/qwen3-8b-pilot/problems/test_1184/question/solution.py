s = input().strip()
content = s[1:-1]
if not content:
    print(0)
else:
    letters = content.split(', ')
    print(len(set(letters)))