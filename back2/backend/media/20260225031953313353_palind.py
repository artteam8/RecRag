n = int(input())

a = []

for i in range(n):
    a.append(input())

for i in range(n):
    a[i] = str(int(a[i]) + 1)
    if ''.join(a) != ''.join(a[::-1]):
       print(1)
       exit(0)
    a[i] = str(int(a[i]) - 1)
print(0)
