"""Trusted benchmark fixtures. All functions are manually written here and accept one argument."""
def cuts_a(xs):
    count = 0
    for left, right in zip(xs, xs[1:]):
        if right > left:
            count += 1
    return count

def cuts_b(xs):
    count = 0
    for left, right in zip(xs, xs[1:]):
        if right == left:
            count += 1
    return count

def cuts_c(xs):
    prev = xs[0]
    total = 0
    for item in xs[1:]:
        total += max(0, item - prev)
        prev = item
    return total

def cuts_d(xs):
    prev = xs[0]
    total = 0
    for item in xs[1:]:
        total += max(0, prev - item)
        prev = item
    return total

def cuts_e(xs):
    result = 0
    for i in range(1, len(xs)):
        if xs[i] < xs[i - 1]:
            result += 1
    return result

def cuts_f(xs):
    result = 0
    for i in range(1, len(xs)):
        result = max(result, abs(xs[i] - xs[i-1]))
    return result

def cuts_g(xs):
    total = 0
    for i in range(1, len(xs)):
        total += abs(xs[i] - xs[i-1])
    return total

def cuts_h(xs):
    answer = 0
    for left, right in zip(xs, xs[1:]):
        if left != right:
            answer += 1
    return answer

def bins_a(xs):
    bucket = {}
    for x in xs:
        bucket[x] = bucket.get(x, 0) + 1
    return max(bucket.values())

def bins_b(xs):
    bucket = {}
    for x in xs:
        bucket[x] = bucket.get(x, 0) + 1
    return sum(v == 1 for v in bucket.values())

def bins_c(xs):
    values = set()
    for x in xs:
        values.add(x)
    return len(values)

def bins_d(xs):
    seen = set()
    extras = 0
    for x in xs:
        if x in seen:
            extras += 1
        seen.add(x)
    return extras

def bins_e(xs):
    freq = {}
    for x in xs:
        freq[x] = freq.get(x, 0) + 1
    return sum(v * (v - 1) // 2 for v in freq.values())

def bins_f(xs):
    seen, many = set(), set()
    for x in xs:
        if x in seen:
            many.add(x)
        seen.add(x)
    return len(many)

def bins_g(xs):
    count = {}
    for x in xs:
        count[x] = count.get(x, 0) + 1
    m = max(count.values())
    return sum(v == m for v in count.values())

def bins_h(xs):
    active = set()
    for value in xs:
        if value in active:
            active.remove(value)
        else:
            active.add(value)
    return len(active)

def words_a(s):
    tokens = s.split()
    return max((len(x) for x in tokens), default=0)

def words_b(s):
    tokens = s.split()
    return len(set(x.lower() for x in tokens))

def words_c(s):
    result = 0
    for x in s.split():
        if x[0].isupper():
            result += 1
    return result

def words_d(s):
    result = 0
    for x in s.split():
        if x.isupper():
            result += 1
    return result

def words_e(s):
    result = 0
    for x in s.split():
        if x.isalpha():
            result += 1
    return result

def words_f(s):
    answer = 0
    for x in s.split():
        if any(c.isdigit() for c in x):
            answer += 1
    return answer

def words_g(s):
    hits = 0
    for t in s.split():
        if len(t) == 1:
            hits += 1
    return hits

def words_h(s):
    return sum(len(x) for x in s.split())

def mask_a(n):
    count = 0
    while n:
        count += n & 1
        n >>= 1
    return count

def mask_b(n):
    count = 0
    while n:
        count += 1
        n >>= 1
    return count

def mask_c(n):
    k = 0
    while n & 1:
        k += 1
        n >>= 1
    return k

def mask_d(n):
    k = 0
    while n and not n & 1:
        k += 1
        n >>= 1
    return k

def mask_e(n):
    result = 0
    while n:
        result += (n & 3) == 3
        n >>= 1
    return result

def mask_f(n):
    total = 0
    prev = 0
    while n:
        if n & 1 and not prev:
            total += 1
        prev = n & 1
        n >>= 1
    return total

def mask_g(n):
    result = 0
    while n:
        result += n & 1
        n >>= 2
    return result

def mask_h(n):
    total = 0
    while n:
        total += (n & 1) == 0
        n >>= 1
    return total

def grid_a(a):
    n = len(a)
    return sum(a[i][i] for i in range(n))

def grid_b(a):
    n = len(a)
    return sum(a[i][n - i - 1] for i in range(n))

def grid_c(a):
    best = 0
    for row in a:
        best = max(best, sum(row))
    return best

def grid_d(a):
    best = 0
    for column in zip(*a):
        best = max(best, sum(column))
    return best

def grid_e(a):
    result = 0
    for row in a:
        result += int(any(row))
    return result

def grid_f(a):
    n = len(a)
    result = 0
    for j in range(n):
        if all(row[j] for row in a):
            result += 1
    return result

def grid_g(a):
    count = 0
    for i in range(len(a)):
        for j in range(i):
            count += a[i][j]
    return count

def grid_h(a):
    count = 0
    for i, row in enumerate(a):
        count += sum(row[i+1:])
    return count

def runs_a(xs):
    streak = 0
    for x in xs:
        if not x:
            break
        streak += 1
    return streak

def runs_b(xs):
    streak = 0
    for x in reversed(xs):
        if not x:
            break
        streak += 1
    return streak

def runs_c(xs):
    best = run = 0
    for x in xs:
        run = run + 1 if x else 0
        best = max(best, run)
    return best

def runs_d(xs):
    best = run = 0
    for x in xs:
        run = 0 if x else run + 1
        best = max(best, run)
    return best

def runs_e(xs):
    count = 0
    for i in range(len(xs)):
        if xs[i] and (i == 0 or not xs[i-1]):
            count += 1
    return count

def runs_f(xs):
    count = 0
    for i in range(len(xs)):
        if not xs[i] and (i == 0 or xs[i-1]):
            count += 1
    return count

def runs_g(xs):
    total = 0
    length = 0
    for item in xs:
        length = length + 1 if item else 0
        total += length
    return total

def runs_h(xs):
    total = 0
    for i, item in enumerate(xs):
        if not item and 0 < i < len(xs)-1:
            total += xs[i-1] * xs[i+1]
    return total

def decimal_a(n):
    value = 0
    while n:
        n, digit = divmod(n, 10)
        value += digit
    return value

def decimal_b(n):
    result = 1
    while n:
        n, rem = divmod(n, 10)
        result *= rem
    return result

def decimal_c(n):
    value = 0
    while n:
        n, digit = divmod(n, 10)
        value = max(value, digit)
    return value

def decimal_d(n):
    value = 9
    while n:
        n, digit = divmod(n, 10)
        value = min(value, digit)
    return value

def decimal_e(n):
    count = 0
    while n:
        count += (n % 10) > 4
        n //= 10
    return count

def decimal_f(n):
    total = 0
    while n:
        digit = n % 10
        if digit % 2:
            total += digit
        n //= 10
    return total

def decimal_g(n):
    total = 0
    while n:
        total += n % 10
        n //= 100
    return total

def decimal_h(n):
    value = 0
    while n:
        n, rem = divmod(n, 10)
        value += rem == 0
    return value

def balance_a(s):
    amount = 0
    for c in s:
        amount += 1 if c == '+' else -1
    return amount

def balance_b(s):
    level = 0
    answer = 0
    for c in s:
        level += 1 if c == '+' else -1
        answer = max(level, answer)
    return answer

def balance_c(s):
    level = 0
    answer = 0
    for c in s:
        level += 1 if c == '-' else -1
        answer = max(level, answer)
    return answer

def balance_d(s):
    level = 0
    count = 0
    for c in s:
        level += 1 if c == '+' else -1
        count += level == 0
    return count

def balance_e(s):
    level = 0
    count = 0
    for c in s:
        level += 1 if c == '+' else -1
        count += level < 0
    return count

def balance_f(s):
    level = 0
    total = 0
    for c in s:
        level += 1 if c == '+' else -1
        total += level
    return total

def balance_g(s):
    value = 0
    for c in s:
        if c == '+':
            value += 1
        elif value > 0:
            value -= 1
    return value

def balance_h(s):
    total = 0
    for i in range(1, len(s)):
        if s[i-1] == '+' and s[i] == '-':
            total += 1
    return total
