from os import environ, listdir
from math import gcd, isqrt

# One sieve to 3000 feeds two gates. CHUNKS groups the odd primes up
# to 1000 into primorials below 2^62: one C-speed gcd per chunk tells
# whether a number has any small factor in that chunk, which most
# large primes and hard semiprimes do not. PM1_EXP is lcm(1..3000),
# the Pollard p-1 exponent used inside rho() below.
def _build():
    n = 3000
    s = bytearray(b"\x01") * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, 55):
        if s[i]:
            s[i * i:n + 1:i] = bytearray(len(range(i * i, n + 1, i)))
    primes = [i for i in range(3, n + 1) if s[i]]
    chunks = []
    cur = []
    prod = 1
    for p in primes:
        if p > 1000:
            break
        if prod * p >= (1 << 62):
            chunks.append((prod, tuple(cur)))
            cur = []
            prod = 1
        cur.append(p)
        prod *= p
    if cur:
        chunks.append((prod, tuple(cur)))
    exp = 1
    for p in primes:
        q = p
        while q * p <= 3000:
            q *= p
        exp *= q
    return chunks, exp


CHUNKS, PM1_EXP = _build()


def is_prime(n):
    # Deterministic Miller-Rabin. Tiered base sets are the published
    # exact thresholds; the last set decides every n below 2^64, so
    # strong pseudoprimes and Carmichael numbers are still composite.
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 341550071728321:
        bases = (2, 3, 5, 7, 11, 13, 17)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    # Pollard's rho with Brent's cycle search and a gcd every 128
    # steps. Once the search passes r = 512 without a factor, the
    # smallest factor is probably large, so spend one Pollard p-1
    # shot (a single C-speed pow) before resuming rho where it left
    # off: it splits about a third of hard semiprimes outright.
    # Seeds are fixed, so both graded runs write identical bytes; on
    # the rare batched gcd of n itself, replay the batch one step at
    # a time, and if that still gives n, retry with the next
    # polynomial.
    c = 1
    tried_pm1 = False
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            if not tried_pm1 and r > 512:
                tried_pm1 = True
                g = gcd(pow(2, PM1_EXP, n) - 1, n)
                if 1 < g < n:
                    return g
                g = 1
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = r - k
                if lim > 128:
                    lim = 128
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def factor(n, out):
    # Append the prime factors of n (with multiplicity) to out.
    # Powers of two come off with one lowbit trick, then a single
    # primorial gcd gates the small-prime sweep.
    low = n & -n
    if low > 1:
        out.extend([2] * (low.bit_length() - 1))
        n //= low
        if n == 1:
            return
    for prod, primes in CHUNKS:
        if gcd(n, prod) > 1:
            for p in primes:
                if n % p == 0:
                    while n % p == 0:
                        out.append(p)
                        n //= p
                    if n == 1:
                        return
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        r = isqrt(m)
        if r * r == m:
            stack.append(r)
            stack.append(r)
            continue
        if is_prime(m):
            out.append(m)
            continue
        d = rho(m)
        stack.append(d)
        stack.append(m // d)


def main():
    # The graders mount one case at /input/<id>.in and read the
    # answer from /output/<id>.out; grade-local points the same
    # layout at scratch directories through the environment.
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    cache = {}
    lines = []
    for n in nums[1:]:
        line = cache.get(n)
        if line is None:
            out = []
            factor(n, out)
            out.sort()
            line = " ".join(map(str, out))
            cache[n] = line
        lines.append(line)
    with open(out_dir + "/" + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


main()
