# Optimizations

This is a record of what made cofox fast, step by step through the
factoring pipeline: what each change was, what it measured, and what was
tried and dropped. The commit messages have the details; this gathers
them in one place, along with experiments that never became commits.

Unless noted, times are on a 10-core Apple M4 (4 performance and 6
efficiency cores), natively, with release builds. "RSA-100" and "RSA-110"
are the RSA challenge numbers of 330 and 364 bits. Numbers are from the
commit that made the change, so later ones build on earlier ones.

## Contents

- [Arithmetic](#arithmetic)
- [Small factors: trial division, rho, P−1, P+1](#small-factors-trial-division-rho-p1-p1)
- [ECM](#ecm)
- [Quadratic sieve](#quadratic-sieve)
- [Number field sieve](#number-field-sieve)
  - [Polynomial selection](#polynomial-selection)
  - [Sieving](#sieving)
  - [Large primes and cofactors](#large-primes-and-cofactors)
  - [Filtering](#filtering)
  - [Linear algebra](#linear-algebra)
  - [Square root](#square-root)
  - [Memory](#memory)
- [The browser](#the-browser)
- [Ways of measuring that paid off](#ways-of-measuring-that-paid-off)
- [Not yet tried](#not-yet-tried)

## Arithmetic

Numbers are fixed-width `Uint<LIMBS>`, on the stack, with Montgomery
multiplication (CIOS) for everything done modulo `N`.

| Change | Effect |
|---|---|
| 64-bit limbs natively, 32-bit on wasm32 | wasm has no 64×64→128-bit multiply, so a `u128` product is a library call; `u32` limbs with `u64` products are one `i64.mul` |
| Dedicated squaring | Wins only at one limb in the benchmarks, so `Monty::square` uses it there and multiplication elsewhere |
| Inverses by binary extended GCD | Returns the common factor when there is no inverse, which ECM uses as a found factor |
| Wide-arithmetic wasm build | See [the browser](#the-browser) |

`--cfg cofox_limb32` forces 32-bit limbs natively, which is how CI tests
the wasm code path.

## Small factors: trial division, rho, P−1, P+1

| Change | Effect |
|---|---|
| Brent's rho with batched GCDs | 128 differences per GCD, replaying the batch step by step when it collapses to `n`; all in Montgomery form |
| Batched GCDs with checkpoint replay, shared by P−1, P+1 and ECM | One GCD per 1024 primes; a batch whose GCD is `n` is replayed from its checkpoint to separate the factors |
| Stage 2 by baby-step giant-step, shared by P+1 and ECM | `D = 2310`, multiplying differences over primes `kD ± j` |
| Skip P−1 and P+1 below 200 bits | They cost about 50 ms whatever the size, in every worker, longer than the quadratic sieve needs below about 60 digits. A 39-digit semiprime: 0.11 s → 0.02 s; 58 digits: 0.27 s → 0.19 s |
| Roots of perfect powers first | No method splits a prime power, and the quadratic sieve never can, so `r^k` is factored as `r` |

## ECM

Montgomery curves with Suyama's parametrization, x-only arithmetic, the
Montgomery ladder for stage 1, and the shared baby-step giant-step stage 2
with `B2 = 100·B1`. It runs in levels, for 15-, 20-, 25-digit primes and
so on, each with about the expected number of curves, and stops at about
30% of the composite's digits when the quadratic sieve follows. The
curves are independent, so threads and Web Workers share each level's.

**Tried and dropped: ECM on the GPU.** `experiments/gpu-ecm` runs stage 1
in a Metal kernel on the M4's GPU. It does 3 to 5 times the Montgomery
multiplications of all ten CPU cores, and stage 1 reaches about 3.6 times
with 8,192 curves at once, but loses to the CPU with 512. That's more
curves than the pipeline's levels use below 35 digits, so ECM stays on
the CPU.

## Quadratic sieve

Self-initializing (SIQS), with the Knuth–Schroeppel multiplier,
polynomials in Gray-code order, a log sieve over 64 KB blocks, and block
Lanczos for the matrix.

| Change | Effect |
|---|---|
| SIQS with one large prime | 59 digits in about 2 s, 66 in about 10 s, on one thread |
| Values from `(ax + 2b)x + c`, Lemire's remainder by multiplication for trial division, primes below 100 left out of the sieve | Part of the above |
| Block Lanczos instead of dense elimination | 6,500 columns: 0.6 s → 0.1 s; 100k columns about 40 s |
| Sieving on every thread, one collector | Two 33-digit primes in 2.6 s on 10 cores |
| Four sieve blocks a side from 298 bits | At RSA-100, eight times the relations a second of msieve's nine blocks |
| Large primes through buckets | Each polynomial drops their hits into the block they land in; trial division reads them back. RSA-100: 2 h 05 min → 39.7 min; 80 digits: 42.5 s → 17 s; 66 digits: 2.6 s → 1 s |
| Two large primes, from 280 bits | Cofactors split with a 64-bit rho, relations combined through cycles. 90 digits: 224 s → 151 s; RSA-100: 39.7 → 28 min |
| Branch-free root updates and bucket fills | Roots in flat arrays, updated with NEON `umin`: 200 µs → 25 µs a polynomial at RSA-100; unconditional bucket writes: 326 µs → 180 µs. RSA-100: 28 → 19.7 min |

| Medium primes sieved two roots at a time into a fixed 64 KB array with wrapping adds; each large prime's hits pushed by a count fixed per prime, `⌈len/p⌉`, the last one into a spare bucket past the interval when it misses | No bounds checks, and no branch on whether the last hit lands, which was close to a coin flip. One thread, a 100-digit semiprime (331 bits): 605 → 493 µs a polynomial, same relations. Ten threads: 1,049–1,054 → 900–906 s, CPU 10,000 → 8,490–8,620 s, peak footprint unchanged at 1.3–1.4 GB |

A 100-digit semiprime now takes about 15 minutes on 10 threads.

Tried and not kept:

- **Sieving the whole interval directly,** without blocks, as msiqs
  does for large primes: 661–916 µs a polynomial against 523.
- **Pushing every huge prime's roots unconditionally:** 545 µs against
  523.
- **Unrolling the medium-prime loop by two:** no gain.
- **One flat bucket array** instead of a vector per block: 1.7% faster.
- **Leaving primes below 400 out of the sieve,** as msiqs does: 9%
  faster a polynomial but 26% fewer two-large-prime relations. Cutoffs
  of 200 to 400, each with 0 to 8 bits more slack, all lie on the same
  curve of time against relations as 100 with more slack: near 485 µs a
  polynomial every cutoff found 2,810–2,936 of them, and at 3,190 a
  cutoff of 100 was fastest.
- **Bucketing several polynomials at once,** each large prime's roots
  stepped through 4 consecutive polynomials while loaded, an idea from
  msieve: same relations, but 485 → 650 µs a polynomial, and 596 even
  with one at a time. The update of every root, in a vectorized loop of
  its own, costs only 6%, and done prime by prime among the pushes it
  no longer vectorizes; more polynomials also mean more buckets to
  write at once.

**Compared with msiqs.** [msiqs](https://github.com/danaj/msiqs), a C
SIQS, factors the same 100-digit semiprime in 587 s on these 10 threads,
437 MB, with 8.79M polynomials against our 7.30M, and about 230 µs a
polynomial against our 493. Its factor base is smaller (67k primes,
against 113k) and its two-large-prime bound is `LP·pmax`. At its
parameters this sieve takes 407 µs a polynomial, so most of the gap is
the sieve itself rather than the parameters.

## Number field sieve

### Polynomial selection

Polynomial quality turned out to matter more than anything in the
siever. The table follows RSA-110's polynomial through the changes; the
last three columns compare them with CADO-NFS's polynomial for the same
number.

| Change | Effect |
|---|---|
| Base-m, size- and root-optimized, ranked by Murphy's E | RSA-100: α from +0.81 to −4.39, about twice the relations per special-q and per second |
| Kleinjung's method, `g = l·x − m` | RSA-100: size 64.6 → 55.6, Murphy's E 26 times higher, 3.1 times the relations a second |
| A harder search, on all threads | 32% more relations a second at 90 digits, 61% more at RSA-100; 90 digits factored in 365 s instead of 505 s |
| CADO-NFS's stage 1 and size optimization | RSA-110 sieving: 2.5–2.9 → about 1.4 ms a relation |
| Root optimization by size and p-adic α, Murphy's E with the large-prime bounds | RSA-110 sieving: about 1.4 → 1.14–1.18 ms a relation |
| Kleinjung's primes and leading coefficients growing from 125 digits | RSA-140: 1.5–1.75 times the relations a second; RSA-130: 12% more |
| Kleinjung's collisions in 64-bit arithmetic and a hash table | Same candidates; RSA-140's search 2 h 23 min → 35 min, RSA-130's 20 → 6 min |
| Kleinjung's special-q and `l = q·ℓ₁·ℓ₂` past 64 bits | RSA-140: Murphy's E 3.67 → 4.68·10⁻¹⁰, 1.3 times the relations a second, level with CADO-NFS's polynomial |
| Root sieve in cached blocks, `j₀` to 2^20 from 125 digits | Same polynomials 11 times as fast at ±2^20; RSA-130 sieves 5–7% faster, RSA-140 level |
| `j₀` doubling every 10 bits past RSA-140, to 2^23 at RSA-150 | RSA-150, an eighth of the search: 34.5 → 29.9 hours of predicted sieving; RSA-140 the same polynomial |
| Degree 5 from 360 bits rather than 370 | RSA-110: 39 min 43 s → 32 min 04 s on 10 threads |
| Size optimization redone in `BigInt` where 128 bits overflow | RSA-110 sieves 4–12% faster; RSA-130 and RSA-140 keep their polynomials; with a short search, Murphy's E 20–49% higher at 140–160 digits |

The last two came from measuring against CADO-NFS (see [ways of
measuring](#ways-of-measuring-that-paid-off)). On RSA-110:

| Polynomial | Murphy's E, by CADO-NFS | Sieving, ms a relation at special-q 1.5M / 3.5M / 6.5M |
|---|---|---|
| Before (degree 4) | 3.34·10⁻⁶ | 2.80 / 2.86 / 2.51 |
| After stage 1 and size optimization | 4.92·10⁻⁶ | 1.39 / 1.39 / 1.40 |
| After root optimization | 5.74·10⁻⁶ | 1.14 / 1.14 / 1.18 |
| CADO-NFS's (degree 5) | 5.89·10⁻⁶ | 1.07 / 1.27 / 1.44 |

What made the difference, in order of discovery:

1. **Many special-q per leading coefficient.** Stage 1 built one
   special-q from primes with at least two roots, giving at most 64
   roots, and found 954 raw candidates for RSA-110. CADO-NFS walks
   through products of a few small primes, including those with one
   root, up to tens of thousands of roots per coefficient, with
   `q·(2P)⁴ < m₀`.
2. **Kleinjung's transformed problem.** Searching `m̃` with
   `m̃^d ≡ d^d·a_d^(d−1)·N (mod l²)` makes `a_{d−1}` at most `d·a_d/2`,
   so the search's freedom goes into `a_{d−2}`. With both changes, raw
   candidates matched CADO-NFS's: best 49.0 against 50.0, average 58.4
   against 58.3 (log₂ of the L² norm).
3. **Size optimization by LLL.** At each translation, LLL reduction of
   the lattice spanned by `f` and `xⁱ·g`, `i ≤ d − 2`, scaled by the
   skew, finds the smallest `c·f + r·g`. Stepping one coefficient at a
   time gained 1 bit on CADO-NFS's raw candidates, where CADO-NFS gained
   6.8. LLL gets within 0.5 bits of it. The resultant becomes `c·N`,
   which the rest of the pipeline handles; a test factors with `3·f + g`.
4. **A coarse scan of translations first.** The landscape has several
   basins. Without the scan, sizes averaged 54.0; with it, 52.0, against
   CADO-NFS's 51.5.
5. **p-adic α.** Counting prime powers and multiple roots, over primes
   below 2000, rather than simple roots below 200. It matches CADO-NFS's
   α for its polynomial to two decimals.
6. **Root sieve scored by size, not just roots.** Rotations far from 0
   gain roots but grow the size. Each cell is now scored by its size
   after translation, interpolated along the row, less its root gain.
   The root sieve also counts prime powers up to 4096.
7. **Murphy's E with the large-prime bounds.** With the factor bases'
   bounds, E sat so far in the tail of Dickman's ρ that it ranked
   RSA-110's candidates in nearly random order, discarding the root
   sieve's best. CADO-NFS changed to the large-prime bounds in 2018 for
   the same reason.

Tried and dropped:

- **Least-squares rotation.** Solving for the best real rotation at a
  fixed skew and rounding improved size optimization by 2.9 bits, but
  stayed 3 bits behind CADO-NFS, because it can't multiply `f`.
- **Translations from the roots of `f`'s derivatives** as starting
  points: no better than 0.
- **Degree 5 below 360 bits.** CADO-NFS switches at about 100 digits.
  With the old search our degree-5 polynomials were worse; with the new
  one, RSA-110's degree 4 and 5 first tied (5.74 and 5.65·10⁻⁶; 1.15 and
  1.14 ms a relation on average). Below 360 bits degree 4 still wins:
  degree 5 sieved 54–61% slower at RSA-100 and 16–29% slower at 105
  digits, over 1 to 2 times each one's first special-q. From 360 bits
  degree 5 is used; see [Degree 5 at RSA-110](#degree-5-at-rsa-110).
- **Nonlinear pairs**, two cubics or two quadratics, built by Coxon's
  and Montgomery's methods in a Python experiment and scored with the
  same Murphy's E: 12 times worse than our linear pair at RSA-100, 29 at
  RSA-120 and 33 at RSA-130. Even a pair at the resultant bound only
  ties at 130 digits; [ideas.md](ideas.md#nonlinear-polynomial-pairs)
  has the numbers.

Selection now takes about 3 s at 262 bits, 26 s at 330 and about 2
minutes at RSA-110, on 10 threads.

**Past 125 digits.** Kleinjung's primes `ℓ` were about `2·m^(1/6)`,
capped at 2^15, and the leading coefficients the first 100 multiples
of 60, at every size. CADO-NFS widens both: at c140 its primes are
about 125,000 and its leading coefficients run from 1,260 to 70,000 in
steps of 420. Its RSA-140 polynomial sieved twice as fast as ours.
From 415 bits the primes now double every 25 bits (124,000 at RSA-140)
and the step every 16 bits, up to 480. Sieving with each polynomial,
one thread, 1,500 special-q, relations a second:

| Polynomial | Murphy's E, by CADO-NFS | Search, 10 threads | special-q 32M | special-q 60M |
|---|---|---|---|---|
| RSA-130, before | 4.85·10⁻¹⁰ | 12 min | 263 (at 8M) | 213 (at 20M) |
| RSA-130, after | 5.22·10⁻¹⁰ | 20 min (6 min now) | 293 (at 8M) | 239 (at 20M) |
| RSA-140, before | 2.10·10⁻¹⁰ | 62 min | 58 | 51 |
| RSA-140, after | 3.67·10⁻¹⁰ | 2 h 23 min (35 min now) | 102 | 77 |
| RSA-140, special-q past 64 bits | 4.68·10⁻¹⁰ | 38 min | 127 | 98 |
| RSA-140, CADO-NFS's | 4.58·10⁻¹⁰ | about 2 h | 121 | 103 |

Searches were timed on a fanless laptop after hours of load, so they're
long. With CADO-NFS's exact settings, the size matched its polynomial's
(lognorm 42.0 against 41.9) and sieved at 87 and 74. Most of the gap
was the special-q, below.

**The collision search's own cost.** The wider search spent all but
seconds of its time finding collisions: size optimization took 1.5 s
and root optimization 5 s at RSA-140. Three things made it slow, and
removing them leaves the candidates exactly as they were (the same
polynomials at RSA-100, 110, 130 and 140):

1. **128-bit remainders for each `(ℓ, u)` entry,** which are library
   calls. The values are below 2^40, so `a·b mod ℓ²` takes a quotient
   from floating point, off by at most one, and a wrapping remainder.
2. **Sorting about 42,000 entries per root** to find equal `u`. An
   open-addressing table, stamped per root so that clearing it is free,
   reports collisions as entries go in.
3. **An inverse of `q²` modulo every `ℓ²`, in `i128`, for every
   special-q.** At RSA-140 each special-q has one root, so this cost as
   much as the entries. The inverses of the small primes' squares are
   computed once per leading coefficient, and products over the
   special-q's first `i` primes are kept, so a special-q whose last prime
   changed costs one multiplication per `ℓ`.

At RSA-140, with a tenth of the roots, the first two took the
collisions from 727 s (partly sharing the cores) to 315 s; with a
thirtieth, the third took them from 107–115 s to 60–64 s, of which an
`i64` inverse alone gave 72–95 s.
Removing the divisions left in each entry, and halving or doubling the
table, didn't help.

**Special-q past 64 bits.** A special-q is a product of up to eight
small primes, those with the most roots first, while `q·(2ℓ)⁴` stays
below `m̃₀`. At RSA-140 that gives `q` up to 2^48, and
`l = q·ℓ₁·ℓ₂` past 2^64 once `q` passes about 2^30. The roots modulo
`q²` were kept in 64 bits, and the expansion gave up on `l ≥ 2^64`, so
only special-q below 2^29 ever produced a candidate: some leading
coefficients produced none. Now the roots are built in 128 bits, a
special-q with `q² ≥ m̃₀` is skipped (nothing it finds is near `m̃₀`),
and `l` may reach 2^126. With a tenth of the roots, RSA-140 gave 16,574
candidates rather than 2,877, and its best size went from 62.6 to 59.6.
In full the polynomial has lognorm 41.66 (CADO-NFS's, 41.87), Murphy's
E 4.68·10⁻¹⁰, and sieves at 127 and 98 relations a second against
CADO-NFS's 121 and 103 (and the previous 97 and 76). RSA-100, 110 and
130 have their special-q below 2^29 and keep the same polynomials.

**A wider root sieve.** CADO-NFS's root sieve took our RSA-140
polynomial from Murphy's E 4.68 to 5.17·10⁻¹⁰, rotating by
`j₀ = −1,044,120`; ours stopped at `|j₀| < 2^16`. Over the same 32
finalists, `j₀` to 2^18 gave 4.91·10⁻¹⁰, and 2^20 gave 5.16·10⁻¹⁰; 2^23,
or `|j₁|` to 64, or keeping four times the cells, gave nothing more.
RSA-130 went from 5.22 to 5.78·10⁻¹⁰, and RSA-100 to 120 kept their
polynomials. Each row had been sieved whole, so at 2^20 rows of 8 MB per
thread left the cache and the sieve took 206 s rather than the 70 its
width predicts; sieved 16,384 cells at a time, with each progression's
next hit carried over, it takes 18 s and finds the same cells. From 415
bits `j₀` now reaches 2^20. Sieving 15,000 special-q on one thread,
relations a second:

| | Before | After |
|---|---|---|
| RSA-130 at 8M / 20M | 320 / 254 | 344 / 268 |
| RSA-140 at 16M / 32M / 60M / 100M | 166 / 137 / 116 / 101 | 167 / 136 / 115 / 100 |

RSA-140's better E doesn't show in the sieve. Slices of 1,500
special-q varied by ±6% between the two polynomials here; they hold too
few special-q to measure gains under 10%.

Size optimization translates `f` and reduces its rotation lattice in
128-bit integers, and over half of these overflowed at RSA-110, over 80%
from 130 digits, each one a candidate dropped. Redone in `BigInt`, and
kept when the result fits in 128 bits again, they took the full search
at RSA-110 to a polynomial with a lower Murphy's E (8.44 against
9.05·10⁻⁹) that sieves better. One thread, 15,000 special-q:

| RSA-110 | Relations | Relations a second |
|---|---|---|
| At 2M, before / after | 117,813 / 138,356 | 1,139 / 1,274 |
| At 6M, before / after | 117,592 / 125,597 | 1,118 / 1,160 |

RSA-130 and RSA-140 end on the same polynomials as before, sieving
within 0.5%. A search of 1/640 the size gained more: Murphy's E rose
from 4.80 to 6.18·10⁻¹⁰ at RSA-140, 1.61 to 1.94·10⁻¹⁰ at 150 digits
and 2.45 to 3.64·10⁻¹¹ at 160. A full search at 150 and 160 digits, 8
hours or more, hasn't been run. The search takes no longer.

#### RSA-150 against CADO-NFS

CADO-NFS's polynomial search with its c150 parameters (328 leading
coefficients to 140,000, the best 72 by size root-optimized) took 21
core-hours, half our full search's 41, and its polynomial sieved 19%
faster than ours. Predicted sieving for RSA-150 on 10 threads, from
about 10,000 special-q at each of 10M, 20M and 40M, with factor bases
of 67.5M, 29/30-bit large primes and `I` = 2^14:

| Polynomial | Murphy's E, by CADO-NFS | Hours |
|---|---|---|
| Ours, full search, `j₀` to 2^20 | 5.93·10⁻⁷ | 30.7 |
| Ours, an eighth of the search, `j₀` to 2^20 | 5.64·10⁻⁷ | 34.5 |
| Ours, an eighth of the search, `j₀` to 2^23 | 5.93·10⁻⁷ | 29.9 |
| CADO-NFS's best | 6.35·10⁻⁷ | 24.9 |
| Our root sieve on the same candidate, `j₀` to 2^20 / 2^23 | 5.83 / 6.32·10⁻⁷ | 29.2 / 25.9 |
| CADO-NFS's second best | 6.29·10⁻⁷ | 31.1 |

Root-optimizing CADO-NFS's 72 candidates with ours showed the gap was
the width of the root sieve, not its scoring: CADO-NFS's best needed
`j₀` of about −5.25 million in our frame, past 2^20. The last row
shows Murphy's E failing to rank at this size: CADO-NFS's two best are
within 1% by E and 25% apart in sieving. Which of the top few sieves
fastest decided more than anything else here; see test-sieving in
[the ideas](ideas.md). The search's leading coefficients
stop at 48,000; 63 of CADO-NFS's 72 were above that.

#### Degree 5 at RSA-110

Degree 5 started at 370 bits, just above RSA-110's 364. With the
current search, RSA-110's degree-5 polynomial has a lower Murphy's E
than its degree-4 one (5.96 against 8.44·10⁻⁹, by CADO-NFS), but more of
its values split at the small special-q the run needs. One thread,
15,000 special-q, relations a second:

| special-q | 1.25M | 1.5M | 2M | 3M | 6M |
|---|---|---|---|---|---|
| Degree 4 | 1,287 | 1,285 | 1,273 | 1,236 | 1,157 |
| Degree 5 | 1,440 | 1,391 | 1,308 | 1,176 | 1,018 |

Whole runs on 10 threads, the same build otherwise:

| | Degree 4 | Degree 5 |
|---|---|---|
| Polynomial | 63 s | 24 s |
| Sieving | 32 min 54 s, 9.29 million relations to special-q 2.44M | 28 min 22 s, 8.39 million to 2.14M |
| Filtering and matrix | 5 min 26 s | 2 min 47 s |
| Square roots | 13 s | 24 s (the first dependency gave no factor) |
| Total | 39 min 43 s | 32 min 04 s |
| Peak memory | 2.49 GB | 2.20 GB |

At 105 digits (348 bits) degree 4 sieved 16–29% faster and at RSA-100
54–61%, so degree 5 now starts at 360 bits.

### Sieving

A lattice siever: for each special-q ideal, a basis reduced for the
polynomial's skew, and a `2^I` by `2^(I−1)` region, with primes below `I`
sieved row by row and larger ones walked from hit to hit by Franke and
Kleinjung's method.

| Change | Effect |
|---|---|
| Lattice siever instead of a line siever | Needed to scale; with the line siever's parameters it wasn't faster at first |
| One bucket per slab for large primes | Each large prime is walked once per special-q, not once per slab |
| Franke–Kleinjung step by multiplying, not branching | Its case is close to random |
| 32-bit Euclid for root inverses and steps, four primes at once | Their division chains overlap |
| Small primes carry their first hit from row to row | Saves two divisions a row |
| Candidate scan 32 positions at a time | Together with the four rows above, 90 digits: 18.1 s → 10.4 s for the same 138 special-q on one thread; a full matrix in 265 s instead of 559 s on ten |
| Resieving candidates one by one, with a bitset of marked offsets | 64 KB instead of 512 KB, keeping the bucket scans in L1. RSA-110: 2–3.5% faster |
| Remainders by multiplying in the resieve, by Lemire, Kaser and Kurz's method | Each row's first hit and each candidate's test took a division per prime from 256 to `I`; now a multiply by `⌈2^64/p⌉`, and a compare for the test. Same relations; one thread: RSA-110 99.4 → 91.5 s a slice, RSA-140 269 → 256 s |
| The resieve tests each candidate against 16 primes at once, by Granlund and Montgomery's divisibility test, and takes each row's first hits from the sieve | An odd `p` divides `n` when `n·p⁻¹ mod 2^32 ≤ ⌊(2^32 − 1)/p⌋`: 32-bit multiplies, which vectorize, where the 64-bit ones didn't. The sieve keeps each prime's first hit per row as it goes rather than the resieve finding it with two remainders, which alone gained 0.4%. Same relations; one thread: RSA-120 635–640 → 661–670 relations a CPU-second, RSA-140 152 → 160. A first version whose loop over the 16 didn't vectorize was 5% slower; 8 or 32 at once are the same as 16. Efficiency cores and 10 threads within noise |
| 8 more bits of algebraic slack from 130 digits | Candidates were allowed the primes below 30's average share, and values with more and a large cofactor fell short: CADO-NFS's `las` found 17% more relations at RSA-140 with the same polynomial and parameters. One thread, 15,000 special-q: RSA-140 14% more relations, 143 → 156 a second; RSA-130 16% more, 345 → 367. At RSA-110 it cost 17.5%, so it starts at 130 digits |
| Only odd `x` on even rows | Where `i` and `j` are both even, so are `a` and `b`. RSA-110: 3.3% faster |
| Bucket fill on the GPU, in the command-line tool on macOS | For each special-q, the M4's GPU, through Metal, transforms the roots of the primes from a slab up, walks them, and writes their hits into the buckets as the CPU lays them out: each group of 256 primes within a slice counts its hits per slab, prefix sums place the groups, and they walk again to write. That was 40% of the time on the CPU at RSA-150, by sampling: 40 ms a side a special-q on all ten cores against 13.9 ms on the GPU. Same relations; ten threads, sieving a slice of special-q: RSA-150 48.5 → 31.4 s, RSA-140 11.1 → 7.5 s, RSA-130 12.5 → 9.5 s, RSA-120 3.6 → 2.7 s, RSA-110 4.6 → 3.4 s, 90 digits 2.8 → 1.9 s, 81 digits 5.0 → 4.1 s. Peak RSS at RSA-150 4.7 → 3.6 GB, the buckets in one array sized ahead rather than vectors that grow. From 2^18 bucketed ideals, about 80 digits; the siever fills them itself if the GPU fails or they don't fit, and without a GPU, elsewhere and in wasm. Since then: each thread has the GPU fill the next special-q's buckets while it sieves this one, from two sets of buckets, as it had waited for the GPU 7.5 to 12% of its time at 95 digits with the GPU half idle (sieving 172 → 154 s, RSS 879 → 984 MB); and the GPU walks the primes from `I` up rather than from a slab up, as the siever's own walks of the primes in between, each hitting a slab only a few times, cost about four times as much a hit as a bucket's and were 47% of its time at 95 digits, 36% at RSA-120 (sieving a slice 1.5 and 1.4 times as fast; a whole 95-digit factorization 210 → 144 s, RSS 987 MB → 1.54 GB). Against the CPU alone now: 80 digits 34.8 → 20.2 s, 95 digits 32.2 → 13.5 s, RSA-120 11.7 → 5.5 s. The siever also no longer keeps the primes from `J` up whose root makes every hit fall in row 0, which has no candidates, so that both paths divide them out alike. Those two together took RSA-150's buckets to 14.3 GB with ten threads (peak RSS 4.9 → 14.6 GB), so the buckets now have a budget, a quarter of the RAM or `--gpu-memory`, and each sieve takes the fastest layout that fits: from `I` with two sets, from `I` with one, from a slab with two, from a slab with one. At RSA-150 one set is the faster anyway, the GPU keeping up: a slice 92.9 → 85.8 s at 8.1 GB; with 4 GB, from a slab with one set, 117.9 s at 4.9 GB, against 129.3 s before the GPU walked ahead |
| 4-byte bucket entries | An offset and the prime's place in a run of up to 2¹³ bucketed primes with one `log`, each run's start marked in every bucket, rather than the offset, `log` and prime in 8 bytes. Same relations; RSA-120, 150,000 special-q on ten threads: peak memory 610 → 470 MB, time even to 5% faster (181 → 172 s over four interleaved runs each, run order moving either by 10%); one thread even, where an earlier try had been 2–3% slower |

Tried and dropped:

- **Leaving even-even positions out of the buckets too:** slower, as the
  branch mispredicts.
- **The resieve finding primes from 30 rather than 256,** so that
  trial division tries only the 10 unsieved primes directly: under 1%
  faster (RSA-140 109.0 → 108.7 s a 6,000-wide slice, RSA-110 91.9 →
  91.3 s), the same relations with their primes in another order. From
  64: the same.
- **Plain byte adds** in the sieve rather than saturating ones: no
  difference, with the same relations; the loops wait on memory, not
  on the adds.
- **Eight lanes** in the batched root and step setup rather than four:
  5–7% slower.
- **Fewer rows per special-q,** as `las` sieves: at RSA-120, one thread,
  15,000 special-q, 1,024 rows rather than 2,048 found 28% fewer
  relations 3–5% faster (at 4M, 636–651 → 666–672 a second; at 8M,
  529–535 → 553–557), and 512 rows were slower. Making up the relations
  takes special-q from 4M to about 9.4M rather than 7.9M, where they come
  18% slower, so it's a wash. The top 1,024 rows still give about 600
  relations a second at 4M, more than the special-q at the end of the
  range; near 8M about 480, so choosing the rows per special-q might
  save a percent or two at the top of the range.

**Compared with CADO-NFS's `las`.** On the same RSA-110 polynomial and
settings, one thread, special-q 6.5M to 6.503M: cofox found 7,654
relations in 18.9 s (2.48 ms each), `las` 5,587 in 17.1 s (3.06 ms).
`las` sieves only about 700 of the 2,048 rows per special-q. So the inner
loops aren't where cofox was behind; the polynomial was.

### Large primes and cofactors

Each side has a factor-base bound, a large-prime bound and a cofactor
bound, as in CADO-NFS, with up to three large primes a side and special-q
and large primes up to 2⁴⁰.

| Change | Effect |
|---|---|
| Two-prime cofactors past 2⁴⁴ split by 64-bit ECM | 32 curves, `B1 = 200`, `B2 = 5000`, bounds worked out at compile time. Two 31-bit primes: 297 µs → 38 µs; sieving with two 28-bit large primes a side 2.1 times as fast. Rho stays below 2⁴⁴, where it's faster |
| Cofactors past 2⁶² get a quick P−1 alone | Nearly all have a prime too large; the ECM curves found relations at a twentieth of the sieve's rate. 3.3 times the relations a second with two large primes, 3.8 with three |
| Two large primes a side with smaller factor bases from 364 bits | RSA-110: 4 h 56 min → 3 h 19 min on 6 threads. It needed 10.1 million relations rather than 6.3 million, but each special-q gave over twice as many |
| Small primes divided out in 32-bit pieces | No 128-bit division in software |
| Splits wait until both sides pass the cheap tests | A cofactor is first checked for size, `B² ≤ c < L²` and a base-2 probable-prime test; only then are the 2LP splits run, rational side first. RSA-130 slice at 8M with two large primes: 1.03 million rational splits (98,000 successes) → 5,800, split time 2.5 s → 0.27 s, sieving 38.4 s → 36.5 s (5%), the same relations |

Tried and dropped:

- **Two large primes at 90 digits:** more relations, but a full matrix
  later (738 s against 559 s), before the 64-bit ECM splitter existed.
- **CADO-NFS's parameters at 90 digits:** 366 s to enough relations
  against 270 s with this table's larger factor bases. Below 364 bits
  the table still uses large factor bases with one large prime a side.
- **Three large primes:** supported, but below 600 bits they cost more
  per relation than they gain. At RSA-130 (factor bases 10M, 28/29 bits)
  an algebraic cofactor bound of 82 bits gave 14% more relations than 2LP
  with the quick P−1, and 49% more with 200 ECM curves per cofactor, the
  most any splitter could find. But the sieve and resieve alone took
  about 64 s a slice against 2LP's 36 s, so even free splitting loses.
  At RSA-140 (factor bases 20M, 29/29 bits) an algebraic bound of 87 bits
  took 1.6 times as long a slice for about the same relations: 264
  core-hours to enough relations against 174.
- **Batch cofactorization** (Bernstein's) with two large primes: on that
  slice the 2LP splits that fail cost 0.9 s of 38 s, all batch could save,
  and the successes still need splitting, since a gcd says a cofactor is
  smooth without giving its primes. Deferring the splits saved more.

**Parameters for 120 to 140 digits.** No trial factorization is quick
enough to compare settings at these sizes, so each candidate sieved
2000-wide slices of special-q from 250,000 to 32 million (128 million at
140 digits) on one thread, and the time to reach the relations needed
was added up, a relation counting `1/m` for the `m` algebraic primes it
has in the range sieved, since it is found again under each. That
predicted 1.6% duplicates from 2.0 to 2.1 million, against 1.2%
measured, and makes starting low cost more than it saves:

| | Best | Runner-up | Worst tried |
|---|---|---|---|
| RSA-120 | factor bases 5M, 27/28-bit large primes, `I` = 2^12, from 4M: about 10 core-hours | CADO-NFS's c120 parameters, within 4% | 8M, 28/28 bits, `I` = 2^13 (the old guess): about 20% more per relation |
| RSA-130 | factor bases 10M, 28/29 bits, `I` = 2^13, from 8M: about 37 core-hours | CADO-NFS's c130 parameters: 39 | 10M with 29/29 bits: 47 |
| RSA-140 | factor bases 20M, 29/29 bits, `I` = 2^13, from 32M: about 174 core-hours (30M: 172) | 20M with 28/29 bits: 178 | CADO-NFS's c140 parameters (30/30 bits): 244 |
| RSA-150 | factor bases 67.5M, 29/30 bits, `I` = 2^14, from 10M: about 32 hours on 10 threads | the same with `I` = 2^13: 42 | 30M, 29/30 bits, three large primes: 54 |

The relations needed are `0.56·(π(2^lpb₀) + π(2^lpb₁))`, from the real
RSA-120 run, which needed 12.2 million; the RSA-120 and RSA-130 rows
were chosen with 0.66.

Real runs with these rows, on an M4 MacBook Air with 10 threads (4
performance and 6 efficiency cores):

| | RSA-120 | RSA-140 | RSA-150 (aee9813, with the GPU) |
|---|---|---|---|
| Total | 2 h 03 min, with 3 min of polynomial search | 59.5 h, with the polynomial from the tuning (its search took 62 min while sharing the cores) | 33.1 h, with a polynomial chosen beforehand (about 26 min of search) |
| Sieving | 1 h 51 min, special-q 4M to 8.5M | 54.7 h, special-q 30.6M to 75.7M | 22.6 h, special-q 10M to 19.2M |
| Relations | 12.19M distinct of 13.48M | 39.2M distinct of 46.1M | 56.3M distinct of 64.5M |
| Relations needed | 0.56 of the large primes | 0.65: 36.0M, found by replaying the saved relations | at most 0.68, where the check passed, against the row's 0.55 |
| Filtering and matrix | 6.8 min | 4.7 h | 10.5 h: 6.96M columns, 0.69 s a step of block Lanczos |
| Square roots | 15 s a dependency; the first 8 failed, by chance | 90 s a dependency; the second split | 140 s; the first split |
| CPU time | 18.3 core-hours | 538 core-hours | 293 core-hours |
| Peak resident memory | 8.0 GB (5.8 GB after 8b4c806) | 14.8 GB | 11.2 GB; 8.1–8.7 GB sieving, 6.3 GB in block Lanczos |

RSA-140 took twice the model's 30 hours: it needed 16% more relations
than the RSA-120 ratio predicted, its 10 threads sieved at about half
the rate the one-thread slices implied, and the matrix took hours rather
than minutes. A profile of the running sieve put 40% of the time in
each special-q's prime setup and bucket fill, 37% in sieving and 23% in
resieving, with cofactorization about 1%.

RSA-150 took 22.6 hours to sieve against 14 to 18 forecast from
slices: it needed about a quarter more relations than the row's model,
as RSA-140 had, and the fanless Air ran about 30% slower under hours of
load than in 90-second slices. Its matrix, 6.96M columns, took a third
of the run.

RSA-140 also sieved 9% more relations than it needed. The readiness check
ran after every 10% more relations, and missed the point at 35.6M to
pass at 39.2M. Replaying the saved relations showed the surplus of rows
over columns after pruning climbing steadily once any rows survive,
from −2.0M at 28.5M relations to 0 at 36.0M, and each check taking
17 s while the sieving threads went on. The check now extrapolates
from the last two surpluses to when the next should be, between 1% and
10% more relations, which on that curve stops within 1% of the point:
about 4 hours less sieving at RSA-140.

The polynomial search's budget doubled every 20 bits, which took
RSA-130's search 31 minutes on 10 threads; past RSA-110 it now doubles every 30,
as CADO-NFS's does.

### Filtering

Duplicates and singletons are removed, then clique removal drops surplus
rows in groups linked by weight-two columns, and merging eliminates light
columns along a minimum spanning tree of their rows' sums, until rows
average 70 entries. At 90 digits the matrix shrinks from 776k × 732k to
186k × 186k.

The merge target was swept on RSA-110's relations:

| Target density | Matrix step | Peak memory |
|---|---|---|
| 50 | 655 s | 5.6 GB |
| **70 (kept)** | 558 s | 7.0 GB |
| 90 | 559 s | 7.3 GB |
| 120 | 557 s | 7.3 GB |
| 160 | 609 s | 8.1 GB |

### Linear algebra

Montgomery's block Lanczos, 64 vectors at a time, or 128 natively for
matrices of 20,000 columns or more, shared by both sieves.

| Change | Effect |
|---|---|
| Threads take pieces of work as they become free | Faster cores do more. 90 digits: 1690 s on one thread → 24 s on ten, with filtering |
| The 48 densest rows, quadratic characters among them, left out of the iterations | Satisfied in the final elimination instead |
| `B` stored once in 2048 × 2048 blocks of 16-bit offset pairs | Both products run block by block, in L1. 90 digits: 24 s → 17 s on ten threads, half the memory |
| Entries round-robin over each block's columns, and a by-column copy for `Bᵀw` | The small primes' rows put several entries in one column, and `Bᵀw` added them into one word in a chain, each waiting on the last. RSA-110: 27.5 → 18.4 ms a step; matrix step 931–963 s → 574 s. The copy is left out in wasm for memory |
| 128 vectors at a time in a NEON or SSE2 register, from 20,000 columns | Half the steps. A step's products cost about the same, 8.4 rather than 7.9 ms at 150,000 columns, but its vector work twice as much. One thread: 100,000 columns 6.8 → 5.6 s, 150,000 18.1 → 13.6 s; 10,000 columns 10% slower. RSA-120 on ten threads, two runs each on a busy machine: 372 and 420 s → 328 and 383 s, about 12%; its block vectors no longer fit in L2 |

Tried and dropped:

- **4096-row blocks:** 28% slower; 8192 was slower still, and stopped
  after 2 h 18 min.
- **Summing each column in a register in `Bᵀw`,** and **stripes** of
  columns: no gain.
- **128-bit words as `u128`:** the compiler splits each xor in two, and an
  entry of the products took 0.62 ns rather than 0.45.
- **4-bit tables for the 128-bit vector updates,** 8 KB rather than 64:
  faster alone, but a whole solve took 18 s rather than 14.
- **Fusing the vector passes** (the three inner products in one pass,
  the `X` update with the next `V`): slower, 13.8–16.0 s → 17.3–18.7 s at
  150,000 columns and 195–205 s → 236–250 s at 500,000, on one thread.
  The fused passes keep 192–256 KB of tables live rather than 64, past
  L1, and the misses cost more than the vector reads saved.
- **128 vectors at a time in wasm, in `v128` registers:** about 1.6× slower
  than 64 in Node at 30,000 to 200,000 columns (200,000: 33 s → 54 s).

### Square root

The algebraic square root is found modulo an inert prime by
Tonelli–Shanks in `F_(p^d)`, lifted by Newton's method and checked
exactly.

| Change | Effect |
|---|---|
| One dependency at a time on all threads | Each gives a factor with probability about 1/2, so few are needed. 90 digits: 63 s → 25.6 s a square root on six threads |
| NTT multiplication and Barrett reduction | num-bigint multiplies two 64-million-bit numbers in 6 s and takes a remainder in 15. Products now go through number-theoretic transforms modulo two primes below 2⁶², remainders through Barrett's method with a Newton reciprocal, and the lifting goes up by powers of `p` ending just past the bound. RSA-110: 339 s → 84 s natively, 40 → 6 minutes in wasm |
| Products of polynomials transforming each coefficient once | Rather than both operands of every product of two coefficients: about 3 times fewer transforms. RSA-110's first dependency on 6 threads: 63 s → about 40 s |
| Batched Barrett reductions | The reciprocal and modulus transformed once for all of a polynomial's coefficients, and each coefficient and prime its own job: → about 33 s |
| Transforms in cache-sized blocks, each level's twiddle factors in order | Inside a block, each level read its twiddles at a stride across a table of `n/2`: → about 22.5 s |
| The rational side as one product tree | A modular power for each of hundreds of thousands of primes, on one thread, became words multiplied up on all threads and reduced once: → about 18 s |

On one thread the two primes go one after the other, which halves the
memory. In wasm, RSA-110's square root takes 195 s instead of 364 s, at
1.8 GB on its own instead of 1.4 GB, which still fits in the memory the
matrix step leaves: the whole run peaks at 3.6 GB, as before.

Tried and dropped:

- **Shoup's multiplication** by the twiddle factors, and **radix-4
  passes** over the large levels: no faster, as the transforms are
  limited by memory rather than arithmetic.
- **Both primes at once in products of polynomials:** about 2% faster
  natively, but 2.3 GB in wasm.
- **Nothing to fix at degree 5:** the degree-5 RSA-110 run's square root
  took 24 s against degree 4's 13 s, but it tried two dependencies, the
  first giving no factor, as about half do. Each took 11.8–12.0 s for
  1.10M relations, against 13.3 s for 1.40M at degree 4.

### Memory

| Change | Effect |
|---|---|
| Relations packed in one vector of words, pairs seen as 64-bit fingerprints | 90 digits: relations in 526 MB instead of 977 MB |
| Relations and matrix rows in fixed 16 MB chunks, pruning in passes, letting go of the duplicate check before filtering | RSA-110 fits the browser's 4 GB: 2.6 GB peak loading, 3.6 GB through the matrix and square roots |
| Each linear-algebra stage takes the last one's data instead of copying it; dependencies kept as one word per relation; square roots read only `(a, b)` and the rational primes from the store | RSA-120 from its saved relations: live heap peak 4.49 → 2.99 GB, macOS peak footprint 6.48 → 4.43 GB, RSS 8.41 → 5.76 GB. Block Lanczos went from 4.10 to 2.13 GB and the dependencies from 4.49 to 1.46 GB; sieving takes about 50 MB a thread |
| The command-line tool spills the relations to a temporary file once the quadratic characters are taken, before filtering, and reads them back for the square roots. Filtering frees dead rows as they go, rebuilds its column index after clique removal and whenever it grows to twice what it needs, and gives one-row sets no allocation | RSA-140 from its saved relations, live heap: filtering's peak 8.08 → 6.57 GB, with 4.9 GB of relations on disk. Loading, at 11.0 GB with the relations and matrix rows both held, is now the peak |
| The store keeps only `(a, b)` and the rational primes, which the square roots need, not the algebraic primes the matrix rows already cover; the duplicate check grows at three quarters full rather than half; records take a 32-bit start each rather than 64 | RSA-140 at the end of loading its 39.2M relations: physical footprint 11.1 → 7.5 GB, in the same 4.5 minutes. The algebraic primes were 2.5 GB, two thirds of the primes stored. Relations can no longer be added after the matrix is solved, which nothing did |
| Filtering lists the rows only of columns light enough to merge, 30 rows or fewer, and lists any that become light later in one pass; the heavy ones, such as the column in every row, were most of its index | RSA-120: filtering and block Lanczos 2.79 → 2.25 GB of RSS, the same matrix; filtering itself 7.2 s either way, and no column needed listing later |
| With `--save-relations`, the matrix's rows wait in `FILE.rows`, about 130 bytes a relation: memory holds only the duplicate check and a column for each large prime, in a table of 64-bit fingerprints rather than a `BTreeMap`; the checks for enough relations prune in passes over the file; only the rows that survive pruning are read back, and each dependency's relations for its square roots | RSA-120 from its 11.6M saved relations, RSS by stage: loading 2.0 → 0.6 GB, filtering and block Lanczos 2.25 → 1.85 GB, square roots, the peak, 5.0 → 3.8 GB; macOS peak footprint 3.65 → 3.25 GB; the same matrix and dependencies, a check 3.3 → 10.4 s. 90 digits from scratch: 157 s either way, peak footprint 853 → 571 MB |
| The command-line tool's allocator maps blocks of 1 MiB or more from the system and unmaps them when freed, keeping up to 16 of them, 256 MB, to reuse. macOS's malloc kept freed large blocks with little limit, counted against the process: the RSA-120 square root alone, 1.3 GB live on ten threads, had a 3.0 GB footprint. Unmapping every block cost block Lanczos about 10%, as it frees and takes vectors of the same few sizes each step; keeping a few brought that back | RSA-120 with the rows on disk: peak footprint 3.22 → 1.95 GB, RSS 4.33 → 3.42 GB, in the same time, 458 s to the dependencies and 479 s to the factor. RSA-110 from its saved relations: 2.31–2.48 → 1.88–2.04 GB. One-thread sieving and the quadratic sieve unchanged. `malloc_zone_pressure_relief` after each parallel step didn't help |

## The browser

The page runs the same library as wasm, with Web Workers in place of
threads. Natively the arithmetic is about 3 times as fast.

| Change | Effect |
|---|---|
| 32-bit limbs | See [arithmetic](#arithmetic) |
| A second build for the wide-arithmetic proposal | `i64.mul_wide_u` lets wasm use 64-bit limbs. In headless Chrome: ECM on RSA-100 7.75 s → 2.78 s; GNFS sieving 6.99 s → 5.40 s; the quadratic sieve 2%. The worker checks support with a 34-byte module and falls back |
| SIMD (`simd128`) in that build, which every browser with wide arithmetic has | The compiler vectorizes loops in the sieves. In Node, without wide arithmetic: the quadratic sieve on a 76-digit number 59–60 s → 49 s, GNFS sieving at 90 digits 2.52 → 2.36 s; ECM unchanged |
| No by-column copy of the matrix on one worker | Saves memory; the round-robin order alone took `Bᵀw` from 27.5 to 21.4 ms a step |
| The matrix in parts, one a worker, summing vectors with each other | RSA-100 in Node, 3 million relations: the matrix 335 s on one worker → 120 s on eight (166 s on two, 128 on four), with the collector holding none of it |

**The matrix across workers.** Wasm in the browser has no shared-memory
threads without cross-origin isolation, and a worker can't wait for a
message in the middle of a call, so block Lanczos runs as a state machine
on each worker, over a run of the matrix's columns. A worker keeps its
columns' entries and its words of every block vector. Each step needs two
sums over all the workers: `BV`, a word per row, and the three 64 × 64
inner products. Each worker gives out its share, the workers xor them by
reduce-scatter then all-gather over a port between each pair, and each
goes on from the sum, making the same choices as the rest. The random
start depends on a column's index in the whole matrix, so the answer is
the same however it is split.

With a part a worker's entries are small enough to keep the by-column
copy, which alone took one part from the old 335 s to 280 s. On eight
workers a step takes 26.5 ms: 12 of the worker's own work and 14.5
summing, of which the summing itself, timed alone, is 5 ms. The rest is
waiting for the slowest worker: the parts are even over the whole run
(52–56 s each), but this laptop has four fast cores and six slow, and
whichever parts run on slow ones that step hold up the others.

## Ways of measuring that paid off

- **A fixed slice of special-q.** Sieving 3,000 special-q at a few points
  of RSA-110's range on one thread, with the relations' checksum,
  separates siever speed from yield, and catches changes that alter the
  relations found.
- **Comparing with CADO-NFS's tools.** Building `las`, `polyselect`,
  `polyselect_ropt` and `polyselect3` showed which stage was behind: the
  siever matched `las`; CADO-NFS's polynomial sieved 2.0–2.6 times as
  fast in our own siever; CADO-NFS's root optimizer on our finalists
  reached Murphy's E 5.74·10⁻⁶, showing the loss was in root
  optimization; and `polyselect3` scores polynomials on one scale,
  independent of the machine.
- **Feeding one stage's input to both programs.** Size-optimizing
  CADO-NFS's raw candidates with our code isolated size optimization
  from stage 1. (Run CADO-NFS's `polyselect` on one thread for this:
  with several, its output interleaves.)
- **Checking the machine.** Two things made timings wrong. A backup
  running alongside pushed the load average to 59. And a resumed Claude
  Code session ran at macOS's background priority (`ps -o pri` showed 4
  instead of 31), confined to the efficiency cores and about 4 times
  slower. Re-running a known slice first catches both.

## Not yet tried

- **The quadratic sieve against msiqs:** direct one-hit and two-hit loops
  for large primes, smaller factor bases, and an unrolled two-root loop.
- **The default thread count:** the efficiency cores add little to
  sieving, and 4 threads may do as well as 10.
- **Batch cofactorization with three large primes** past 130 digits, if
  three large primes start to pay there.
- **Block Lanczos past a few million columns:** at RSA-150 the two
  sparse products were 86% of each step, the vector work 8%. A block
  vector there is 111 MB, so a 2048 × 2048 block holds about 40 entries
  and nearly every one reads its word from a different cache line in
  memory. 256 vectors at a time would halve the steps for the same
  lines read; blocks taller or wider on the side that is read might
  reuse lines.
- **Further square-root work:** less padding to powers of 2, and keeping
  idle threads busy where a step has fewer jobs than threads.
