# Topic 2: Radar waveform design under interference: student package

## Files
- `problem.py`: `load(path)` returns the data of one instance (`param`); `objective(x, param)` is the objective,
  and `project(x, param)` the projection onto the constraints.
- `public/`: the 12 public instances, three of each type (`A_1.npz` ... `D_3.npz`).
- `test_solver.py`: runs your solver exactly as in grading, and shows its status, time and objective value.
- `example_solver.py`: a minimal solver that shows the interface.
- `common/`: the code that runs and scores a solver. Do not modify it.

## Quick start
```
python test_solver.py example_solver.py
python test_solver.py my_solver.py --only B_1.npz --run short
```

## The problem
```
minimize   f(x) = (1/N) * sum_i x^H A_i x
subject to |x_n| = 1   for n = 0, ..., N-1        (x is complex; only the phases are free)

A_i = c_i c_i^H      for interference source i   (positive semidefinite; x^H A_i x = |c_i^H x|^2)
A_i = - s_j s_j^H    for wanted signal j         (negative semidefinite; only in some types)
A = sum_i A_i        (Hermitian; it may have negative eigenvalues when there are wanted signals)

c_i[n] = a_i * exp(-((n - tau_i) / L_i)^2 / 2) * exp(2 pi i (f_i n + beta_i n^2 / 2))
s_j[n] = b_j * exp(2 pi i (g_j n + eta_j n^2 / 2))
```
Data of an instance (`param = load("public/A_1.npz")`):
- `param.A` (N x N, complex Hermitian): the sum of all the matrices A_i
- `param.C` (N x K): column i is c_i; `param.S` (N x J): column j is s_j (J = 0 in some types). The single
  matrices are not stored (there are thousands): A_i = outer(C[:, i], conj(C[:, i])), or minus the same with S
- `param.freq`, `param.tau`, `param.width`, `param.chirp`, `param.amp` (K each): f_i, tau_i, L_i, beta_i, a_i
- `param.s_freq`, `param.s_chirp`, `param.s_amp` (J each): g_j, eta_j, b_j
- `param.N`, `param.K`, `param.J`: numbers of samples, interference sources and wanted signals
- `param.x0`: a starting point: the linear chirp x0[n] = exp(i pi n^2 / N)

Solution: a complex vector `x` of length N. A NumPy array or a PyTorch tensor.
Projection: every entry is divided by its modulus (an entry equal to 0 becomes 1); the length must be right and the entries finite.

Baselines (to implement yourselves): gradient descent on the phases with backtracking, and the power-method-like iteration x <- phase((lam I - A) x), where lam is the largest eigenvalue of A and phase(y) = y / |y| entry by entry (it never increases the objective).

Types of instances:
- A. Short pulse, one wanted signal
- B. Crowded band
- C. Crowded band, 16 wanted signals
- D. Long pulse, crowded band

## Your solver
```python
def solver(param, max_time):
    ...            # your method
    return x
```
The hidden instances are run twice: a short run with max_time = 5 seconds and a long run with
max_time = 20 seconds, on one CPU core. Loading the data does not count; the time runs from the call
until your function returns. Your function receives max_time, so it may use a different method in each run. Leave a safety margin
(for example, return by 0.9 max_time): a solver that returns late gets nothing on that instance.
We project the x that you return and compute its objective.

## Scoring
In each run, on every hidden instance, we compare the value of the objective at the point your solver returned
with the values of the other groups with your topic, and with the baselines. Lower is better; values that are
practically equal count as equal. Only the value counts, not the time: a solver that returns after 10 seconds
has no advantage over one that uses all 20.
A solver gets nothing on an instance if it fails, returns after max_time, or returns something that cannot be
projected (a wrong shape, or entries that are not finite).
We do not publish the values that our solvers reach, or the best values that we know: implement the baselines
yourselves, compare with them, and explore
how far you can get.
