# Bak-Sneppen Model: Session Notes

**Date:** 2026-10-12
**Context:** Applied Physics 195, Machine Problem 3 (`RIVERA_MP3_AppPhy195.ipynb`)
**Purpose:** Journal entry and context file. Read this first to pick up where we left off.

---

## 1. The model (quick reference)

Toy model of co-evolution that shows self-organized criticality (Bak and Sneppen, 1993).

**Rules**
1. N species on a ring (1D, periodic boundaries), each with fitness f_i ~ U[0, 1].
2. Each step: find the species with the **lowest** fitness.
3. Replace it **and its two nearest neighbors** with fresh U[0, 1] values.
4. Repeat.

**Expected behavior**
- Stationary state: fitness is roughly uniform on [f_c, 1] with f_c ≈ **0.667** in 1D (about 0.33 in 2D).
- The minimum occasionally dips below f_c, which starts an **avalanche**.
- Avalanche sizes follow a power law, P(s) ~ s^(-τ), τ ≈ 1.07 in 1D.
- Mean-field version (random neighbors) gives τ = 3/2.
- Dynamics show punctuated equilibrium: long quiet stretches broken by bursts.
- Related: extremal dynamics, invasion percolation, sandpile (BTW) model, Kauffman NK model.

**Caveats:** very stylized; no exact solution in finite dimensions (f_c is numerical); real-world power laws in extinction data are debated.

---

## 2. Code review outcomes

### Original buggy version (initial paste)
- `lattice[lattice_size]` is out of bounds (IndexError when min is at index 0). Should wrap to `N - 1`.
- `if` / `if...elif` chain was fragile. Use modulo instead.
- `history = [lattice]` stored a reference, not a copy, so the first entry was overwritten.
- No `return`.
- `np.min` + `np.where` is clunky; `np.argmin` is cleaner.

### Second version (with `mins_idx`, `mins_val`, `history`)
Verified **correct** as Bak-Sneppen:
- Ring with periodic BC via `(i + j) % N`.
- Selects global minimum with `argmin`, replaces min and both neighbors.
- Records the min index/value *before* the update (correct).

Notes, not bugs:
- `np.flip(history, axis=0)` reverses time (row 0 = final state).
- Transient: discard the first several×N steps before computing statistics.

### Final preferred version (keeps full history, preallocated)

```python
def simulate_lattice(N, steps):
    lattice = np.random.rand(N)
    history = np.empty((steps + 1, N))
    history[0] = lattice
    mins_idx = np.empty(steps, dtype=int)
    mins_val = np.empty(steps)

    for t in range(steps):
        i = np.argmin(lattice)
        mins_idx[t], mins_val[t] = i, lattice[i]
        lattice[[(i - 1) % N, i, (i + 1) % N]] = np.random.rand(3)
        history[t + 1] = lattice

    return lattice, mins_idx, mins_val, history
```

Row `t` of `history` is the state after `t` updates (row 0 = initial). The user wants to **keep** the history for plotting. For large runs, use `float32` or store every k-th step.

---

## 3. Plotting recommendations

The raw fitness heatmap is a poor choice: after the transient, most sites are uniform noise above f_c, which hides the avalanche structure.

Better plots:
1. **Space-time plot of the minimum's position** (`mins_idx` vs `t`). This is the classic BS plot. Use the last few thousand steps with `','k'` markers.
2. **Histogram of the final (or pooled late-time) fitness**, with a vertical line at 0.667. It should be flat above f_c.
3. **Minimum fitness vs time** with a line at f_c.
4. **Avalanche size distribution**, log-log with log-spaced bins. Define an avalanche as a run of consecutive steps where `mins_val < λ` (e.g. λ = 0.65). A straight line indicates SOC.
5. **Heatmap, if wanted:** zoom into the last ~2000 steps and use `origin='lower'`, `extent=[0, N, steps-2000, steps]`. Plotting `history[-2000:] < 0.667` as a binary map highlights active sites much better than raw values.

---

## 4. Suggested next steps

- Run longer (10^5 to 10^6 steps) and drop the first few thousand steps as transient.
- Reproduce f_c ≈ 0.667 from the histogram.
- Extract avalanche statistics and fit τ (compare with ≈ 1.07).
- Optionally implement the mean-field variant (two *random* neighbors) and compare τ to 3/2.
- Optionally try a 2D lattice and check f_c ≈ 0.33.
