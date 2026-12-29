# Pyomo exercises for *Power Generation, Operation, and Control*

Hands-on exercises for Wood, Wollenberg and Sheblé (3rd edition, 2014), building up to a full security-constrained unit commitment (SCUC) and its market pricing.

## Setup

```bash
cd exercises
pip install -r requirements.txt
jupyter lab
```

Open the notebooks **from this folder**, so that `import powerlab` works. No commercial solver is needed; everything runs on HiGHS, which comes with `highspy`.

## The modules

Do these in order; each builds on the one before.

| Notebook | Topic | Book | What you build |
|---|---|---|---|
| `01_economic_dispatch` | Economic dispatch | Ch 3 | QP dispatch, lambda iteration, chord and tangent cost models |
| `02_dc_network_sensitivities` | DC network | §6.18, §7.4 | B matrix, DC power flow, PTDF, LODF, N-1 screen (NumPy) |
| `03_dcopf_lmp` | DCOPF and prices | Ch 8, §11.11 | Two OPF formulations, LMP decomposition, settlement, a bid market |
| `04_sced` | **SCED** | §8.12 | Security constraints, the book's iterative search, penalty prices, ramping |
| `05_unit_commitment` | **Unit commitment** | Ch 4 | Enumeration, Lagrange relaxation, dynamic programming, MILP |
| `06_scuc_capstone` | **SCUC** | §4.3, §11.11 | Full SCUC, lazy constraints, LMPs, uplift, reserves, outage stress test |

## How each exercise works

1. Read the theory in the notebook, and open a hint only if you need one.
2. Replace the `raise NotImplementedError` in the cell marked `YOUR CODE`.
3. Run the check below it. It prints PASS or FAIL for each number.
4. Try the "Think about it" question, then compare with `ANSWERS` in the solutions file.

Run All never crashes on unfinished work. Later notebooks import reference tools from earlier modules (shown in their setup cell), so you can start any module, but that import does reveal the earlier module's solution if you open it.

## Solutions

`solutions/mNN_*.py` holds one function per exercise, with the same names and signatures as the notebook stubs, plus an `ANSWERS` dictionary for the "Think about it" questions. To compare with yours, paste a reference function into a cell or import it:

```python
from solutions.m01_economic_dispatch import solve_ed_qp, ANSWERS
print(ANSWERS["1.2"])
```

## Where the numbers come from

- Most checks use **numbers printed in the book**.
- Checks tagged `[reference]` use values from these solutions, where the book has no number. Where possible, they're also confirmed another way: for example, each outage is rebuilt and re-solved.
- `powerlab/check.py` doesn't import the solutions.

### Where the calculations differ from the book

| Place | Book says | Calculated | Explanation |
|---|---|---|---|
| Table 4.2, 500 MW | Unit 1 alone | Units 2+3 | $4,868 vs. $4,912 |
| Example 4D, first table | Unit 2 = 9.48 | 9.401 | The book's next table also says 9.401 |
| Example 4E, closing J* | 20,017 | At least 20,162.75 | Enumeration proves the optimum; the book's value can't be from a real schedule |
| Example 4E, J* values | 36,024, 28,906, 20,170 | 36,016, 28,898, 20,162.75 | Consistently about $8 higher in the book |
| Example 4E, iteration 5 | q = 19.532 | 19,532 | Typo |
| Example 3C, cost data | 0.00562 for unit 1 | 0.001562 | Typo; the book's table uses 0.001562 |
| Example 11C, text | Load unserved at buses 4 and 5 | Buses 4 and 6 | The book's Table 11.3 also shows 4 and 6 |
| Example 8D, base import | 197.6 MW | 197.5 MW | The book's own generation and load figures give 197.5 |

One more isn't a typo but a limit of the book's method. Table 4.7 gives Example 4F Case 3 as $74,110, but the optimum under its stated rules is $74,004.62. Its dynamic program treats states as on/off combinations alone, so it can discard a cheaper path that differs only in time in status. Exercises 5.5 and 5.6 reproduce both numbers.

### What isn't from the book

- **The capstone's test system** (`C.case6_scuc`): the book's six-bus network and costs, with an invented 24-hour load shape, start-up costs and minimum times, and line ratings raised 20%. At the book's ratings, the N-1 problem is provably infeasible. These numbers demonstrate model behaviour and don't describe a real system.
- **Ramp limits** in Exercise 4.6 and the **fleets** in Exercise 5.7 are also invented.
- **The tight UC formulation** in Exercise 5.5 is from Garver (1962) and Rajan and Takriti (2005), since the book doesn't give one.

## Tests

```bash
cd exercises
python -m pytest tests -q
```

These confirm that every check passes on the reference solutions and rejects a wrong answer, that each notebook runs blank without errors and passes with the solutions swapped in, and that stubs match solution signatures. They also test the capstone's LMPs against finite differences. A run takes about a minute.
