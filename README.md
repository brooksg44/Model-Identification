# Model Identification

Finds gain, time constant and dead time from a CSV of time, PV and CO:

    ./identify.sh example.csv
    ./identify.sh example.csv --report report.html --pv-range 100 300

**CSV:** columns named `time`, `pv`, `co` in any order. If no names are recognised, the first
three columns are taken as time, PV, CO. For other names use `--time`, `--pv` and `--co`.
Time may be numbers (results are in the same unit) or date/clock times (results are in minutes).

**Gain** is in PV units per CO unit. Give `--pv-range LOW HIGH` (and `--co-range` if CO is not
0-100) to get %/% as well, which is what most controller tuning rules need.

**Good data:** start with the process settled, step the CO in manual, keep loads steady, and wait
until the PV levels out. Use `--start` and `--end` (time from the first row) to select a section.

`./identify.sh --help` lists every option. `--json` prints the result for use by other programs.

## Tank levels

A level usually keeps rising or falling after a CO change instead of settling, so it has no time
constant. Use the integrating model, K e^(-theta s) / s:

    ./identify.sh example-level.csv --model integrating --unit min --pv-range 0 100

- **Gain** is PV units per time unit, per CO unit: how fast the level's rate changes per unit of CO.
- **Balance CO** is the output that holds the level steady at the loads during the test.
- The level may already be drifting when the test starts, but include some data from before the
  first CO move so the drift can be separated. Stepping up, then down, gives the best result and
  keeps the level in range.
- Keep the other flows steady, and leave out any time when the tank was at its high or low limit.

The fitting code comes from Loopwright (MIT licence).

Tests: `.venv/bin/python -m unittest`
