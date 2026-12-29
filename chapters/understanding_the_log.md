<a name="understanding-the-log"></a>

## Understanding the CP-SAT Log

<!-- START_SKIP_FOR_README -->

![Cover Image Log](https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/logo_logs.webp)

<!-- STOP_SKIP_FOR_README -->

If you want to master CP-SAT, understanding the log is crucial. The log is the
output of the solver that shows you what the solver is doing and how it is
progressing.

The log consists of different parts. Let us go through them step by step.

> [!TIP]
>
> Use the [Log Analyzer](https://cpsat-loganalyzer.krupke-algorithms.de/) to get
> your own logs explained to you. Paste a log, upload a file, or open one of the
> bundled examples; nothing is stored, and you can also run the whole thing
> locally with a single `docker compose up`.
>
> [![Open the Log Analyzer](https://img.shields.io/badge/Open-CP--SAT%20Log%20Analyzer-brightgreen?style=for-the-badge)](https://cpsat-loganalyzer.krupke-algorithms.de/)
>
> [![d-krupke - CP-SAT Log Analyzer](https://img.shields.io/badge/d--krupke-CP--SAT%20Log%20Analyzer-blue?style=for-the-badge&logo=github)](https://github.com/d-krupke/CP-SAT-Log-Analyzer)

As a reminder, you activate logging with

```python
solver.parameters.log_search_progress = True  # Enable logging
```

The log in this chapter is from CP-SAT 9.15 and belongs to a small production
plan: which of 40 products do we make in which of 6 weeks, and in which lot
sizes, to maximize the profit? You can find the model in
[log_example.py](https://github.com/d-krupke/cpsat-primer/blob/main/examples/log_example.py)
and create the log yourself. The times and the order of the solutions will
differ a little on your computer. Other versions of CP-SAT may also use slightly
different names and tables.

### Initialization

The log starts with the version of CP-SAT and the parameters you set. For
example, we have set a time limit of 30 seconds via `max_time_in_seconds` and
use 16 workers. If you are given a log, you can directly see under which
conditions the solver was running. If you do not set the number of workers
yourself, there will also be a line such as `Setting number of workers to 24`.

```
Starting CP-SAT solver v9.15.6755
Parameters: max_time_in_seconds: 30 log_search_progress: true num_workers: 16
```

### Initial Model Description

The next block provides an overview of the model before presolve, detailing the
number of variables and constraints, as well as their coefficients and domains.

```
Initial optimization model '': (model_fingerprint: 0x9acc4307ede83c73)
#Variables: 1'000 (#bools: 240 #ints: 480 in objective) (760 primary variables)
  - 280 Booleans in [0,1]
  - 240 in [0][20][30][40][60][100]
  - 65 in [0,15]
  - 54 in [0,30]
  - 65 in [0,45]
  - 56 in [0,60]
  - 240 in [0,80]
#kAtMostOne: 60 (#literals: 240)
#kBoolOr: 40 (#literals: 240)
#kLinear1: 240 (#enforced: 240)
#kLinear3: 40
#kLinearN: 206 (#terms: 1'280)
```

For example, `- 65 in [0,45]` indicates that there are 65 variables with a
domain of `[0,45]`, meaning their values can range between 0 and 45. The line
`- 240 in [0][20][30][40][60][100]` stands for the 240 variables that select a
lot size and can only take one of these six values.

Similarly, `#kLinearN: 206 (#terms: 1'280)` indicates the presence of 206 linear
constraints with 1,280 terms in total. The `#enforced: 240` behind `#kLinear1`
tells you that these constraints have an `only_enforce_if`.

Comparing this data to the model after presolve (coming up soon) is useful to
ensure it aligns with your expectations. The presolve phase often reformulates
your model extensively to enhance efficiency.

Since most optimization models are created dynamically in code, reviewing this
section can help identify bugs or inefficiencies. Take the time to verify that
the numbers match your expectations and ensure you do not have too many or too
few variables or constraints of a certain type. This step is crucial as it also
provides insight into the number of auxiliary variables in your model, helping
you better understand its structure and complexity.

### Presolve Log

The next block represents the presolve phase, an essential component of CP-SAT.
During this phase, the solver reformulates your model for greater efficiency.
For instance, it may detect an affine relationship between variables, such as
`x=2y-1`, and replace `x` with `2y-1` in all constraints. It can also identify
and remove redundant constraints or unnecessary variables. For example, the log
entry `rule 'presolve: 40 unused variables removed.' was applied 1 time` may
indicate that some variables created by your code were unnecessary or became
redundant due to the reformulation. Multiple rounds of applying various rules
for domain reduction, expansion, equivalence checking, substitution, and probing
are performed during presolve. These rules can significantly enhance the
efficiency of your model, though they may take some time to run. However, this
time investment usually pays off during the search phase.

In our example, the 40 unused variables are indeed a mistake in the code: there
is a variable for each product that never appears in a constraint. The 240
affine relations are the lot sizes, which are all multiples of 10. CP-SAT
replaces them by variables that are ten times smaller.

```
Starting presolve at 0.00s
  2.46e-04s  0.00e+00d  [DetectDominanceRelations]
  2.02e-03s  0.00e+00d  [PresolveToFixPoint] #num_loops=2 #num_dual_strengthening=1
  7.52e-06s  0.00e+00d  [ExtractEncodingFromLinear] #potential_supersets=60
  3.81e-05s  0.00e+00d  [DetectDuplicateColumns]
  2.57e-04s  0.00e+00d  [DetectDuplicateConstraints]
[Symmetry] Graph for symmetry has 3'276 nodes and 3'900 arcs.
[Symmetry] Symmetry computation done. time: 0.000313848 dtime: 0.00071502
[SAT presolve] num removable Booleans: 0 / 240
[SAT presolve] num trivial clauses: 0
[SAT presolve] [0s] clauses:40 literals:240 vars:150 one_side_vars:150 simple_definition:0 singleton_clauses:0
[SAT presolve] [1.083e-05s] clauses:40 literals:240 vars:150 one_side_vars:150 simple_definition:0 singleton_clauses:0
[SAT presolve] [2.0919e-05s] clauses:40 literals:240 vars:150 one_side_vars:150 simple_definition:0 singleton_clauses:0
  2.89e-04s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
  1.96e-03s  6.42e-04d  [Probe] #probed=1'040
  5.67e-05s  5.22e-05d  [MaxClique]
  2.22e-04s  0.00e+00d  [DetectDominanceRelations]
  1.25e-03s  0.00e+00d  [PresolveToFixPoint] #num_loops=1 #num_dual_strengthening=1
  9.34e-05s  0.00e+00d  [ProcessAtMostOneAndLinear]
  2.56e-04s  0.00e+00d  [DetectDuplicateConstraints]
  2.44e-04s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
...

Presolve summary:
  - 240 affine relations were detected.
  - rule 'TODO domination: unexploited dominations' was applied 9 times.
  - rule 'TODO dual: only one blocking constraint?' was applied 3'870 times.
  - rule 'affine: new relation' was applied 240 times.
  - rule 'deductions: 330 stored' was applied 1 time.
  - rule 'dual: make encoding equiv' was applied 810 times.
  - rule 'linear: divide by GCD' was applied 246 times.
  - rule 'linear: reduced variable domains' was applied 69 times.
  - rule 'linear: remapped using affine relations' was applied 486 times.
  - rule 'linear: simplified rhs' was applied 360 times.
  - rule 'presolve: 40 unused variables removed.' was applied 1 time.
  - rule 'presolve: iteration' was applied 3 times.
  - rule 'variables: canonicalize affine domain' was applied 240 times.
  - rule 'variables: detect fully reified value encoding' was applied 90 times.
  - rule 'variables: detect half reified value encoding' was applied 330 times.
```

The presolve log can be challenging to read, but it provides vital information
on the simplifications and optimizations made by CP-SAT. Reviewing this log can
help you understand the transformations applied to your model, allowing you to
identify and address any unnecessary variables or constraints in your code.

### Presolved Model

This is the most important block of the presolve phase and gives an overview of
the model after presolve. It contains the number of variables and constraints,
as well as coefficients and domains.

`- 65 in [0,45]` still indicates that there are 65 variables with values between
0 and 45. The lot sizes are now listed as `- 175 in [0][2,4][6][10]`, i.e., 175
variables with the values 0, 2, 3, 4, 6, and 10: they have been divided by 10.
For another 65 variables, the largest lot was removed because it can never be
used. The unused variables are gone, and there are 90 additional `#kLinear1`
constraints.

It is useful to compare this to the initial model, to see if your model was
simplified by presolve, which indicates that you can simplify your model
yourself, saving presolve time. If you notice that a lot of time is spent in
presolve but it does not simplify your model, you can try to disable/reduce
presolve.

It is also interesting to see if the presolve replaced some of your constraints
with more efficient ones.

```
Presolved optimization model '': (model_fingerprint: 0x6f0d15b94ca95d3)
#Variables: 960 (#bools: 240 #ints: 480 in objective) (720 primary variables)
  - 240 Booleans in [0,1]
  - 65 in [0][2,4][6]
  - 175 in [0][2,4][6][10]
  - 13 in [0][5,40][45,60]
  - 65 in [0,15]
  - 54 in [0,30]
  - 65 in [0,45]
  - 56 in [0,60]
  - 4 in [0,60][70,80]
  - 223 in [0,80]
#kAtMostOne: 60 (#literals: 240)
#kBoolOr: 40 (#literals: 240)
#kLinear1: 330 (#enforced: 330)
#kLinear3: 40
#kLinearN: 206 (#terms: 1'280)
```

> [!NOTE]
>
> This is the same model as in the initial model description. Take some time to
> compare the two and see how much the presolve-phase has reformulated the
> model.

### Preloading Model

This block serves as a prelude to the search phase and provides an overview of
the model at the beginning of the search. Typically, this information is not
very interesting unless the presolve phase was highly effective, essentially
solving the model before the search phase begins. This can lead to entries that
look very similar to that of the actual search phase, which comes next. Here, we
only learn that the best profit has to be between -90,420 and 118,770, which
follows directly from the domains.

```
Preloading model.
#Bound   0.03s best:-inf  next:[-90420,118770] initial_domain
#Model   0.03s var:960/960 constraints:676/676
```

### Search Phase

The search progress log is an essential element of the overall log, crucial for
identifying performance bottlenecks. It clearly demonstrates the solver's
progression over time and pinpoints where it faces significant challenges. It is
important to discern whether the upper or lower bounds are causing issues, or if
the solver initially finds a near-optimal solution but struggles to minimize a
small remaining gap.

> [!WARNING]
>
> For models without an objective, especially the log of the search phase will
> look very different. This chapter focuses on models with an objective.

The structure of the log entries is standardized as follows:

```
EVENT NAME | TIME  | BEST SOLUTION | RANGE OF THE SEARCH | COMMENT
```

For instance, an event marked `#2` indicates the discovery of the second
solution. Here, you will observe an improvement in the `BEST SOLUTION` metric. A
notation like `best:16` confirms that the solver has found a solution with a
value of 16.

An event with `#Bound` denotes an enhancement in the bound, as seen by a
reduction in the `RANGE OF THE SEARCH`. A detail such as `next:[7,14]` signifies
that the solver is now focused on finding a solution valued between 7 and 14.

The `COMMENT` section provides essential information about the strategies that
led to these improvements.

Events labeled `#Model` signal modifications to the model, such as fixing
certain variables. An event `#Done` names the subsolver that finished the
search.

If there are too many new bounds, CP-SAT does not show all of them.
`[skipped_logs=11]` tells you that 11 lines are missing at this point.

```
Starting search at 0.03s with 16 workers.
11 full problem subsolvers: [core, default_lp, lb_tree_search, max_lp, no_lp, objective_lb_search, probing, pseudo_costs, quick_restart, quick_restart_no_lp, reduced_costs]
5 first solution subsolvers: [fj(2), fs_random, fs_random_no_lp, fs_random_quick_restart_no_lp]
11 interleaved subsolvers: [feasibility_pump, graph_arc_lns, graph_cst_lns, graph_dec_lns, graph_var_lns, lb_relax_lns, ls, ls_lin, rins/rens, rnd_cst_lns, rnd_var_lns]
3 helper subsolvers: [neighborhood_helper, synchronization_agent, update_gap_integral]

#1       0.03s best:-5695 next:[-5694,118770] fj_restart(batch:1 lin{mvs:24 evals:76} #w_updates:0 #perturb:0)
#2       0.03s best:5498  next:[5499,118770] no_lp
#3       0.03s best:21277 next:[21278,118770] core
#Bound   0.03s best:21277 next:[21278,114026] reduced_costs
#Bound   0.03s best:21277 next:[21278,62604] quick_restart
#Bound   0.04s best:21277 next:[21278,57433] reduced_costs
#Bound   0.04s best:21277 next:[21278,50808] max_lp
#4       0.04s best:21927 next:[21928,50808] core
#5       0.04s best:22190 next:[22191,50808] core
#6       0.05s best:22814 next:[22815,50808] core
#Bound   0.05s best:22814 next:[22815,48448] max_lp
#Bound   0.06s best:22814 next:[22815,47346] max_lp
#Bound   0.06s best:22814 next:[22815,47262] lb_tree_search
#Bound   0.06s best:22814 next:[22815,46830] lb_tree_search
#Bound   0.06s best:22814 next:[22815,46078] max_lp
#7       0.07s best:22815 next:[22816,46078] quick_restart_no_lp
#Bound   0.08s best:22815 next:[22816,45590] lb_tree_search
#Bound   0.08s best:22815 next:[22816,45087] max_lp
#8       0.10s best:33890 next:[33891,45087] quick_restart
#Bound   0.11s best:33890 next:[33891,44793] lb_tree_search
#Bound   0.11s best:33890 next:[33891,44671] lb_tree_search
#9       0.11s best:37452 next:[37453,44671] reduced_costs
#Bound   0.11s best:37452 next:[37453,44654] lb_tree_search
#Bound   0.11s best:37452 next:[37453,44619] lb_tree_search
#10      0.12s best:37749 next:[37750,44619] quick_restart_no_lp
#Bound   0.15s best:37749 next:[37750,44469] lb_tree_search
#11      0.16s best:37869 next:[37870,44469] quick_restart_no_lp
#12      0.16s best:38081 next:[38082,44469] quick_restart_no_lp
#13      0.18s best:38482 next:[38483,44469] graph_dec_lns (d=5.00e-01 s=22 t=0.10 p=0.00 stall=0 h=base)
#Bound   0.21s best:38482 next:[38483,44361] lb_tree_search
#14      0.21s best:38492 next:[38493,44361] quick_restart_no_lp
#Bound   0.21s best:38492 next:[38493,44337] lb_tree_search
#Bound   0.21s best:38492 next:[38493,44335] lb_tree_search
#15      0.23s best:38503 next:[38504,44335] quick_restart_no_lp
...
#Bound  10.00s best:42367 next:[42368,44083] lb_tree_search (nodes=77/77 rc=42 decisions=6245 @root=81 restarts=6 lp_iters=[0, 0, 97'605, 26'405])  [skipped_logs=8]
#Bound  10.52s best:42367 next:[42368,44071] lb_tree_search (nodes=151/151 rc=44 decisions=6934 @root=81 restarts=6 lp_iters=[0, 0, 108'567, 27'985])  [skipped_logs=11]
#Bound  11.90s best:42367 next:[42368,44066] lb_tree_search (nodes=216/216 rc=48 decisions=8041 @root=89 restarts=7 lp_iters=[0, 0, 123'145, 34'279])  [skipped_logs=4]
#134    12.16s best:42368 next:[42369,44066] graph_arc_lns (d=3.91e-01 s=581 t=0.10 p=0.51 stall=45 h=stalling)
#135    12.17s best:42384 next:[42385,44066] quick_restart_no_lp
#136    12.19s best:42401 next:[42402,44066] quick_restart_no_lp
#137    12.21s best:42404 next:[42405,44066] ls_restart_decay_compound_perturb(batch:1 lin{mvs:0 evals:28'401} gen{mvs:163 evals:0} comp{mvs:19 btracks:72} #w_updates:3 #perturb:0)
#138    12.21s best:42419 next:[42420,44066] rins_pump_lns (d=2.11e-01 s=591 t=0.10 p=0.49 stall=44 h=stalling)
#139    12.21s best:42422 next:[42423,44066] rins_pump_lns (d=2.11e-01 s=591 t=0.10 p=0.49 stall=44 h=stalling) [combined with: ls_restart_decay_com...]
#140    12.29s best:42423 next:[42424,44066] quick_restart_no_lp
#141    12.30s best:42424 next:[42425,44066] quick_restart_no_lp
#Bound  12.80s best:42424 next:[42425,44064] lb_tree_search (nodes=231/231 rc=54 decisions=8990 @root=93 restarts=8 lp_iters=[0, 0, 133'717, 39'206])  [skipped_logs=1]
#142    13.78s best:42462 next:[42463,44063] graph_arc_lns (d=2.66e-01 s=669 t=0.10 p=0.48 stall=3 h=base)
#Bound  13.67s best:42424 next:[42425,44063] lb_tree_search (nodes=264/264 rc=64 decisions=9982 @root=95 restarts=9 lp_iters=[0, 0, 146'114, 45'736])  [skipped_logs=0]
#Bound  14.99s best:42462 next:[42463,44061] lb_tree_search (nodes=267/267 rc=81 decisions=11135 @root=101 restarts=10 lp_iters=[0, 0, 159'095, 52'546])  [skipped_logs=1]
#143    15.15s best:42471 next:[42472,44060] graph_var_lns (d=3.90e-01 s=727 t=0.10 p=0.51 stall=55 h=stalling)
#Bound  16.02s best:42471 next:[42472,44055] lb_tree_search (nodes=474/474 rc=100 decisions=12889 @root=101 restarts=10 lp_iters=[0, 0, 178'648, 55'943])  [skipped_logs=5]
#Bound  16.70s best:42471 next:[42472,44052] lb_tree_search (nodes=622/622 rc=113 decisions=14019 @root=101 restarts=10 lp_iters=[0, 0, 192'295, 58'506])  [skipped_logs=2]
...
#Bound  27.43s best:42471 next:[42472,44033] lb_tree_search (nodes=2271/2271 rc=343 decisions=31115 @root=104 restarts=10 lp_iters=[0, 0, 347'637, 84'416])  [skipped_logs=0]
#Bound  28.76s best:42471 next:[42472,44031] lb_tree_search (nodes=2536/2536 rc=380 decisions=33810 @root=105 restarts=10 lp_iters=[0, 0, 372'452, 88'634])  [skipped_logs=1]
#Bound  29.39s best:42471 next:[42472,44030] lb_tree_search (nodes=2629/2629 rc=394 decisions=35026 @root=106 restarts=10 lp_iters=[0, 0, 383'797, 89'908])  [skipped_logs=0]
```

You can see how the roles are split in this example. At first, many different
subsolvers contribute solutions. Later, `lb_tree_search` slowly improves the
bound, while new solutions become rare. The search ends after 30 seconds with a
gap of a few percent.

As this log is event-driven, it can be challenging to interpret. The
[Log Analyzer](https://cpsat-loganalyzer.krupke-algorithms.de/) helps by
plotting these values for you. Since the values at the beginning of the search
are often out of scale, it hides the early outliers by default, and a click on
any point takes you to the log line that produced it.

|                                         ![Search Progress](https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/log_analyzer_progress.png)                                          |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| The incumbent objective and the proven bound over time. A flat objective with a rising bound means the solver is busy proving; a flat bound with improving solutions means the relaxation is weak. |

### Subsolver Details

Now there comes a lot of information about the different subsolvers that are
used. This is a very detailed part of the log and can be overwhelming. You
already need to be rather deep into the details of CP-SAT to actually make any
use of this information. It is primarily intended for the developers of CP-SAT.
It gives you insights into how the various subsolvers have been contributing to
the solution, how the otherwise hidden LP-techniques, including cutting planes,
have been used, and how the different heuristics have been applied. Based on
this data, you could try to tune the various parameters of CP-SAT for your
problem. However, note that you will probably need a lot of experience and
experiments to gain an advantage compared to the default settings.

The tables that are the easiest to use are those that tell you who was
successful. In `LNS stats`, `Improv/Calls` shows how often a neighborhood led to
an improvement. The tables `Solutions` and `Objective bounds` are explained in
the chapter on [parameters](#05-parameters).

```
Task timing                                n [     min,      max]      avg      dev     time         n [     min,      max]      avg      dev    dtime
                           'core':         1 [  30.15s,   30.15s]   30.15s   0.00ns   30.15s         2 [462.24us,    1.47m]   44.13s   44.13s    1.47m
                     'default_lp':         1 [  29.97s,   29.97s]   29.97s   0.00ns   29.97s         2 [592.21us,   21.66s]   10.83s   10.83s   21.66s
               'feasibility_pump':       148 [ 29.78us,  24.78ms]  21.21ms   4.97ms    3.14s       145 [154.13us,  22.19ms]  21.32ms   2.95ms    3.09s
                      'fs_random':         1 [  1.07ms,   1.07ms]   1.07ms   0.00ns   1.07ms         0 [  0.00ns,   0.00ns]   0.00ns   0.00ns   0.00ns
                  'graph_arc_lns':       131 [  3.34ms, 269.53ms] 113.49ms  91.60ms   14.87s       131 [  2.62us, 102.03ms]  56.79ms  46.74ms    7.44s

...

LNS stats           Improv/Calls  Closed  Difficulty  TimeLimit
  'graph_arc_lns':        10/131     50%    3.11e-01       0.10
  'graph_cst_lns':         5/122     51%    4.23e-01       0.10
  'graph_dec_lns':        11/125     50%    5.17e-01       0.10
  'graph_var_lns':         8/124     50%    3.44e-01       0.10
   'lb_relax_lns':          5/31     45%    1.99e-01       0.50
      'rins/rens':        16/126     49%    1.87e-01       0.10
    'rnd_cst_lns':        13/124     50%    4.68e-01       0.10
    'rnd_var_lns':        23/131     50%    5.69e-01       0.10

...

Clauses shared                      #Exported  #Imported  #BinaryRead  #BinaryTotal
                           'core':          1         18            0             0
                     'default_lp':          3         18            0             0
                      'fs_random':          0          0            0             0
                'fs_random_no_lp':          0          0            0             0
  'fs_random_quick_restart_no_lp':          0          0            0             0
                 'lb_tree_search':          0         16            0             0
                         'max_lp':          0         21            0             0
                          'no_lp':          2         18            0             0
            'objective_lb_search':          3         16            0             0
                        'probing':          0         21            0             0
                   'pseudo_costs':          0         20            0             0
                  'quick_restart':          0         21            0             0
            'quick_restart_no_lp':         12          7            0             0
                  'reduced_costs':          0         21            0             0
```

### Summary

This final block of the log contains a summary by the solver. Here you find the
most important information, such as how successful the search was.

You can find the original documentation
[here](https://github.com/google/or-tools/blob/v9.15/ortools/sat/cp_model.proto#L730).

```
CpSolverResponse summary:
status: FEASIBLE  # The status of the search. Can be FEASIBLE, OPTIMAL, INFEASIBLE, UNKNOWN, or MODEL_INVALID.
objective: 42471  # The value of the objective function for the best solution found.
best_bound: 44030  # The proven bound on the objective function, i.e., the best possible value.
integers: 960
booleans: 390
conflicts: 0
branches: 0
propagations: 0
integer_propagations: 0
restarts: 0
lp_iterations: 0
walltime: 30.186  # The time in seconds since solver creation.
usertime: 30.186
deterministic_time: 405.603
gap_integral: 2989.81  # The integral of the gap over time. A lower value will indicate that the solver is converging faster.
solution_fingerprint: 0x438ad21c0b83f3a7  # Useful to check if two runs result in the same solution.
```

Do not be surprised by the zeros: with multiple workers, the numbers from
`integers` to `lp_iterations` only describe one of the subsolvers and not the
whole search. You find the numbers of the other subsolvers in the tables above.
