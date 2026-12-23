// Saved CP-SAT output for the original 100-item example.
export const sampleLog = `Starting CP-SAT solver v9.15.9999
Parameters: log_search_progress: true num_workers: 1

Initial optimization model '': (model_fingerprint: 0xfa7004bb24e18896)
#Variables: 100 (#bools: 100 in objective) (100 primary variables)
  - 100 Booleans in [0,1]
#kLinearN: 1 (#terms: 100)

Starting presolve at 0.00s
  0.00e+00s  0.00e+00d  [DetectDominanceRelations]
  4.00e-03s  0.00e+00d  [PresolveToFixPoint] #num_loops=1 #num_dual_strengthening=1
  0.00e+00s  0.00e+00d  [ExtractEncodingFromLinear]
  0.00e+00s  0.00e+00d  [DetectDuplicateColumns]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraints]
[Symmetry] Graph for symmetry has 100 nodes and 0 arcs.
[Symmetry] Symmetry computation done. time: 0 dtime: 6e-06
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
  1.00e-03s  0.00e+00d  [Probe]
  0.00e+00s  0.00e+00d  [MaxClique]
  0.00e+00s  0.00e+00d  [PresolveToFixPoint]
  0.00e+00s  0.00e+00d  [ProcessAtMostOneAndLinear]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraints]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
  0.00e+00s  0.00e+00d  [DetectDominatedLinearConstraints]
  0.00e+00s  0.00e+00d  [DetectDifferentVariables]
  0.00e+00s  0.00e+00d  [ProcessSetPPC]
  0.00e+00s  0.00e+00d  [TransformClausesToExactlyOne]
  0.00e+00s  0.00e+00d  [DetectEncodedComplexDomains]
  0.00e+00s  0.00e+00d  [FindAlmostIdenticalLinearConstraints]
  0.00e+00s  0.00e+00d  [FindBigAtMostOneAndLinearOverlap]
  0.00e+00s  0.00e+00d  [FindBigVerticalLinearOverlap]
  0.00e+00s  0.00e+00d  [FindBigHorizontalLinearOverlap]
  0.00e+00s  0.00e+00d  [MergeClauses]
  0.00e+00s  0.00e+00d  [PresolveToFixPoint]
  0.00e+00s  0.00e+00d  [PresolveToFixPoint]
  0.00e+00s  0.00e+00d  [DetectDuplicateColumns]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraints]
[Symmetry] Graph for symmetry has 100 nodes and 0 arcs.
[Symmetry] Symmetry computation done. time: 0 dtime: 6e-06
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
  0.00e+00s  0.00e+00d  [Probe]
  0.00e+00s  0.00e+00d  [MaxClique]
  0.00e+00s  0.00e+00d  [PresolveToFixPoint]
  0.00e+00s  0.00e+00d  [ProcessAtMostOneAndLinear]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraints]
  0.00e+00s  0.00e+00d  [DetectDuplicateConstraintsWithDifferentEnforcements]
  0.00e+00s  0.00e+00d  [DetectDominatedLinearConstraints]
  0.00e+00s  0.00e+00d  [DetectDifferentVariables]
  0.00e+00s  0.00e+00d  [ProcessSetPPC]
  0.00e+00s  0.00e+00d  [TransformClausesToExactlyOne]
  0.00e+00s  0.00e+00d  [DetectEncodedComplexDomains]
  0.00e+00s  0.00e+00d  [FindAlmostIdenticalLinearConstraints]
  0.00e+00s  0.00e+00d  [FindBigAtMostOneAndLinearOverlap]
  0.00e+00s  0.00e+00d  [FindBigVerticalLinearOverlap]
  0.00e+00s  0.00e+00d  [FindBigHorizontalLinearOverlap]
  0.00e+00s  0.00e+00d  [MergeClauses]
  0.00e+00s  0.00e+00d  [PresolveToFixPoint]
  0.00e+00s  0.00e+00d  [MergeNoOverlap]
  0.00e+00s  0.00e+00d  [MergeNoOverlap2D]
  0.00e+00s  0.00e+00d  [ExpandObjective]

Presolve summary:
  - 0 affine relations were detected.
  - rule 'independent linear: solved by DP' was applied 1 time.
  - rule 'objective: variable not used elsewhere' was applied 100 times.
  - rule 'presolve: 100 unused variables removed.' was applied 1 time.
  - rule 'presolve: iteration' was applied 2 times.

Presolved optimization model '': (model_fingerprint: 0x71476ea13f7f5aa0)
#Variables: 0 ( in objective) (0 primary variables)

[Symmetry] Graph for symmetry has 0 nodes and 0 arcs.

Preloading model.
#Bound   0.01s best:-inf  next:[1161,1161] initial_domain
The solution hint is complete and is feasible. Its objective value is 1161.

Starting search at 0.01s with 1 workers.
1 full problem subsolver: [main]

#1       0.01s best:1161  next:[]         main
#Done    0.01s main

Task timing           n [     min,      max]      avg      dev     time         n [     min,      max]      avg      dev    dtime
      'main':         1 [  0.00ns,   0.00ns]   0.00ns   0.00ns   0.00ns         1 [ 10.00ns,  10.00ns]  10.00ns   0.00ns  10.00ns

Search stats    Bools  Conflicts  Branches  Restarts  BacktrackToRoot  Backtrack  BoolPropag  IntegerPropag
       'main':      0          0         0         0                0          0           0              1

SAT formula    Fixed  Equiv  Total  VarLeft  BinaryClauses  PermanentClauses  TemporaryClauses
      'main':      0      0      0        0              0                 0                 0

SAT stats    ClassicMinim  LitRemoved  LitRemovedBinary  LitLearned  LitForgotten  Subsumed
    'main':             0           0                 0           0             0         0

Vivification    Clauses  Decisions  LitTrue  Subsumed  LitRemoved  DecisionReused  Conflicts
       'main':        0          0        0         0           0               0          0

Clause deletion    at_true  l_and_not(l)  to_binary  sub_conflict  sub_extra  sub_decisions  sub_eager  sub_vivify  sub_probing  sub_inpro  blocked  eliminated  forgotten  promoted  conflicts
          'main':        0             0          0             0          0              0          0           0            0          0        0           0          0         0          0

Solutions (1)    Num   Rank
        'main':    2  [0,1]

Objective bounds     Num
  'initial_domain':    1

Solution repositories    Added  Queried  Synchro
    'alternative_path':      0        0        0
      'best_solutions':      1        0        1
   'fj solution hints':      0        0        0

LRAT_status: NA
CpSolverResponse summary:
status: OPTIMAL
objective: 1161
best_bound: 1161
integers: 1
booleans: 0
conflicts: 0
branches: 0
propagations: 0
integer_propagations: 1
restarts: 0
lp_iterations: 0
walltime: 0.00899994
usertime: 0.00899994
deterministic_time: 1e-08
gap_integral: 0
solution_fingerprint: 0x63e1692564f28c9e`;
