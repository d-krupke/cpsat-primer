<!-- EDIT THIS PART VIA lns.md -->

# Part 2: Advanced Topics

<a name="09-lns"></a>

## Using CP-SAT for Bigger Problems with Large Neighborhood Search

<!-- START_SKIP_FOR_README -->

![Cover Image LNS](https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/logo_6.webp)

<!-- STOP_SKIP_FOR_README -->

CP-SAT is great at solving small and medium-sized problems. But what if you have
a really big problem on your hands? One option might be to use a special kind of
algorithm known as a "meta-heuristic", like a
[genetic algorithm](https://en.wikipedia.org/wiki/Genetic_algorithm). But these
can be hard to set up and might not even give you good results.

Sometimes you will see new algorithms with cool-sounding names in scientific
papers. While tempting, these are often just small twists on older methods and
might leave out key details that make them work. If you are interested, there's
a discussion about this issue in a paper by Sörensen, called
["Metaheuristics – The Metaphor Exposed"](http://onlinelibrary.wiley.com/doi/10.1111/itor.12001).

The good news? You do not have to implement an algorithm that simulates the
mating behavior of forest frogs to solve your problem. If you already know how
to use CP-SAT, you can stick with it to solve big problems without adding
unnecessary complications. Even better? This technique, called Large
Neighborhood Search, often outperforms all other approaches.

<a name="example-1-knapsack"></a>

### A Familiar Example: Knapsack

Let us start with a problem that we already know from the introduction, so that
we can focus on what is new: the knapsack problem. As a quick recap, we have
items $I$, each item $i\in I$ with a weight $w_i$ and a value $v_i$, and we want
to pick the most valuable selection that stays within the weight limit $C$.

```math
\max \sum_{i \in I} v_i x_i
```

```math
\text{s.t.} \sum_{i \in I} w_i x_i \leq C
```

```math
x_i \in \{0,1\}
```

We do not really need Large Neighborhood Search for this problem: CP-SAT is able
to solve many large instances in an instant, and there is also a dynamic
programming approach that runs in pseudo-polynomial time. However, its simple
structure allows us to follow every step.

A simple idea for the LNS is to delete some elements from the current solution,
compute the remaining capacity after deletion, select some additional items from
the remaining items, and try to find the optimal solution to fill the remaining
capacity with the deleted items and the newly selected items. Repeat this until
you are happy with the solution quality. The number of items you delete and
select can be fixed such that the problem can be easily solved by CP-SAT.

Let us look at a single move in detail. We have 100 items and a capacity of
$C=151$. The initial solution consists of the first ten items $I_0,\ldots,I_9$
and has a value of 442. We delete the five items $I_0, I_6, I_7, I_8, I_9$. The
five items that stay have a weight of 79, so there is a capacity of $151-79=72$
left. To fill it, we allow the five deleted items and nine additional ones:

| Item      | Weight | Value |   Before the move    |    After the move    |
| :-------- | -----: | ----: | :------------------: | :------------------: |
| $I_{0}$   |     12 |    37 |        packed        |                      |
| $I_{6}$   |     18 |    54 |        packed        |                      |
| $I_{7}$   |     16 |    56 |        packed        |                      |
| $I_{8}$   |     14 |    45 |        packed        |        packed        |
| $I_{9}$   |     12 |    39 |        packed        |        packed        |
| $I_{11}$  |     19 |    43 |                      |                      |
| $I_{13}$  |     19 |    66 |                      |        packed        |
| $I_{14}$  |     20 |    54 |                      |                      |
| $I_{38}$  |     17 |    57 |                      |        packed        |
| $I_{47}$  |     10 |    37 |                      |        packed        |
| $I_{57}$  |     14 |    43 |                      |                      |
| $I_{60}$  |     16 |    48 |                      |                      |
| $I_{73}$  |     13 |    28 |                      |                      |
| $I_{86}$  |     15 |    35 |                      |                      |
| **Total** |        |       | weight 72, value 231 | weight 72, value 244 |

CP-SAT finds the best solution for this small knapsack problem. The deleted
items had a value of 231, the new ones have a value of 244, so the value of the
whole solution increases from 442 to 455. If we repeat this four more times with
other randomly chosen items, the value increases to 509, 526, 540, and
finally 560.

Note that this move essentially considers $2^{14}=16384$ neighbored solutions.
However, we could easily scale it up to consider $2^{1000}\sim 10^{300}$
neighbored solutions in each iteration thanks to the implicit representation of
the neighbored solutions and CP-SAT's ability to prune large parts of the search
space.

In code, a move is just the usual model for the knapsack problem, but only for
the free items and the remaining capacity:

```python
import random

from ortools.sat.python import cp_model


def reoptimize(
    weights: list[int],
    values: list[int],
    capacity: int,
    packed: set[int],
    free: set[int],
) -> set[int]:
    """Decide again about the items in `free`, all others stay as they are."""
    fixed = packed - free
    remaining_capacity = capacity - sum(weights[i] for i in fixed)

    model = cp_model.CpModel()
    x = {i: model.new_bool_var(f"x_{i}") for i in free}
    model.add(sum(weights[i] * x[i] for i in free) <= remaining_capacity)
    model.maximize(sum(values[i] * x[i] for i in free))
    for i in free:
        model.add_hint(x[i], i in packed)  # start with the current solution

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 2.0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return packed  # nothing found in time: keep what we have
    return fixed | {i for i in free if solver.value(x[i])}
```

Around it, we need an instance, an initial solution, and a loop. In every
iteration, 100 items of the solution and 900 other items are free:

```python
# A random instance
random.seed(0)
items = range(10_000)
weights = [random.randint(10, 1000) for _ in items]
values = [random.randint(1, 100) * w for w in weights]
capacity = sum(weights) // 10


def total_value(packed: set[int]) -> int:
    return sum(values[i] for i in packed)


# A bad initial solution: take everything that still fits
packed: set[int] = set()
remaining_capacity = capacity
for i in items:
    if weights[i] <= remaining_capacity:
        packed.add(i)
        remaining_capacity -= weights[i]
print(f"Initial value: {total_value(packed)}")

# The LNS
for iteration in range(20):
    free = set(random.sample(sorted(packed), 100))
    free |= set(random.sample(sorted(set(items) - packed), 900))
    new = reoptimize(weights, values, capacity, packed, free)
    if total_value(new) >= total_value(packed):
        packed = new
    print(f"Iteration {iteration}: {total_value(packed)}")
```

```
Initial value: 24513917
Iteration 0: 27210586
Iteration 1: 29599410
Iteration 2: 31431317
...
Iteration 19: 45257649
```

Your numbers may differ slightly after some iterations, as CP-SAT can find
another selection of the same value, from which the search then goes on.

The structure stays the same for every other problem: choose a part, solve it
again while the rest is fixed, and keep the result if it is not worse. The hint
gives CP-SAT the current solution to start with, so it usually has at least this
solution even if the time limit is too short to find a better one. You can find
a longer implementation under
[examples/lns_knapsack.ipynb](https://github.com/d-krupke/cpsat-primer/blob/main/examples/lns_knapsack.ipynb).

### What Sets Large Neighborhood Search Apart?

You may wonder why we need a solver for this, as we could also just swap single
items. Many traditional methods do exactly that: they generate several
"neighbor" options around an existing solution and pick the best one. However,
making each neighbor solution takes time, limiting how many you can examine.
Even worse, small changes often get stuck in a _local optimum_: no single swap
improves the solution anymore, but changing several items at once still would.

Large Neighborhood Search (LNS) offers a more efficient approach. Instead of
generating neighbors one by one, LNS formulates a "mini-problem" that modifies
parts of the current solution. This often involves randomly selecting some
variables, resetting them, and using CP-SAT (or a similar tool) to find the
optimal new values within the context of the remaining solution. This method,
known as "destroy and repair," allows for a broader exploration of neighbor
solutions without constructing each one individually.

When looking into the logs of CP-SAT, you may notice that it uses LNS itself to
find better solutions.

```
9 interleaved subsolvers: [feasibility_pump, graph_arc_lns, graph_cst_lns, graph_dec_lns, graph_var_lns, ls, rins/rens, rnd_cst_lns, rnd_var_lns]
```

Why does it then not suffice to just run CP-SAT if it already solves the problem
with LNS? The reason is that CP-SAT has to be relatively problem-agnostic. It
has no way of knowing the structure of your problem and thus cannot use this
information to improve the search. You on the other hand know a lot about your
problem and can use this knowledge to implement a more efficient version.

So what do we know about our problem that CP-SAT does not? For the knapsack
problem, not much: any selection of items is about as good as any other. For
most problems, however, some parts belong together, and this is where the
interesting work begins.

### What Belongs Together?

Assume that we free ten random cities of a tour through a whole country. Hardly
any of them are close to each other, so most of them will simply go back to
where they were. We could solve many of these subproblems without any
improvement. The free parts have to be able to interact with each other, for
example, by exchanging their places or by competing for the same resource. In
other words, simply removing a portion of the solution and then trying to fix it
is not the most effective approach. We have to remove the right portion.

<a name="example-2-different-neighborhoods-for-the-traveling-salesman-problem"></a>

#### Near in Space: The Traveling Salesman Problem

In the Traveling Salesman Problem (TSP), we look for the shortest tour that
visits all cities. The geometry of the TSP not only permits advantageous
neighborhoods but also offers visually appealing representations.

A simple neighborhood consists of the cities around a point. We remove all
connections of these cities, which leaves some paths through the remaining
cities. CP-SAT then connects the free cities and the ends of these paths in the
best possible way. The paths are fixed, but the tour may use them in the
opposite direction. Without this small freedom, many improvements would be
impossible, for example, to remove a crossing.

#### Several Tours at Once: Vehicle Routing

In the capacitated vehicle routing problem, several vehicles start at a depot
and deliver goods to all customers. Each vehicle can only carry a limited
amount, and the total length of all routes should be as short as possible.

The same idea works here: we remove a few customers that are close to each other
from their routes. Connections between the remaining customers are kept, and
CP-SAT decides where to insert the removed customers again. As nearby customers
often belong to different routes, this can move customers from one vehicle to
another, and not just change the order within a route. The capacities still
apply to the whole routes, so a customer can only move to a vehicle that has
enough space left or gives away another customer. If we just freed the customers
of a single route, we could never repair a bad assignment.

#### Near in a Table: Shift Rostering

What if there is no map? A shift roster states who works when. In this example,
ten people cover the early, late, and night shifts of two weeks. Nobody may work
more than five days in a row or start earlier than on the day before, unless
there is a free day in between. Every shift should have the right number of
people, everybody should work about the same number of days, and as many wishes
for a free day as possible should be granted.

Here, the table itself offers natural neighborhoods. We can reoptimize a few
people on a few consecutive days, a single person for the whole period, or
everybody on a single day. The remaining entries become constants in the model.
A block of several people on the same days is especially useful because these
people can swap shifts. If you free just one person, the others already
determine how many people are missing in each shift.

### What Does the Subproblem Need to Know?

So far, the fixed part was easy to handle: a remaining capacity, some paths, or
some constants in a table. In general, the subproblem needs to know everything
about the fixed part that limits the free part, but ideally nothing else. The
less it needs to know, the smaller the model, and the larger the neighborhoods
that we can afford.

#### Only the Boundary: Triangulation

A triangulation connects a set of points with edges that do not cross until
there are only triangles left. We want the total length of the edges to be as
small as possible. This minimum-weight triangulation is one of the nicest
NP-hard problems: it was
[an open question for decades](https://arxiv.org/abs/cs/0601002) whether it is
hard at all, and in practice, it rarely is. An edge can only be part of an
optimal solution if, on at least one of its sides, a certain flat isosceles
triangle over it contains no other points. Such local properties already exclude
most edges, and [Haas](https://arxiv.org/abs/1802.06415) used them to solve
instances with 30 million uniformly distributed points to proven optimality in
less than four minutes. In a follow-up,
[Fekete et al.](https://www.ibr.cs.tu-bs.de/users/fekete/hp/publications/PDF/eurocg20_32.pdf)
deliberately tried to construct difficult instances, but could still solve all
of them with up to 300 points quickly. You therefore rarely need an LNS for this
problem, but its locality makes it a perfect example for one.

The neighborhood removes some triangles that are close to each other. This
leaves a hole, and its boundary is all that the subproblem needs to know about
the rest of the triangulation. CP-SAT gets a Boolean variable for each triangle
that could be used in the hole and selects the best ones that fill it. It does
not matter if there are a hundred or a million triangles outside. This is a
common pattern for geometric problems: if you cut out a region, the outside only
matters along its boundary.

#### More Than the Boundary: Districting

In districting, a map of small areas is divided into larger districts, for
example for elections or sales representatives. Here, we need six connected
districts with about the same number of people, and we want their borders to be
as short as possible.

The neighborhood consists of the areas around a point, which can all change
their district, while the rest of the map is fixed. Only places where districts
meet are interesting: in the middle of a district, there is nothing to improve.

This time, the boundary is not enough. The districts have to stay connected, and
the free areas can split the fixed part of a district into several pieces. When
we look only at the boundary, we cannot tell if two pieces are still connected
somewhere else on the map. We therefore compute the pieces before we build the
model, and the subproblem has to connect them again. The total number of people
in the fixed part of each district is also needed, but this is just a constant.
When you design a neighborhood, always ask which constraints reach beyond the
free part. If you forget one, the subproblem returns a solution that does not
fit the rest.

### How Large Should a Move Be?

Now we know what to free, but not how much. The following table shows this for
the instances of the interactive examples on the website: a knapsack problem
with 80 items and the triangulation from above. For each size, we ran the LNS 20
times until no move of this size improved the solution anymore.

| Free items or triangles | Value of the knapsack (higher is better) | Length of the triangulation (lower is better) |
| ----------------------: | ---------------------------------------: | --------------------------------------------: |
|                       2 |                              1347 – 1351 |                               39,876 – 40,055 |
|                       4 |                              1427 – 1470 |                               24,579 – 30,969 |
|                       8 |                              1476 – 1497 |                                        22,462 |
|                      30 |                              1501 – 1504 |                                        22,462 |

With only two triangles, a move can at most flip the edge between them. This is
a small neighborhood as in the traditional methods, and it gets stuck early in a
bad local optimum. With eight triangles, we always reach the same solution, no
matter which moves we choose. Larger moves also need fewer iterations, but each
of them takes longer. In our routing example, a move with twelve customers
sometimes already reaches the time limit of two seconds.

You have two main options to determine the appropriate size: conduct preliminary
experiments or adjust the size adaptively during the search. Simply allocate a
time limit for each iteration. If the solver does not optimize within that
timeframe, decrease the region size. Conversely, if it does, increase the size.
Utilizing exponential factors will help the size swiftly converge to its optimal
dimension. However, it's essential to note that this method assumes subproblems
are of comparable difficulty and may necessitate additional conditions.

#### Moves That Pay Off Later: Tours with a Limited Length

Size is not the only reason why a search can get stuck. Sometimes, a move is
useful, but the objective does not show it.

Assume that we cannot visit all places. In the orienteering problem, every place
has a value, and we look for a tour of limited length that collects as much
value as possible. This combines the knapsack problem with the TSP: we have to
select the places and find a short tour through them. The neighborhood again
consists of the places around a point, whether they are on the tour or not. For
each of them, CP-SAT decides if the tour visits it, and in which order. The rest
of the tour stays the same.

A move that only makes the tour shorter does not collect anything, but it is
still useful because a later move can spend the saved length on another place.
We should therefore also accept such moves, for example, by using the length as
a second objective. For the same reason, our loop for the knapsack problem also
accepts solutions of equal value: they may open up new possibilities.

### Combining Several Neighborhoods

Until now, each problem had a single kind of neighborhood, and its place could
simply be chosen at random. We can do better on both.

First, we can choose the place more cleverly. The [image](#fig-lns-coverage)
illustrates an optimization process for a tour that needs to traverse the green
areas, factoring in turn costs, within an embedded graph (mesh). The
optimization involves choosing specific regions (highlighted in red) and
calculating the optimal tour within them. As iterations progress, the initial
tour generally improves, although some iterations may not yield any enhancement.
Regions in red are selected due to the high cost of the tour within them. Once
optimized, the center of that region is added to a tabu list, preventing it from
being chosen again.

<a name="fig-lns-coverage"></a>

|                                                                  ![Large Neighborhood Search Geometry Example](https://github.com/d-krupke/cpsat-primer/blob/main/images/lns_pcpp.png)                                                                   |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Large Neighborhood Search for Coverage Path Planning by repeatedly selecting a geometric region (red) and optimizing the tour within it. The red parts of the tour highlight the changes in the iteration. Read from left to right, and from up to down. |

Second, we can use different kinds of neighborhoods. For the Euclidean TSP,
geometric regions are not the only option. Multiple effective strategies exist,
such as employing a segment from the previous tour rather than a geometric
region. By implementing various neighborhoods and evaluating their success
rates, you can allocate a higher selection probability to the top-performing
ones. This is known as Adaptive Large Neighborhood Search (ALNS). It is
demonstrated in [an animation](#fig-alns-tsp) crafted by two of my students,
Gabriel Gehrke and Laurenz Illner. They incorporated four distinct neighborhoods
and utilized ALNS to dynamically select the most effective one.

<a name="fig-alns-tsp"></a>

|                                                                             ![ALNS TSP](https://github.com/d-krupke/cpsat-primer/blob/main/images/alns_tsp_compr.gif)                                                                              |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| Animation of an Adaptive Large Neighborhood Search for the classical Traveling Salesman Problem. It uses four different neighborhood strategies which are selected randomly with a probability based on their success rate in previous iterations. |

#### Multi-Armed Bandit: Exploration vs. Exploitation

Having multiple strategies for each iteration of your Large Neighborhood Search
(LNS) is beneficial, but how do you decide which one to use? While you could
select a strategy at random, this approach is inefficient because it is unlikely
to choose the best one. Alternatively, you could stick to the strategy that
performed well in the past, but there may be a better option you have not tried
yet. This brings us to the classic exploration vs. exploitation dilemma. On one
hand, you want to exploit strategies that have proven successful, but on the
other, you need to explore new strategies to discover potentially better ones.

Fortunately, this issue has been widely studied as the
[Multi-Armed Bandit Problem](https://en.wikipedia.org/wiki/Multi-armed_bandit),
and there are numerous effective solutions available. One popular approach is
the Upper Confidence Bound (UCB1) algorithm. I wanted to highlight this dilemma
to make you aware that many experts have already tackled it and developed
sophisticated strategies.

CP-SAT has the same problem because it also has several LNS strategies. It
solves it in a simple way: whenever a worker is free, it continues with the
strategy that has used the least time so far. The following log is from a TSP
with 250 cities. Each strategy got between 9.3 and 9.6 seconds, so those with
quick subproblems were called more often.

```
LNS stats                Improv/Calls  Closed  Difficulty  TimeLimit
       'graph_arc_lns':          1/79     54%    6.62e-01       0.10
       'graph_cst_lns':          0/82     54%    6.34e-01       0.10
       'graph_dec_lns':          0/77     52%    4.85e-01       0.10
       'graph_var_lns':          1/78     54%    6.43e-01       0.10
           'rins/rens':         17/57     40%    8.73e-02       0.10
         'rnd_cst_lns':          1/87     53%    3.66e-01       0.10
         'rnd_var_lns':          1/75     53%    6.04e-01       0.10
    'routing_path_lns':         12/38     50%    6.31e-01       0.10
  'routing_random_lns':         10/37     54%    8.14e-01       0.10
```

The success of a strategy plays no role in this choice. Here, `'rins/rens'` and
the two routing strategies found 39 of the 43 improvements, but the other six
strategies still got two thirds of the time. There might be room for performance
improvements by employing a more advanced strategy selection algorithm. However,
it is important to recognize the relatively low number of calls to each strategy
in combination with diminishing and noisy returns. If you only have a few
iterations, a more advanced algorithm may not have enough data to make reliable
decisions.

The log also shows how CP-SAT chooses the size of its neighborhoods.
`Difficulty` is roughly the share of the problem that is free, and `Closed` is
the share of subproblems that were solved to the end within the time limit.
CP-SAT adjusts the former for each strategy until about half of the subproblems
can be closed. This is the adaptive approach from the previous section.

> [!TIP]
>
> We have found the following simple procedure effective:
>
> - Begin with a strategy optimized for low-hanging fruit, i.e., a relatively
>   fast-converging method.
> - If progress stalls, randomly select a new strategy from your predefined
>   pool.
>
> Predicting the optimal strategy at each stage is challenging as the best
> strategy changes during the search, and may not be worth the effort. This
> simple approach exploits a working strategy until it stalls, then explores a
> new one, automatically favoring strategies that yield progress. To avoid
> fixation on a slowly converging method, optionally enforce a switch after a
> predetermined number of iterations.

### Building Your Own

If you want to implement an LNS for your own problem, you can go through the
same questions:

1. **Initial solution:** How do you get a feasible solution? A simple greedy
   algorithm or a short run of CP-SAT is often enough.
2. **Neighborhood:** Which parts of a solution can interact with each other?
   Places that are close, people on the same days, or tasks on the same machine
   are good candidates.
3. **Subproblem:** What does the free part need to know about the fixed part?
   Start with your full model and fix variables, and only build a smaller model
   if this becomes too slow.
4. **Size:** How much can you free so that CP-SAT still solves most subproblems
   within a few seconds?
5. **Acceptance:** Do you also accept solutions that are equally good or that
   improve a second objective?
6. **Selection:** Only if a single neighborhood gets stuck, add further ones.

Always check the complete solution after each move with an independent function,
at least during development. A forgotten constraint is otherwise hard to notice
because the objective value looks better than it should.

LNS can also easily be mixed with other methods like genetic algorithms. If you
are already using a genetic algorithm, you could supercharge it by applying
CP-SAT to find the best possible crossover of two or more existing solutions. It
is like genetic engineering, but without any ethical worries!

**Literature:**

- General Paper on LNS-variants:
  [Pisinger and Ropke - 2010](https://backend.orbit.dtu.dk/ws/portalfiles/portal/5293785/Pisinger.pdf)
- A generic variant (RINS), that is also used by CP-SAT:
  [Danna et al. 2005](https://link.springer.com/article/10.1007/s10107-004-0518-7)
- Solving huge minimum-weight triangulations to optimality:
  [Haas - 2018](https://arxiv.org/abs/1802.06415)
- On the search for difficult minimum-weight triangulations:
  [Fekete et al. 2020](https://www.ibr.cs.tu-bs.de/users/fekete/hp/publications/PDF/eurocg20_32.pdf)
