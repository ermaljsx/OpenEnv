# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Quadratic assignment problem (QAP), minimizing flow times distance.

The uniform design reproduces published Taillard instances from the seed in
"Robust taboo search for the quadratic assignment problem" (1991), section 4.
https://doi.org/10.1016/S0167-8191(05)80147-4

The structured design uses clustered Euclidean locations and sparse, directed
flows as in "Comparison of iterative searches for the quadratic assignment
problem" (1995), section 3.5. https://doi.org/10.1016/0966-8349(95)00008-6
"""

import math
import random
from time import monotonic

NAME = "qap"

SIZES = {"n5": 5, "n12": 12, "n20": 20, "n30": 30}
DEFAULT_SIZE = "n20"

STATEMENT = """\
Quadratic assignment problem (minimize total flow times distance).

Assign n facilities to n locations, for example products to storage slots. The
nonnegative integer `flow[i][j]` is the flow from facility i to facility j, and
`distance[k][l]` is the distance from location k to location l.

Solution: `{"assignment": a}` where a[i] is the location of facility i. The
assignment must be a permutation of `range(n)`.
Objective: minimize `sum(flow[i][j] * distance[a[i]][a[j]] for i in range(n) for j in range(n))`.
Include every ordered pair (i, j), including i == j. Neither matrix is required
to be symmetric.
"""


def taillard(n: int, seed: int) -> dict:
    """Uniform Taillard QAP instance from its original generator seed."""
    modulus = 2**31 - 1
    distance, flow = ([[0] * n for _ in range(n)] for _ in range(2))
    for matrix in (distance, flow):
        for i in range(n):
            for j in range(i + 1, n):
                seed = 16807 * seed % modulus
                matrix[i][j] = matrix[j][i] = 100 * seed // modulus
    # QAPLIB's tai*a files store the second generated matrix first.
    return {"flow": flow, "distance": distance}


def generate(seed: int, size: str = DEFAULT_SIZE) -> dict:
    """Generate a fresh instance of either Taillard design from `seed`."""
    rng = random.Random(seed)
    n = SIZES[size]
    if rng.randrange(2) == 0:
        return taillard(n, rng.randrange(1, 2**31 - 1))

    points = []
    while len(points) < n:
        angle = rng.uniform(0, math.tau)
        radius = rng.uniform(0, 1000)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        for _ in range(min(rng.randint(1, 20), n - len(points))):
            angle = rng.uniform(0, math.tau)
            radius = rng.uniform(0, 10)
            points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
    return {
        "flow": [
            [0 if i == j else int(10 ** rng.uniform(-10, 5)) for j in range(n)]
            for i in range(n)
        ],
        "distance": [[int(math.dist(a, b)) for b in points] for a in points],
    }


def load(path: str, index: int = 0, n: int | None = None) -> dict:
    """Load a QAPLIB .dat file with one instance at index 0 and optional expected size."""
    if index != 0:
        raise ValueError("A QAPLIB .dat file contains only one instance, at index 0.")
    with open(path) as f:
        values = [int(token) for token in f.read().split()]
    if not values:
        raise ValueError("Missing QAPLIB instance size.")
    size, *entries = values
    if n is not None and n != size:
        raise ValueError(f"Expected QAPLIB instance size {n}, got {size}.")
    n = size
    if n <= 0 or len(entries) != 2 * n * n or any(v < 0 for v in entries):
        raise ValueError(
            "Expected a positive size and two nonnegative n by n matrices."
        )
    split = n * n
    return {
        "flow": [entries[i : i + n] for i in range(0, split, n)],
        "distance": [entries[i : i + n] for i in range(split, len(entries), n)],
    }


def evaluate(instance: dict, solution: dict) -> int:
    """Return the cost over all ordered pairs, rejecting missing matrices or invalid assignments."""
    try:
        flow, distance = instance["flow"], instance["distance"]
    except KeyError as error:
        raise ValueError(
            f"QAP instance is missing the `{error.args[0]}` matrix."
        ) from error
    assignment = solution.get("assignment")
    n = len(flow)
    if (
        not isinstance(assignment, (list, tuple))
        or len(assignment) != n
        or any(type(location) is not int for location in assignment)
        or sorted(assignment) != list(range(n))
    ):
        raise ValueError(f"`assignment` must be a permutation of range({n}).")
    return sum(
        flow[i][j] * distance[a][b]
        for i, a in enumerate(assignment)
        for j, b in enumerate(assignment)
    )


BASELINE = "assign facility i to location i"


def baseline(instance: dict) -> int:
    """Return the cost of the identity assignment described in `BASELINE`."""
    return evaluate(instance, {"assignment": list(range(len(instance["flow"])))})


class _SwapSearch:
    def __init__(self, flow, distance):
        import numpy as np

        self.flow, self.distance = flow, distance
        self.i, self.j = np.triu_indices(len(flow), k=1)
        i, j = self.i, self.j
        rows = np.arange(len(i))
        self.outgoing = flow[i] - flow[j]
        self.incoming = flow.T[i] - flow.T[j]
        for differences in (self.outgoing, self.incoming):
            differences[rows, i] = differences[rows, j] = 0
        if np.array_equal(distance, distance.T):
            self.outgoing += self.incoming
            self.incoming = None
        self.diagonal = flow[i, i] - flow[j, j]
        self.cross = flow[i, j] - flow[j, i]

    def descent(self, assignment, deadline):
        """Update the permutation by best improving swaps and return its cost."""
        i, j = self.i, self.j
        distance = self.distance
        value = int((self.flow * distance[assignment[:, None], assignment]).sum())
        while len(i) and monotonic() < deadline:
            a, b = assignment[i], assignment[j]
            rows = distance[b[:, None], assignment] - distance[a[:, None], assignment]
            delta = (self.outgoing * rows).sum(axis=1)
            if self.incoming is not None:
                dist = distance.T
                columns = dist[b[:, None], assignment] - dist[a[:, None], assignment]
                delta += (self.incoming * columns).sum(axis=1)
                delta += self.cross * (distance[b, a] - distance[a, b])
            delta += self.diagonal * (distance[b, b] - distance[a, a])
            swap = delta.argmin()
            if delta[swap] >= 0:
                break
            assignment[i[swap]], assignment[j[swap]] = b[swap], a[swap]
            value += int(delta[swap])
        return value


def _gilmore_lawler(flow, distance):
    import numpy as np
    from ortools.graph.python import linear_sum_assignment

    n = len(flow)
    off_diagonal = ~np.eye(n, dtype=bool)
    outgoing = np.sort(flow[off_diagonal].reshape(n, n - 1), axis=1)
    distances = np.sort(distance[off_diagonal].reshape(n, n - 1), axis=1)
    diagonals = flow.diagonal()[:, None] * distance.diagonal()
    costs = diagonals + outgoing @ distances[:, ::-1].T
    assignment = linear_sum_assignment.SimpleLinearSumAssignment()
    rows, columns = np.indices(costs.shape, dtype=np.int32)
    assignment.add_arcs_with_cost(rows.ravel(), columns.ravel(), costs.ravel())
    if assignment.solve() != assignment.OPTIMAL:
        raise RuntimeError("OR-Tools could not solve the QAP bound assignment.")
    return costs.tolist(), assignment.optimal_cost()


def _prove(instance, hint, hint_value, lower_costs, bound, deadline, num_workers):
    from ortools.sat.python import cp_model

    flow, distance = instance["flow"], instance["distance"]
    n = len(flow)
    model = cp_model.CpModel()
    # Placement variables and exactly-one constraints as in OR-Tools examples/cpp/qap_sat.cc.
    place = [[model.new_bool_var(f"x_{i}_{a}") for a in range(n)] for i in range(n)]
    for placements in [*place, *zip(*place)]:
        model.add_exactly_one(placements)

    row_costs = []
    for i, row in enumerate(flow):
        if monotonic() >= deadline:
            return {"assignment": hint}, hint_value, bound
        hint_cost = sum(row[j] * distance[hint[i]][hint[j]] for j in range(n))
        cost = model.new_int_var(0, hint_value, f"cost_{i}")
        row_costs.append(cost)
        model.add_hint(cost, hint_cost)
        for a, distance_row in enumerate(distance):
            model.add_hint(place[i][a], a == hint[i])
            objective_terms = [
                (place[j][b], row[j] * distance_row[b])
                for j in range(n)
                for b in range(n)
                if j != i and b != a and row[j] and distance_row[b]
            ]
            linear_cost = cp_model.LinearExpr.weighted_sum(
                [var for var, _ in objective_terms],
                [weight for _, weight in objective_terms],
            )
            # Once i goes to a, its outgoing flow cost is linear in the other placements.
            model.add(cost == row[i] * distance_row[a] + linear_cost).only_enforce_if(
                place[i][a]
            )
        model.add(cost >= cp_model.LinearExpr.weighted_sum(place[i], lower_costs[i]))
    objective = sum(row_costs)
    model.add_linear_constraint(objective, bound, hint_value)
    model.minimize(objective)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = num_workers
    remaining = deadline - monotonic()
    if remaining <= 0:
        return {"assignment": hint}, hint_value, bound
    solver.parameters.max_time_in_seconds = remaining
    status = solver.solve(model)
    bound = max(bound, int(solver.best_objective_bound))
    if status == cp_model.UNKNOWN:
        return {"assignment": hint}, hint_value, bound
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT could not solve QAP: {solver.status_name(status)}.")
    solution = {
        "assignment": [
            next(a for a, x in enumerate(row) if solver.value(x)) for row in place
        ]
    }
    value = evaluate(instance, solution)
    return solution, value, value if status == cp_model.OPTIMAL else bound


def reference(
    instance: dict, time_limit: float, num_workers: int = 8, *, seed: int = 0
) -> tuple[dict, int, int]:
    """Return `(solution, objective, lower_bound)` from seeded search and CP-SAT."""
    start = monotonic()
    import numpy as np

    flow = np.asarray(instance["flow"], dtype=np.int64)
    distance = np.asarray(instance["distance"], dtype=np.int64)
    n = len(flow)
    if not n:
        return {"assignment": []}, 0, 0
    # Gilmore–Lawler: minimize the oppositely sorted row costs over placements.
    lower_costs, bound = _gilmore_lawler(flow, distance)
    prove = n <= 10
    deadline = start + max(0, time_limit - 0.05)
    search_deadline = min(deadline, start + 0.6 * time_limit) if prove else deadline
    search = _SwapSearch(flow, distance)
    rng = np.random.default_rng(seed)
    assignment = np.arange(n)
    best = assignment.copy()
    best_value = baseline(instance)
    stale = 0
    while best_value > bound and stale < 1024 and monotonic() < search_deadline:
        value = search.descent(assignment, search_deadline)
        stale += 1
        if value < best_value:
            best, best_value = assignment.copy(), value
            stale = 0
        # Alternate incumbent perturbations with fresh starts during stagnation.
        if stale % 24 == 23:
            assignment = rng.permutation(n)
        else:
            if stale % 4 == 0:
                assignment = best.copy()
            kick = rng.choice(n, min(n, rng.integers(3, 7)), replace=False)
            assignment[kick] = assignment[np.roll(kick, 1)]

    best = best.tolist()
    if prove and best_value > bound and monotonic() < deadline:
        return _prove(
            instance, best, best_value, lower_costs, bound, deadline, num_workers
        )
    return {"assignment": best}, best_value, bound
