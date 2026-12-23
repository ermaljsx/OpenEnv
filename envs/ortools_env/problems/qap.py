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


def _swap_start(instance: dict) -> tuple[list[int], int]:
    flow, distance = instance["flow"], instance["distance"]
    n = len(flow)
    assignment = list(range(n))
    best_assignment = assignment.copy()
    best_value = baseline(instance)
    rng = random.Random(0)
    for _ in range(4):
        while True:
            best_delta = 0
            swap = None
            for i, a in enumerate(assignment):
                for j in range(i + 1, n):
                    b = assignment[j]
                    delta = (flow[i][i] - flow[j][j]) * (
                        distance[b][b] - distance[a][a]
                    )
                    delta += (flow[i][j] - flow[j][i]) * (
                        distance[b][a] - distance[a][b]
                    )
                    for k, c in enumerate(assignment):
                        if k != i and k != j:
                            delta += (flow[i][k] - flow[j][k]) * (
                                distance[b][c] - distance[a][c]
                            )
                            delta += (flow[k][i] - flow[k][j]) * (
                                distance[c][b] - distance[c][a]
                            )
                    if delta < best_delta:
                        best_delta, swap = delta, (i, j)
            if swap is None:
                break
            i, j = swap
            assignment[i], assignment[j] = assignment[j], assignment[i]
        value = evaluate(instance, {"assignment": assignment})
        if value < best_value:
            best_assignment, best_value = assignment.copy(), value
        rng.shuffle(assignment)
    return best_assignment, best_value


def reference(
    instance: dict, time_limit: float, num_workers: int = 8
) -> tuple[dict, int, int]:
    """Solve with CP-SAT and return `(solution, objective, lower_bound)`."""
    from ortools.sat.python import cp_model

    flow, distance = instance["flow"], instance["distance"]
    n = len(flow)
    model = cp_model.CpModel()
    hint, hint_value = _swap_start(instance)
    # Placement variables and exactly-one constraints as in OR-Tools examples/cpp/qap_sat.cc.
    place = [[model.new_bool_var(f"x_{i}_{a}") for a in range(n)] for i in range(n)]
    for row in place:
        model.add_exactly_one(row)
    for column in zip(*place):
        model.add_exactly_one(column)

    row_costs = []
    for i, row in enumerate(flow):
        hint_cost = sum(row[j] * distance[hint[i]][hint[j]] for j in range(n))
        cost = model.new_int_var(0, hint_value, f"cost_{i}")
        row_costs.append(cost)
        model.add_hint(cost, hint_cost)
        sorted_flows = sorted(row[j] for j in range(n) if j != i)
        lower_costs = []
        for a, distance_row in enumerate(distance):
            model.add_hint(place[i][a], a == hint[i])
            diagonal = row[i] * distance_row[a]
            other_distances = sorted(
                (distance_row[b] for b in range(n) if b != a), reverse=True
            )
            # Oppositely sorted rows give a lower bound for this placement.
            lower_costs.append(
                diagonal + sum(f * d for f, d in zip(sorted_flows, other_distances))
            )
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
            model.add(cost == diagonal + linear_cost).only_enforce_if(place[i][a])
        model.add(cost >= cp_model.LinearExpr.weighted_sum(place[i], lower_costs))
    model.add(sum(row_costs) <= hint_value)
    model.minimize(sum(row_costs))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = num_workers
    status = solver.solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        assignment = [
            next(a for a, var in enumerate(row) if solver.value(var)) for row in place
        ]
        solution = {"assignment": assignment}
        value = evaluate(instance, solution)
        if status == cp_model.OPTIMAL:
            return solution, value, value
        return solution, value, int(solver.best_objective_bound)
    if status == cp_model.UNKNOWN:
        return {"assignment": hint}, hint_value, int(solver.best_objective_bound)
    raise RuntimeError(f"CP-SAT could not solve QAP: {solver.status_name(status)}.")
