# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Placement and contraction of a fixed, ordered binary reduction expression."""

from dataclasses import dataclass
from math import inf


@dataclass
class OrderedTree:
    # Postorder. An int is a rank/argument leaf, a pair names its child vertices.
    vertices: list

    @classmethod
    def parse(cls, expression):
        vertices, roots = [], []
        pending = [(expression, False)]
        while pending:
            item, visited = pending.pop()
            if type(item) is int:
                vertex = item
            elif visited:
                right, left = roots.pop(), roots.pop()
                vertex = (left, right)
            elif isinstance(item, tuple) and len(item) == 2:
                pending.extend(((item, True), (item[1], False), (item[0], False)))
                continue
            else:
                raise ValueError("expected a rank or an ordered binary pair")
            roots.append(len(vertices))
            vertices.append(vertex)
        return cls(vertices)

    def evaluate(self, arguments, operation):
        values = []
        for item in self.vertices:
            if isinstance(item, int):
                values.append(arguments[item])
            else:
                left, right = item
                values.append(operation(values[left], values[right]))
        return values[-1]

    def chain_sites(self, node_indices, eligible):
        """On a comb, send the running state to the node that holds the next leaf.

        For the bottom pair (new leaf, initial state), the left leaf supplies the site.
        """
        assignment = []
        for item in self.vertices:
            if isinstance(item, int):
                site = node_indices[item]
            else:
                left, right = (self.vertices[i] for i in item)
                if isinstance(left, int):
                    site = node_indices[left]
                elif isinstance(right, int):
                    site = node_indices[right]
                else:
                    return None
                if site not in eligible:
                    return None
            assignment.append(site)
        return assignment

    def place(self, node_indices, eligible, owner, replicate):
        """Minimize single-copy inter-node edges, including delivery of the final value.

        Sites are dense node indices. Within-node traffic has zero weight in this objective.
        Leaves stay at their input sites. A legal internal site has an interchangeable executor.
        """
        count = max(node_indices) + 1
        sites = range(count)
        rows, best = [], []
        for item in self.vertices:
            if isinstance(item, int):
                row = [inf] * count
                row[node_indices[item]] = 0
            else:
                left, right = item
                row = [
                    (
                        min(rows[left][v], rows[left][best[left]] + 1)
                        + min(rows[right][v], rows[right][best[right]] + 1)
                        if v in eligible
                        else inf
                    )
                    for v in sites
                ]
            rows.append(row)
            best.append(min(sites, key=row.__getitem__))

        def delivery(v):
            return count - 1 if replicate else int(v != node_indices[owner])

        root_site = min(
            sites, key=lambda v: (rows[-1][v] + delivery(v), v != node_indices[owner])
        )
        assignment = [root_site] * len(rows)
        for i in range(len(rows) - 1, -1, -1):
            item = self.vertices[i]
            if isinstance(item, tuple):
                parent = assignment[i]
                for child in item:
                    if rows[child][parent] <= rows[child][best[child]] + 1:
                        assignment[child] = parent
                    else:
                        assignment[child] = best[child]
        return assignment

    def workers(self, assignment):
        """Yield one ordered local expression for every maximal same-site internal component."""
        component = list(range(len(self.vertices)))
        for i in range(len(component) - 1, -1, -1):
            item = self.vertices[i]
            if isinstance(item, tuple):
                for child in item:
                    if (
                        isinstance(self.vertices[child], tuple)
                        and assignment[child] == assignment[i]
                    ):
                        component[child] = component[i]

        boundaries, expressions = {}, {}
        for i, item in enumerate(self.vertices):
            if isinstance(item, int):
                continue
            root = component[i]
            operands = boundaries.setdefault(root, [])
            pair = []
            for child in item:
                if component[child] == root:
                    pair.append(expressions.pop(child))
                else:
                    pair.append(len(operands))
                    operands.append(child)
            expressions[i] = tuple(pair)
            if i == root:
                yield i, assignment[i], boundaries.pop(root), expressions.pop(i)
