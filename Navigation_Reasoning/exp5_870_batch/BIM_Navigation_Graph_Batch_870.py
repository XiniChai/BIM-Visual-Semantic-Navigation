# -*- coding: utf-8 -*-
"""
Batch graph preparation for 870 BIM navigation tasks.

The BIM topology is static. The graph is built once, and Dijkstra distances
are calculated once for each unique target space (normally 30 targets).
SWRL remains responsible for inferring goalDirectedCandidate.
"""

from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from time import perf_counter
import csv
import heapq
import math
import re

from rdflib import Graph, Namespace, RDF, Literal
from rdflib.namespace import XSD


# ============================================================
# 1. Paths and settings
# ============================================================

BASE_DIR = Path(
    r"D:\Master SEU\02-thesis\00-Train models\code_dataset"
    r"\20261207\BIM_Topology"
)

INPUT_TTL = (
    BASE_DIR
    / "navigation_test"
    / "exp7_new" 
    / "Chouse_topology_updated_batch_870.ttl"
)

OUTPUT_DIR = BASE_DIR / "navigation_test" / "exp7_new" 
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BRIDGE_TTL = OUTPUT_DIR / "navigation_bridge_batch.ttl"
GRAPH_RESULTS_CSV = OUTPUT_DIR / "batch_graph_results.csv"
DISTANCE_CSV = OUTPUT_DIR / "batch_distance_records.csv"
GRAPH_TIMING_CSV = OUTPUT_DIR / "batch_graph_timing.csv"

EXPECTED_ROBOT_COUNT = 870
EXPECTED_EDGE_WEIGHT = 1.0
EDGE_TOLERANCE = 1e-6
EPSILON = 1e-9


# ============================================================
# 2. Namespaces
# ============================================================

B = Namespace("http://www.semanticweb.org/xinichai/ontologies/2026/Bso/")
BOT = Namespace("https://w3id.org/bot#")
BRICK = Namespace("https://brickschema.org/schema/Brick#")


# ============================================================
# 3. Helper functions
# ============================================================

def local_name(uri):
    return str(uri).replace("#", "/").rstrip("/").split("/")[-1]


def space_sort_key(uri):
    name = local_name(uri)
    match = re.fullmatch(r"space_(\d+)", name, flags=re.IGNORECASE)
    return (0, int(match.group(1))) if match else (1, name)


def robot_sort_key(uri):
    name = local_name(uri)
    match = re.fullmatch(r"BatchRobot_(\d+)", name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else 10**12


def require_one(values, description):
    values = list(values)
    if len(values) != 1:
        raise ValueError(
            f"{description} must have exactly one value; found {len(values)}."
        )
    return values[0]


def dijkstra_to_goal(graph, goal):
    """Return shortest distances from every reachable node to goal."""
    distances = {goal: 0.0}
    heap = [(0.0, local_name(goal), goal)]

    while heap:
        current_distance, _, current = heapq.heappop(heap)
        if current_distance > distances[current] + EPSILON:
            continue

        for neighbor, weight in graph[current]:
            new_distance = current_distance + weight
            if new_distance < distances.get(neighbor, float("inf")) - EPSILON:
                distances[neighbor] = new_distance
                heapq.heappush(
                    heap, (new_distance, local_name(neighbor), neighbor)
                )

    return distances


def csv_list(values):
    return ";".join(local_name(v) for v in sorted(values, key=space_sort_key))


# ============================================================
# 4. Load the initial ontology
# ============================================================

overall_start = perf_counter()
if not INPUT_TTL.exists():
    raise FileNotFoundError(f"Input TTL file does not exist: {INPUT_TTL}")

load_start = perf_counter()
g = Graph()
g.parse(INPUT_TTL, format="turtle")
ttl_load_seconds = perf_counter() - load_start

robots = [
    robot for robot in g.subjects(BRICK.isLocatedAt, None)
    if re.fullmatch(
        r"BatchRobot_\d+", local_name(robot), flags=re.IGNORECASE
    )
]
robots = sorted(set(robots), key=robot_sort_key)

if len(robots) != EXPECTED_ROBOT_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_ROBOT_COUNT} BatchRobot individuals, "
        f"but found {len(robots)}. Check the Robot class assertions "
        f"and the individual names."
    )

tasks = []
for robot in robots:
    start = require_one(
        g.objects(robot, BRICK.isLocatedAt),
        f"{local_name(robot)} isLocatedAt"
    )
    goal = require_one(
        g.objects(robot, B.hasTarget),
        f"{local_name(robot)} hasTarget"
    )
    tasks.append((robot, start, goal))

spaces = set(g.subjects(RDF.type, BOT.Space))
coordinates = {}
traversable = {}

for space in spaces:
    x = require_one(g.objects(space, B.CoordinateX), f"{local_name(space)} CoordinateX")
    y = require_one(g.objects(space, B.CoordinateY), f"{local_name(space)} CoordinateY")
    z = require_one(g.objects(space, B.CoordinateZ), f"{local_name(space)} CoordinateZ")
    t = require_one(g.objects(space, B.isTraversable), f"{local_name(space)} isTraversable")

    coordinates[space] = (float(x), float(y), float(z))
    traversable[space] = bool(t.toPython())


# ============================================================
# 5. Build the static traversable graph once
# ============================================================

graph_start = perf_counter()
navigation_graph = defaultdict(list)

for space in spaces:
    if traversable[space]:
        navigation_graph[space] = []

seen_edges = set()
for s1, s2 in g.subject_objects(B.edgeAdjacentTo):
    if s1 not in spaces or s2 not in spaces:
        continue
    if not traversable[s1] or not traversable[s2]:
        continue

    edge_key = frozenset((s1, s2))
    if edge_key in seen_edges:
        continue
    seen_edges.add(edge_key)

    weight = math.dist(coordinates[s1], coordinates[s2])
    if not math.isclose(
        weight, EXPECTED_EDGE_WEIGHT, rel_tol=0.0, abs_tol=EDGE_TOLERANCE
    ):
        raise ValueError(
            f"Non-1.0 m edge found: {local_name(s1)} - {local_name(s2)} "
            f"({weight:.6f} m). The current SWRL distance-decreasing "
            f"condition assumes 1.0 m edge weights."
        )

    navigation_graph[s1].append((s2, weight))
    navigation_graph[s2].append((s1, weight))

graph_build_seconds = perf_counter() - graph_start

# Validate task endpoints against the graph.
for robot, start, goal in tasks:
    if start not in spaces or goal not in spaces:
        raise ValueError(
            f"{local_name(robot)} has a start or target outside BOT.Space."
        )
    if not traversable[start] or not traversable[goal]:
        raise ValueError(
            f"{local_name(robot)} has a non-traversable start or target."
        )


# ============================================================
# 6. Run Dijkstra once per unique target
# ============================================================

dijkstra_start = perf_counter()
unique_goals = sorted({goal for _, _, goal in tasks}, key=space_sort_key)
distance_cache = {
    goal: dijkstra_to_goal(navigation_graph, goal)
    for goal in unique_goals
}
dijkstra_seconds = perf_counter() - dijkstra_start


# ============================================================
# 7. Remove old DistanceRecords and generate records for all goals
# ============================================================

record_start = perf_counter()

old_records = set(g.subjects(RDF.type, B.DistanceRecord))
for record in old_records:
    for triple in list(g.triples((record, None, None))):
        g.remove(triple)
    for triple in list(g.triples((None, None, record))):
        g.remove(triple)

distance_rows = []
for goal in unique_goals:
    distances = distance_cache[goal]
    for space, distance in distances.items():
        record = B[f"DistanceRecord_{local_name(goal)}_{local_name(space)}"]
        g.add((record, RDF.type, B.DistanceRecord))
        g.add((record, B.distanceForGoal, goal))
        g.add((record, B.distanceAtSpace, space))
        g.add((
            record,
            B.distanceValue,
            Literal(Decimal(f"{distance:.4f}"), datatype=XSD.decimal)
        ))
        distance_rows.append((
            local_name(record), local_name(goal), local_name(space),
            round(distance, 4)
        ))

# Clear stale inferred/navigation outputs from each batch robot.
# SWRL will regenerate candidateSpace, traversableCandidate and
# goalDirectedCandidate after this bridge TTL is loaded in Protégé.
for robot, _, _ in tasks:
    for prop in (
        B.candidateSpace,
        B.traversableCandidate,
        B.goalDirectedCandidate,
        B.preferredSpace,
        B.hasNextStep,
        B.goalDirectedCondition,
    ):
        g.remove((robot, prop, None))

record_generation_seconds = perf_counter() - record_start


# ============================================================
# 8. Create one reference row per task
# ============================================================

result_rows = []
for robot, start, goal in tasks:
    distances = distance_cache[goal]

    if start == goal:
        status = "AT_GOAL"
        current_distance = 0.0
        direct_neighbors = []
        reference_candidates = []
    elif start not in distances:
        status = "UNREACHABLE"
        current_distance = ""
        direct_neighbors = list(navigation_graph[start])
        reference_candidates = []
    else:
        status = "REACHABLE"
        current_distance = round(distances[start], 4)
        direct_neighbors = list(navigation_graph[start])
        reference_candidates = [
            neighbor for neighbor, _ in direct_neighbors
            if neighbor in distances
            and distances[neighbor] < distances[start] - EPSILON
        ]

    result_rows.append({
        "Robot_ID": local_name(robot),
        "Current_Space": local_name(start),
        "Target_Space": local_name(goal),
        "Current_Distance_m": current_distance,
        "Navigation_Status": status,
        "Direct_Traversable_Neighbors": csv_list(
            [n for n, _ in direct_neighbors]
        ),
        "Reference_Candidates": csv_list(reference_candidates),
        "Reference_Candidate_Count": len(reference_candidates),
    })

# Write task-level reference data.
with open(GRAPH_RESULTS_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
    writer.writeheader()
    writer.writerows(result_rows)

with open(DISTANCE_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "DistanceRecord", "Target_Space", "Space_ID", "Distance_to_Goal_m"
    ])
    writer.writerows(distance_rows)


# ============================================================
# 9. Save bridge TTL and timing report
# ============================================================

save_start = perf_counter()
g.serialize(destination=str(BRIDGE_TTL), format="turtle")
ttl_save_seconds = perf_counter() - save_start

overall_seconds = perf_counter() - overall_start
timing_rows = [
    ("TTL loading", ttl_load_seconds),
    ("Static graph construction", graph_build_seconds),
    ("Dijkstra for unique targets", dijkstra_seconds),
    ("DistanceRecord generation and stale-output cleanup", record_generation_seconds),
    ("TTL serialization", ttl_save_seconds),
    ("Total Graph script runtime", overall_seconds),
    ("Average Graph runtime per task", overall_seconds / len(tasks)),
]

with open(GRAPH_TIMING_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Stage", "Time_seconds"])
    writer.writerows((name, round(seconds, 6)) for name, seconds in timing_rows)

print("\n========== BATCH GRAPH SUMMARY ==========")
print("Batch robots:", len(tasks))
print("Unique target spaces:", len(unique_goals))
print("Traversable graph nodes:", len(navigation_graph))
print("Unique traversable edges:", len(seen_edges))
print("DistanceRecord individuals:", len(distance_rows))
print("REACHABLE:", sum(r["Navigation_Status"] == "REACHABLE" for r in result_rows))
print("AT_GOAL:", sum(r["Navigation_Status"] == "AT_GOAL" for r in result_rows))
print("UNREACHABLE:", sum(r["Navigation_Status"] == "UNREACHABLE" for r in result_rows))
print("\nRuntime (seconds):")
for name, seconds in timing_rows:
    print(f"{name}: {seconds:.6f}")
print("\nBridge TTL:", BRIDGE_TTL)
print("Graph results:", GRAPH_RESULTS_CSV)
print("Distance records:", DISTANCE_CSV)
print("Timing report:", GRAPH_TIMING_CSV)
print("\nBatch Graph preparation completed.")
