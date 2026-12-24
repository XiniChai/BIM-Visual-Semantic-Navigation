# -*- coding: utf-8 -*-
"""
Batch navigation decision for 870 robots.

Input must be the TTL saved by Protégé after SWRL reasoning.
SWRL infers goalDirectedCandidate. This script only selects one candidate
using ascending numeric space ID and writes hasNextStep.
"""

from pathlib import Path
from time import perf_counter
import csv
import re

from rdflib import Graph, Namespace


# ============================================================
# 1. Paths and settings
# ============================================================

BASE_DIR = Path(
    r"D:\Master SEU\02-thesis\00-Train models\code_dataset"
    r"\20261207\BIM_Topology"
)

OUTPUT_DIR = BASE_DIR / "navigation_test" / "exp7_new" 
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save the SWRL-inferred ontology from Protégé using this exact filename,
# or change the path below to match the file you actually save.
INPUT_TTL = OUTPUT_DIR / "navigation_inferred_batch.ttl"
OUTPUT_TTL = OUTPUT_DIR / "navigation_final_batch.ttl"

GRAPH_RESULTS_CSV = OUTPUT_DIR / "batch_graph_results.csv"
DECISION_RESULTS_CSV = OUTPUT_DIR / "batch_decision_results.csv"
DECISION_TIMING_CSV = OUTPUT_DIR / "batch_decision_timing.csv"

EXPECTED_ROBOT_COUNT = 870


# ============================================================
# 2. Namespace
# ============================================================

B = Namespace("http://www.semanticweb.org/xinichai/ontologies/2026/Bso/")


# ============================================================
# 3. Helper functions
# ============================================================

def local_name(uri):
    return str(uri).replace("#", "/").rstrip("/").split("/")[-1]


def robot_sort_key(uri):
    match = re.fullmatch(
        r"BatchRobot_(\d+)", local_name(uri), flags=re.IGNORECASE
    )
    return int(match.group(1)) if match else 10**12


def space_sort_key(uri):
    name = local_name(uri)
    match = re.fullmatch(r"space_(\d+)", name, flags=re.IGNORECASE)
    return (0, int(match.group(1))) if match else (1, name)


def csv_list(values):
    return ";".join(local_name(v) for v in sorted(values, key=space_sort_key))


# ============================================================
# 4. Load graph reference table and SWRL-inferred ontology
# ============================================================

overall_start = perf_counter()

if not INPUT_TTL.exists():
    raise FileNotFoundError(
        f"SWRL-inferred TTL not found: {INPUT_TTL}\n"
        "In Protégé, run the SWRL rules on navigation_bridge_R3_batch.ttl "
        "and save the inferred ontology using the filename above."
    )
if not GRAPH_RESULTS_CSV.exists():
    raise FileNotFoundError(f"Graph results CSV not found: {GRAPH_RESULTS_CSV}")

load_start = perf_counter()
with open(GRAPH_RESULTS_CSV, newline="", encoding="utf-8-sig") as f:
    graph_rows = list(csv.DictReader(f))
graph_by_robot = {row["Robot_ID"]: row for row in graph_rows}

g = Graph()
g.parse(INPUT_TTL, format="turtle")
ttl_load_seconds = perf_counter() - load_start

robots = sorted(
    {
        robot for robot in g.subjects()
        if re.fullmatch(
            r"BatchRobot_\d+", local_name(robot), flags=re.IGNORECASE
        )
    },
    key=robot_sort_key
)

if len(robots) != EXPECTED_ROBOT_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_ROBOT_COUNT} batch robots in inferred TTL, "
        f"but found {len(robots)}."
    )
if len(graph_rows) != EXPECTED_ROBOT_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_ROBOT_COUNT} graph reference rows, "
        f"but found {len(graph_rows)}."
    )


# ============================================================
# 5. Read SWRL results and select the next step
# ============================================================

selection_start = perf_counter()
decision_rows = []

for robot in robots:
    robot_id = local_name(robot)
    if robot_id not in graph_by_robot:
        raise ValueError(f"No graph reference row found for {robot_id}.")

    graph_row = graph_by_robot[robot_id]
    navigation_status = graph_row["Navigation_Status"]

    swrl_candidates = set(g.objects(robot, B.goalDirectedCandidate))
    candidates_sorted = sorted(swrl_candidates, key=space_sort_key)

    if navigation_status == "AT_GOAL":
        selected = None
        decision_status = "AT_GOAL"
    elif navigation_status == "UNREACHABLE":
        selected = None
        decision_status = "UNREACHABLE"
    elif not candidates_sorted:
        selected = None
        decision_status = "NO_GOAL_DIRECTED_CANDIDATE"
    else:
        selected = candidates_sorted[0]
        decision_status = "SELECTED"

    # Remove stale hasNextStep values and write at most one selected step.
    g.remove((robot, B.hasNextStep, None))
    if selected is not None:
        g.add((robot, B.hasNextStep, selected))

    reference_candidates = {
        name for name in graph_row["Reference_Candidates"].split(";") if name
    }
    swrl_candidate_names = {local_name(candidate) for candidate in candidates_sorted}
    true_positive = len(reference_candidates & swrl_candidate_names)
    false_positive = len(swrl_candidate_names - reference_candidates)
    false_negative = len(reference_candidates - swrl_candidate_names)
    selected_name = local_name(selected) if selected else ""
    decision_valid = bool(selected_name and selected_name in reference_candidates)

    decision_rows.append({
        "Robot_ID": robot_id,
        "Current_Space": graph_row["Current_Space"],
        "Target_Space": graph_row["Target_Space"],
        "Navigation_Status": navigation_status,
        "SWRL_Goal_Directed_Candidates": csv_list(candidates_sorted),
        "SWRL_Candidate_Count": len(candidates_sorted),
        "Selected_Next_Step": local_name(selected) if selected else "",
        "Decision_Status": decision_status,
        "Reference_Candidates": graph_row["Reference_Candidates"],
        "Candidate_TP": true_positive,
        "Candidate_FP": false_positive,
        "Candidate_FN": false_negative,
        "Selected_Decision_Valid": int(decision_valid),
    })

selection_seconds = perf_counter() - selection_start


# ============================================================
# 6. Save final ontology and decision results
# ============================================================

save_start = perf_counter()
g.serialize(destination=str(OUTPUT_TTL), format="turtle")

with open(DECISION_RESULTS_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(decision_rows[0].keys()))
    writer.writeheader()
    writer.writerows(decision_rows)

ttl_save_seconds = perf_counter() - save_start
overall_seconds = perf_counter() - overall_start

timing_rows = [
    ("TTL and graph CSV loading", ttl_load_seconds),
    ("Candidate reading and next-step selection", selection_seconds),
    ("Final TTL and CSV saving", ttl_save_seconds),
    ("Total Decision script runtime", overall_seconds),
    ("Average Decision runtime per task", overall_seconds / len(robots)),
]

with open(DECISION_TIMING_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Stage", "Time_seconds"])
    writer.writerows((name, round(seconds, 6)) for name, seconds in timing_rows)

print("\n========== BATCH DECISION SUMMARY ==========")
print("Batch robots:", len(robots))
print("Selected:", sum(r["Decision_Status"] == "SELECTED" for r in decision_rows))
print("At goal:", sum(r["Decision_Status"] == "AT_GOAL" for r in decision_rows))
print("Unreachable:", sum(r["Decision_Status"] == "UNREACHABLE" for r in decision_rows))
print(
    "No goal-directed candidate:",
    sum(r["Decision_Status"] == "NO_GOAL_DIRECTED_CANDIDATE" for r in decision_rows)
)
print("\nRuntime (seconds):")
for name, seconds in timing_rows:
    print(f"{name}: {seconds:.6f}")
print("\nFinal TTL:", OUTPUT_TTL)
print("Decision results:", DECISION_RESULTS_CSV)
print("Timing report:", DECISION_TIMING_CSV)
print("\nBatch Decision completed.")
