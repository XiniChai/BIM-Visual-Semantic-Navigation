from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import csv
import heapq
import math

from rdflib import Graph, Namespace, RDF, Literal
from rdflib.namespace import XSD


# ============================================================
# 1. 路径和运行配置
# ============================================================

BASE_DIR = Path(
    r"D:\Master SEU\02-thesis\00-Train models\code_dataset"
    r"\20261207\BIM_Topology"
)

INPUT_TTL = (
    BASE_DIR
    / "navigation_test"
    / "exp1_new"/"R3"
    / "navigation_state_R3.ttl"
)

OUTPUT_DIR = BASE_DIR / "navigation_test" / "exp1_new"/ "R3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DISTANCE_CSV = OUTPUT_DIR / "distance_to_goal_R3.csv"
CANDIDATE_CSV = OUTPUT_DIR / "candidate_condition_R3.csv"
BRIDGE_TTL = OUTPUT_DIR / "navigation_bridge_R3.ttl"

# 当前单任务测试的机器人个体。
# 870组批量实验时，需要把这一部分扩展为遍历所有 batch_robot 个体。
ROBOT_ID = "Robot_1"

# 空间网格边权重已确认均为 1.0 m。
EXPECTED_EDGE_WEIGHT = 1.0
EDGE_TOLERANCE = 1e-6
EPSILON = 1e-9


# ============================================================
# 2. Namespace
# ============================================================

B = Namespace(
    "http://www.semanticweb.org/xinichai/ontologies/2026/Bso/"
)

BOT = Namespace("https://w3id.org/bot#")
BRICK = Namespace("https://brickschema.org/schema/Brick#")


# ============================================================
# 3. 工具函数
# ============================================================

def local_name(uri):
    """Extract the local name from an RDF URI."""
    return str(uri).replace("#", "/").rstrip("/").split("/")[-1]


def require_one(values, description):
    values = list(values)
    if len(values) != 1:
        raise ValueError(
            f"{description}必须且只能有一个，当前数量为{len(values)}"
        )
    return values[0]


# ============================================================
# 4. 读取输入本体
# ============================================================

if not INPUT_TTL.exists():
    raise FileNotFoundError(f"输入TTL文件不存在：{INPUT_TTL}")

g = Graph()
g.parse(INPUT_TTL, format="turtle")

print("Input TTL loaded successfully:")
print(INPUT_TTL)

robot = B[ROBOT_ID]

start = require_one(
    g.objects(robot, BRICK.isLocatedAt),
    f"{ROBOT_ID} 的 isLocatedAt"
)

goal = require_one(
    g.objects(robot, B.hasTarget),
    f"{ROBOT_ID} 的 hasTarget"
)


# ============================================================
# 5. 读取空间坐标和可通行属性
# ============================================================

spaces = set(g.subjects(RDF.type, BOT.Space))

coordinates = {}
traversable = {}

for space in spaces:

    x_values = list(g.objects(space, B.CoordinateX))
    y_values = list(g.objects(space, B.CoordinateY))
    z_values = list(g.objects(space, B.CoordinateZ))
    t_values = list(g.objects(space, B.isTraversable))

    if not (
        len(x_values) == 1
        and len(y_values) == 1
        and len(z_values) == 1
        and len(t_values) == 1
    ):
        raise ValueError(
            f"{local_name(space)} 的坐标或可通行属性缺失/不唯一"
        )

    coordinates[space] = (
        float(x_values[0]),
        float(y_values[0]),
        float(z_values[0])
    )

    traversable[space] = bool(t_values[0].toPython())


if start not in spaces or goal not in spaces:
    raise ValueError("起点或目标不属于 BOT.Space")

if not traversable[start]:
    raise ValueError("机器人当前所在空间不可通行")

if not traversable[goal]:
    raise ValueError("目标空间不可通行")


# ============================================================
# 6. 建立可通行无向图
#    只保留 edgeAdjacentTo 两端均可通行的边
# ============================================================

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

    # 所有 edgeAdjacentTo 边的权重均为1.0 m。
    # 这里进行检查，避免未来坐标或拓扑数据变化后，
    # SWRL 的 swrlb:lessThan 规则仍被错误使用。
    if not math.isclose(
        weight,
        EXPECTED_EDGE_WEIGHT,
        rel_tol=0.0,
        abs_tol=EDGE_TOLERANCE
    ):
        raise ValueError(
            f"发现非1.0 m的邻接边："
            f"{local_name(s1)} - {local_name(s2)}，"
            f"实际权重={weight:.6f} m。"
            f"当前 lessThan 距离判断前提不再成立。"
        )

    navigation_graph[s1].append((s2, weight))
    navigation_graph[s2].append((s1, weight))


print("Unique traversable edges:", len(seen_edges))
print("Traversable graph nodes:", len(navigation_graph))

if start not in navigation_graph:
    raise ValueError(f"起点 {local_name(start)} 未加入导航图")

if goal not in navigation_graph:
    raise ValueError(f"目标 {local_name(goal)} 未加入导航图")


# ============================================================
# 7. Dijkstra：从目标空间反向计算所有可达空间的距离
# ============================================================

dist = {goal: 0.0}
next_to_goal = {}

heap = [(0.0, local_name(goal), goal)]

while heap:

    current_dist, _, current = heapq.heappop(heap)

    if current_dist > dist[current] + EPSILON:
        continue

    for neighbor, weight in navigation_graph[current]:

        new_dist = current_dist + weight

        if new_dist < dist.get(neighbor, float("inf")) - EPSILON:

            dist[neighbor] = new_dist
            next_to_goal[neighbor] = current

            heapq.heappush(
                heap,
                (new_dist, local_name(neighbor), neighbor)
            )


# ============================================================
# 8. 判断当前导航任务状态
# ============================================================

if start == goal:
    navigation_status = "AT_GOAL"

elif start not in dist:
    navigation_status = "UNREACHABLE"

else:
    navigation_status = "REACHABLE"

print("\nNavigation status:", navigation_status)


# ============================================================
# 9. 创建动态距离记录 DistanceRecord
#
# 每条记录表示：
#   distanceForGoal  -> 本轮目标空间
#   distanceAtSpace  -> 被计算距离的空间
#   distanceValue    -> 该空间到目标的最短距离
#
# 本脚本是单任务版本，只生成当前目标对应的距离记录。
# 不会将 goalDirectedCandidate 或 goalDirectedCondition
# 预先写入本体，候选推理由 SWRL 完成。
# ============================================================

# 清除工作图中上一轮生成的距离记录。
# 原始 INPUT_TTL 不会被覆盖。
old_distance_records = set(
    g.subjects(RDF.type, B.DistanceRecord)
)

for record in old_distance_records:
    for triple in list(g.triples((record, None, None))):
        g.remove(triple)

# 如果有其他个体反向引用旧记录，也一并清除。
for record in old_distance_records:
    for triple in list(g.triples((None, None, record))):
        g.remove(triple)


distance_record_count = 0

for space, distance in dist.items():

    record_id = (
        f"DistanceRecord_{local_name(goal)}_{local_name(space)}"
    )
    record = B[record_id]

    g.add((record, RDF.type, B.DistanceRecord))
    g.add((record, B.distanceForGoal, goal))
    g.add((record, B.distanceAtSpace, space))

    # 统一使用 xsd:decimal，供 SWRL 数值比较。
    distance_literal = Literal(
        Decimal(f"{distance:.4f}"),
        datatype=XSD.decimal
    )

    g.add((record, B.distanceValue, distance_literal))

    distance_record_count += 1


print("DistanceRecord individuals generated:", distance_record_count)


# ============================================================
# 10. 输出距离记录CSV，供人工核查
# ============================================================

with open(DISTANCE_CSV, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "distance_record",
        "target_space",
        "space_id",
        "distance_to_goal_m"
    ])

    for space in sorted(dist, key=lambda x: (dist[x], local_name(x))):

        record_id = (
            f"DistanceRecord_{local_name(goal)}_{local_name(space)}"
        )

        writer.writerow([
            record_id,
            local_name(goal),
            local_name(space),
            round(dist[space], 4)
        ])


# ============================================================
# 11. 获取当前位置的直接可通行邻居
#
# 这里只输出候选邻居及其距离，供检查使用。
# 不在 Python 中判断 goal-directed condition。
# 该判断将由 SWRL 的 swrlb:lessThan 完成。
# ============================================================

candidate_records = []

if navigation_status == "REACHABLE":

    for neighbor, weight in navigation_graph[start]:

        neighbor_distance = dist.get(neighbor)

        candidate_records.append({
            "candidate": neighbor,
            "edge_weight": weight,
            "distance_to_goal": neighbor_distance
        })


elif navigation_status == "UNREACHABLE":

    for neighbor, weight in navigation_graph[start]:

        candidate_records.append({
            "candidate": neighbor,
            "edge_weight": weight,
            "distance_to_goal": None
        })


elif navigation_status == "AT_GOAL":

    candidate_records = []


# ============================================================
# 12. 输出候选邻居检查表
# ============================================================

with open(CANDIDATE_CSV, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "robot_id",
        "current_space",
        "target_space",
        "candidate_space",
        "edge_weight_m",
        "candidate_distance_to_goal_m"
    ])

    for item in candidate_records:

        writer.writerow([
            ROBOT_ID,
            local_name(start),
            local_name(goal),
            local_name(item["candidate"]),
            round(item["edge_weight"], 4),
            round(item["distance_to_goal"], 4)
            if item["distance_to_goal"] is not None else ""
        ])


# ============================================================
# 13. 清除当前机器人的旧推理结果
#
# 注意：不生成 goalDirectedCondition。
# SWRL 将根据 candidateSpace、traversableCandidate
# 和 DistanceRecord 推导 goalDirectedCandidate。
# ============================================================

for prop in [
    B.candidateSpace,
    B.traversableCandidate,
    B.goalDirectedCandidate,
    B.preferredSpace,
    B.hasNextStep,
    B.goalDirectedCondition
]:
    g.remove((robot, prop, None))


# ============================================================
# 14. 保存导航桥接TTL
# ============================================================

g.serialize(
    destination=str(BRIDGE_TTL),
    format="turtle"
)


# ============================================================
# 15. 输出运行摘要
# ============================================================

print("\n========== NAVIGATION GRAPH SUMMARY ==========")

print("Robot:", ROBOT_ID)
print("Current:", local_name(start))
print("Target:", local_name(goal))
print("Navigation status:", navigation_status)
print("DistanceRecord count:", distance_record_count)

if navigation_status == "REACHABLE":

    print(
        "Current distance to goal:",
        round(dist[start], 4),
        "m"
    )

    print("\nDirect traversable neighbors:")

    for item in candidate_records:

        print(
            local_name(item["candidate"]),
            "| edge weight:", round(item["edge_weight"], 4),
            "| distance to goal:",
            round(item["distance_to_goal"], 4)
            if item["distance_to_goal"] is not None else "N/A"
        )

    # 输出一条最短路径，仅用于结果检查和展示。
    route = [start]
    node = start

    while node != goal:

        if node not in next_to_goal:
            raise RuntimeError(
                f"无法继续构建最短路径，当前空间：{local_name(node)}"
            )

        node = next_to_goal[node]
        route.append(node)

    print("\nOne shortest route:")
    print(" -> ".join(local_name(x) for x in route))


elif navigation_status == "UNREACHABLE":

    print("Current distance to goal: N/A")
    print("No valid route exists between current location and target.")
    print("SWRL reasoning should be skipped for this task.")


elif navigation_status == "AT_GOAL":

    print("Current distance to goal: 0.0 m")
    print("Robot has already reached the target.")
    print("No next step is required.")


print("\nDistance table:", DISTANCE_CSV)
print("Candidate table:", CANDIDATE_CSV)
print("Bridge TTL:", BRIDGE_TTL)
print("\nNavigation Graph processing completed.")
