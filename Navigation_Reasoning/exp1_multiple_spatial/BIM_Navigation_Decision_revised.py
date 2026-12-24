
from pathlib import Path
import re

from rdflib import Graph, Namespace


# ============================================================
# 1. 文件路径配置
# ============================================================

BASE_DIR = Path(
    r"D:\Master SEU\02-thesis\00-Train models\code_dataset"
    r"\20261207\BIM_Topology"
)

INPUT_TTL = BASE_DIR / "navigation_test" / "exp1_new" / "R3"/ "navigation_inferred_R3.ttl"

OUTPUT_TTL = (
    BASE_DIR / "navigation_test" / "exp1_new" / "R3"/ "navigation_final_R3.ttl"
)

ROBOT_ID = "Robot_1"


# ============================================================
# 2. Namespace
# ============================================================

B = Namespace(
    "http://www.semanticweb.org/xinichai/ontologies/2026/Bso/"
)

# ============================================================
# 3. 读取Drools推理后的TTL
# ============================================================

g = Graph()
g.parse(str(INPUT_TTL), format="turtle")

robot = B[ROBOT_ID]

print("\n========== NAVIGATION DECISION ==========")
print("Robot:", ROBOT_ID)

# ============================================================
# 4. 读取SWRL推理得到的目标导向候选
# ============================================================

goal_candidates = set(
    g.objects(robot, B.goalDirectedCandidate)
)

if not goal_candidates:
    g.remove((robot, B.hasNextStep, None))

    g.serialize(
        destination=str(OUTPUT_TTL),
        format="turtle"
    )

    print("No goal-directed candidate inferred.")
    print("No next step was generated.")
    print("Output TTL:", OUTPUT_TTL)

    raise SystemExit(0)


# 空间编号自然排序
def space_sort_key(uri):
    name = str(uri).rstrip("/").split("/")[-1]
    match = re.fullmatch(r"space_(\d+)", name)

    if match:
        return int(match.group(1))

    return name


# 确定性选择
sorted_candidates = sorted(
    goal_candidates,
    key=space_sort_key
)

selected = sorted_candidates[0]

# 清除旧的下一步关系
g.remove((robot, B.hasNextStep, None))

# 写入唯一下一步
g.add((
    robot,
    B.hasNextStep,
    selected
))

print("Goal-directed candidates:")

for candidate in sorted_candidates:
    print(str(candidate).split("/")[-1])

print(
    "Selected next step:",
    str(selected).split("/")[-1]
)


# ============================================================
# 11. 保存最终本体
# ============================================================

g.serialize(
    destination=str(OUTPUT_TTL),
    format="turtle"
)


# ============================================================
# 12. 输出决策结果
# ============================================================

print("\n========== FINAL NAVIGATION DECISION ==========")

print("Robot:", ROBOT_ID)

print(
    "Selected next step:",
    str(selected).split("/")[-1]
)

print("\nFinal hasNextStep:")

for obj in g.objects(robot, B.hasNextStep):
    print(str(obj).split("/")[-1])

print("\nOutput TTL:", OUTPUT_TTL)

print("\nNavigation decision completed.")
