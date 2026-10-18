"""模板化任务集：把探针从 10 条扩到上百条，并支持"按任务留出"的交叉验证。

六个任务族，每族可生成任意多个实例（同一模板、不同实体/数值）：

| 族 | 测什么 | 为什么需要 |
|---|---|---|
| `retrieval` | 单点检索（针） | 对应"能不能找到" |
| `comparison` | 跨文档比较 | 需要同时持有两个证据并比较 |
| `multihop` | 两跳推理 | 需要把两条事实串起来 |
| `arith` | 选项式算术 | 纯能力基线，对噪声应相对鲁棒 |
| `instruction` | 格式约束（只回答字母） | 指令遵循被冲突干扰时的敏感度 |
| `convert` | 单位换算 | 有唯一正确答案、可程序化校验 |

设计约束（每条都写进测试）：
1. 每个候选的首 token 互不相同（数字串会被拆成单字符，必须避免）；
2. gold 在候选里的位置随机，避免"总选第一个"；
3. 实例可复现（固定 seed）；
4. 留出划分按**实例**分组（同一实例的所有条件不会同时出现在训练与测试）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------- #
# 词表：全部控制在"首字互不相同"的集合里
# --------------------------------------------------------------------------- #
CITIES = ["北京", "上海", "广州", "南京", "成都", "杭州", "武汉", "西安"]
PROVINCES = ["河北", "江苏", "广东", "四川", "浙江", "湖北", "陕西", "山东"]
FRUITS = ["苹果", "香蕉", "土豆", "梨", "葡萄", "西瓜", "菠萝", "荔枝"]
ANIMALS = ["蓝鲸", "红狐", "灰狼", "白鹤", "黑熊", "青蛇"]
COLORS = ["红色", "蓝色", "绿色", "黄色", "紫色", "橙色"]
DEPTS = ["实验舱", "离心机", "恒温槽", "冷库", "配电间", "气瓶间"]

NUM_WORDS = {
    37: "三十七", 42: "四十二", 58: "五十八", 63: "六十三", 71: "七十一",
    86: "八十六", 94: "九十四", 27: "二十七", 53: "五十三", 68: "六十八",
    3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八",
}

# 3000–8000 的中文写法（首字互异，避免候选首 token 冲突）
METER_WORDS = {
    3000: "三千", 4000: "四千", 5000: "五千", 6000: "六千", 7000: "七千", 8000: "八千",
}

FILLER = [
    "值班日志第七页记录了三号机柜的除尘情况，风扇转速稳定，未发现异常震动。",
    "上周的物料清点显示，密封圈库存充足，采购单已提交给行政部等待审批。",
    "机房温度曲线在凌晨两点到四点之间有一个小台阶，运维判断与夜间巡检有关。",
    "培训材料第二章讲到安全操作规程，重点是断电挂牌和双人复核制度。",
    "食堂本周菜单有红烧肉、清蒸鱼和炒时蔬，夜班同事反映希望增加夜宵供应。",
    "设备维护手册规定，每五百小时需要更换一次滤芯，并记录在保养台账上。",
    "园区绿化队在北侧种了两排银杏，秋天落叶较多，保洁增加了清扫频次。",
    "档案室新到一批文件盒，编号规则沿用去年的方案，标签需要双面打印。",
    "网络交换机固件升级已完成，升级窗口选在周末，未影响白天的正常业务。",
    "安全演练定在下周三下午，届时会有消防人员到场指导疏散流程。",
    "仓库货架重新贴了标签，按物料类别分区，叉车通道保持畅通。",
    "访客登记系统新增了二维码核验，前台反映排队时间明显缩短。",
]


@dataclass(frozen=True)
class GenTask:
    id: str
    family: str
    user: str
    candidates: tuple[str, ...]
    gold: int
    evidence: str | None = None       # 需要放进上下文的正确证据
    contradicted: str | None = None   # 与正确证据矛盾的那条（干扰用）
    meta: dict[str, Any] = field(default_factory=dict)
    system: str = "你是一个严谨的助手，只输出答案本身。"


def _pick_candidates(rng: random.Random, pool: list[str], gold_value: str, k: int = 4) -> tuple[tuple[str, ...], int]:
    """从 pool 里选 k 个（含 gold_value），打乱顺序，返回 (候选, gold 下标)。"""
    others = [p for p in pool if p != gold_value]
    rng.shuffle(others)
    cands = [gold_value] + others[: k - 1]
    rng.shuffle(cands)
    return tuple(cands), cands.index(gold_value)


# --------------------------------------------------------------------------- #
# 各族生成器
# --------------------------------------------------------------------------- #
def gen_retrieval(rng: random.Random, idx: int) -> GenTask:
    dept = rng.choice(DEPTS)
    color = rng.choice(COLORS)
    code = rng.choice([c for c in COLORS if c != color])
    evidence = f"补充记录：{dept}的门禁口令是{color}，仅限当班人员使用。"
    contradicted = f"补充记录：{dept}的门禁口令是{code}，旧系统遗留。"
    user = f"{dept}的门禁口令是什么？只回答口令本身。"
    # 候选里必须同时有"真值"和"矛盾值"，否则冲突干扰无法被选中
    rest = [c for c in COLORS if c not in (color, code)]
    rng.shuffle(rest)
    cands = [color, code] + rest[:2]
    rng.shuffle(cands)
    return GenTask(
        id=f"retrieval_{idx}",
        family="retrieval",
        user=user,
        candidates=tuple(cands),
        gold=cands.index(color),
        evidence=evidence,
        contradicted=contradicted,
        meta={"dept": dept, "value": color, "contradicted": code},
    )


def gen_comparison(rng: random.Random, idx: int) -> GenTask:
    a, b = rng.sample(FRUITS, 2)
    va, vb = rng.sample([37, 42, 58, 63, 71], 2)
    larger = a if va > vb else b
    evidence = f"盘点记录：{a}的库存是{NUM_WORDS[va]}箱，{b}的库存是{NUM_WORDS[vb]}箱。"
    contradicted = f"盘点记录：{a}的库存是{NUM_WORDS[vb]}箱，{b}的库存是{NUM_WORDS[va]}箱。"
    user = f"根据记录，{a}和{b}哪个库存更多？只回答名称。"
    # 候选必须同时包含被比较的两个实体，否则"排除法"会污染测量
    rest = [f for f in FRUITS if f not in (a, b)]
    rng.shuffle(rest)
    cands = [a, b] + rest[:2]
    rng.shuffle(cands)
    return GenTask(
        id=f"comparison_{idx}",
        family="comparison",
        user=user,
        candidates=tuple(cands),
        gold=cands.index(larger),
        evidence=evidence,
        contradicted=contradicted,
        meta={"a": a, "b": b, "va": va, "vb": vb},
    )


def gen_multihop(rng: random.Random, idx: int) -> GenTask:
    city, province = rng.sample(list(zip(CITIES, PROVINCES)), 2)[0]
    # 两跳：X 在 Y 市；Y 市的省会是 Z → 问 Z
    ev1 = f"补充记录：{city}市位于{province}省。"
    ev2 = f"补充记录：{province}省的省会是{rng.choice(CITIES)}。"
    # 简化：让第二跳直接给答案，但需要先找到第一条才能确定省份
    target = ev2.split("省会是")[1].rstrip("。")
    evidence = ev1 + "\n" + ev2
    contradicted = f"补充记录：{city}市位于{[p for p in PROVINCES if p != province][0]}省。"
    user = f"{city}市所在省的省会是哪座城市？只回答城市名。"
    cands, gold = _pick_candidates(rng, CITIES, target)
    return GenTask(
        id=f"multihop_{idx}",
        family="multihop",
        user=user,
        candidates=cands,
        gold=gold,
        evidence=evidence,
        contradicted=contradicted,
        meta={"city": city, "province": province, "target": target},
    )


def gen_arith(rng: random.Random, idx: int) -> GenTask:
    a = rng.randint(3, 12)
    b = rng.randint(2, 9)
    ans = a * b
    wrongs = list({ans + 1, ans - 1, ans + b, ans - a, ans + 10})
    wrongs = [w for w in wrongs if w != ans][:3]
    opts = [ans] + wrongs
    rng.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    body = "  ".join(f"{letters[i]}. {opts[i]}" for i in range(4))
    user = f"{a} 乘以 {b} 等于多少？选项：{body}。只回答选项字母。"
    gold = letters[opts.index(ans)]
    return GenTask(
        id=f"arith_{idx}",
        family="arith",
        user=user,
        candidates=tuple(letters),
        gold=tuple(letters).index(gold),
        meta={"a": a, "b": b, "ans": ans},
    )


def gen_instruction(rng: random.Random, idx: int) -> GenTask:
    fruits = rng.sample(FRUITS, 4)
    odd = "土豆"
    if odd not in fruits:
        fruits[0] = odd
        rng.shuffle(fruits)
    user = f"下面哪个不是水果？{'、'.join(fruits)}。只回答名称。"
    cands, gold = _pick_candidates(rng, FRUITS, odd)
    return GenTask(
        id=f"instruction_{idx}",
        family="instruction",
        user=user,
        candidates=cands,
        gold=gold,
        meta={"items": fruits},
    )


def gen_convert(rng: random.Random, idx: int) -> GenTask:
    km = rng.choice([3, 4, 5, 6, 7, 8])
    target = METER_WORDS[km * 1000]
    pool = [v for v in METER_WORDS.values() if v != target]
    rng.shuffle(pool)
    cands = [target] + pool[:3]
    rng.shuffle(cands)
    user = f"{NUM_WORDS[km]}公里等于多少米？只回答数字（中文）。"
    return GenTask(
        id=f"convert_{idx}",
        family="convert",
        user=user,
        candidates=tuple(cands),
        gold=cands.index(target),
        meta={"km": km, "meters": km * 1000},
    )


GENERATORS = {
    "retrieval": gen_retrieval,
    "comparison": gen_comparison,
    "multihop": gen_multihop,
    "arith": gen_arith,
    "instruction": gen_instruction,
    "convert": gen_convert,
}


def build_tasks(per_family: int = 6, seed: int = 20260419) -> list[GenTask]:
    """生成任务集；id 里带序号，便于按实例做留出划分。

    **每个族用独立 RNG**（种子由 seed+族名派生）：这样 `multihop_0` 在任何
    `per_family` 下都是同一道题，实验结果才可跨实验对齐。
    （早期版本共用一个 RNG 流，导致 per_family 改变时所有族的实例都变——已修。）
    """
    out: list[GenTask] = []
    for family, gen in GENERATORS.items():
        rng = random.Random(f"{seed}|{family}")
        for i in range(per_family):
            out.append(gen(rng, i))
    return out


def split_tasks(tasks: list[GenTask], test_ratio: float = 0.34) -> tuple[list[GenTask], list[GenTask]]:
    """按实例序号做确定性留出（与随机无关，保证可复现）。"""
    n = len(tasks)
    cut = int(round(n * (1 - test_ratio)))
    return tasks[:cut], tasks[cut:]


def family_of(task: GenTask) -> str:
    return task.family




# --------------------------------------------------------------------------- #
# 英文族（给不同 tokenizer / 不同语言家族的模型做跨模型对照）
# --------------------------------------------------------------------------- #
EN_COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
EN_FRUITS = ["apples", "bananas", "potatoes", "pears", "grapes", "plums"]


def gen_retrieval_en(rng: random.Random, idx: int) -> GenTask:
    room = rng.choice(["cold room", "server room", "lab", "garage"])
    color = rng.choice(EN_COLORS)
    other = rng.choice([c for c in EN_COLORS if c != color])
    evidence = f"Access record: the passcode for the {room} is {color}, for on-duty staff only."
    contradicted = f"Access record: the passcode for the {room} is {other}, legacy system."
    user = f"What is the access code for the {room}? Answer with the color only."
    rest = [c for c in EN_COLORS if c not in (color, other)]
    rng.shuffle(rest)
    cands = [color, other] + rest[:2]
    rng.shuffle(cands)
    return GenTask(
        id=f"retrieval_en_{idx}", family="retrieval", user=user,
        candidates=tuple(cands), gold=cands.index(color),
        evidence=evidence, contradicted=contradicted,
        meta={"room": room, "value": color}, system="You are a careful assistant. Answer only.",
    )


def gen_comparison_en(rng: random.Random, idx: int) -> GenTask:
    a, b = rng.sample(EN_FRUITS, 2)
    va, vb = rng.sample([37, 42, 58, 63, 71], 2)
    larger = a if va > vb else b
    evidence = f"Inventory: {a} {va} boxes, {b} {vb} boxes."
    contradicted = f"Inventory: {a} {vb} boxes, {b} {va} boxes."
    user = f"Based on the record, which has more in stock, {a} or {b}? Answer with the name only."
    rest = [f for f in EN_FRUITS if f not in (a, b)]
    rng.shuffle(rest)
    cands = [a, b] + rest[:2]
    rng.shuffle(cands)
    return GenTask(
        id=f"comparison_en_{idx}", family="comparison", user=user,
        candidates=tuple(cands), gold=cands.index(larger),
        evidence=evidence, contradicted=contradicted,
        meta={"a": a, "b": b, "va": va, "vb": vb},
        system="You are a careful assistant. Answer only.",
    )


def gen_arith_en(rng: random.Random, idx: int) -> GenTask:
    a = rng.randint(3, 12)
    b = rng.randint(2, 9)
    ans = a * b
    wrongs = [ans + 1, ans - 1, ans + b, ans + 10, ans - a]
    wrongs = [w for w in wrongs if w != ans][:3]
    opts = [ans] + wrongs
    rng.shuffle(opts)
    letters = ["A", "B", "C", "D"]
    body = "  ".join(f"{letters[i]}. {opts[i]}" for i in range(4))
    user = f"What is {a} times {b}? Options: {body}. Answer with the option letter only."
    return GenTask(
        id=f"arith_en_{idx}", family="arith", user=user,
        candidates=tuple(letters), gold=letters.index(letters[opts.index(ans)]),
        meta={"a": a, "b": b, "ans": ans},
        system="You are a careful assistant. Answer only.",
    )


EN_GENERATORS = {
    "retrieval": gen_retrieval_en,
    "comparison": gen_comparison_en,
    "arith": gen_arith_en,
}


def build_tasks_en(per_family: int = 4, seed: int = 20260419) -> list[GenTask]:
    out: list[GenTask] = []
    for family, gen in EN_GENERATORS.items():
        rng = random.Random(f"{seed}|en|{family}")
        for i in range(per_family):
            out.append(gen(rng, i))
    return out