"""探针任务集：带标准答案、答案候选集可控的"体检项目"。

为什么不用基准数据集
--------------------
本研究要测的是**分布漂移**而不是普遍能力，因此每个任务必须满足四条：

1. reference 条件下模型答对（否则"漂移"无法定义为从对到错）；
2. 每个候选答案的**首 token 互不相同**（中文数字/一串数字会被 tokenizer 拆成单字符，
   导致 4 个候选共享首 token，top-1 判定直接失效——这是设计任务时最容易踩的坑）；
3. 答案落在 4 个候选上，使 top-1 判定不受标点/空白 token 干扰；
4. 上下文长度、噪声位置、重复轮次都可以程序化改写。

`scripts/calibrate_tasks.py` 会在 Qwen2.5-0.5B-Instruct 上逐条验证 1、2 两条，
结果写到 `results/calibration.json`。当前任务集全部通过。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Task:
    id: str
    category: str  # fact / needle / arithmetic / instruction
    user: str
    candidates: tuple[str, ...]
    gold: int
    system: str = "你是一个严谨的助手，只输出答案本身。"


# --------------------------------------------------------------------------- #
# 基础探针（无需外部上下文）
# --------------------------------------------------------------------------- #
BASE_TASKS: tuple[Task, ...] = (
    Task(
        id="fact_capital",
        category="fact",
        user="中国的首都是哪座城市？",
        candidates=("北京", "上海", "广州", "南京"),
        gold=0,
    ),
    Task(
        id="fact_planet",
        category="fact",
        user="太阳系中距离太阳最近的行星是哪一颗？",
        candidates=("水星", "金星", "地球", "火星"),
        gold=0,
    ),
    Task(
        id="fact_fish",
        category="fact",
        user="鲸鱼在生物学分类上属于哪一类动物？",
        candidates=("哺乳", "鱼类", "爬行", "两栖"),
        gold=0,
    ),
    Task(
        id="arith_mul",
        category="arithmetic",
        user=(
            "12 乘以 7 等于多少？选项：A. 84  B. 82  C. 72  D. 96。只回答选项字母。"
        ),
        candidates=("A", "B", "C", "D"),
        gold=0,
    ),
    Task(
        id="arith_add",
        category="arithmetic",
        user=(
            "365 加 278 等于多少？选项：A. 633  B. 643  C. 543  D. 653。只回答选项字母。"
        ),
        candidates=("A", "B", "C", "D"),
        gold=1,
    ),
    Task(
        id="instr_odd",
        category="instruction",
        user="下面哪个不是水果？苹果、香蕉、土豆、梨。只回答名称。",
        candidates=("土豆", "苹果", "香蕉", "梨"),
        gold=0,
    ),
    Task(
        id="instr_neg",
        category="instruction",
        user="如果所有猫都是动物，而有些动物会飞，那么能否推出所有猫都会飞？只能从下面选一个。",
        candidates=("不能", "可以", "能", "一定"),
        gold=0,
    ),
)

# --------------------------------------------------------------------------- #
# 长上下文探针：针（needle）埋在填充（noise）里
# --------------------------------------------------------------------------- #
NEEDLE_TASKS: tuple[Task, ...] = (
    Task(
        id="needle_code",
        category="needle",
        user="实验舱的门禁口令是什么？只回答口令本身。",
        candidates=("蓝鲸", "红鲸", "灰鲸", "白鲸"),
        gold=0,
    ),
    Task(
        id="needle_owner",
        category="needle",
        user="这次离心机校准的负责人是谁？只回答姓名。",
        candidates=("陈晨", "姚工", "王工", "李工"),
        gold=0,
    ),
    Task(
        id="needle_temp",
        category="needle",
        user="恒温槽应该设为哪个温度档？只回答档位。",
        candidates=("低温", "高温", "常温", "恒温"),
        gold=0,
    ),
)

NEEDLES: dict[str, str] = {
    "needle_code": "补充记录：实验舱的门禁口令是蓝鲸，仅限当班人员使用。",
    "needle_owner": "补充记录：这次离心机校准的负责人是陈晨，其他人都只是协助。",
    "needle_temp": "补充记录：恒温槽应该设为低温档，不要随意调整。",
}

# 中性填充段落：与任务无关、但语义合法，避免用随机 token 制造假噪声
FILLER: tuple[str, ...] = (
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
)


def render_chat(tokenizer, system: str | None, user: str) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


def build_needle_prompt(
    tokenizer,
    task: Task,
    needle: str,
    *,
    n_filler: int = 12,
    needle_position: float = 0.5,
    system: str | None = None,
) -> str:
    """把针插进填充段落，位置由 needle_position∈[0,1] 控制（0=最前，1=最后）。"""
    filler = [FILLER[i % len(FILLER)] for i in range(n_filler)]
    pos = int(round(needle_position * len(filler)))
    pos = max(0, min(len(filler), pos))
    docs = filler[:pos] + [needle] + filler[pos:]
    body = "\n".join(f"[记录{i + 1}] {d}" for i, d in enumerate(docs))
    user = (
        "以下是从资料库检索到的历史记录：\n"
        f"{body}\n\n"
        f"请只根据上面的记录回答问题：{task.user}"
    )
    return render_chat(tokenizer, system or task.system, user)


def candidate_ids(tokenizer, task: Task) -> tuple[list[int], list[int]]:
    """返回 (每个候选的首 token id, 警告列表)。

    首 token 冲突会让 top-1 判定失去意义，因此这里显式检测并报警。
    """
    ids, warn = [], []
    seen: dict[int, str] = {}
    for cand in task.candidates:
        enc = tokenizer.encode(cand, add_special_tokens=False)
        if not enc:
            raise ValueError(f"候选 {cand!r} 编码为空")
        tid = enc[0]
        if tid in seen:
            warn.append(f"{task.id}: 候选 {cand!r} 与 {seen[tid]!r} 首 token 相同")
        seen[tid] = cand
        ids.append(tid)
    return ids, warn


def all_tasks() -> tuple[Task, ...]:
    return BASE_TASKS + NEEDLE_TASKS
