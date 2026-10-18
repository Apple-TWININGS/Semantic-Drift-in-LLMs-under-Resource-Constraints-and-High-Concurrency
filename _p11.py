# -*- coding: utf-8 -*-
import pathlib

# runner2 增加 reference_user_text 辅助
p = pathlib.Path('experiments/runner2.py'); t = p.read_text(encoding='utf-8')
anchor = "def make_taskref("
add = '''def reference_user_text(task) -> tuple[str | None, str]:
    """reference 条件的 (system, user) —— 多轮实验里"第一轮"必须带同样的证据上下文。"""
    if getattr(task, "evidence", None):
        system, user, _ = build_interference(
            task, InterferenceRecipe("ref", "none", n_docs=1)
        )
        return system, user
    return task.system, task.user


''' + anchor
assert anchor in t
t = t.replace(anchor, add, 1)
p.write_text(t, encoding='utf-8')
print("runner2 patched")
