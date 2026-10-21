# -*- coding: utf-8 -*-
"""检查 .pt 权重是否完整下载（无需 torch.load，秒级）。

判据：
1) 头部 zip magic == b'PK\\x03\\x04'；
2) 尾部 1MB 不全为 0（预分配的空洞文件尾部是 0）；
3) 抽样非零比例 > 60%。

用法：
    python scripts/check_ckpt_integrity.py D:\\path\\a.pt D:\\path\\b.part
"""

from __future__ import annotations

import pathlib
import sys


def check(p: pathlib.Path) -> tuple[bool, str]:
    if not p.exists():
        return False, "missing"
    size = p.stat().st_size
    if size < 100 * 1024 * 1024:
        return False, f"too small ({size})"
    with p.open("rb") as f:
        head = f.read(4)
        f.seek(-1024 * 1024, 2)
        tail = f.read()
    if head != b"PK\x03\x04":
        return False, f"bad zip magic {head!r}"
    if all(b == 0 for b in tail):
        return False, "tail is all zeros (preallocated, still downloading)"
    with p.open("rb") as f:
        f.seek(0)
        step = max(1, size // 1000)
        sample = []
        for _ in range(1000):
            b = f.read(1)
            if not b:
                break
            sample.append(b[0])
            f.seek(step - 1, 1)
    nonzero = sum(1 for b in sample if b)
    if nonzero / max(1, len(sample)) < 0.6:
        return False, f"mostly zeros ({nonzero}/{len(sample)})"
    return True, f"ok ({size/1e9:.2f} GB, nonzero {nonzero}/{len(sample)})"


def main() -> None:
    bad = 0
    for raw in sys.argv[1:]:
        p = pathlib.Path(raw)
        ok, why = check(p)
        if not ok:
            bad += 1
        print(f"{'OK  ' if ok else 'BAD '} {p.name:<28} {why}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
