"""兼容入口：原仓库根目录的 convert_probe.py 已重构为 scripts/convert_compare.py（对照见 REFACTOR.md 与 CHANGES.md）。

保留这个文件，是为了让按原仓库命令运行的读者不至于找不到入口；参数与新脚本相同。
"""

import runpy
import sys
from pathlib import Path

target = Path(__file__).resolve().parent / "scripts" / "convert_compare.py"
sys.argv[0] = str(target)
runpy.run_path(str(target), run_name="__main__")
