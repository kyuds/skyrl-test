"""Writes reference/tasks.txt: the 640 CodeContests tasks every run of this experiment trains on, in a fixed order.

SkyRL's recipe passes the directory of all tasks, and SkyRL lists that directory in file-system order
(skyrl/integration/harbor/dataset.py), which is not the same on two machines; the trainer then shuffles that list
with its seed. With the tasks named one by one in a fixed order, step n has the same 32 tasks on both vendors.
640 is 20 steps of 32. Run once, on any machine that has the tasks; the file is then part of the kit.

    python make_tasks.py <directory of the prepared tasks> > reference/tasks.txt
"""
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "instruction.md").is_file())
chosen = random.Random(20261122).sample(names, 640)
print(f"# 640 of the {len(names)} tasks of open-thoughts/CodeContests, drawn with random.Random(20261122).sample from the sorted names")
print("\n".join(chosen))
