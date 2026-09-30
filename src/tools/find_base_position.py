import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pybullet as p
from tools.robot_arm import UR5eArm

TOOTH_CENTER = np.array([-0.00075, 0.02840, 0.00408])

scan_positions = [
    TOOTH_CENTER + np.array([0,    -0.010, 0]),
    TOOTH_CENTER + np.array([-0.046, 0,    0]),
    TOOTH_CENTER + np.array([0.035,  0,    0]),
    TOOTH_CENTER + np.array([0,     0.010, 0]),
    TOOTH_CENTER + np.array([0,    -0.010, 0.015]),
]

# Breitere Suche nach bester Basis-Position
base_candidates = []
for x in np.linspace(-0.2, 0.2, 3):
    for y in np.linspace(-0.6, -0.3, 4):
        for z in [0, 0.05, 0.1]:
            base_candidates.append([x, y, z])

best_base  = None
best_count = 0

print(f"Teste {len(base_candidates)} Basis-Positionen...")

for base in base_candidates:
    arm   = UR5eArm(base_position=base, gui=False)
    count = 0
    for i, pos in enumerate(scan_positions):
        target = TOOTH_CENTER.tolist()
        if arm.is_reachable(pos.tolist(), target):
            count += 1
    arm.disconnect()

    label = [f"{x*100:.0f}cm" for x in base]
    print(f"  {label}: {count}/{len(scan_positions)}")

    if count > best_count:
        best_count = count
        best_base  = base

print(f"\nBeste Basis: {best_base} ({best_count} erreichbar)")