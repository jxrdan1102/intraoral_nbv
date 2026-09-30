import os
import pybullet as p

# 1. Datei prüfen
path = "models/ur5e/ur5e.urdf"
if os.path.exists(path):
    size = os.path.getsize(path)
    print(f"Datei vorhanden: {path} ({size} bytes)")
else:
    print(f"Datei NICHT gefunden: {path}")
    print("Verfügbare Dateien in models/:")
    for f in os.listdir("models"):
        print(f"  {f}")
    exit()

# 2. PyBullet laden
p.connect(p.DIRECT)
print("PyBullet verbunden")

try:
    rid = p.loadURDF(path, useFixedBase=True)
    print(f"UR5e geladen, ID: {rid}")
    n = p.getNumJoints(rid)
    print(f"Gelenke: {n}")
    for i in range(n):
        info = p.getJointInfo(rid, i)
        print(f"  {i}: {info[1].decode()}")
except Exception as e:
    print(f"Fehler: {e}")

p.disconnect()