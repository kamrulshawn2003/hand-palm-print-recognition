"""Headless smoke test for run/1.py: executes everything above the GUI section."""
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\ARAKSUKI\Desktop\web desigining\practices\.vscode\Hand palm prints recognition"
os.chdir(os.path.join(ROOT, "run"))

src = open(os.path.join(ROOT, "run", "1.py"), encoding="utf-8").read()
head = src.split("style = Style(")[0]
ns = {"__name__": "smoke", "__file__": os.path.join(ROOT, "run", "1.py")}
exec(compile(head, "1.py", "exec"), ns)

img = cv2.imread(os.path.join(ROOT, "enhanced", "webpalm4.jpg"))
if img is None:
    sys.exit("test image missing")
img = cv2.resize(img, (640, 480))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
eq = cv2.equalizeHist(gray)

print("preprocess :", ns["preprocess"](eq).shape)
out = ns["process"](eq)
print("process    :", out.shape, "range", round(float(out.min()), 3), round(float(out.max()), 3))

square = np.array([[[10, 10]], [[10, 30]], [[30, 30]], [[30, 10]]])
print("calc       :", ns["calc"](square))

degenerate = np.array([[[5, 5]], [[5, 5]], [[5, 5]]])
print("calc zero  :", ns["calc"](degenerate))

print("load_capture      :", callable(ns["load_capture"]))
print("pick_line_roi     :", callable(ns["pick_line_roi"]))
print("warn              :", callable(ns["warn"]))
print("Palmprint dir     :", os.path.isdir("./Palmprint"))
print("ok")
