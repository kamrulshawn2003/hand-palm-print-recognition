"""Regenerate the PNG screenshots used by README.md from the raw project outputs.

GitHub does not render .bmp files inline, so the images referenced in the README
are stored as .png under docs/images/.

Only non-personal material is exported: the palm-line diagram from the GUI and the
web-sourced test palm. Do NOT add the camera captures under run/Palmprint/ — they
contain the operator's face and bystanders.
"""
import os
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "images")

SOURCES = {
    "palm-lines.png": os.path.join(ROOT, "run", "Pictures", "introduce.png"),
    "web-palm-input.png": os.path.join(ROOT, "enhanced", "webpalm4.jpg"),
    "web-palm-gabor.png": os.path.join(ROOT, "enhanced", "output", "webpalm4_gabor.png"),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, src in SOURCES.items():
        img = cv2.imread(src)
        if img is None:
            print("skip (not found):", src)
            continue
        cv2.imwrite(os.path.join(OUT, name), img)
        print("wrote", name)


if __name__ == "__main__":
    main()
