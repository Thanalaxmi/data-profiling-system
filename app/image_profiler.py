import os
from PIL import Image, ImageStat
import hashlib
import numpy as np
import cv2


def get_image_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def detect_image_issues(folder_path):
    report = {
        "total_images": 0,
        "corrupted": [],
        "duplicates": [],
        "dark_images": [],
        "blurry_images": [],
        "size_variations": {}
    }

    seen_hashes = set()

    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)

        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        report["total_images"] += 1

        try:
            # Open image
            img = Image.open(path)

            # 🔁 Duplicate detection
            img_hash = get_image_hash(path)
            if img_hash in seen_hashes:
                report["duplicates"].append(file)
            else:
                seen_hashes.add(img_hash)

            # 🌑 Dark detection
            stat = ImageStat.Stat(img)
            brightness = sum(stat.mean) / len(stat.mean)
            if brightness < 40:
                report["dark_images"].append(file)

            # 🔍 Blur detection (using OpenCV)
            img_cv = cv2.imread(path)
            gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
            variance = cv2.Laplacian(gray, cv2.CV_64F).var()
            if variance < 100:
                report["blurry_images"].append(file)

            # 📏 Size tracking
            size = img.size
            report["size_variations"].setdefault(str(size), 0)
            report["size_variations"][str(size)] += 1

        except Exception:
            report["corrupted"].append(file)

    return report