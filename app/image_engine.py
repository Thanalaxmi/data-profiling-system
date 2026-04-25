import os
from PIL import Image, ImageEnhance, ImageFilter
import hashlib


# 🔍 Generate hash for duplicate detection
def get_image_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def process_images(folder_path):
    valid_images = []
    removed_images = []
    processed_images = []
    duplicate_images = []

    seen_hashes = set()

    # 🔥 NEW → processed folder
    processed_folder = os.path.join(folder_path, "processed")
    os.makedirs(processed_folder, exist_ok=True)

    for file in os.listdir(folder_path):

        # 🔥 Skip folders
        if os.path.isdir(os.path.join(folder_path, file)):
            continue

        # 🔥 Skip already augmented
        if file.startswith("aug_"):
            continue

        path = os.path.join(folder_path, file)

        try:
            # ❌ Skip non-image files
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            img = Image.open(path)

            # ✅ Validate
            img.verify()

            # reopen after verify
            img = Image.open(path)

            # 🔁 Duplicate detection
            img_hash = get_image_hash(path)
            if img_hash in seen_hashes:
                duplicate_images.append(file)
                os.remove(path)
                continue
            else:
                seen_hashes.add(img_hash)

            # 📏 Resize
            img = img.resize((224, 224))

            # 🎨 Convert
            img = img.convert("RGB")

            # 🔆 Brightness
            brightness = ImageEnhance.Brightness(img)
            img = brightness.enhance(1.2)

            # 🔍 Sharpen
            img = img.filter(ImageFilter.SHARPEN)

            # 🔄 Augmentation
            augmented = img.transpose(Image.FLIP_LEFT_RIGHT)

            # 💾 SAVE → processed folder (NOT overwrite 🔥)
            processed_path = os.path.join(processed_folder, file)
            img.save(processed_path, quality=70, optimize=True)

            # 💾 Save augmented image
            aug_path = os.path.join(processed_folder, f"aug_{file}")
            augmented.save(aug_path, quality=70, optimize=True)

            valid_images.append(file)
            processed_images.append(file)

        except Exception:
            removed_images.append(file)
            if os.path.exists(path):
                os.remove(path)

    return {
        "total_images": len(valid_images) + len(removed_images) + len(duplicate_images),
        "valid_images": len(valid_images),
        "processed_images": len(processed_images),
        "removed_corrupted": removed_images,
        "removed_duplicates": duplicate_images,
        "augmented_images_created": len(processed_images),
        "processed_folder": processed_folder,   # 🔥 helpful for API
        "status": "completed"
    }