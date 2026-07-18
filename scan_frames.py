import os
from PIL import Image

root = "./input_vids"
bad_files = []

for dirpath, _, filenames in os.walk(root):
    for fname in filenames:
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            fpath = os.path.join(dirpath, fname)
            try:
                with Image.open(fpath) as img:
                    img.load()  # forces full decode, catches truncation
            except Exception as e:
                bad_files.append((fpath, str(e)))

print(f"Found {len(bad_files)} bad files")
for f, e in bad_files:
    print(f, "->", e)
