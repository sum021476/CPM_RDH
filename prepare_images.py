"""Download the standard test images and build comparison/images.pkl.

Images come from the public standard-test-images mirror used for the
manuscript runs. Pixel-array MD5s are verified against
comparison/image_hashes.csv; a mismatch aborts with a clear message.
Dataset licensing: standard test images (incl. Lena/Barbara) have unclear
redistribution terms, so images are downloaded, never committed.
"""
import csv, hashlib, os, pickle, subprocess, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
MIRROR = "https://github.com/mohammadimtiazz/standard-test-images-for-Image-Processing.git"
FILES = {"Airplane":"jetplane.tif","Mandrill":"baboon.png","Peppers":"peppers_gray.tif",
 "Boat":"boat.png","House":"house.tif","Lena":"lena_gray_512.tif","Barbara":"barbara.bmp",
 "Lake":"lake.tif","Cameraman":"cameraman.tif","Pirate":"pirate.tif"}

def gray(path):
    try:
        im = Image.open(path); im.load()
    except Exception:
        import tifffile
        a = tifffile.imread(path)
        if a.ndim == 3:
            a = a[..., 0] if a.shape[-1] == 2 else np.array(
                Image.fromarray(a[..., :3]).convert("L"))
        return a.astype(np.uint8)
    if im.mode in ("RGB","RGBA","P","CMYK"):
        im = im.convert("RGB").convert("L")
    elif im.mode != "L":
        im = im.convert("L")
    return np.array(im)

def main():
    data = os.path.join(ROOT, "data")
    std = os.path.join(data, "std", "standard_test_images")
    if not os.path.isdir(std):
        os.makedirs(data, exist_ok=True)
        print("Cloning standard test images mirror ...")
        subprocess.run(["git","clone","--depth","1",MIRROR,os.path.join(data,"std")], check=True)
    imgs = {k: gray(os.path.join(std, f)) for k, f in FILES.items()}
    expected = {}
    with open(os.path.join(ROOT,"comparison","image_hashes.csv")) as fh:
        for row in csv.DictReader(fh):
            expected[row["image"]] = row["md5_of_pixels"]
    bad = [k for k,a in imgs.items()
           if hashlib.md5(a.tobytes()).hexdigest() != expected.get(k)]
    if bad:
        sys.exit(f"Image hash mismatch for {bad}: downloaded copies differ "
                 "from the manuscript arrays; results will not match the paper.")
    out = os.path.join(ROOT, "comparison", "images.pkl")
    with open(out, "wb") as fh:
        pickle.dump(imgs, fh)
    print(f"OK: {len(imgs)} images verified, wrote {out}")

if __name__ == "__main__":
    main()
