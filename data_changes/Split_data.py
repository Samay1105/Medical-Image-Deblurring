import os
import random
import shutil

orig = "data/Original"
blur = "data/Blurred"

train_sharp = "data/train/sharp"
train_blur = "data/train/blur"
test_sharp = "data/test/sharp"
test_blur = "data/test/blur"

os.makedirs(train_sharp, exist_ok=True)
os.makedirs(train_blur, exist_ok=True)
os.makedirs(test_sharp, exist_ok=True)
os.makedirs(test_blur, exist_ok=True)

images = os.listdir(orig)
random.shuffle(images)

split = int(0.8 * len(images))

train_imgs = images[:split]
test_imgs = images[split:]

for img in train_imgs:
    shutil.copy(os.path.join(orig, img), os.path.join(train_sharp, img))
    shutil.copy(os.path.join(blur, img), os.path.join(train_blur, img))

for img in test_imgs:
    shutil.copy(os.path.join(orig, img), os.path.join(test_sharp, img))
    shutil.copy(os.path.join(blur, img), os.path.join(test_blur, img))

print("Dataset split complete")