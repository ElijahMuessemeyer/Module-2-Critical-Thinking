from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "shutterstock147979985--250.jpg"

image = cv2.imread(str(IMAGE_PATH))
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

blue_channel = image_rgb[:, :, 2]
green_channel = image_rgb[:, :, 1]
red_channel = image_rgb[:, :, 0]

merged_image = np.dstack((red_channel, green_channel, blue_channel))

swapped_image = np.dstack((green_channel, red_channel, blue_channel))

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(image_rgb)
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(red_channel, cmap='Reds')
plt.title('Red Channel')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(green_channel, cmap='Greens')
plt.title('Green Channel')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(blue_channel, cmap='Blues')
plt.title('Blue Channel')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(merged_image)
plt.title('Merged RGB Image')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(swapped_image)
plt.title('GRB Swapped Image')
plt.axis('off')

plt.tight_layout()
plt.show()

print(f"Original image shape: {image_rgb.shape}")
print(f"Red channel shape: {red_channel.shape}")
print(f"Green channel shape: {green_channel.shape}")
print(f"Blue channel shape: {blue_channel.shape}")
print(f"Merged image shape: {merged_image.shape}")
print(f"Swapped image shape: {swapped_image.shape}")
