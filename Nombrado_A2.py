import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('cow.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mask = np.zeros(img.shape[:2], dtype="uint8")

center_x, center_y = img.shape[1] // 2, img.shape[0] // 2
cv2.circle(mask, (center_x, center_y), 100, 255, -1)

masked_img = cv2.bitwise_and(img, img, mask=mask)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img)

plt.subplot(1, 2, 2)
plt.title("Masked Image")
plt.imshow(masked_img)
plt.show()