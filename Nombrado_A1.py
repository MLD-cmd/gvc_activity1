import cv2
import numpy as np
import matplotlib.pyplot as plt

filename = 'cat.jpg'
img = cv2.imread(filename)

print("-" * 30)
print("IMAGE PROPERTIES")
print(f"Dimensions: {img.shape}")  
print(f"Total Pixels: {img.size}")
print(f"Data Type: {img.dtype}")
print("-" * 30)

img_color = cv2.imread(filename, cv2.IMREAD_COLOR)
img_gray_flag = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

cv2.imshow('Flag: IMREAD_COLOR', img_color)
cv2.imshow('Flag: IMREAD_GRAYSCALE', img_gray_flag)
print("Press any key on the image windows to continue to the plots...")
cv2.waitKey(0) 
cv2.destroyAllWindows()

gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

h, w = gray_image.shape
pixel_val = gray_image[h//2, w//2]
print(f"Pixel value at center ({h//2}, {w//2}): {pixel_val}")

_, bw_image = cv2.threshold(gray_image, 127, 255, cv2.THRESH_BINARY)

titles = ['Original Image', 'Grayscale', 'Black and White']

images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), gray_image, bw_image]

plt.figure(figsize=(12, 8))

for i in range(3):

    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap='gray' if i > 0 else None)
    plt.title(titles[i])
    plt.axis('off')

    plt.subplot(2, 3, i + 4)
    plt.hist(images[i].ravel(), 256, [0, 256])
    plt.title(f'Histogram: {titles[i]}')

plt.tight_layout()
plt.show()