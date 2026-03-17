import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from skimage import data
from skimage.metrics import structural_similarity as ssim

# ==========================
# Load gambar
# ==========================

img = data.camera()
img = cv2.resize(img, (256,256))

# ==========================
# Fungsi Noise
# ==========================

def gaussian_noise(image):
    noise = np.random.normal(0,20,image.shape)
    noisy = image + noise
    return np.clip(noisy,0,255).astype(np.uint8)

def salt_pepper_noise(image,prob=0.05):

    noisy = image.copy()
    rnd = np.random.random(image.shape)

    noisy[rnd < prob/2] = 0
    noisy[rnd > 1 - prob/2] = 255

    return noisy

def speckle_noise(image):

    noise = np.random.randn(*image.shape)
    noisy = image + image * noise * 0.2
    return np.clip(noisy,0,255).astype(np.uint8)

# ==========================
# Filter Non Linear tambahan
# ==========================

def min_filter(image):
    kernel = np.ones((3,3),np.uint8)
    return cv2.erode(image,kernel)

# ==========================
# Metrik evaluasi
# ==========================

def compute_metrics(original,filtered):

    mse = np.mean((original.astype(float) - filtered.astype(float))**2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10*np.log10((255**2)/mse)

    ssim_value = ssim(original, filtered, data_range=255)

    return mse,psnr,ssim_value


# ==========================
# Daftar filter
# ==========================

filters = {

"Mean 3x3": lambda x: cv2.blur(x,(3,3)),
"Mean 7x7": lambda x: cv2.blur(x,(7,7)),

"Gaussian sigma1": lambda x: cv2.GaussianBlur(x,(5,5),1),
"Gaussian sigma2": lambda x: cv2.GaussianBlur(x,(5,5),2),

"Median 3x3": lambda x: cv2.medianBlur(x,3),
"Median 5x5": lambda x: cv2.medianBlur(x,5),

"Min filter": lambda x: min_filter(x)

}

# ==========================
# Generate noise
# ==========================

noisy_images = {

"Gaussian Noise": gaussian_noise(img),
"SaltPepper Noise": salt_pepper_noise(img),
"Speckle Noise": speckle_noise(img)

}

# ==========================
# Evaluasi
# ==========================

results = []

for noise_name,noisy in noisy_images.items():

    for filter_name,filter_func in filters.items():

        start = time.time()

        filtered = filter_func(noisy)

        end = time.time()

        mse,psnr,ssim_val = compute_metrics(img,filtered)

        runtime = end-start

        results.append([noise_name,filter_name,mse,psnr,ssim_val,runtime])

        print(noise_name,filter_name,psnr)

# ==========================
# Visualisasi contoh
# ==========================

plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.imshow(img,cmap='gray')
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(noisy_images["Gaussian Noise"],cmap='gray')
plt.title("Gaussian Noise")

plt.show()

# ==========================
# Tabel hasil
# ==========================

import pandas as pd

df = pd.DataFrame(results,columns=[
"Noise",
"Filter",
"MSE",
"PSNR",
"SSIM",
"Runtime"
])

print(df)

df.to_csv("hasil_evaluasi_filter.csv",index=False)