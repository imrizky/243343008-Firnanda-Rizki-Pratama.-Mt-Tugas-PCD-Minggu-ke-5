import numpy as np
import cv2
import matplotlib.pyplot as plt


# ===============================
# Fungsi Adaptive Mean Filter
# ===============================
def adaptive_mean_filter(image, window_size=3, threshold=30):

    h, w = image.shape
    output = image.copy().astype(float)

    pad = window_size // 2
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+window_size, j:j+window_size]

            local_mean = np.mean(window)
            local_var = np.var(window)

            if local_var > threshold:
                output[i, j] = local_mean

    return np.clip(output, 0, 255).astype(np.uint8)


# ===============================
# Hybrid Filter
# ===============================
def hybrid_filter(image):

    # median → hapus salt pepper
    median = cv2.medianBlur(image,3)

    # gaussian → hapus gaussian noise
    gaussian = cv2.GaussianBlur(median,(3,3),0)

    return gaussian


# ===============================
# SSIM sederhana
# ===============================
def calculate_ssim(img1,img2):

    C1 = (0.01*255)**2
    C2 = (0.03*255)**2

    mu1 = cv2.GaussianBlur(img1.astype(float),(11,11),1.5)
    mu2 = cv2.GaussianBlur(img2.astype(float),(11,11),1.5)

    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1*mu2

    sigma1_sq = cv2.GaussianBlur(img1.astype(float)**2,(11,11),1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2.astype(float)**2,(11,11),1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1.astype(float)*img2.astype(float),(11,11),1.5) - mu1_mu2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    return np.mean(ssim_map)


# ===============================
# Program utama
# ===============================
def adaptive_hybrid_filters():

    print("PRAKTIKUM 5.4: ADAPTIVE & HYBRID FILTER")
    print("="*50)

    # Membuat gambar dasar
    clean_img = np.zeros((256,256),dtype=np.uint8)

    for i in range(0,256,32):
        cv2.rectangle(clean_img,(i,i),(i+16,i+16),200,-1)

    # Tambah Gaussian noise
    noisy_img = clean_img.astype(float)
    gaussian_noise = np.random.normal(0,20,clean_img.shape)

    noisy_img += gaussian_noise

    # Tambah salt pepper noise
    salt_pepper = np.random.random(clean_img.shape)

    noisy_img[salt_pepper < 0.02] = 255
    noisy_img[salt_pepper > 0.98] = 0

    noisy_img = np.clip(noisy_img,0,255).astype(np.uint8)

    # Daftar filter
    filters = {

        "Noisy Image": lambda x: x,

        "Mean 3x3": lambda x: cv2.blur(x,(3,3)),

        "Median 3x3": lambda x: cv2.medianBlur(x,3),

        "Adaptive Mean": lambda x: adaptive_mean_filter(x,3,30),

        "Hybrid Filter": lambda x: hybrid_filter(x),

        "Bilateral Filter": lambda x: cv2.bilateralFilter(x,9,75,75)

    }

    results = []

    fig, axes = plt.subplots(2,3,figsize=(15,10))
    axes = axes.ravel()

    for idx,(name,func) in enumerate(filters.items()):

        filtered = func(noisy_img)

        mse = np.mean((clean_img.astype(float) - filtered.astype(float))**2)

        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10*np.log10((255**2)/mse)

        ssim = calculate_ssim(clean_img,filtered)

        results.append((name,mse,psnr,ssim))

        axes[idx].imshow(filtered,cmap="gray")
        axes[idx].set_title(f"{name}\nPSNR:{psnr:.2f}\nSSIM:{ssim:.3f}")
        axes[idx].axis("off")

    plt.tight_layout()
    plt.show()

    # Tabel hasil
    print("\nPERBANDINGAN FILTER LANJUTAN")
    print("-"*60)
    print("{:<20}{:<10}{:<10}{:<10}".format("Filter","MSE","PSNR","SSIM"))

    for r in results:
        print("{:<20}{:<10.2f}{:<10.2f}{:<10.3f}".format(r[0],r[1],r[2],r[3]))


adaptive_hybrid_filters()