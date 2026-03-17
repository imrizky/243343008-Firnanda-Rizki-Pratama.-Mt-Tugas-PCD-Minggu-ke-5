import numpy as np
import cv2
import matplotlib.pyplot as plt


def add_salt_pepper_noise(image, prob=0.05):

    noisy = image.copy()
    total_pixels = image.size

    # salt noise
    num_salt = int(total_pixels * prob / 2)
    coords = [np.random.randint(0, i-1, num_salt) for i in image.shape]
    noisy[coords[0], coords[1]] = 255

    # pepper noise
    num_pepper = int(total_pixels * prob / 2)
    coords = [np.random.randint(0, i-1, num_pepper) for i in image.shape]
    noisy[coords[0], coords[1]] = 0

    return noisy


def nonlinear_filters_demo():

    print("PRAKTIKUM 5.3: FILTER NON-LINEAR")
    print("="*50)

    # Membuat gambar dasar
    clean_img = np.zeros((200,200), dtype=np.uint8)

    for i in range(0,200,20):
        cv2.line(clean_img,(i,0),(i,199),100,1)
        cv2.line(clean_img,(0,i),(199,i),100,1)

    cv2.rectangle(clean_img,(50,50),(150,150),200,-1)
    cv2.circle(clean_img,(100,100),40,150,-1)

    # Tambah noise
    noisy_img = add_salt_pepper_noise(clean_img,0.05)

    # Filter yang dibandingkan
    filters = {

        "Noisy": lambda x : x,

        "Mean 3x3": lambda x : cv2.blur(x,(3,3)),

        "Gaussian 3x3": lambda x : cv2.GaussianBlur(x,(3,3),0),

        "Median 3x3": lambda x : cv2.medianBlur(x,3),

        "Median 5x5": lambda x : cv2.medianBlur(x,5),

        "Min 3x3": lambda x : cv2.erode(x,np.ones((3,3),np.uint8)),

        "Max 3x3": lambda x : cv2.dilate(x,np.ones((3,3),np.uint8))
    }

    results = []

    fig, axes = plt.subplots(2,4,figsize=(16,8))
    axes = axes.ravel()

    # Terapkan filter
    for idx,(name,func) in enumerate(filters.items()):

        filtered = func(noisy_img)

        mse = np.mean((clean_img.astype(float) - filtered.astype(float))**2)

        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10*np.log10((255**2)/mse)

        results.append((name,mse,psnr))

        axes[idx].imshow(filtered,cmap="gray")
        axes[idx].set_title(f"{name}\nPSNR:{psnr:.2f}")
        axes[idx].axis("off")

    plt.tight_layout()
    plt.show()

    print("\nPERBANDINGAN FILTER NON-LINEAR")
    print("-"*50)
    print("{:<15}{:<12}{:<10}".format("Filter","MSE","PSNR"))

    for r in results:
        print("{:<15}{:<12.2f}{:<10.2f}".format(r[0],r[1],r[2]))

    # Grafik PSNR
    names = [r[0] for r in results]
    psnr = [r[2] for r in results]

    plt.figure(figsize=(8,5))
    plt.bar(names,psnr)
    plt.title("Perbandingan PSNR Filter Non Linear")
    plt.ylabel("PSNR")
    plt.xticks(rotation=45)
    plt.show()


nonlinear_filters_demo()