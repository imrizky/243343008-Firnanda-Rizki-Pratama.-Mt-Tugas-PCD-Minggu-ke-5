import numpy as np
import cv2
import matplotlib.pyplot as plt


def compare_linear_filters():

    print("PRAKTIKUM 5.2: PERBANDINGAN FILTER LINEAR")
    print("="*50)

    # Membuat gambar dasar
    clean_img = np.zeros((200,200), dtype=np.uint8)

    cv2.rectangle(clean_img,(50,50),(150,150),128,-1)
    cv2.circle(clean_img,(100,100),30,200,-1)

    # Menambahkan Gaussian noise
    noise = np.random.normal(0,30,clean_img.shape)

    noisy_img = clean_img.astype(float) + noise
    noisy_img = np.clip(noisy_img,0,255).astype(np.uint8)

    # Daftar filter
    filters = {

        "Noisy" : lambda x : x,

        "Mean 3x3" : lambda x : cv2.blur(x,(3,3)),

        "Mean 5x5" : lambda x : cv2.blur(x,(5,5)),

        "Mean 7x7" : lambda x : cv2.blur(x,(7,7)),

        "Gaussian 3x3" : lambda x : cv2.GaussianBlur(x,(3,3),0),

        "Gaussian 5x5" : lambda x : cv2.GaussianBlur(x,(5,5),1),

        "Gaussian 7x7" : lambda x : cv2.GaussianBlur(x,(7,7),2)

    }

    results = []

    fig, axes = plt.subplots(2,4,figsize=(16,8))
    axes = axes.ravel()

    # Terapkan filter
    for idx,(name,func) in enumerate(filters.items()):

        filtered = func(noisy_img)

        # Hitung MSE
        mse = np.mean((clean_img.astype(float) - filtered.astype(float))**2)

        # Hitung PSNR
        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10*np.log10((255**2)/mse)

        results.append((name,mse,psnr))

        axes[idx].imshow(filtered,cmap="gray")
        axes[idx].set_title(f"{name}\nMSE:{mse:.2f}\nPSNR:{psnr:.2f}")
        axes[idx].axis("off")

    plt.tight_layout()
    plt.show()

    # Tabel hasil
    print("\nPERBANDINGAN HASIL FILTER")
    print("-"*50)
    print("{:<15}{:<12}{:<10}".format("Filter","MSE","PSNR"))

    for r in results:
        print("{:<15}{:<12.2f}{:<10.2f}".format(r[0],r[1],r[2]))

    # Grafik PSNR
    names = [r[0] for r in results]
    psnr = [r[2] for r in results]

    plt.figure(figsize=(8,5))
    plt.bar(names,psnr)
    plt.title("Perbandingan PSNR Filter Linear")
    plt.ylabel("PSNR")
    plt.xticks(rotation=45)
    plt.show()


compare_linear_filters()