import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def analyze_image_properties(img, name="image"):
    """Fungsi analisis parameter citra dan simulasi perubahan memori"""
    if len(img.shape) == 2:
        height, width = img.shape
        channels = 1
    else:
        height, width, channels = img.shape

    # 1. Parameter Dasar
    resolution = width * height
    aspect_ratio = width / height
    bit_depth = img.dtype.itemsize * 8 

    # 2. Ukuran Memori Saat Ini
    memory_bytes = img.size * img.dtype.itemsize
    memory_kb = memory_bytes / 1024
    memory_mb = memory_kb / 1024

    print(f"\n{'='*45}")
    print(f" HASIL ANALISIS: {name}")
    print(f"{'='*45}")
    print(f"Resolusi Spasial  : {width} x {height} ({resolution:,} total piksel)")
    print(f"Channels          : {channels} (BGR)")
    print(f"Aspect Ratio      : {aspect_ratio:.2f}")
    print(f"Bit Depth         : {bit_depth}-bit per channel")
    print(f"Ukuran Memori (B) : {memory_bytes:,} Byte")
    print(f"Ukuran Memori (KB): {memory_kb:.2f} KB")
    print(f"Ukuran Memori (MB): {memory_mb:.2f} MB")

    # 3. Simulasi Pembaruan
    new_width = width * 2
    new_height = height * 2
    new_bit_depth = bit_depth / 2
    
    # Perhitungan: (Resolusi Baru * Channel * Bit Depth Baru) / 8 bit
    new_memory_bytes = (new_width * new_height * channels * new_bit_depth) / 8
    new_memory_kb = new_memory_bytes / 1024
    new_memory_mb = new_memory_kb / 1024
    
    print(f"\n--- SIMULASI PEMBARUAN ---")
    print(f"Hitung kebutuhan memori jika resolusi dinaikkan 2x lipat dan bit depth diturunkan setengahnya:")
    print(f"resolusi baru      : {new_width} x {new_height}")
    print(f"bit depth baru     : {new_bit_depth:.1f} bit")
    print(f"memori baru (byte) : {new_memory_bytes:,} Byte")
    print(f"memori baru (KB)   : {new_memory_kb:.2f} KB")
    print(f"memori baru (MB)   : {new_memory_mb:.2f} MB")

# --- MAIN PROCESS ---

filename = 'img.jpeg'

if not os.path.exists(filename):
    print(f"Error: File '{filename}' tidak ditemukan!")
else:
    # A. BACA CITRA DIGITAL
    img_bgr = cv2.imread(filename)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # B. REPRESENTASI MATRIKS & VEKTOR
    print("\n[ REPRESENTASI CITRA ]")
    
    # 1. Matriks (5x5 Piksel Pertama)
    print("\n1. Representasi Matriks BGR (5x5 piksel pertama):")
    print(img_bgr[0:5, 0:5, :])

    # 2. Vektor (Flattened)
    print("\n2. Representasi Vektor (20 elemen pertama):")
    vektor = img_bgr.flatten()
    print(vektor[:20]) 
    print(f"Total elemen dalam vektor: {len(vektor)}")


    # C. ANALISIS PARAMETER & SIMULASI
    analyze_image_properties(img_rgb, "Foto Digital (BGR)")

    # D. MANIPULASI DASAR (Visualisasi)
    h, w = img_rgb.shape[:2]
    img_cropped = img_rgb[h//4:3*h//4, w//4:3*w//4]
    img_resized = cv2.resize(img_rgb, (int(w*1.5), int(h*1.5)))
    img_flipped = cv2.flip(img_rgb, 1)

    # E. VISUALISASI AKHIR
    plt.figure(figsize=(12, 8))
    titles = ["Original (RGB)", "Cropping", "Resizing (1.5x)", "Horizontal Flip"]
    images = [img_rgb, img_cropped, img_resized, img_flipped]

    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.imshow(images[i])
        plt.title(titles[i])
        plt.axis('off')

    plt.tight_layout()
    print("\nMenampilkan visualisasi gambar...")
    plt.show()