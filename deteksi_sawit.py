import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==============================================================================
# 1. KONFIGURASI & GENERATOR DATASET SESUAI TAMPILAN HILIRISET (6 KELAS)
# ==============================================================================
DATASET_DIR = "dataset_sawit"

DAFTAR_PENYAKIT_UI = [
    "Anthracnose",
    "Cercospora_Leaf_Spot",
    "Defisiensi_Kalium",
    "Defisiensi_Magnesium",
    "Ganoderma_Boninense"
]

REKOMENDASI_PENANGANAN = {
    "Normal": "Tanaman dalam kondisi sehat. Lanjutkan pemupukan dan perawatan rutin.",
    "Anthracnose": "Gunakan fungisida berbahan aktif mankozeb/karbendazim dan pangkas daun terinfeksi.",
    "Cercospora_Leaf_Spot": "Aplikasikan fungisida kontak/sistemik serta perbaiki drainase dan jarak tanam.",
    "Defisiensi_Kalium": "Berikan pupuk Kalium (MOP / KCl) sesuai dosis anjuran umur tanaman.",
    "Defisiensi_Magnesium": "Aplikasikan pupuk Kieserite atau Dolomit untuk mengatasi klorosis daun.",
    "Ganoderma_Boninense": "Lakukan sanitasi pangkal batang, isolasi parit, dan aplikasi agen hayati Trichoderma."
}

def buat_dataset_simulasi(base_dir):
    """Membuat 360 citra simulasi untuk 6 kelas (Normal + 5 penyakit pada UI Hiliriset)."""
    kelas_simulasi = {
        "Normal": (34, 139, 34),                # Hijau daun sehat (BGR)
        "Anthracnose": (38, 120, 50),           # Hijau dengan bercak cokelat tua
        "Cercospora_Leaf_Spot": (45, 130, 75),  # Hijau zaitun dengan bintik cokelat kemerahan
        "Defisiensi_Kalium": (30, 165, 195),    # Hijau dengan bercak oranye/kuning
        "Defisiensi_Magnesium": (25, 205, 225), # Kuning pucat klorosis
        "Ganoderma_Boninense": (65, 85, 110)    # Pangkal batang cokelat + tubuh buah jamur putih
    }
    for nama_kelas, warna_dasar in kelas_simulasi.items():
        folder_kelas = os.path.join(base_dir, nama_kelas)
        os.makedirs(folder_kelas, exist_ok=True)
        for i in range(60):  # 60 citra per kelas (total 360 citra)
            img = np.full((224, 224, 3), warna_dasar, dtype=np.uint8)
            noise = np.random.randint(-15, 15, (224, 224, 3))
            img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
            
            # Pola visual khas tiap penyakit
            if nama_kelas == "Anthracnose":
                for _ in range(14):
                    cx, cy = np.random.randint(30, 194, size=2)
                    cv2.circle(img, (cx, cy), np.random.randint(7, 15), (18, 35, 85), -1)
            elif nama_kelas == "Cercospora_Leaf_Spot":
                for _ in range(22):
                    cx, cy = np.random.randint(25, 199, size=2)
                    cv2.circle(img, (cx, cy), np.random.randint(4, 8), (25, 110, 155), -1)
            elif nama_kelas == "Defisiensi_Kalium":
                for _ in range(14):
                    cx, cy = np.random.randint(30, 194, size=2)
                    cv2.circle(img, (cx, cy), np.random.randint(8, 16), (15, 140, 245), -1)
            elif nama_kelas == "Defisiensi_Magnesium":
                for _ in range(10):
                    x1, y1 = np.random.randint(20, 150, size=2)
                    cv2.rectangle(img, (x1, y1), (x1 + 50, y1 + 18), (60, 235, 245), -1)
            elif nama_kelas == "Ganoderma_Boninense":
                for _ in range(6):
                    cx, cy = np.random.randint(40, 184, size=2)
                    cv2.ellipse(img, (cx, cy), (22, 10), 0, 0, 360, (215, 225, 235), -1)
            
            cv2.imwrite(os.path.join(folder_kelas, f"sampel_{i+1}.jpg"), img)
    print(f"[INFO] Dataset 6 kelas berhasil dibuat di folder '{base_dir}' (360 citra).")

if not os.path.exists(DATASET_DIR) or len(os.listdir(DATASET_DIR)) == 0:
    buat_dataset_simulasi(DATASET_DIR)

# ==============================================================================
# 2. PREPROCESSING & EKSTRAKSI 12 FITUR STATISTIK WARNA (OpenCV)
# ==============================================================================
NAMA_FITUR = [
    "Mean_Hue", "Mean_Sat", "Mean_Val",
    "Std_Hue", "Std_Sat", "Std_Val",
    "Mean_R", "Mean_G", "Mean_B",
    "Std_R", "Std_G", "Std_B"
]

def ekstrak_fitur_citra(path_gambar):
    img = cv2.imread(path_gambar)
    if img is None:
        return None
    img_resized = cv2.resize(img, (224, 224))
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    mean_hsv, std_hsv = cv2.meanStdDev(img_hsv)
    mean_rgb, std_rgb = cv2.meanStdDev(img_rgb)
    
    return np.concatenate([
        mean_hsv.flatten(), std_hsv.flatten(),
        mean_rgb.flatten(), std_rgb.flatten()
    ])

data_fitur, label_kelas, path_semua_gambar = [], [], []
daftar_kelas = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

for idx, nama_kelas in enumerate(daftar_kelas):
    folder_kelas = os.path.join(DATASET_DIR, nama_kelas)
    for nama_file in os.listdir(folder_kelas):
        if nama_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            full_path = os.path.join(folder_kelas, nama_file)
            fitur = ekstrak_fitur_citra(full_path)
            if fitur is not None:
                data_fitur.append(fitur)
                label_kelas.append(idx)
                path_semua_gambar.append(full_path)

X = np.array(data_fitur)
y = np.array(label_kelas)
paths = np.array(path_semua_gambar)

# ==============================================================================
# 3. PEMBAGIAN DATA (80% TRAIN : 20% TEST) & TRAINING RANDOM FOREST
# ==============================================================================
X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
    X, y, paths, test_size=0.2, random_state=42, stratify=y
)

model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

# ==============================================================================
# 4. EVALUASI MODEL & SIMULASI OUTPUT ANTARMUKA SCAN LIGHT SAWIT
# ==============================================================================
y_pred = model_rf.predict(X_test)
y_prob = model_rf.predict_proba(X_test)
akurasi = accuracy_score(y_test, y_pred)

print("\n" + "="*60)
print(f"HASIL AKURASI MODEL RANDOM FOREST: {akurasi * 100:.2f}%")
print("="*60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=daftar_kelas))

# Simulasi Output Format UI Hiliriset pada 1 Sampel Uji
hasil_sampel = daftar_kelas[y_pred[0]]
print("-" * 60)
print(f"SIMULASI OUTPUT SCAN LIGHT SAWIT (File: {os.path.basename(paths_test[0])})")
print("Hasil Deteksi:")
for penyakit in DAFTAR_PENYAKIT_UI:
    status = "Terdeteksi" if penyakit == hasil_sampel else "Tidak"
    print(f"  - {penyakit.replace('_', ' ')}: {status}")
print(f"Rekomendasi:\n  - {REKOMENDASI_PENANGANAN[hasil_sampel]}")
print("-" * 60)

# --- Grafik 1: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=daftar_kelas, yticklabels=daftar_kelas)
plt.title("Confusion Matrix Deteksi Penyakit Sawit (6 Kelas)")
plt.xlabel("Prediksi Model AI")
plt.ylabel("Label Sebenarnya")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("1_confusion_matrix.png", dpi=300)
plt.show()

# --- Grafik 2: Feature Importance ---
importances = model_rf.feature_importances_
indices = np.argsort(importances)[::-1]
fitur_terurut = np.array(NAMA_FITUR)[indices]
skor_terurut = importances[indices]

plt.figure(figsize=(8, 5))
sns.barplot(x=skor_terurut, y=fitur_terurut, hue=fitur_terurut, palette="viridis", legend=False)
plt.title("Tingkat Kepentingan Fitur Warna (Feature Importance)")
plt.xlabel("Skor Kepentingan")
plt.ylabel("Fitur Citra")
plt.tight_layout()
plt.savefig("2_feature_importance.png", dpi=300)
plt.show()

# --- Grafik 3: Sampel Prediksi Visual ---
plt.figure(figsize=(12, 7))
for i in range(6):
    img_bgr = cv2.imread(paths_test[i])
    img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (224, 224)), cv2.COLOR_BGR2RGB)
    aktual = daftar_kelas[y_test[i]]
    prediksi = daftar_kelas[y_pred[i]]
    confidence = np.max(y_prob[i]) * 100
    warna_judul = "green" if aktual == prediksi else "red"
    
    plt.subplot(2, 3, i + 1)
    plt.imshow(img_rgb)
    plt.title(f"Aktual: {aktual}\nPrediksi: {prediksi} ({confidence:.1f}%)", color=warna_judul, fontsize=9)
    plt.axis("off")

plt.suptitle("Hasil Pengujian Deteksi Penyakit Scan Light Sawit", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("3_hasil_prediksi_sampel.png", dpi=300)
plt.show()