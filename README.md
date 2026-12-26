# Scan Light Sawit — Computer Vision & ML Enhancement Study

An academic computer vision and machine learning study (November 2026) exploring automated oil palm leaf disease detection, developed as an enhancement analysis referencing the *Scan Light Sawit* product (PT Ciera Cahaya Harmoni) listed on the Hiliriset portal.

## Pipeline Overview
1. **Feature Extraction (OpenCV):** Extracts 12 color-based statistical features in `deteksi_sawit.py`.
2. **Classes (6 Categories):** `Anthracnose`, `Cercospora_Leaf_Spot`, `Defisiensi_Kalium`, `Defisiensi_Magnesium`, `Ganoderma_Boninense`, and `Normal`.
3. **Classification:** Supervised **Random Forest Classifier** (`scikit-learn`) using an 80:20 train-test split on 360 images (`dataset_sawit/`).
4. **Evaluation & Output:** Confusion matrix, feature importance, sample prediction results, and disease handling recommendations, achieving **100% accuracy** on the 80:20 test split of this dataset.

![Confusion Matrix](1_confusion_matrix.png)

## Tech Stack
- Python
- OpenCV (`cv2`), NumPy
- Scikit-learn (`RandomForestClassifier`)
- Matplotlib & Seaborn

## How to Run
1. Install dependencies:
   ```bash
   pip install opencv-python numpy matplotlib seaborn scikit-learn
   ```
2. Run:
   ```bash
   python deteksi_sawit.py
   ```
   *(If `dataset_sawit/` is not present, the script generates the synthetic dataset automatically.)*

## Notes
- Raw dataset images (`dataset_sawit/`) and PDF reports are excluded from this repository.
- Original product concept credit belongs to **PT Ciera Cahaya Harmoni** (Hiliriset).
