# Real-Time Traffic Sign Recognition System (Deep CNN)

An end-to-end Computer Vision pipeline built with TensorFlow/Keras, OpenCV, Scikit-learn, and Pandas for multi-class traffic sign classification on the German Traffic Sign Recognition Benchmark (GTSRB) dataset (50,000+ images across 43 classes).

## Key Highlights & Results
- **Official Benchmark Performance:** Achieved 99.26% Test Accuracy and 0.9901 Macro F1-Score on the unseen 12,630-image `Test.csv` holdout benchmark.
- **Metadata Integration & ROI Cropping:** Performs relational joins (`pd.merge`) between `Train.csv`, `Test.csv`, and `Meta.csv` (`ClassId`, `ShapeId`, `ColorId`) and crops exact Region-of-Interest (`Roi.X1, Roi.Y1, Roi.X2, Roi.Y2`) bounding boxes to remove background noise.
- **CLAHE Illumination Normalization:** Converts BGR images to the **YUV color space** and applies **Contrast Limited Adaptive Histogram Equalization (CLAHE)** strictly on the Y (luminance) channel to handle harsh shadows and glare without distorting sign color hues.
- **Zero Data Leakage & Imbalance Mitigation:** Uses stratified train-validation splitting prior to augmentation, balanced class weighting (`compute_class_weight`), and domain-aware geometric augmentation (rotation, zoom, shear, shift—excluding horizontal flips to preserve directional sign semantics).

## Model Architecture
3-Block VGG-Style Double-Convolution CNN (`32 -> 64 -> 128` filters) with `BatchNormalization`, `MaxPooling2D`, progressive `Dropout (0.25 -> 0.50)`, and `ReduceLROnPlateau` + `EarlyStopping` callbacks.

## Tech Stack
- **Languages & Libraries:** Python, TensorFlow, Keras, OpenCV, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
