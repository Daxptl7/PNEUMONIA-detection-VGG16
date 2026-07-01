# Pneumonia Detection using VGG16

Deep learning project for binary classification of chest X-ray images (**PNEUMONIA** vs **NORMAL**) using a VGG16-based pipeline in TensorFlow/Keras.

---

## 📌 Project Overview

This repository contains a Jupyter/Colab notebook that builds a pneumonia detection workflow using:

- GPU-enabled TensorFlow environment
- Kaggle dataset download and extraction
- Preprocessing and training preparation for chest X-ray images
- VGG16-based model experimentation for classification

Notebook file:
- `Vcc16_implimention.ipynb`

---

## 📂 Dataset

This project uses the Kaggle dataset:

- **Chest X-Ray Images (Pneumonia)**  
  https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The notebook downloads the dataset via Kaggle API and extracts it into the working directory (e.g., `/content/chest_xray` in Colab).

---

## ⚙️ Environment Setup

### 1) Clone the repository

```bash
git clone https://github.com/Daxptl7/PNEUMONIA-detection-VGG16.git
cd PNEUMONIA-detection-VGG16
```

### 2) Install dependencies

At minimum, install:

```bash
pip install tensorflow kaggle
```

You may also want:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn opencv-python
```

### 3) Configure Kaggle API credentials

1. Download `kaggle.json` from your Kaggle account settings.
2. Place it in your runtime (or project root), then run:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

---

## ▶️ Run the Notebook

Open and run:

- `Vcc16_implimention.ipynb`

Recommended: run on **Google Colab with GPU**.

The notebook includes a GPU check:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

And NVIDIA runtime verification:

```bash
!nvidia-smi
```

---

## 🧠 Model Approach (VGG16)

The project is based on transfer learning / CNN workflow centered around **VGG16** for chest X-ray binary classification.

Typical pipeline in this project context:

1. Load chest X-ray images
2. Split/train-validation-test usage from dataset folders
3. Preprocess and resize images for VGG16 input
4. Train/fine-tune VGG16-based classifier head
5. Evaluate binary classification performance

---

## 📁 Repository Structure

```text
PNEUMONIA-detection-VGG16/
├── README.md
└── Vcc16_implimention.ipynb
```

---

## 📊 Expected Output

After running the notebook end-to-end, you should obtain:

- Trained pneumonia classification model
- Training/validation metrics (accuracy/loss)
- Model performance on test chest X-ray samples

---

## ⚠️ Notes

- Ensure Kaggle credentials are valid before dataset download.
- GPU runtime is strongly recommended for faster training.
- Dataset is imbalanced in many medical image tasks—consider class weighting/augmentation in future improvements.
- File name in this repo is currently `Vcc16_implimention.ipynb` (spelling kept as-is from source).

---

## 🚀 Future Improvements

- Add `requirements.txt`
- Save model checkpoints and export final model
- Add confusion matrix, precision/recall/F1, ROC-AUC
- Add Grad-CAM visualization for explainability
- Refactor notebook code into modular Python scripts

---

## 📜 License

No license file is currently defined in this repository.  
If you plan to share or reuse this project publicly, add a license (e.g., MIT).

---

## 🙌 Acknowledgements

- Kaggle dataset by Paul Mooney:
  https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- TensorFlow / Keras community resources
