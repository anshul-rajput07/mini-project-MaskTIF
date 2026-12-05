# MaskTIF – Masked Thermal Infrared Face Image Processing

## 1. Project Overview

MaskTIF is a machine learning project focused on processing and reconstructing masked thermal infrared face images using a U-Net deep learning architecture.

The project explores how deep learning can learn spatial features from thermal facial images and generate reconstructed image outputs. It uses supervised image-to-image learning with paired input and target images.

The primary objective is to develop a thermal image processing pipeline and evaluate the reconstruction performance of a trained U-Net model.

## 2. Objectives

- Process thermal infrared facial images.
- Improve image contrast and visibility through preprocessing.
- Prepare paired input and target images for supervised learning.
- Train a U-Net model for image-to-image reconstruction.
- Evaluate the trained model using standard image quality metrics.

## 3. Dataset

The project uses the ThermVision thermal image dataset.

### Dataset Summary

| Description | Count |
|---|---:|
| Total thermal frames inventoried | 21,535 |
| Female thermal frames | 14,170 |
| Male thermal frames | 7,365 |
| Unique subjects in final split | 62 |

### Dataset Split

| Dataset | Subjects | Image Pairs |
|---|---:|---:|
| Training | 43 | 15,057 |
| Validation | 9 | 3,312 |
| Testing | 10 | 3,166 |
| **Total** | **62** | **21,535** |

The dataset was divided by subjects to reduce the possibility of subject overlap between training, validation, and testing.

## 4. Image Preprocessing

Preprocessing prepares thermal images for model training.

The following operations are used:

1. **Image Loading:** Images are loaded using the Python Imaging Library (PIL).
2. **RGB Conversion:** Images are converted into RGB format where required.
3. **Grayscale Conversion:** Thermal images are converted into grayscale.
4. **CLAHE:** Contrast Limited Adaptive Histogram Equalization is applied to improve local contrast.
5. **Image Preparation:** Images are prepared in the required format for the U-Net model.

### CLAHE Configuration

- Clip Limit: 2.0
- Tile Grid Size: (8, 8)

## 5. Image Pairing

The model uses supervised image-to-image learning.

Each input image is paired with its corresponding target image.

- Input images are provided to the model.
- Target images represent the expected output.
- The model learns the relationship between input and target images.
- The difference between predicted and target images is used to calculate training loss.

Correct pairing is important because incorrect input-target relationships can negatively affect model training.

## 6. U-Net Architecture

U-Net is a convolutional neural network architecture commonly used for image-to-image tasks.

The architecture consists of four main components:

### Encoder

The encoder extracts important image features through convolution and downsampling operations.

### Bottleneck

The bottleneck captures deeper contextual information from the encoded features.

### Decoder

The decoder progressively upsamples feature maps to reconstruct the output image.

### Skip Connections

Skip connections transfer spatial information from the encoder to the corresponding decoder stages. They help preserve image details during reconstruction.

### Why U-Net Was Selected

U-Net was selected because:

- It is suitable for image-to-image reconstruction.
- Its encoder-decoder structure captures both local and contextual features.
- Skip connections help retain spatial information.
- It provides a practical architecture for supervised image reconstruction.

## 7. Model Training

The U-Net model was trained using paired thermal image data.

The training pipeline includes:

1. Loading the prepared training dataset.
2. Loading corresponding input-target image pairs.
3. Passing input images through the U-Net model.
4. Generating predicted output images.
5. Comparing predictions with target images using a loss function.
6. Updating model parameters through backpropagation.
7. Evaluating performance on validation data.
8. Saving the best-performing model checkpoint.

### Model Checkpoint

The trained model checkpoint is:

`checkpoints/masktif_unet_best.pth`

## 8. Model Evaluation

The trained model was evaluated using 3,166 test image pairs.

Three image reconstruction metrics were used.

| Metric | Result | Meaning |
|---|---:|---|
| MAE | 0.057302 | Mean Absolute Error |
| PSNR | 20.4116 dB | Peak Signal-to-Noise Ratio |
| SSIM | 0.757832 | Structural Similarity Index |

### Understanding the Metrics

- **MAE:** Measures the average absolute difference between predicted and target pixels. Lower values indicate less pixel error.
- **PSNR:** Measures reconstruction quality based on signal-to-noise ratio. Higher values generally indicate better reconstruction.
- **SSIM:** Measures structural similarity between two images. Values closer to 1 indicate greater structural similarity.

These metrics evaluate image reconstruction quality, not biometric face-recognition accuracy.

## 9. Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Pillow (PIL)
- U-Net
- FastAPI
- HTML
- CSS
- JavaScript

## 10. Project Structure

A simplified representation of the project structure:

```text
MaskTIF/
│
├── backend/
│   └── api.py
│
├── checkpoints/
│   └── masktif_unet_best.pth
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── processed_dataset/
│   ├── input/
│   └── target/
│
├── sample_pairs/
│
├── README.md
├── requirements.txt
└── .gitignore
```

Actual files may vary depending on the local project version.

## 11. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### Step 2: Open the Project Directory

```bash
cd MaskTIF
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application Locally

```bash
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open the application at:

`http://127.0.0.1:8000`

## 12. Limitations

- Thermal image datasets are comparatively limited.
- Reconstruction quality depends on dataset quality and image alignment.
- Some reconstructed images may lose fine facial details.
- Image reconstruction does not guarantee recovery of a person's actual hidden facial appearance.
- The current evaluation measures image similarity, not identity recognition performance.

## 13. Future Scope

- Increase the diversity of thermal image datasets.
- Improve reconstruction quality and preserve fine details.
- Experiment with different loss functions and model configurations.
- Explore additional deep learning architectures.
- Investigate validated masked-face recognition methods in future work.

## 14. Team Members

- Anshul Rajput
- Nirzara Chauhan
- Abhishek Varshney
- Namrata Gupta

## 15. Conclusion

MaskTIF demonstrates a supervised deep learning pipeline for masked thermal infrared facial image processing using U-Net.

The project includes dataset preparation, preprocessing, input-target image pairing, model training, and quantitative evaluation.

The experimental results provide a baseline for further research and improvements in thermal facial image reconstruction.

---

**Project:** MaskTIF  
**Architecture:** U-Net  
**Task:** Thermal Facial Image Reconstruction  
**Dataset:** ThermVision
