# Handwritten Digit Recognition Application Using Mean Template, SVD, HOSVD, and Neural Network Methods

## 1. Introduction

This project compares five handwritten digit recognition methods on the USPS dataset: Mean classifier, SVD classifier, HOSVD classifier, MLP, and CNN. The goal is to study the differences between a simple average-based baseline, low-rank subspace models, tensor-based models, and neural network approaches.

## 2. Dataset and Preprocessing

### 2.1 USPS Dataset

- Dataset: USPS handwritten digit dataset
- Image size: `16 x 16`
- Grayscale format
- Training set size: fill in after running `main.py`
- Testing set size: fill in after running `main.py`

### 2.2 My Handwritten Digits

- Collect digit images under:

```text
my_digits/
  0/
  1/
  ...
  9/
```

- Each image is converted to grayscale, cropped, resized, centered, and normalized into USPS-like `16 x 16` images.

### 2.3 Preprocessing Steps

1. Load USPS data from `usps.h5`
2. Convert the data into `16 x 16` images
3. Flatten images into 256-dimensional vectors for Mean, SVD, and MLP
4. Keep the `16 x 16` structure for HOSVD and CNN
5. Normalize pixel values into `[0, 1]`

## 3. Methods

### 3.1 Mean Classifier

For each digit class `c`, the mean image is computed by:

```math
\mu_c = \frac{1}{N_c}\sum_{i:y_i=c} x_i
```

Classification is performed by the nearest mean image:

```math
\hat{y} = \arg\min_c ||x - \mu_c||_2
```

### 3.2 SVD Classifier

For each class, centered training vectors are decomposed by SVD:

```math
\tilde{X}_c = U_c \Sigma_c V_c^T
```

The top-`k` singular vectors form a class-specific low-rank subspace. A test image is classified by the smallest reconstruction error.

### 3.3 HOSVD Classifier

For each class, images are organized as a tensor:

```math
\mathcal{X}_c \in \mathbb{R}^{N_c \times 16 \times 16}
```

HOSVD preserves spatial information by learning row and column subspaces. Classification is based on the Frobenius norm of the reconstruction error.

### 3.4 MLP

The MLP architecture used in this homework is:

```text
256 -> 128 -> 64 -> 10
```

with ReLU activation and dropout.

### 3.5 CNN

The CNN model contains:

1. `Conv(1 -> 16) + ReLU + MaxPool`
2. `Conv(16 -> 32) + ReLU + MaxPool`
3. Fully connected classifier

## 4. Experiments

### 4.1 USPS Test Results

Fill in the final results from [outputs/results.csv](/C:/Users/user/Desktop/HW2/outputs/results.csv).

| Method | USPS Test Accuracy |
| --- | --- |
| Mean | |
| SVD | |
| HOSVD | |
| MLP | |
| CNN | |

### 4.2 My Handwritten Digits Results

| Method | My Digits Accuracy |
| --- | --- |
| Mean | |
| SVD | |
| HOSVD | |
| MLP | |
| CNN | |

### 4.3 Figures to Include

- USPS sample images: [outputs/usps_samples.png](/C:/Users/user/Desktop/HW2/outputs/usps_samples.png)
- Mean images: [outputs/mean_images.png](/C:/Users/user/Desktop/HW2/outputs/mean_images.png)
- SVD rank curve: [outputs/svd_rank_curve.png](/C:/Users/user/Desktop/HW2/outputs/svd_rank_curve.png)
- HOSVD rank curve: [outputs/hosvd_rank_curve.png](/C:/Users/user/Desktop/HW2/outputs/hosvd_rank_curve.png)
- Accuracy comparison: [outputs/accuracy_comparison.png](/C:/Users/user/Desktop/HW2/outputs/accuracy_comparison.png)

### 4.4 Confusion Matrices

- Mean: [outputs/cm_mean.png](/C:/Users/user/Desktop/HW2/outputs/cm_mean.png)
- SVD: [outputs/cm_svd.png](/C:/Users/user/Desktop/HW2/outputs/cm_svd.png)
- HOSVD: [outputs/cm_hosvd.png](/C:/Users/user/Desktop/HW2/outputs/cm_hosvd.png)
- MLP: [outputs/cm_mlp.png](/C:/Users/user/Desktop/HW2/outputs/cm_mlp.png)
- CNN: [outputs/cm_cnn.png](/C:/Users/user/Desktop/HW2/outputs/cm_cnn.png)

## 5. Results and Discussion

The Mean classifier is the simplest baseline and is easy to interpret, but it cannot model large intra-class variations. The SVD classifier improves over the Mean method by learning the major variation directions of each class. HOSVD further preserves the 2D spatial structure of handwritten digits by learning row and column subspaces. MLP and CNN are nonlinear models, so they usually achieve better performance than linear low-rank methods. Among them, CNN is usually the most accurate because it can capture local stroke patterns and spatial features.

When testing on my own handwritten digits, the performance may drop because of domain shift. Differences in writing style, stroke thickness, centering, scale, and imaging conditions can reduce accuracy. Better preprocessing often improves the cross-domain results.

## 6. Conclusion

This homework compares five approaches for handwritten digit recognition. The Mean classifier provides a simple baseline. SVD and HOSVD show how low-rank modeling and tensor structure can improve recognition performance. Neural network methods, especially CNN, usually achieve the highest accuracy because they can learn nonlinear local features. The experiment on self-collected handwritten digits also demonstrates the importance of preprocessing and domain adaptation.

## Appendix: Commands

Install packages:

```bash
pip install -r requirements.txt
```

Run the full experiment:

```bash
python main.py --data usps.h5 --my-digits my_digits --output-dir outputs
```
