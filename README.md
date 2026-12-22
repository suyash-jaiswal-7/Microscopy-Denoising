# Noise-Aware Deep Learning for Microscopy Image Denoising

**Deep Learning | Image Restoration | PyTorch**

A collaborative research project exploring deep learning approaches for fluorescence microscopy image denoising, with a focus on noise-aware learning, structural preservation, and model generalization.

**Autumn 2026 Research Internship**  
**IDEAS – Institute of Data Engineering, Analytics and Science Foundation, Indian Statistical Institute (ISI), Kolkata**

---

## Overview

Fluorescence microscopy images often contain noise that reduces image clarity and obscures important cellular structures, including nuclear boundaries and internal textures.

This project investigates supervised deep learning techniques for reconstructing cleaner microscopy images from noisy inputs while preserving meaningful structural information.

Using the **AI4Life Microscopy Supervised Denoising Challenge (MDC25), 2D Nuclei task**, we explored classical image-processing techniques, convolutional neural networks, noise-conditioned architectures, and transformer-based approaches.

The research involved model development, training, validation, quantitative evaluation, visual analysis, and investigation of generalization across different image dimensions.

This is an image denoising and restoration project, not a biomedical image segmentation benchmark.

## Research Objectives

The primary objectives of the project were:

- Investigate deep learning architectures for supervised microscopy image denoising.
- Compare conventional U-Net architectures with noise-aware and edge-aware approaches.
- Explore the application of DnCNN and Swin-based architectures for image restoration.
- Examine whether edge-preservation objectives improve the reconstruction of cellular structures.
- Evaluate model performance using quantitative metrics and visual comparisons.
- Investigate generalization from smaller training images to larger microscopy images.

## Dataset

The project uses paired noisy and ground-truth microscopy images from the **AI4Life MDC25 2D Nuclei denoising dataset**.

- Dataset: [AI4Life-MDC25-Nuclei](https://zenodo.org/records/15624741)
- Benchmark: [AI4Life MDC25 Grand Challenge](https://ai4life-mdc25.grand-challenge.org/)
- Image type: Grayscale fluorescence microscopy
- Format: TIFF
- Image data type: 16-bit unsigned integer (`uint16`)

### Dataset Groups

| Dataset group | Image pairs | Dimensions | Purpose |
|---|---:|---:|---|
| Small images | 2,457 | 256 × 256 | Model development, training and validation |
| Large images | 20 | 1024 × 1024 | Separate hold-out evaluation |

Each noisy image is associated with a corresponding ground-truth image.

The large-image evaluation was conducted separately to investigate the challenges of applying models to images with different dimensions and intensity distributions.

### Preprocessing Pipeline

The general preprocessing workflow included:

1. Loading noisy and corresponding ground-truth image pairs.
2. Matching image filenames to establish correct input-target pairs.
3. Inspecting image dimensions, intensity distributions and data types.
4. Normalizing image intensities for model training.
5. Converting images into PyTorch tensors.
6. Creating training, validation and test partitions.
7. Applying tiled inference for large-image evaluation where required.

**Important:** Different experiments used different normalization procedures, splits and training configurations. Their results should be interpreted within their respective experimental setups.

## Methodology and Experiments

The project explored the following approaches.

### 1. Classical Denoising Baselines

Traditional image-processing methods were investigated as reference approaches.

- Gaussian Filtering
- Median Filtering

These methods provide computationally inexpensive noise reduction but may smooth fine cellular structures and nuclear boundaries.

### 2. Standard U-Net (E3)

A conventional encoder-decoder architecture was used as a primary deep learning baseline.

Key characteristics:

- Encoder-decoder architecture.
- Double convolution blocks with ReLU activation.
- Max pooling for downsampling.
- Transposed convolutions for upsampling.
- Skip connections to preserve spatial information.
- L1 reconstruction loss.

### 3. U-Net with Edge Loss (E4)

This experiment investigated whether explicitly encouraging edge preservation could improve the reconstruction of cellular structures.

The objective combined pixel-level reconstruction error with edge-based error:

`Total Loss = L1 Loss + λ × Edge Loss`

The edge component compares horizontal and vertical image gradients between predicted and ground-truth images.

The experiment used λ = 0.1.

### 4. Noise-Aware U-Net

Noise-aware learning was explored by providing the network with additional information about the estimated noise level.

Feature-conditioning mechanisms, including FiLM-style conditioning, were investigated to help the network adapt its reconstruction behaviour to varying noise conditions.

### 5. Noise-Aware U-Net with Edge Loss (E6)

This approach combined noise conditioning with an edge-preservation objective.

It investigated whether incorporating both noise information and structural constraints could improve denoising performance and generalization.

### 6. DnCNN (E5)

DnCNN is a residual convolutional neural network designed for image denoising.

Rather than directly predicting a clean image, the network estimates the noise component:

`Denoised Image = Noisy Image − Predicted Noise`

The supplementary implementation used:

- 17 convolutional layers.
- 64 feature channels.
- Batch Normalization in intermediate layers.
- ReLU activation.
- MSE reconstruction loss.

### 7. Swin-Based Denoising (E7)

A transformer-based approach was investigated using Swin-style attention mechanisms.

The architecture uses shifted-window self-attention to model relationships between image regions.

This experiment explored the potential of transformer-based image restoration, particularly under the separate large-image evaluation setting.

An additional noise-aware Swin configuration with edge loss was also explored, although its final saved training run was not completed.

## Experimental Results

Results are presented separately because the experiments did not all use identical data splits, normalization procedures, or training configurations.

### A. Main Collaborative Experiment: Cross-Validation

The main challenge notebook reports three-fold cross-validation results on 256 × 256 images.

The following values represent mean ± standard deviation across the three folds.

**In-domain evaluation — 256 × 256 images**

| Model | PSNR (dB) ↑ | SSIM ↑ | Edge Error ↓ | Dice ↑ |
|---|---:|---:|---:|---:|
| Standard U-Net (E3) | 28.789 ± 0.232 | 0.882 ± 0.006 | 0.054 ± 0.002 | 0.920 ± 0.003 |
| Noise-Aware U-Net + Edge (E6) | 28.889 ± 0.180 | 0.883 ± 0.005 | 0.053 ± 0.002 | 0.921 ± 0.003 |
| Swin Denoiser (E7) | 26.711 ± 0.227 | 0.840 ± 0.005 | 0.064 ± 0.002 | 0.889 ± 0.008 |

**Observations:**

- Standard U-Net performed strongly on images similar to the training data.
- The noise-aware and edge-aware configuration produced small improvements over standard U-Net in the reported metrics.
- Swin-based denoising showed lower in-domain scores under this experimental configuration.

### B. Large-Image Hold-Out Evaluation

A separate evaluation was conducted on 20 images of dimensions 1024 × 1024.

| Model | PSNR (dB) ↑ | SSIM ↑ | Edge Error ↓ | Dice ↑ |
|---|---:|---:|---:|---:|
| Standard U-Net (E3) | 13.041 ± 0.611 | 0.352 ± 0.011 | 0.112 ± 0.007 | 0.558 ± 0.156 |
| Noise-Aware U-Net + Edge (E6) | 14.828 ± 0.313 | 0.459 ± 0.006 | 0.103 ± 0.005 | 0.466 ± 0.069 |
| Swin Denoiser (E7) | 15.010 ± 0.160 | 0.508 ± 0.026 | 0.080 ± 0.004 | 0.744 ± 0.004 |

**Observations:**

- All three models experienced a substantial performance reduction on the large-image hold-out group.
- Noise-aware U-Net with edge loss improved PSNR and SSIM compared with standard U-Net.
- Swin achieved the highest reported PSNR and SSIM and the lowest edge error in this evaluation.
- Tiled inference introduced challenges such as visible seams, brightness inconsistencies and loss of fine nuclear texture.

These results indicate that generalization across image dimensions and acquisition characteristics remains challenging.

### C. Supplementary Independent Test-Set Analysis

A separate saved-checkpoint evaluation was conducted on 369 test images.

This analysis compared three models using the corresponding independent experimental setup.

| Model | PSNR (dB) ↑ | SSIM ↑ | Mean MAE ↓ |
|---|---:|---:|---:|
| Standard U-Net | **33.5645** | **0.94884** | **0.01189** |
| U-Net + Edge Loss | 33.1809 | 0.94486 | 0.01260 |
| DnCNN | 32.4976 | 0.92415 | 0.01446 |

**Observations:**

- Standard U-Net achieved the highest PSNR and SSIM in this evaluation.
- Edge Loss did not improve the reported metrics under the tested configuration.
- DnCNN demonstrated noise reduction, although some smoothing of fine image details was observed.

A separate instructional experiment also reported a PSNR comparison of 29.92 for Standard U-Net and 30.84 for Noise-Aware U-Net. This result is retained separately rather than merged with the other evaluations.

**Research reporting note:** The three result groups above are not directly comparable. They use different experimental configurations and are reported separately to preserve the integrity of the analysis.

## Evaluation Metrics

The project uses multiple metrics to assess reconstruction quality and structural preservation.

| Metric | Purpose | Preferred direction |
|---|---|---|
| PSNR | Measures reconstruction quality based on pixel-level error | Higher |
| SSIM | Measures structural similarity between predicted and ground-truth images | Higher |
| Edge Error | Measures differences in image gradients | Lower |
| Dice Coefficient | Measures overlap between thresholded foreground masks | Higher |
| MAE | Measures average absolute pixel-level error | Lower |

No single metric fully captures microscopy image quality. Numerical results are therefore complemented by visual comparisons of noisy inputs, ground-truth images, denoised predictions and zoomed nuclear regions.

The Dice coefficient is used as an additional structural evaluation metric; the project is not a segmentation benchmark.

## Visual Analysis

The research notebooks include visual comparisons of:

- Noisy microscopy inputs.
- Ground-truth images.
- Standard U-Net predictions.
- Edge-aware and noise-aware predictions.
- DnCNN outputs.
- Swin-based denoising outputs.
- Zoomed nuclear regions.
- Structural and foreground comparisons.

Visual inspection is particularly important for identifying fine-detail loss, over-smoothing, tile boundaries and brightness inconsistencies that may not be fully reflected in aggregate metrics.

## Repository Structure

The repository is organized to distinguish personal model implementations, collaborative research notebooks and supporting outputs.

```text
Microscopy-Denoising/
│
├── README.md
│
├── notebooks/
│   │
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_unet_model.ipynb
│   ├── 03_unet_model_E3_E4.ipynb
│   ├── 05_dncnn_model.ipynb
│   ├── 06_results_analysis.ipynb
│   │
│   └── Teammates_Notebooks/
│       ├── README.md
│       ├── Arindam_Samadder/
│       │   └── original_notebook.ipynb
│       │
│       └── Abinash_Mallick/
│           └── original_notebook.ipynb
│
├── outputs/
│   ├── splits/
│   └── evaluation/
│
├── results/
│   └── figures/
│
├── requirements.txt
└── .gitignore
```

*The structure above is the proposed organization. Actual filenames and folders may differ as the repository is updated.*

### Notebook Documentation

The notebooks document different stages of the collaborative research:

- Data exploration and preprocessing.
- Model architecture implementation.
- Training and validation.
- Noise-aware and transformer-based experiments.
- Independent test-set evaluation.
- Quantitative and qualitative result analysis.

Original notebook authorship is retained in the collaborative notebooks directory.

## Running the Project

The experiments were developed using Python, PyTorch and Jupyter Notebook, with GPU acceleration where available.

General execution workflow:

1. Clone or download the repository.
2. Create a Python environment.
3. Install the required dependencies.
4. Download the AI4Life MDC25 dataset.
5. Extract the dataset and configure the notebook data paths.
6. Open the relevant notebooks in Jupyter or Google Colab.
7. Execute preprocessing, training and evaluation cells in the appropriate order.

Before reproducing the experiments, check:

- Dataset version and location.
- Python and PyTorch versions.
- CUDA and GPU compatibility.
- Random seeds and dataset splits.
- Normalization settings.
- Saved model checkpoint paths.

Exact reproduction requires matching the original experimental configuration.

## Individual Contributions

**Suyash Jaiswal — B.Tech. Computer Science & Engineering (Data Science), Haldia Institute of Technology**

Contributed to model development and experimental evaluation, including:

- Implementation and experimentation with standard U-Net.
- Investigation of edge-aware U-Net training using an additional edge loss.
- Implementation and evaluation of DnCNN.
- Independent test-set comparison across three denoising models.
- Quantitative evaluation using PSNR, SSIM and MAE.
- Comparative analysis and documentation of experimental findings.

## Research Team

**Autumn 2026 Research Internship**  
IDEAS – Institute of Data Engineering, Analytics and Science Foundation, Indian Statistical Institute (ISI), Kolkata.

The project was conducted collaboratively by three research interns under the guidance of a project mentor.

| Research Intern | Academic Background |
|---|---|
| Suyash Jaiswal | B.Tech. CSE (Data Science), Haldia Institute of Technology |
| Abinash Mallick | M.Sc. Data Science, Symbiosis Institute of Geoinformatics |
| Arindam Samadder | Master of Computer Applications, Techno India University |

**Project Mentor**

Mr. Aditya Shankar Pal  
PhD Scholar, Indian Statistical Institute, Kolkata.
LinkedIn-https://www.linkedin.com/in/aditya-shankar-pal-133a74161/

## Limitations and Future Work

### Current Limitations

- The large-image hold-out evaluation contains only 20 image pairs.
- Different experiments use different normalization procedures and data splits.
- Tiled inference can introduce visible seams and brightness inconsistencies.
- Fine nuclear textures may be lost during reconstruction.
- The transformer-based and noise-aware architectures require further investigation.
- Quantitative improvements do not necessarily guarantee better preservation of biological structures.

### Future Directions

- Evaluate models on larger and independent microscopy datasets.
- Improve tiled inference and overlapping-patch blending.
- Investigate generalization across different imaging conditions.
- Explore additional noise-aware and transformer-based architectures.
- Improve structural and texture preservation.
- Investigate downstream biological applications of denoised images.

## Acknowledgements

We sincerely thank **IDEAS – Institute of Data Engineering, Analytics and Science Foundation, Indian Statistical Institute (ISI), Kolkata**, for providing the research internship opportunity and research environment.

We are grateful to our project mentor, **Mr. Aditya Shankar Pal**, for his guidance, technical insights and support throughout the project.

We also acknowledge the organizers of the AI4Life MDC25 Grand Challenge for providing the microscopy denoising benchmark and dataset.

## References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
2. Zhang, K., Zuo, W., Chen, Y., Meng, D., & Zhang, L. (2017). Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising. IEEE Transactions on Image Processing.
3. Liang, J., et al. (2021). SwinIR: Image Restoration Using Swin Transformer. ICCVW.
4. Perez, E., et al. (2018). FiLM: Visual Reasoning with a General Conditioning Layer. AAAI.
5. Immerkær, J. (1996). Fast Noise Variance Estimation. Computer Vision and Image Understanding.
6. AI4Life Microscopy Supervised Denoising Challenge 2025: [2D Nuclei Task](https://ai4life-mdc25.grand-challenge.org/).
7. AI4Life-MDC25-Nuclei Dataset: [Zenodo](https://zenodo.org/records/15624741).

---

**Project Status:** Research and Experimental Documentation

*This repository documents the collaborative research, individual model implementations and experimental evaluations conducted during the Autumn 2026 research internship.*
