# Image Super-Resolution with GAN

## Overview

This project implements a Super-Resolution Generative Adversarial Network (SRGAN) using PyTorch for single-image super-resolution.

The generator reconstructs high-resolution images from low-resolution inputs using residual learning and sub-pixel convolution. A discriminator and a pretrained VGG-19 feature extractor provide adversarial and perceptual training objectives.

Four experimental configurations are evaluated to investigate:

- Image super-resolution at 2x, 3x, and 4x scaling factors.
- Generator pretraining with pixel-wise mean squared error.
- The balance between perceptual and adversarial losses.
- Reconstruction fidelity and perceptual image quality.

The models are evaluated using Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index (SSIM), and qualitative image comparisons.

## Dataset

The project uses DIV2K for training and validation, together with four commonly used super-resolution benchmark datasets.

| Dataset | Images | Purpose |
|---|---:|---|
| DIV2K Training | 800 | Training |
| DIV2K Validation | 100 | Evaluation |
| Set5 | 5 | Benchmark |
| Set14 | 14 | Benchmark |
| B100 | 100 | Benchmark |
| Urban100 | 100 | Benchmark |

### Dataset Sources

- [DIV2K Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- [Super-Resolution Benchmark Datasets](https://github.com/jbhuang0604/SelfExSR)

The 4x experiments use the provided bicubic-downsampled low-resolution images paired with their high-resolution counterparts.

For the 2x and 3x experiments, low-resolution images are generated from high-resolution images using bicubic interpolation.

### Data Preprocessing

- Match low-resolution and high-resolution image pairs.
- Convert images to RGB format.
- Normalize pixel values to the range [0, 1].
- Extract aligned low-resolution and high-resolution patches.
- Apply random horizontal and vertical flipping.
- Use 96 × 96 high-resolution training patches.

The corresponding low-resolution patch dimensions depend on the scaling factor.

| Scaling Factor | LR Patch | HR Patch |
|---|---|---|
| 2x | 48 × 48 | 96 × 96 |
| 3x | 32 × 32 | 96 × 96 |
| 4x | 24 × 24 | 96 × 96 |

## Model Architecture

The model consists of a generator, a discriminator, and a frozen VGG-19 feature extractor.

### Generator

The generator follows an SRGAN-style residual architecture.

```text
Low-Resolution RGB Image
           |
           v
    Conv 9x9 + PReLU
           |
           v
   16 Residual Blocks
           |
           v
     Conv 3x3 + BN
           |
    Global Skip Connection
           |
           v
  PixelShuffle Upsampling
           |
           v
      Conv 9x9 + Tanh
           |
           v
High-Resolution RGB Image
```

Each residual block contains:

- Two 3 × 3 convolutional layers
- Batch normalization
- PReLU activation
- Identity skip connection

The main feature extraction layers use 64 channels.

The upsampling module is configured according to the desired scaling factor:

| Scaling Factor | Upsampling Configuration |
|---|---|
| 2x | One PixelShuffle layer with factor 2 |
| 3x | One PixelShuffle layer with factor 3 |
| 4x | Two consecutive PixelShuffle layers with factor 2 |

The final output is transformed to the range [0, 1].

### Discriminator

The discriminator distinguishes generated high-resolution patches from real high-resolution patches.

Its architecture includes:

- Eight convolutional layers
- Progressive channel expansion from 64 to 512
- Strided convolution for spatial downsampling
- Batch normalization
- LeakyReLU activation
- Fully connected classification layers

The discriminator produces a single real-valued logit and is optimized using binary cross-entropy with logits.

### Perceptual Feature Extractor

An ImageNet-pretrained VGG-19 network extracts intermediate visual representations from generated and ground-truth images.

Features are obtained from the `relu3_4` layer.

The VGG-19 parameters remain frozen throughout training, while gradients propagate through the generated image to the generator.

## Loss Functions

### Perceptual Content Loss

The perceptual loss measures the mean squared difference between VGG-19 feature representations:

$$
L_{content} =
\frac{1}{N}
\left\|
\phi(I_{SR})-\phi(I_{HR})
\right\|_2^2
$$

where:

- \(I_{SR}\) is the generated super-resolution image.
- \(I_{HR}\) is the ground-truth high-resolution image.
- \(\phi\) represents the frozen VGG-19 feature extractor.
- \(N\) is the number of feature elements.

### Adversarial Loss

The generator is encouraged to produce images that the discriminator classifies as real.

The adversarial objective uses binary cross-entropy with logits.

### Combined Generator Loss

During adversarial training, the generator minimizes:

$$
L_G = L_{content} + 0.001L_{adversarial}
$$

### Generator Pretraining

An additional experiment initializes the generator through eight epochs of pixel-wise MSE training:

$$
L_{MSE} =
\frac{1}{N}
\left\|I_{SR}-I_{HR}\right\|_2^2
$$

The remaining 92 epochs use the combined perceptual and adversarial objective.

This configuration maintains the same total training budget of 100 epochs.

## Implementation

- SRGAN-style generator and discriminator
- Residual feature learning
- PixelShuffle-based upsampling
- VGG-19 perceptual feature extraction
- Adversarial optimization
- Generator pretraining using pixel-wise MSE
- Paired image patch extraction
- Random geometric augmentation
- BF16 mixed-precision training
- Checkpoint saving and training resumption
- Overlapping tiled inference
- Luminance-based PSNR and SSIM evaluation
- Per-image and dataset-level metric reporting
- Qualitative reconstruction comparisons

## Experimental Setup

All four configurations are trained using a shared optimization setup.

| Parameter | Value |
|---|---|
| Epochs | 100 per configuration |
| Batch size | 16 |
| HR patch size | 96 × 96 |
| Optimizer | Adam |
| Generator learning rate | 0.0001 |
| Discriminator learning rate | 0.0001 |
| Adversarial loss weight | 0.001 |
| VGG feature layer | relu3_4 |
| Residual blocks | 16 |
| Random seed | 7 |
| Training precision | BF16 mixed precision |
| Hardware | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.8.0 + CUDA 12.8 |
| Platform | RunPod |

### Experimental Configurations

| Configuration | Scale | MSE Pretraining | GAN Training | Total Epochs |
|---|---:|---:|---:|---:|
| x4 Baseline | 4x | 0 | 100 | 100 |
| x2 | 2x | 0 | 100 | 100 |
| x3 | 3x | 0 | 100 | 100 |
| x4 Pretrained | 4x | 8 | 92 | 100 |

All experiments start with randomly initialized generators.

The pretrained configuration refers to task-specific MSE warm-up rather than initialization from an externally pretrained super-resolution model.

## Evaluation Metrics

### Peak Signal-to-Noise Ratio

PSNR measures pixel-level reconstruction fidelity.

$$
PSNR =
10\log_{10}
\left(
\frac{255^2}{MSE}
\right)
$$

Higher PSNR generally indicates lower pixel-wise reconstruction error.

### Structural Similarity Index

SSIM evaluates image similarity based on luminance, contrast, and structural information.

Higher SSIM indicates greater structural similarity between reconstructed and ground-truth images.

### Evaluation Protocol

- Convert RGB images to the BT.601 luminance channel.
- Crop image boundaries by the corresponding scaling factor.
- Calculate PSNR using a pixel range of 255.
- Calculate Gaussian-weighted SSIM with an 11 × 11 window and sigma of 1.5.
- Average individual image scores within each dataset.

Full-resolution inference uses overlapping tiles to reduce GPU memory requirements.

The overlap provides additional spatial context around tile boundaries and helps reduce boundary artifacts.

## Experimental Results

### Effect of Scaling Factor

The following results are obtained on the 100-image DIV2K validation dataset.

| Scaling Factor | PSNR (dB) | SSIM |
|---|---:|---:|
| 2x | 30.5413 | 0.9058 |
| 3x | 27.3439 | 0.8048 |
| 4x | 26.7938 | 0.7628 |

Reconstruction fidelity decreases as the scaling factor increases.

Larger scaling factors require the model to reconstruct more missing spatial information from the available low-resolution input.

The 2x and 3x experiments use programmatically generated bicubic inputs, while the 4x experiment uses the provided low-resolution image pairs. Differences in downsampling implementation may therefore also influence the comparison.

### Effect of Generator Pretraining

The 4x baseline and MSE-pretrained configurations are evaluated across five datasets.

#### PSNR Comparison

| Dataset | Baseline | Pretrained | Difference |
|---|---:|---:|---:|
| DIV2K Validation | 26.7938 | 27.2594 | +0.4656 |
| Set5 | 27.4970 | 27.2403 | -0.2568 |
| Set14 | 25.3415 | 25.5742 | +0.2326 |
| B100 | 25.2287 | 25.4434 | +0.2147 |
| Urban100 | 22.9084 | 23.0896 | +0.1812 |

#### SSIM Comparison

| Dataset | Baseline | Pretrained |
|---|---:|---:|
| DIV2K Validation | 0.7628 | 0.7747 |
| Set5 | 0.8068 | 0.8215 |
| Set14 | 0.6985 | 0.7119 |
| B100 | 0.6617 | 0.6702 |
| Urban100 | 0.6638 | 0.6749 |

Generator pretraining improves SSIM across all five evaluation datasets and improves PSNR on four of the five datasets.

On DIV2K validation, pretraining increases PSNR by approximately 0.47 dB.

Set5 exhibits a different pattern: SSIM improves while PSNR decreases slightly.

This result illustrates that pixel-level reconstruction fidelity and structural similarity do not necessarily improve together.

### Adversarial and Perceptual Loss Balance

The following table summarizes the average loss components over the final ten training epochs.

| Configuration | Discriminator Loss | Content Loss | Adversarial Loss | Weighted Adversarial Share |
|---|---:|---:|---:|---:|
| x4 Baseline | 0.0076 | 6.579 | 17.05 | 0.258% |
| x4 Pretrained | 0.0105 | 6.561 | 16.75 | 0.255% |
| x2 | 0.0471 | 3.071 | 10.75 | 0.349% |
| x3 | 0.0245 | 5.900 | 17.20 | 0.291% |

The weighted adversarial term accounts for less than 0.4% of the numerical generator objective in all four configurations.

The discriminator losses are also relatively low, suggesting that the discriminator can distinguish real and generated patches effectively.

These observations motivate further investigation of the adversarial loss weight and generator-discriminator training balance.

However, the numerical magnitude of a loss component does not directly establish its contribution to parameter gradients or perceptual image quality.

## Qualitative Results

### Set5 Reconstruction Comparison

![Set5 Reconstruction Comparison](results/analysis/set5_grid.png)

### Local Detail Comparison

![Super-Resolution Detail Comparison](results/analysis/set5_zoom.png)

### Individual Reconstruction Example

The following example compares bicubic interpolation, SRGAN reconstruction, and the ground-truth high-resolution image.

![Butterfly Super-Resolution](results/x4_pretrained/Set5/butterfly_comparison.png)

The panel order is:

```text
Bicubic Interpolation | SRGAN | Ground Truth
```

Qualitative evaluation complements PSNR and SSIM by examining:

- Edge sharpness
- Texture reconstruction
- Fine spatial details
- Color consistency
- Reconstruction artifacts

Adversarial and perceptual objectives may produce visually different results from pixel-wise reconstruction objectives, even when conventional image quality metrics are similar.

## Key Findings

- Reconstruction becomes more challenging as the scaling factor increases.
- MSE-based generator pretraining improves structural similarity across all five evaluation datasets.
- Pretraining improves PSNR on four of the five datasets.
- PSNR and SSIM capture different aspects of reconstruction quality.
- Perceptual content loss dominates the numerical generator objective under the selected loss weighting.
- Quantitative metrics and qualitative image comparisons provide complementary information about super-resolution performance.

## Repository Structure

```text
Image-Super-Resolution-with-GAN/
├── image_super_resolution.ipynb
├── hw7.py
├── analysis.py
├── run.sh
├── requirements.txt
├── results/
│   ├── config.json
│   ├── metrics.csv
│   ├── x2_training.csv
│   ├── x2_per_image.csv
│   ├── x3_training.csv
│   ├── x3_per_image.csv
│   ├── x4_baseline_training.csv
│   ├── x4_baseline_per_image.csv
│   ├── x4_pretrained_training.csv
│   ├── x4_pretrained_per_image.csv
│   ├── x4_baseline/
│   │   └── Set5/
│   ├── x4_pretrained/
│   │   └── Set5/
│   └── analysis/
│       ├── loss_balance.csv
│       ├── set5_color_stats.csv
│       ├── set5_grid.png
│       └── set5_zoom.png
└── README.md
```

### Main Components

- `image_super_resolution.ipynb`: Notebook-based experimental workflow with recorded execution outputs.
- `hw7.py`: Standalone implementation of dataset preparation, model architecture, training, inference, evaluation, and result exporting.
- `analysis.py`: Additional quantitative analysis and reconstruction visualization.
- `run.sh`: Shell script for installing dependencies and launching the training pipeline.
- `requirements.txt`: Python dependencies.
- `results/`: Recorded experimental metrics, training histories, and reconstructed images.

Datasets and trained model checkpoints are not included in this repository.

## Requirements

- Python 3
- PyTorch
- torchvision
- NumPy
- OpenCV
- scikit-image
- Matplotlib
- Pillow
- CUDA-compatible GPU

Install the required packages:

```bash
pip install -r requirements.txt
```

A CUDA-enabled PyTorch installation compatible with the available GPU is required.

The original experiments were conducted using PyTorch 2.8.0 with CUDA 12.8 on an NVIDIA RTX 4090.

## Usage

### 1. Prepare the Datasets

Download or prepare the following five dataset archives:

```text
DIV2K_train_HR.zip
DIV2K_train_LR_bicubic_X4.zip
DIV2K_valid_HR.zip
DIV2K_valid_LR_bicubic_X4.zip
benchmark.zip
```

The benchmark archive should contain Set5, Set14, B100, and Urban100 with their corresponding high-resolution and 4x bicubic low-resolution images.

The archives can be placed in a common directory or its subdirectories.

The training script recursively searches the specified directory for the required archives and extracts them automatically.

### 2. Run the Notebook

Open `image_super_resolution.ipynb` in a GPU-enabled Jupyter environment.

Configure the workspace paths according to the execution environment and run the notebook cells.

### 3. Run from the Command Line

Alternatively, execute the provided shell script:

```bash
bash run.sh /workspace
```

Replace `/workspace` with the directory containing the dataset archives.

The training script can also be launched directly:

```bash
python hw7.py /workspace
```

The pipeline automatically:

1. Extracts and validates the dataset archives.
2. Prepares aligned image pairs.
3. Initializes the generator, discriminator, and VGG-19 feature extractor.
4. Trains all four experimental configurations.
5. Saves checkpoints after each epoch.
6. Evaluates the trained models.
7. Generates reconstruction comparisons.
8. Exports the results into `result.zip`.

Existing checkpoints can be used to resume interrupted training.

### 4. Analyze the Results

Run the additional analysis script after training:

```bash
python analysis.py
```

The recorded experimental results are available in the `results/` directory.

## Generated Outputs

The experimental pipeline generates:

- Model checkpoints
- Per-epoch generator and discriminator losses
- Perceptual and adversarial loss histories
- Training runtime and GPU memory records
- Per-image PSNR and SSIM scores
- Dataset-level evaluation metrics
- Super-resolution images
- Bicubic and ground-truth comparisons
- Loss balance analysis
- Color statistics
- Experiment configuration files
- Compressed result archives

## Limitations

- Each configuration is trained once using a fixed random seed.
- The 100-epoch training budget may not represent full model convergence.
- Generator pretraining and adversarial training durations are not independently varied.
- The 2x and 3x low-resolution inputs are generated using OpenCV bicubic interpolation, which may differ from the provided 4x bicubic degradation process.
- Only the 4x configurations are evaluated on all four external benchmark datasets.
- PSNR and SSIM do not fully capture perceptual realism.
- No learned perceptual evaluation metric, such as LPIPS, is included.
- The adversarial loss weight is fixed rather than systematically optimized.
- The experiments focus on bicubic degradation rather than real-world image degradation.

The project is intended to investigate foundational GAN-based super-resolution methods rather than achieve state-of-the-art benchmark performance.

## Technologies

Python · PyTorch · GAN · SRGAN · VGG-19 · PixelShuffle · Residual Networks · Computer Vision · Image Super-Resolution · CUDA · RunPod

## References and Acknowledgments

This project was developed as part of a deep learning course using SRGAN-related reference materials.

- Ledig et al. [Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network](https://arxiv.org/abs/1609.04802). CVPR 2017.
- Shi et al. [Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network](https://arxiv.org/abs/1609.05158). CVPR 2016.
- Simonyan and Zisserman. [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556). ICLR 2015.
- [DIV2K Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- [SRGAN-PyTorch Reference Implementation](https://github.com/Lornatang/SRGAN-PyTorch)

