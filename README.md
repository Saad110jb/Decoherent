# Generative AI Assignment #4: Denoising Diffusion Probabilistic Models (DDPM)

**Authors:** 22F-3411 (Muhammad  Saad)

## Overview
This repository contains a complete PyTorch implementation of a **Denoising Diffusion Probabilistic Model (DDPM)**. The project is designed to generate high-quality images by learning to reverse a Markovian diffusion process. It includes everything from automated dataset downloading (CelebA-HQ, FFHQ, WikiArt) and custom data loading to training a U-Net architecture from scratch, evaluating the results quantitatively (using PSNR), and deploying the model through an interactive **Gradio** web interface.

## Key Features
*   **Automated Dataset Handling:** Integrated Kaggle API scripts to seamlessly download and extract large-scale image datasets like CelebA-HQ (256x256), FFHQ, and WikiArt without manual intervention.
*   **Forward & Reverse Diffusion:** 
    *   *Forward Process:* Systematically adds Gaussian noise to input images over a series of timesteps using a linear beta schedule.
    *   *Reverse Process:* A trained model learns to denoise the images step-by-step to recover the original data distribution.
*   **U-Net Architecture:** A custom PyTorch `SimpleUNet` model with:
    *   Sinusoidal Position Embeddings for timestep awareness.
    *   Residual blocks (`Block`) with Time-MLP integration and Batch Normalization.
    *   Downsampling (Max Pooling) and Upsampling (ConvTranspose2d) layers with skip connections.
*   **Optimized Training Loop:** Utilizes `AdamW` optimizer and PyTorch Automatic Mixed Precision (AMP) via `GradScaler` to accelerate training and reduce memory consumption on GPUs.
*   **Visual & Quantitative Evaluation:**
    *   Generates side-by-side grids visualizing both the forward diffusion (adding noise) and reverse diffusion (denoising) processes.
    *   Calculates **Peak Signal-to-Noise Ratio (PSNR)** to quantitatively evaluate reconstruction quality.
*   **Interactive Gradio Web UI:** A built-in user interface to easily visualize the diffusion steps and generate new images directly from the browser, making it perfect for portfolio showcases or Medium blog posts.

## Project Structure
The code is contained entirely within the provided Jupyter Notebook: `22F_3411&22F_3242(A_4)pynb.ipynb`.

The notebook is divided into the following logical sections:
1.  **Setup & Data Acquisition:** Environment setup, Kaggle authentication, and dataset downloading.
2.  **Hyperparameters & Device Configuration:** Setup for learning rate, batch size, timesteps ($T=300$), and CUDA/CPU device mapping.
3.  **Diffusion Helpers:** Mathematical functions for computing $\alpha$, $\beta$, cumulative products, and applying forward noise.
4.  **U-Net Architecture:** Definition of the neural network used for noise prediction.
5.  **Data Loading Pipeline:** A robust `MultiDataset` class capable of recursively scanning directories and loading/transforming images.
6.  **Training Loop:** The core loop predicting noise with MSE loss, updating weights, and generating sample grids every few epochs.
7.  **Evaluation & Visualization:** PSNR metric computation and step-by-step diffusion plotting.
8.  **Gradio Deployment:** Launching a public web application for interactive model testing.

## Dependencies
To run this notebook, you will need the following Python libraries installed:
*   `torch`, `torchvision`, `torchaudio`
*   `numpy`
*   `matplotlib`
*   `Pillow` (PIL)
*   `tqdm`
*   `kaggle`
*   `gradio`

*Note: The notebook is optimized for Google Colab with GPU acceleration (T4).*

## How to Run
1.  **Open the Notebook:** Open `22F_3411(A_4)pynb.ipynb` in Google Colab or your local Jupyter environment.
2.  **Kaggle API:** Ensure you provide your own Kaggle API token in the first cell if you wish to download the datasets automatically.
3.  **Execute Cells:** Run the cells sequentially. The first cell will prepare the `dataset/` directory.
4.  **Training:** The training cell will automatically begin processing the images. You can adjust the `EPOCHS` and `BATCH_SIZE` variables in the Hyperparameters section depending on your hardware limits.
5.  **Launch UI:** Run the final cell to launch the Gradio interface. A public URL will be generated that you can use to interact with your trained DDPM.

## References & Inspiration
This implementation serves as the practical component for Assignment #4, exploring state-of-the-art Generative AI techniques, moving beyond standard GAN architectures (like DCGAN, WGAN-GP, Pix2Pix, and CycleGAN) into the domain of Diffusion Models.
