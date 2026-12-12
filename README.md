# CUDA Batch Image Processing

GPU-Accelerated Image Processing Using CUDA C++

## Project Overview

This project implements parallel image processing using NVIDIA CUDA. It processes a batch of images using custom GPU kernels for grayscale conversion, Gaussian blur, and Sobel edge detection.

The project demonstrates how GPU parallelism can accelerate image-processing workloads by assigning image pixels to CUDA threads.

## Objectives

- Implement image-processing operations using CUDA C++.
- Utilize GPU parallel computation for pixel-level processing.
- Process multiple images in a single execution.
- Apply grayscale conversion, Gaussian blur, and Sobel edge detection.
- Save processed images for visual analysis.
- Demonstrate CUDA execution on an NVIDIA GPU.

## Technologies Used

- CUDA C++
- NVIDIA CUDA Toolkit
- NVIDIA GPU
- C++17
- stb_image
- stb_image_write
- Google Colab

## Processing Pipeline

Each input image passes through the following operations:

1. Image loading
2. Grayscale conversion
3. Gaussian blur
4. Sobel edge detection
5. Output image generation

## CUDA Kernels

### 1. Grayscale Conversion

Converts RGB images into grayscale images using weighted RGB intensity values.

Formula:

Gray = 0.299R + 0.587G + 0.114B

### 2. Gaussian Blur

Applies a 3 × 3 Gaussian filter to reduce noise and smooth image details.

The filter uses a weighted neighborhood averaging operation.

### 3. Sobel Edge Detection

Detects edges using horizontal and vertical gradients.

The gradient magnitude is calculated using:

G = |Gx| + |Gy|

The resulting image highlights prominent edges and boundaries.

## Dataset

Dataset: BSD100 High-Resolution Images

Source: https://huggingface.co/datasets/eugenesiow/BSD100

The project was tested using 100 PNG images.

The dataset is downloaded directly into Google Colab to avoid local storage requirements.

## Requirements

- NVIDIA GPU supporting CUDA
- CUDA Toolkit with NVCC
- C++17-compatible compiler
- stb_image.h
- stb_image_write.h

## Compilation

Compile the CUDA program using:

```bash
nvcc -O2 -std=c++17 batch_image_processing.cu -o batch_image_processing
```

## Execution

Run the program with the default dataset and output directories:

```bash
./batch_image_processing
```

Alternatively, specify custom input and output directories:

```bash
./batch_image_processing /path/to/input /path/to/output
```

## Output

For every successfully processed input image, the program generates:

- Grayscale image
- Gaussian blurred image
- Sobel edge-detected image
  
The generated images are saved in the specified output directory.

## Experimental Results

Hardware: NVIDIA Tesla T4

| Metric | Result |
|---|---|
| Dataset images | 100 |
| Successfully processed images | 100 |
| Generated output images | 300 |
| Total execution time | 5.4275 seconds |
| CUDA kernels implemented | 3 |

The reported execution time represents the program's measured end-to-end processing time, including image processing and associated host-device transfers and output operations.

## Project Structure

```text
cuda-batch-image-processing/
├── batch_image_processing.cu
├── stb_image.h
├── stb_image_write.h
├── README.md
├── Makefile
├── run.sh
└── results/
```

## Learning Outcomes

- Understanding CUDA thread and block organization
- Implementing image-processing algorithms as GPU kernels
- Managing host-to-device and device-to-host memory transfers
- Using CUDA memory allocation and synchronization
- Processing multiple images using GPU acceleration
- Understanding practical GPU-based image processing

## Future Improvements

- Implement CUDA streams for overlapping transfers and computation.
- Compare GPU execution against a CPU implementation.
- Measure individual kernel execution times using CUDA events.
- Optimize image processing using shared memory.
- Extend the project with additional filters and image transformations.

## Execution Proof

### GPU Information
<img width="902" height="401" alt="GPU" src="https://github.com/user-attachments/assets/3d4cb8a6-e07b-44e0-ae9a-b0e30bb6fbb7" />

### CUDA Execution
<img width="385" height="420" alt="Execution proof" src="https://github.com/user-attachments/assets/8c7ec7da-93fc-488d-a066-1ee119cdd7fb" />

### Image Processing Results
<img width="1247" height="427" alt="Visual comparison" src="https://github.com/user-attachments/assets/8ea0aace-6c59-4418-b04a-54fde052db7b" />

### Batch Processing
<img width="625" height="122" alt="Output count" src="https://github.com/user-attachments/assets/8705b708-6d1c-4ef7-9546-0f8a0dcd3a99" />

## Author

Bavya Sri B

Third-Year Artificial Intelligence and Data Science Student

## License

This project is intended for educational and academic purposes.
