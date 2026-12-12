#!/bin/bash
set -e

echo "Compiling CUDA Batch Image Processing..."
nvcc -O2 -std=c++17 batch_image_processing.cu -o batch_image_processing

echo "Running image processing..."
./batch_image_processing

echo "Project execution completed."
