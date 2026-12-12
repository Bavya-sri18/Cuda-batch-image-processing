#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
} while(0)

__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* gray,
    int width, int height, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    int rgb = idx * channels;

    unsigned char r = input[rgb];
    unsigned char g = input[rgb + 1];
    unsigned char b = input[rgb + 2];

    gray[idx] = (unsigned char)(0.299f*r + 0.587f*g + 0.114f*b);
}

__global__ void gaussianKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int kernel[3][3] = {
        {1,2,1},
        {2,4,2},
        {1,2,1}
    };

    int sum = 0;
    int weight = 0;

    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int px = min(max(x+kx,0),width-1);
            int py = min(max(y+ky,0),height-1);

            sum += input[py*width+px] * kernel[ky+1][kx+1];
            weight += kernel[ky+1][kx+1];
        }
    }

    output[y*width+x] = sum / weight;
}

__global__ void sobelKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int gx[3][3] = {
        {-1,0,1},
        {-2,0,2},
        {-1,0,1}
    };

    const int gy[3][3] = {
        {-1,-2,-1},
        {0,0,0},
        {1,2,1}
    };

    int sx = 0, sy = 0;

    for (int ky=-1; ky<=1; ky++) {
        for (int kx=-1; kx<=1; kx++) {
            int px = min(max(x+kx,0),width-1);
            int py = min(max(y+ky,0),height-1);
            int value = input[py*width+px];

            sx += value * gx[ky+1][kx+1];
            sy += value * gy[ky+1][kx+1];
        }
    }

    int magnitude = abs(sx) + abs(sy);
    output[y*width+x] = (unsigned char)min(magnitude,255);
}

int main(int argc, char** argv)
{
    std::string inputDir = "/content/dataset/BSD100_HR";
    std::string outputDir = "/content/processed";

    if (argc >= 2) inputDir = argv[1];
    if (argc >= 3) outputDir = argv[2];

    fs::create_directories(outputDir);

    std::vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file() &&
            entry.path().extension() == ".png") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    std::cout << "CUDA Batch Image Processing Project\n";
    std::cout << "GPU: ";
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    std::cout << prop.name << "\n";
    std::cout << "Images found: " << files.size() << "\n";

    int processed = 0;

    auto totalStart = std::chrono::high_resolution_clock::now();

    for (const auto& file : files) {
        int width, height, channels;

        unsigned char* image = stbi_load(
            file.string().c_str(),
            &width, &height, &channels, 3);

        if (!image) {
            std::cerr << "Could not load " << file << "\n";
            continue;
        }

        channels = 3;
        size_t pixels = (size_t)width * height;

        unsigned char *d_input, *d_gray, *d_blur, *d_edges;

        CUDA_CHECK(cudaMalloc(&d_input,pixels*3));
        CUDA_CHECK(cudaMalloc(&d_gray,pixels));
        CUDA_CHECK(cudaMalloc(&d_blur,pixels));
        CUDA_CHECK(cudaMalloc(&d_edges,pixels));

        CUDA_CHECK(cudaMemcpy(
            d_input,image,pixels*3,cudaMemcpyHostToDevice));

        dim3 block(16,16);
        dim3 grid((width+15)/16,(height+15)/16);

        grayscaleKernel<<<grid,block>>>(
            d_input,d_gray,width,height,3);

        gaussianKernel<<<grid,block>>>(
            d_gray,d_blur,width,height);

        sobelKernel<<<grid,block>>>(
            d_blur,d_edges,width,height);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<unsigned char> gray(pixels);
        std::vector<unsigned char> blur(pixels);
        std::vector<unsigned char> edges(pixels);

        CUDA_CHECK(cudaMemcpy(
            gray.data(),d_gray,pixels,cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            blur.data(),d_blur,pixels,cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            edges.data(),d_edges,pixels,cudaMemcpyDeviceToHost));

        std::string name = file.stem().string();

        stbi_write_png(
            (outputDir+"/"+name+"_gray.png").c_str(),
            width,height,1,gray.data(),width);

        stbi_write_png(
            (outputDir+"/"+name+"_blur.png").c_str(),
            width,height,1,blur.data(),width);

        stbi_write_png(
            (outputDir+"/"+name+"_sobel.png").c_str(),
            width,height,1,edges.data(),width);

        cudaFree(d_input);
        cudaFree(d_gray);
        cudaFree(d_blur);
        cudaFree(d_edges);
        stbi_image_free(image);

        processed++;

        if (processed % 10 == 0)
            std::cout << "Processed " << processed
                      << " images\n";
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    auto totalEnd = std::chrono::high_resolution_clock::now();

    double elapsed =
        std::chrono::duration<double>(totalEnd-totalStart).count();

    std::cout << "\nSuccessfully processed: "
              << processed << " images\n";
    std::cout << "Generated outputs: "
              << processed*3 << "\n";
    std::cout << "Total execution time: "
              << elapsed << " seconds\n";
    std::cout << "Output folder: " << outputDir << "\n";

    return 0;
}
