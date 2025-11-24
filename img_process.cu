// img_process [type of image processing tech] [path to image] [new image name]
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define MAX_ARGS 3

#define TYPE 1
#define INPUT_FILE 2
#define OUTPUT_FILE 3

#define BLUR_RADIUS 25

typedef void (*ImageKernel)(char unsigned *, char unsigned *, int, int, int);

__global__ void image_grayscale_kernel(char unsigned *input,
                                       char unsigned *output, int width,
                                       int height, int channel_count) {
  int x = blockDim.x * blockIdx.x + threadIdx.x;
  int y = blockDim.y * blockIdx.y + threadIdx.y;

  if (x < width && y < height) {
    int current_index = y * width + x;
    int pixel_start = current_index * channel_count;

    float r = input[pixel_start] / 255.f;
    float g = input[pixel_start + 1] / 255.f;
    float b = input[pixel_start + 2] / 255.f;

    float r_gray = 0.3;
    float g_gray = 0.6;
    float b_gray = 0.1;

    float gray_val = r * r_gray + g * g_gray + b * b_gray;

    output[pixel_start] = gray_val * 255.0f;
    output[pixel_start + 1] = gray_val * 255.0f;
    output[pixel_start + 2] = gray_val * 255.0f;

    // alpha should remain the same
    if (channel_count == 4) {
      output[pixel_start + 3] = input[pixel_start + 3];
    }
  }
}

__global__ void image_blur_kernel(char unsigned *input, char unsigned *output,
                                  int width, int height, int channel_count) {
  int x = blockDim.x * blockIdx.x + threadIdx.x;
  int y = blockDim.y * blockIdx.y + threadIdx.y;

  if (x < width && y < height) {
    int current_index = y * width + x;
    int pixel_start = current_index * channel_count;

    int accumulated_r = 0;
    int accumulated_g = 0;
    int accumulated_b = 0;
    int count = 0;

    for (int row = -BLUR_RADIUS; row <= BLUR_RADIUS; ++row) {
      for (int col = -BLUR_RADIUS; col <= BLUR_RADIUS; ++col) {
        int px = x + col;
        int py = y + row;
        if (px < 0 || py < 0 || px >= width || py >= height)
          continue;
        int idx = (py * width + px) * channel_count;

        count += 1;

        accumulated_r += input[idx];
        accumulated_g += input[idx + 1];
        accumulated_b += input[idx + 2];
      }
    }

    if (count == 0)
      count = 1;

    output[pixel_start] = (char unsigned)(accumulated_r / count);
    output[pixel_start + 1] = (char unsigned)(accumulated_g / count);
    output[pixel_start + 2] = (char unsigned)(accumulated_b / count);

    // alpha should remain the same
    if (channel_count == 4) {
      output[pixel_start + 3] = input[pixel_start + 3];
    }
  }
}

__global__ void image_outline_kernel(char unsigned *input,
                                     char unsigned *output, int width,
                                     int height, int channel_count) {
  int x = blockDim.x * blockIdx.x + threadIdx.x;
  int y = blockDim.y * blockIdx.y + threadIdx.y;

  if (x < width && y < height) {
    int current_index = y * width + x;
    int pixel_start = current_index * channel_count;

    int outline_radius = 1;
    float harshness = 1.0;
    float outline_kernel[] = {-harshness, -harshness, -harshness, -harshness, 8,
                              -harshness, -harshness, -harshness, -harshness};

    float sum_r = 0;
    float sum_g = 0;
    float sum_b = 0;

    int kernel_index = 0;
    int pixels_computed = 0;

    for (int row = -outline_radius; row <= outline_radius; ++row) {
      int py = y + row;
      for (int col = -outline_radius; col <= outline_radius; ++col) {

        int px = x + col;

        if (px < 0 || px >= width || py < 0 || py >= height) {
          kernel_index += 1;

          // If the pixel is along the edges, we
          // want it black
          pixels_computed -= 3;
          continue;
        }

        int img_idx = (py * width + px) * channel_count;

        sum_r += outline_kernel[kernel_index] * input[img_idx];
        sum_g += outline_kernel[kernel_index] * input[img_idx + 1];
        sum_b += outline_kernel[kernel_index] * input[img_idx + 2];

        kernel_index += 1;
        pixels_computed += 1;
      }
    }

    if (sum_r > 255) {
      sum_r = 255;
    }
    if (sum_g > 255) {
      sum_g = 255;
    }
    if (sum_b > 255) {
      sum_b = 255;
    }
    if (sum_r < 0) {
      sum_r = 0;
    }
    if (sum_g < 0) {
      sum_g = 0;
    }
    if (sum_b < 0) {
      sum_b = 0;
    }

    if (pixels_computed < 5) {
      sum_r = sum_g = sum_b = 0;
    }

    output[pixel_start] = sum_r;
    output[pixel_start + 1] = sum_g;
    output[pixel_start + 2] = sum_b;

    // alpha should remain the same
    if (channel_count == 4) {
      output[pixel_start + 3] = input[pixel_start + 3];
    }
  }
}

void image_convert(char const *input_file, char const *output_file,
                   ImageKernel kernel) {
  int width = 0;
  int height = 0;
  int channels = 0;
  char unsigned *image = stbi_load(input_file, &width, &height, &channels, 0);
  if (image == NULL) {
    char const *reason = stbi_failure_reason();
    fprintf(stderr, "Unable to load %s. Reason: %s\n", input_file, reason);
    return;
  }

  char unsigned *input_d = NULL;
  char unsigned *output_d = NULL;

  int size = width * height * channels;

  char unsigned *final_output = (char unsigned *)malloc(size);

  cudaMalloc((void **)&input_d, size);
  cudaMalloc((void **)&output_d, size);

  cudaMemcpy(input_d, image, size, cudaMemcpyHostToDevice);

  float pixel_grid_size = 32.f;

  dim3 block(ceilf(width / pixel_grid_size), ceilf(height / pixel_grid_size),
             1);
  dim3 threads(pixel_grid_size, pixel_grid_size, 1);
  kernel<<<block, threads>>>(input_d, output_d, width, height, channels);

  cudaMemcpy(final_output, output_d, size, cudaMemcpyDeviceToHost);

  cudaFree(input_d);
  cudaFree(output_d);

  int success =
      stbi_write_jpg(output_file, width, height, channels, final_output, 90);

  if (success) {
    printf("Written %s successfully\n", output_file);
  } else {
    char const *reason = stbi_failure_reason();
    printf("Unable to write %s [FAILED] because %s\n", output_file, reason);
  }

  stbi_image_free(image);
  free(final_output);
}

void print_help() {
  printf("img_process -[type of image processing tech]");
  printf(" [path to image] [new image name]\n");
  printf("Image processing options:\n");
  printf("-gs (Grayscale)\n");
  printf("-bl (Blur)\n");
  printf("-ol (Outline)\n");
}

int main(int argc, char **argv) {
  if (argc > MAX_ARGS + 1 || argc < MAX_ARGS + 1) {
    fprintf(stderr, "Incorrect number of arguments\n");
    print_help();
    exit(1);
  }

  char const *type_str = argv[TYPE];
  char const *input_str = argv[INPUT_FILE];
  char const *output_str = argv[OUTPUT_FILE];

  if (strcmp(type_str, "-gs") == 0) {
    image_convert(input_str, output_str, image_grayscale_kernel);
  } else if (strcmp(type_str, "-bl") == 0) {
    image_convert(input_str, output_str, image_blur_kernel);
  } else if (strcmp(type_str, "-ol") == 0) {
    image_convert(input_str, output_str, image_outline_kernel);
  } else {
    fprintf(stderr, "Invalid image conversion type passed!\n");
    print_help();
  }

  return 0;
}
