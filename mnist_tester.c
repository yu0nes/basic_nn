#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define nn_core
#include "nn.h"

void read_mnist_images(const char *filename, uint8_t **images, int *num_images, int *rows, int *cols) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        perror("Error opening file");
        exit(EXIT_FAILURE);
    }

    uint32_t magic_number;
    fread(&magic_number, sizeof(uint32_t), 1, file);
    magic_number = __builtin_bswap32(magic_number); 
    if (magic_number != 0x00000803) {
        fprintf(stderr, "Invalid magic number: %u\n", magic_number);
        fclose(file);
        exit(EXIT_FAILURE);
    }

    fread(num_images, sizeof(uint32_t), 1, file);
    *num_images = __builtin_bswap32(*num_images);

    fread(rows, sizeof(uint32_t), 1, file);
    *rows = __builtin_bswap32(*rows);

    fread(cols, sizeof(uint32_t), 1, file);
    *cols = __builtin_bswap32(*cols);

    int image_size = (*rows) * (*cols);

    *images = (uint8_t *)malloc((*num_images) * image_size);
    if (!*images) {
        perror("Memory allocation failed");
        fclose(file);
        exit(EXIT_FAILURE);
    }
    fread(*images, sizeof(uint8_t), (*num_images) * image_size, file);
    fclose(file);
}

void print_image(double *image, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%c", image[i * cols + j] > 0.5 ? '#' : '.'); 
        }
        printf("\n");
    }
}


void read_mnist_labels(const char *filename, uint8_t **labels, int *num_labels) {
    FILE *file = fopen(filename, "rb");
    if (!file) {
        perror("Error opening file");
        exit(EXIT_FAILURE);
    }

    // Read magic number
    uint32_t magic_number;
    fread(&magic_number, sizeof(uint32_t), 1, file);
    magic_number = __builtin_bswap32(magic_number); // Convert from big-endian to host-endian
    if (magic_number != 0x00000801) {
        fprintf(stderr, "Invalid magic number: %u\n", magic_number);
        fclose(file);
        exit(EXIT_FAILURE);
    }

    // Read number of labels
    fread(num_labels, sizeof(uint32_t), 1, file);
    *num_labels = __builtin_bswap32(*num_labels);

    // Allocate memory for labels
    *labels = (uint8_t *)malloc(*num_labels);
    if (!*labels) {
        perror("Memory allocation failed");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    // Read labels
    fread(*labels, sizeof(uint8_t), *num_labels, file);

    fclose(file);
}

int main() {
  const char *labelsfile = "./mnist/testdata/labels.idx1-ubyte";
  uint8_t *labels = NULL;
  int num_labels;
  read_mnist_labels(labelsfile, &labels, &num_labels);
  printf("Number of labels: %d\n", num_labels);


  const char *filename = "./mnist/testdata/images.idx3-ubyte";
  uint8_t *images = NULL;
  int num_images, rows, cols;
  read_mnist_images(filename, &images, &num_images, &rows, &cols);
  printf("Number of images: %d\n", num_images);

  double *fimages = malloc(num_images*rows*cols*sizeof(double));
  for (int i=0;i<num_images*rows*cols; i++) {
    fimages[i] = images[i]/255.0f;
  }
  double *flabels = calloc(num_labels*10, sizeof(double));
  for (int i=0;i<num_labels; i++) {
    flabels[i*10+labels[i]] = 1.0f;
  }



  FILE *file = fopen("mnistnn" ,"rb"); 

  nNet nn = nnLoad(file);
  int n = 0;
  while (n!=-1) {
    printf("index between 0 and %d : ", num_labels);
    scanf("%d", &n);
    printf("\nimage no: %d\n", n);
    print_image(fimages+(n*rows*cols), rows, cols);
    for (int j=0;j<rows*cols;j++) {
      mat_at(nnInput(nn), 0, j) = *(fimages+(n*rows*cols)+j);
    }
    nnForward(nn);
    int p = 0;
    float c;
    for (int k =0;k<10;k++) {
      if (mat_at(nnOutput(nn), 0, k)>0.5f) {
        p=k;
        c=mat_at(nnOutput(nn), 0, k) * 100;
      }
    }
    printf("expected : %d, got : %d, confidence : %.2f\%\n", labels[n], p, c); 
  }
  fclose(file);
  return 0;
}
