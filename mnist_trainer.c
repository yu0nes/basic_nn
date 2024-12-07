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
  const char *labelsfile = "./mnist/labels.idx1-ubyte";
  uint8_t *labels = NULL;
  int num_labels;
  read_mnist_labels(labelsfile, &labels, &num_labels);
  printf("Number of labels: %d\n", num_labels);


  const char *filename = "./mnist/train-images.idx3-ubyte";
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

  FILE *file = fopen("mnistnn" ,"wb+"); 
  double t0, t1;

  Mat in = {.cols = cols*rows, .rows = num_images, .stride = rows*cols, .s = fimages};
  Mat out = {.cols = 10, .rows = num_labels, .stride = 10, .s = flabels};
  Mat combined = combineCols(in, out); 
  srand(time(0));

  size_t arch[] = {rows*cols, 64, 64, 10};
  int l = sizeof(arch)/sizeof(arch[0]);
  nNet nn = nnAlloc(arch, l);
  nNet ng = nnAlloc(arch, l);
  nNet v = nnAlloc(arch, l);
  nNet m = nnAlloc(arch, l);
  nnRand(nn, arch);
  nnNull(v);
  nnNull(m);

  double cost;
  getT(&t0);
  int niter = 2000; 
  double rate = 0.01f, b1 =0.7f, b2=0.8f, eps = 1e-8;
  for (int i=0;i<niter;i++) {
    nnStocBackprop(nn, ng, in, out, combined, i, &cost);
    //nnLearn(nn, ng, rate); 
    
    nnAdamLearn(nn, ng, v, m, b1, b2, rate, eps);
    if (i%10 == 0) {
      printf("Epoch %d, Cost: %f\n", i, cost);
    }
  }
  getT(&t1);

  printf("Epoch %d, Cost: %f, took : %fs\n", niter, nnCost(nn, in, out), t1-t0);

  nnSave(nn, arch, l, file);
  
  for (int i = 0 ;i<10;i++) {
    printf("number : %d\n", labels[i]);
    print_image(fimages+(i*rows*cols), rows, cols);
    for (int j=0;j<rows*cols;j++) {
      mat_at(nnInput(nn), 0, j) = *(fimages+(i*rows*cols)+j);
    }
    nnForward(nn);
    int p = 0;
    for (int k =0;k<10;k++) {
      if (mat_at(nnOutput(nn), 0, k)>0.5f) {
        p=k;
      }
    }
    printf("prediction : %d\n", p); 
  }
  fclose(file);
  
  return 0;
}
