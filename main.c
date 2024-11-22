#include <stdio.h>

#include <time.h>

#define nn_core
#include "nn.h"

float data[] = {
  0, 0, 0, 0,
  0, 0, 1, 0,
  0, 1, 0, 0,
  0, 1, 1, 1,
  1, 0, 0, 1,
  1, 0, 1, 1,
  1, 1, 0, 1,
  1, 1, 1, 0,
};
int main(void)
{
  int stride =4;
  int n = sizeof(data)/sizeof(data[0])/stride;

  Mat in = {.cols = 3, .rows = n, .stride = stride, .s = data};
  Mat out = {.cols = 1, .rows = n, .stride = stride, .s = data + 3};

  srand(69);
  float rate = 0.3f; 
  int arch[] = {3, 8, 1};
  nNet nn = nnAlloc(arch, sizeof(arch)/sizeof(arch[0]));
  nNet ng = nnAlloc(arch, sizeof(arch)/sizeof(arch[0]));
  nnRand(nn);
  
  printf("Epoch %d, Cost: %f\n", 0, nnCost(nn, in, out));
  for (int i=0;i<100*1000;i++) {
    nnBackprop(nn, ng, in, out);
    nnLearn(nn, ng, rate); 
  }

  printf("Epoch %d, Cost: %f\n", 1, nnCost(nn, in, out));

  for (int i =0; i<2;i++) {
    for (int j=0;j<2;j++) {
      for (int k=0;k<2;k++) {
        mat_at(nnInput(nn), 0, 0) = i;
        mat_at(nnInput(nn), 0, 1) = j;
        mat_at(nnInput(nn), 0, 2) = k;
        nnForward(nn);
        printf("%d + %d * %d = %f\n", i, j, k, mat_at(nnOutput(nn), 0, 0));
      }
    }
  }
  return 0;
}
