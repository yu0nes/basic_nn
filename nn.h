#ifndef NN
#define NN
#include <stdlib.h>
#include <stddef.h>
#include <math.h>
#include <assert.h>

#define mat_at(m, i, j) (m).s[(j)+(i)*((m).stride)]
#define nnInput(nn) (nn).acts[0] 
#define nnOutput(nn) (nn).acts[(nn).l] 

typedef struct{
  int rows, cols, stride;
  float *s;
}Mat;
Mat matAlloc(int rows, int cols);
Mat matRow(Mat m, int i);
void printMat(Mat m);
void matSum(Mat dest, Mat a);
void matProd(Mat dest, Mat a, Mat b);
void matFill(Mat m, float x);
void matRand(Mat a);
void matSig(Mat m);
void matCopy(Mat b, Mat a);

typedef struct {
  int l;
  Mat *weights;
  Mat *biases;
  Mat *acts;
}nNet;
nNet nnAlloc(int *layers, int l);
void nnPrint(nNet n);
void nnRand(nNet n);
void nnForward(nNet n);
void nnFinite(nNet nn, nNet ng, float eps, Mat in, Mat out);
void nnBackprop(nNet nn, nNet ng, Mat in, Mat out);
void nnLearn(nNet nn, nNet ng, float r);
void nnNull(nNet nn);
float nnCost(nNet n, Mat in, Mat out);

float sig(float a);

#endif // !NN
#ifdef nn_core

float sig(float a){
  return 1/(1+exp(-a));
}

void matSig(Mat m){
  for (int i = 0; i < m.rows; i++) {
    for (int j = 0; j < m.cols; j++) {
      mat_at(m, i, j) = sig(mat_at(m, i, j));
    }
  }
}
void printMat(Mat m){
  for (int i=0;i<m.rows;i++) {
    for (int j=0;j<m.cols;j++) {
      printf("%f, ", mat_at(m, i, j));
    }
  printf("\n");
  }
}
void matRand(Mat a){
  for (int i=0;i<(a.cols*a.rows);i++) {
    a.s[i] = ((float)rand()/RAND_MAX)*2 -1;
  }
}

Mat matAlloc(int rows, int cols){
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.s = malloc(sizeof(float)*rows*cols);
  return m;
}

void matSum(Mat dest, Mat a){
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (int i=0;i<a.rows;i++) {
    for (int j=0;j<a.cols;j++) {
      mat_at(dest, i,j) += mat_at(a, i,j); 
    }
  }
}
void matProd(Mat dest, Mat a, Mat b){
  
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  for (int i=0;i<dest.rows;i++) {
    for (int j=0;j<dest.cols;j++) {
      for (int k = 0; k < a.cols; k++) {
        mat_at(dest, i, j) += mat_at(a, i, k)*mat_at(b, k, j);
      }
    }
  }
}

void matFill(Mat m, float x){
  for (int i=0;i<m.rows;i++) {
    for (int j=0;j<m.cols;j++) {
      mat_at(m, i, j) = x;
    }
  }
}

void matCopy(Mat b, Mat a){
  assert(a.cols == b.cols);
  assert(a.rows == b.rows);
  for (int i = 0; i < a.rows; i++) {
    for (int j = 0; j < a.cols; j++) {
      mat_at(b, i, j) = mat_at(a, i, j); 
    }
  }
}

Mat matRow(Mat m, int i){
  return (Mat){.rows = 1, 
               .cols = m.cols,
               .stride = m.stride,
               .s = &mat_at(m, i, 0)};
}

nNet nnAlloc(int *layers, int l){
  nNet r_nn;
  r_nn.l = l - 1;
  r_nn.weights = malloc(sizeof(*r_nn.weights)*(r_nn.l));
  r_nn.biases = malloc(sizeof(*r_nn.biases)*(r_nn.l)); 
  r_nn.acts = malloc(sizeof(*r_nn.acts)*(r_nn.l+1));
  
  r_nn.acts[0] = matAlloc(1, layers[0]);
  for (int i = 1; i < l; i++) {
    r_nn.weights[i-1] = matAlloc(r_nn.acts[i-1].cols, layers[i]);
    r_nn.biases[i-1] = matAlloc(1, layers[i]);
    r_nn.acts[i] = matAlloc(1, layers[i]);
  }
  return r_nn;
}

void nnRand(nNet n){
  for (int i = 0; i < n.l; i++) {
    matRand(n.weights[i]);
    matRand(n.biases[i]);
  }
}

void nnPrint(nNet n){
  for (int i = 0; i < n.l; i++) {
    printf("weights %d \n", i);
    printMat(n.weights[i]);
    
    printf("biases %d \n", i);
    printMat(n.biases[i]);
  }
}

void nnNull(nNet nn){
  for (int i = 0; i < nn.l; i++) {
    matFill(nn.weights[i], 0);
    matFill(nn.biases[i], 0);
    matFill(nn.acts[i], 0);
  }
  matFill(nn.acts[nn.l], 0);
}

void nnForward(nNet n){
  for (int i = 0; i < n.l; i++) {
    matProd(n.acts[i+1], n.acts[i], n.weights[i]);
    matSum(n.acts[i+1], n.biases[i]);
    matSig(n.acts[i+1]);
  }
}

float nnCost(nNet n, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(out.cols == nnOutput(n).cols);
  float c = 0;
  int l = in.rows;
  for (int i = 0; i < l; i++) {
    Mat x = matRow(in, i);
    Mat y = matRow(out, i);
    matCopy(nnInput(n), x);
    nnForward(n);
    for (int j = 0; j < out.cols; j++) {
      float d = mat_at(nnOutput(n), 0, j) - mat_at(y, 0, j);
      c += d*d;
    }
  }
  return c/l;
}

void nnBackprop(nNet nn, nNet ng, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(nnOutput(nn).cols == out.cols);
  int n = in.rows;
  nnNull(ng);
  for (int i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);
    for (int j = 0; j < nn.l; j++) {
      matFill(ng.acts[j], 0);
    }
    for (int j = 0; j < out.cols; j++) {
      mat_at(nnOutput(ng), 0, j) = mat_at(nnOutput(nn), 0, j) - mat_at(out, i, j);
    }
    for (int l = nn.l; l >0; l--) {
      for (int j = 0; j < nn.acts[l].cols; j++) {
        float a = mat_at(nn.acts[l], 0, j);
        float da = mat_at(ng.acts[l], 0, j);
        mat_at(ng.biases[l-1], 0, j) +=2*da*(1-a);
        for (int k = 0; k < nn.acts[l-1].cols; k++) {
          float pa = mat_at(nn.acts[l-1], 0, k);
          float w = mat_at(nn.weights[l-1], k, j);
          mat_at(ng.weights[l-1], k, j) += 2*da*a*(1-a)*pa;
          mat_at(ng.acts[l-1], 0, k) += 2*da*a*(1-a)*w;
        }
      }
    }
  }
  for (int i = 0; i < ng.l; i++) {
    for (int j = 0; j < ng.weights[i].rows; j++) {
      for (int k = 0; k < ng.weights[i].cols; k++) {
        mat_at(ng.weights[i], j, k) /= n; 
      }
    }
    for (int j = 0; j < ng.weights[i].rows; j++) {
      for (int k = 0; k < ng.weights[i].cols; k++) {
        mat_at(ng.biases[i], j, k) /= n; 
      }
    }
  }
}

void nnLearn(nNet nn, nNet ng, float r){
  for (int i = 0; i < nn.l; i++) {
    for (int j = 0; j < nn.weights[i].rows; j++) {
      for (int k = 0; k < nn.weights[i].cols; k++) {
        mat_at(nn.weights[i], j, k) -= r*mat_at(ng.weights[i], j, k);
      }
    }
    for (int j = 0; j < nn.biases[i].rows; j++) {
      for (int k = 0; k < nn.biases[i].cols; k++) {
        mat_at(nn.biases[i], j, k) -= r*mat_at(ng.biases[i], j, k);
      }
    }
  }
}
#endif // nn_core 
