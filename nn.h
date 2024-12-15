#ifndef NN
#define NN
#include <cblas.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <math.h>
#include <assert.h>
#include <omp.h>
#include <stdio.h>
#include <time.h>

#define mat_at(m, i, j) (m).s[(j)+(i)*((m).stride)]
#define nnInput(nn) (nn).acts[0] 
#define nnOutput(nn) (nn).acts[(nn).l] 
#define nnBatch 300 

typedef struct{
  size_t rows, cols, stride;
  double *s;
}Mat;
Mat matAlloc(size_t rows, size_t cols);
Mat matRow(Mat m, size_t i);
void printMat(Mat m);
void matSum(Mat dest, Mat a);
void matProd(Mat dest, Mat a, Mat b);
void matFill(Mat m, double x);
void matRand(Mat a, double min, double max);
void matSig(Mat m);
void matCopy(Mat b, Mat a);
Mat matSlice(Mat m, size_t n, size_t i);
void shuffleRows(Mat m);
Mat combineCols(Mat a, Mat b);

typedef struct {
  size_t l;
  Mat *weights;
  Mat *biases;
  Mat *acts;
}nNet;
nNet nnAlloc(size_t *layers, size_t l);
void nnPrint(nNet n);
void nnRand(nNet n, size_t *arch);
void nnForward(nNet n);
void nnBackprop(nNet nn, nNet ng, Mat in, Mat out);
void nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out);
void nnStocBackprop(nNet nn, nNet ng, Mat in, Mat out, Mat g, size_t current, double *cost);
void nnLearn(nNet nn, nNet ng, double r);
void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter);
void nnNull(nNet nn);
double nnCost(nNet n, Mat in, Mat out);
void nnSave(nNet nn, size_t *arch, size_t l, FILE *out);
nNet nnLoad(FILE *in);

double sig(double a);
void getT(double *ss);

void matProd_t(Mat dest, Mat a, Mat b);
void matSum_t(Mat dest, Mat a);
void scaleRow(Mat m, size_t row, double alpha);

#endif // !NN
#ifdef nn_core

void getT(double *ss){
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  *ss = ts.tv_sec + ts.tv_nsec/1000000000.0;
}


double sig(double a){
  return 1/(1+exp(-a));
}

void matSig(Mat m){
  for (size_t i = 0; i < m.rows; i++) {
    for (size_t j = 0; j < m.cols; j++) {
      mat_at(m, i, j) = sig(mat_at(m, i, j));
    }
  }
}
void printMat(Mat m){
  for (size_t i=0;i<m.rows;i++) {
    for (size_t j=0;j<m.cols;j++) {
      printf("%f, ", mat_at(m, i, j));
    }
  printf("\n");
  }
}
void matRand(Mat a, double min, double max){
  for (size_t i=0;i<(a.cols*a.rows);i++) {
    a.s[i] = ((double)rand()/RAND_MAX)*(max-min) - (max-min)/2;
  }
}

Mat matAlloc(size_t rows, size_t cols){
  assert(rows > 0);
  assert(cols > 0);
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.s = calloc(rows*cols ,sizeof(double));
  assert(m.s != NULL);
  return m;
}

void matSum(Mat dest, Mat a){
  assert(a.rows == dest.rows);
  assert(a.cols == dest.cols);
  for (size_t i=0;i<a.rows;i++) {
    for (size_t j=0;j<a.cols;j++) {
      mat_at(dest, i,j) += mat_at(a, i,j); 
    }
  }
}
void matSum_t(Mat dest, Mat a){
 for (size_t i = 0; i < a.rows; i++) {
    cblas_daxpy(a.cols, 1.0, &mat_at(a, i, 0), 1, &mat_at(dest, i, 0), 1);
  }
}

void matProd(Mat dest, Mat a, Mat b){
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  for (size_t i=0;i<dest.rows;i++) {
    for (size_t j=0;j<dest.cols;j++) {
      for (size_t k = 0; k < a.cols; k++) {
        mat_at(dest, i, j) += mat_at(a, i, k)*mat_at(b, k, j);
      }
    }
  }
}

void matProd_t(Mat dest, Mat a, Mat b){ 
  assert(a.cols == b.rows);
  assert(dest.rows == a.rows);
  assert(dest.cols == b.cols);
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              a.rows, b.cols, a.cols, 1.0, a.s, a.stride,
              b.s, b.stride, 0.0, dest.s, dest.stride);
}

void scaleRow(Mat m, size_t row, double alpha) {
  cblas_dscal(m.cols, alpha, &mat_at(m, row, 0), 1);
}

void matFill(Mat m, double x){
  memset(m.s, x, m.rows * m.cols * sizeof(double));
  /*for (size_t i=0;i<m.rows;i++) {
    for (size_t j=0;j<m.cols;j++) {
      mat_at(m, i, j) = x;
    }
  }*/
}

void matCopy(Mat b, Mat a){
  assert(a.cols == b.cols);
  assert(a.rows == b.rows);
  memcpy(b.s, a.s, (b.rows*b.cols)*sizeof(double));
  /*for (size_t i = 0; i < a.rows; i++) {
    for (size_t j = 0; j < a.cols; j++) {
      mat_at(b, i, j) = mat_at(a, i, j); 
    }
  }*/
}

Mat matRow(Mat m, size_t i){
  return (Mat){.rows = 1, 
               .cols = m.cols,
               .stride = m.stride,
               .s = &mat_at(m, i, 0)};
}

Mat matSlice(Mat m, size_t n, size_t i){
  assert(n<m.rows);
  return (Mat){.rows = n, 
               .cols = m.cols,
               .stride = m.stride,
               .s = m.s+(i*m.stride)};
}

void shuffleRows(Mat m){
  assert(m.rows > 0);
  double *temp = malloc(sizeof(double)*m.stride);
  for (size_t i = m.rows - 1; i > 0; i--) {
    size_t j = rand() % (i + 1); 
    memmove(temp, m.s+(i*m.stride), (m.stride)*sizeof(double));
    
    memmove(m.s+(i*m.stride), m.s+(j*m.stride), (m.stride)*sizeof(double));
    memmove(m.s+(j*m.stride), temp, (m.stride)*sizeof(double));
  }
  free(temp);
}

Mat combineCols(Mat a, Mat b){
  assert(a.rows == b.rows);
  size_t ncols = a.cols + b.cols;
  Mat c = matAlloc(a.rows, ncols);
  for (size_t i = 0; i < a.rows; i++) {
    memmove(c.s+(i*ncols), a.s+(i*a.stride), sizeof(double)*a.cols);
    memmove(c.s+(i*ncols+a.cols), b.s+(i*b.stride), sizeof(double)*b.cols);
  }
  return c;
}

nNet nnAlloc(size_t *layers, size_t l){
  nNet r_nn;
  r_nn.l = l - 1;
  r_nn.weights = malloc(sizeof(*r_nn.weights)*(r_nn.l));
  r_nn.biases = malloc(sizeof(*r_nn.biases)*(r_nn.l)); 
  r_nn.acts = malloc(sizeof(*r_nn.acts)*(r_nn.l+1));
  
  r_nn.acts[0] = matAlloc(1, layers[0]);
  for (size_t i = 1; i < l; i++) {
    r_nn.weights[i-1] = matAlloc(r_nn.acts[i-1].cols, layers[i]);
    r_nn.biases[i-1] = matAlloc(1, layers[i]);
    r_nn.acts[i] = matAlloc(1, layers[i]);
  }
  return r_nn;
}

void nnRand(nNet n, size_t *arch){
  for (size_t i = 0; i < n.l; i++) {
    double xlim = 1;// sqrt(6.0/(arch[i]+arch[i+1]));

    matRand(n.weights[i], (-1)*xlim, xlim);
    matRand(n.biases[i], (-1)*xlim, xlim);
  }
}

void nnPrint(nNet n){
  for (size_t i = 0; i < n.l; i++) {
    printf("weights %zu \n", i);
    printMat(n.weights[i]);
    
    printf("biases %zu \n", i);
    printMat(n.biases[i]);
  }
}

void nnNull(nNet nn){
  for (size_t i = 0; i < nn.l; i++) {
    matFill(nn.weights[i], 0);
    matFill(nn.biases[i], 0);
    matFill(nn.acts[i], 0);
  }
  matFill(nn.acts[nn.l], 0);
}

void nnForward(nNet n){
  //double t0,t1;
  //getT(&t0);
  for (size_t i = 0; i < n.l; i++) {
    matProd_t(n.acts[i+1], n.acts[i], n.weights[i]);
    matSum_t(n.acts[i+1], n.biases[i]);
    matSig(n.acts[i+1]);
  }
  //getT(&t1);
  //printf("nnforward took %f\n", t1-t0);
}

double nnCost(nNet n, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(out.cols == nnOutput(n).cols);
   
  double c = 0; //t0, t1;
  //getT(&t0);
  size_t l = in.rows;
  for (size_t i = 0; i < l; i++) {
    Mat x = matRow(in, i);
    Mat y = matRow(out, i);
    matCopy(nnInput(n), x);
    nnForward(n);
    for (size_t j = 0; j < out.cols; j++) {
      double d = mat_at(nnOutput(n), 0, j) - mat_at(y, 0, j);
      c += d*d;
    }
  } 
  //getT(&t1);
  //printf("cost took %f\n", t1-t0);

  return c/l;
}

void nnOptimisedBackprop(nNet nn, nNet ng, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(nnOutput(nn).cols == out.cols);
  size_t n = in.rows;
  nnNull(ng);
//  double t0, t1;
  //getT(&t0);
  for (size_t i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);
    
    Mat output_error = matAlloc(1, nnOutput(nn).cols);
    matCopy(output_error, nnOutput(nn));
    cblas_daxpy(out.cols, -1.0, out.s+i*out.stride, 1, output_error.s, 1);
    for (size_t l = nn.l; l > 0; l--) {
      Mat act_deriv = matAlloc(1, nn.acts[l].cols);
      for (size_t j = 0; j < nn.acts[l].cols; j++) {
          float a = mat_at(nn.acts[l], 0, j); 
          mat_at(act_deriv, 0, j) = a * (1 - a); 
          mat_at(ng.biases[l-1], 0, j) += 2*mat_at(output_error, 0, j) * mat_at(act_deriv, 0, j);
      }

      Mat weight_grad = matAlloc(nn.acts[l-1].cols, nn.acts[l].cols);
      cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                  nn.acts[l-1].cols, output_error.cols, nn.acts[l-1].rows, 
                  1.0, nn.acts[l-1].s, nn.acts[l-1].stride, output_error.s, output_error.stride,
                  0.0, weight_grad.s, weight_grad.stride);

      for(size_t rows=0; rows<weight_grad.rows; ++rows){
        for(size_t cols=0; cols<weight_grad.cols; ++cols){
          mat_at(weight_grad, rows, cols) *= mat_at(act_deriv, 0, cols);
          mat_at(ng.weights[l-1], rows, cols) += 2*mat_at(weight_grad, rows, cols);
        }
      }
      free(weight_grad.s);

      if (l > 1) { 
        Mat new_output_error = matAlloc(1, nn.acts[l-1].cols);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    output_error.rows, nn.weights[l-1].rows, output_error.cols, 
                  1.0, output_error.s, output_error.stride, nn.weights[l-1].s, nn.weights[l-1].stride,
                    0.0, new_output_error.s, new_output_error.stride);

        
        for(size_t j=0; j<new_output_error.cols; ++j){
          mat_at(new_output_error, 0, j) *= mat_at(act_deriv, 0, j);
        }

        free(output_error.s);
        output_error = new_output_error;
      }
      free(act_deriv.s);
    }
      
    free(output_error.s);
  }

  double alpha = 1.0 / n; 
  for (size_t i = 0; i < ng.l; i++) {
    cblas_dscal(ng.weights[i].rows*ng.weights[i].cols, alpha, ng.weights[i].s, 1); 
    cblas_dscal(ng.biases[i].rows*ng.biases[i].cols, alpha, ng.biases[i].s, 1); 
  }
  //getT(&t1);
  //printf("optimised backprop took %f\n", t1-t0);
}


void nnBackprop(nNet nn, nNet ng, Mat in, Mat out){
  assert(in.rows == out.rows);
  assert(nnOutput(nn).cols == out.cols);
  size_t n = in.rows;
  nnNull(ng);
  double t0, t1;
  getT(&t0);
  for (size_t i = 0; i < n; i++) {
    matCopy(nnInput(nn), matRow(in, i));
    nnForward(nn);
    for (size_t j = 0; j < nn.l; j++) {
      matFill(ng.acts[j], 0);
    }
    for (size_t j = 0; j < out.cols; j++) {
      mat_at(nnOutput(ng), 0, j) = mat_at(nnOutput(nn), 0, j) - mat_at(out, i, j);
    }
    for (size_t l = nn.l; l >0; l--) {
      for (size_t j = 0; j < nn.acts[l].cols; j++) {
        double a = mat_at(nn.acts[l], 0, j);
        double da = mat_at(ng.acts[l], 0, j);
        mat_at(ng.biases[l-1], 0, j) +=2*da*a*(1-a);
        for (size_t k = 0; k < nn.acts[l-1].cols; k++) {
          double pa = mat_at(nn.acts[l-1], 0, k);
          double w = mat_at(nn.weights[l-1], k, j);
          mat_at(ng.weights[l-1], k, j) += 2*da*a*(1-a)*pa;
          mat_at(ng.acts[l-1], 0, k) += 2*da*a*(1-a)*w;
        }
      }
    }
  }
  for (size_t i = 0; i < ng.l; i++) {
    double alpha = 1.0 / n; 
    cblas_dscal(ng.weights[i].rows*ng.weights[i].cols, alpha, ng.weights[i].s, 1); 
    cblas_dscal(ng.biases[i].rows*ng.biases[i].cols, alpha, ng.biases[i].s, 1); 
    /*for (size_t j = 0; j < ng.weights[i].rows; j++) {
      for (size_t k = 0; k < ng.weights[i].cols; k++) {
        mat_at(ng.weights[i], j, k) /= n; 
      }
    }
    for (size_t j = 0; j < ng.biases[i].rows; j++) {
      for (size_t k = 0; k < ng.biases[i].cols; k++) {
        mat_at(ng.biases[i], j, k) /= n; 
      }
    }*/
  }
  getT(&t1);
  //printf("backprop took %f\n", t1-t0);
}

void nnStocBackprop(nNet nn, nNet ng, Mat in, Mat out, Mat g, size_t current, double *cost){
  assert(in.rows == out.rows);
  assert(nnOutput(nn).cols == out.cols);
  assert(in.rows%nnBatch == 0);

  size_t niter = (current * nnBatch)/in.rows;
  size_t local_current = current*nnBatch - niter*in.rows;

  if (local_current == 0 ) shuffleRows(g);
  
  Mat s_g = matSlice(g, nnBatch, local_current);
  Mat s_in = {.cols = in.cols, .rows = nnBatch, .stride = s_g.stride, .s = s_g.s};
  Mat s_out = {.cols = out.cols, .rows = nnBatch, .stride = s_g.stride, .s = s_g.s + in.cols};
  *cost = nnCost(nn, s_in, s_out);
  
  nnOptimisedBackprop(nn, ng, s_in, s_out);
}
  

void nnLearn(nNet nn, nNet ng, double r){
  for (size_t i = 0; i < nn.l; i++) {
    for (size_t j = 0; j < nn.weights[i].rows; j++) {
      for (size_t k = 0; k < nn.weights[i].cols; k++) {
        mat_at(nn.weights[i], j, k) -= r*mat_at(ng.weights[i], j, k);
      }
    }
    for (size_t j = 0; j < nn.biases[i].rows; j++) {
      for (size_t k = 0; k < nn.biases[i].cols; k++) {
        mat_at(nn.biases[i], j, k) -= r*mat_at(ng.biases[i], j, k);
      }
    }
  }
}
void nnAdamLearn(nNet nn, nNet ng, nNet v, nNet m, double b1, double b2, double r, double eps, int iter){
  double t0, t1;
  getT(&t0);
  for (size_t i = 0; i < nn.l; i++) {
    for (size_t j = 0; j < nn.weights[i].rows; j++) {
      for (size_t k = 0; k < nn.weights[i].cols; k++) {
        double g = mat_at(ng.weights[i], j, k);
        
        mat_at(v.weights[i], j, k) = b2*mat_at(v.weights[i], j, k) + (1-b2)*g*g;
        double v1 = mat_at(v.weights[i], j, k); 
        v1 /= 1-pow(b2, iter+1);

        mat_at(m.weights[i], j, k) = b1*mat_at(m.weights[i], j, k) + (1-b1)*g;
        double m1 = mat_at(m.weights[i], j, k); 
        m1 /= 1-pow(b1, iter+1);
        
        mat_at(nn.weights[i], j, k) -= (r/(eps+sqrt(v1)))*m1;
      }
    }
    for (size_t j = 0; j < nn.biases[i].rows; j++) {
      for (size_t k = 0; k < nn.biases[i].cols; k++) {
        double g = mat_at(ng.biases[i], j, k);
        
        mat_at(v.biases[i], j, k) = b2*mat_at(v.biases[i], j, k) + (1-b2)*g*g;
        double v1 = mat_at(v.biases[i], j, k); 
        v1 /= 1-pow(b2, iter+1);

        mat_at(m.biases[i], j, k) = b1*mat_at(m.biases[i], j, k) + (1-b1)*g;
        double m1 = mat_at(m.biases[i], j, k); 
        m1 /= 1-pow(b1, iter+1);
        
        mat_at(nn.biases[i], j, k) -= (r/(eps+sqrt(v1)))*m1;
      }
    }
  }
  getT(&t1);
  //printf("learning took %f\n", t1-t0);
}


void nnSave(nNet nn, size_t *arch, size_t l, FILE *out){
  const char *magic = "nn.h.mat";
  fwrite(magic, strlen(magic), 1, out);
  
  fwrite(&l, sizeof(l), 1, out);
  fwrite(arch, sizeof(*arch), l, out);
  
  for (size_t i = 1; i < l; i++) {
    Mat w = nn.weights[i-1];
    size_t r = w.rows;
    size_t c = w.cols;

    size_t n = fwrite(w.s, sizeof(*(w.s)), r*c, out);
    while (n<r*c && !ferror(out)) {
      size_t k = fwrite(w.s + n, sizeof(*(w.s)), r*c - n, out);
      n+=k;
    }
  }
  for (size_t i = 1; i < l; i++) {
    Mat b = nn.biases[i-1]; 
    size_t c = b.cols;

    size_t n = fwrite(b.s, sizeof(*(b.s)), c, out);
    while (n<c && !ferror(out)) {
      size_t k = fwrite(b.s + n, sizeof(*(b.s)), c - n, out);
      n+=k;
    }
  } 
  printf("saved successfully\n"); 
}
nNet nnLoad(FILE *in){
  uint64_t magic;
  fread(&magic, sizeof(magic), 1, in);
  assert(magic == 0x74616d2e682e6e6e);
  
  size_t l;
  fread(&l, sizeof(l), 1, in);
  assert(l!=0);

  size_t arch[l];
  fread(&arch, sizeof(*arch), l, in);
  
  nNet nn = nnAlloc(arch, l);
  for (size_t i = 1; i < l; i++) {
    Mat w = nn.weights[i-1]; 
    size_t r = w.rows;
    size_t c = w.cols;
    assert(c != 0 && r != 0);

    size_t n = fread(w.s, sizeof(*(w.s)), r*c, in);
    while (n<r*c && !ferror(in)) {
      size_t k = fread(w.s + n, sizeof(*(w.s)), r*c - n, in);
      n+=k;
    }
  }
  for (size_t i = 1; i < l; i++) {
    Mat b = nn.biases[i-1]; 
    size_t c = b.cols;
    assert(c != 0);

    size_t n = fread(b.s, sizeof(*(b.s)), c, in);
    while (n<c && !ferror(in)) {
      size_t k = fread(b.s + n, sizeof(*(b.s)), c - n, in);
      n+=k;
    }
  }
  printf("finished reading successfully\n");
  return nn;
}


#endif // nn_core 
