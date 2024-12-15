#define nn_core
#include "nn.h"
#include "./include/raylib.h"

void print_image(double *image, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      printf("%c", image[i * cols + j] > 0.5 ? '#' : '.'); 
    }
    printf("\n");
  }
}


int main() {
  FILE *file = fopen("mnistnn" ,"rb"); 
  nNet nn = nnLoad(file);
  
  const int screenWidth = 1280;
  const int screenHeight = 720;
  const int zoneWidth = 560;
  const int zoneHeight = 560;
  const int zoneCenterX = screenWidth/2 -zoneWidth/2;
  const int zoneCenterY = 100;
  const int radius =1;
  double opacity = 1.0f;
  Mat canvas = matAlloc(28,28); 
  
  InitWindow(screenWidth, screenHeight, "Numg");
  SetTargetFPS(60); 
  while (!WindowShouldClose()) { 
    int mouseX = GetMouseX();
    int mouseY = GetMouseY();
    BeginDrawing();
    ClearBackground(BLACK);
    for (int i =0;i<28;i++) {
      DrawLine(i*20+zoneCenterX, zoneCenterY, i*20+zoneCenterX, zoneHeight + zoneCenterY, GRAY);
      DrawLine(zoneCenterX, i*20+zoneCenterY,  zoneWidth + zoneCenterX, i*20+zoneCenterY, GRAY);
      for (int j=0;j<28;j++) {
        if (mat_at(canvas, i, j) == 1) {
          DrawRectangle(j*20+zoneCenterX, i*20+zoneCenterY, 20, 20, WHITE);
        }
      }
    }
    DrawRectangleLines(zoneCenterX, zoneCenterY, zoneWidth, zoneHeight, WHITE);
    Color col = GRAY;
    DrawRectangle(50, 250, 300, 100, col);
    DrawText("reset", 135, 275, 50, BLACK);
    //button
    if(IsMouseButtonPressed(0) && mouseX < 350 && mouseX > 50 
                               && mouseY < 350 && mouseY > 250){
      col = BLACK;
      matFill(canvas, 0);
    }


    //draw
    if(IsMouseButtonDown(0) && mouseX < zoneCenterX+zoneWidth && mouseX > zoneCenterX 
                         && mouseY < zoneCenterY+zoneHeight && mouseY > zoneCenterY){
      for (int ri = -radius;ri<=radius;ri++) {
        for (int rj = -radius;rj<=radius;rj++) {
          if (sqrt(ri*ri+rj*rj) <= radius) {
            DrawRectangle(mouseX+ri*20-10, mouseY+rj*20-10, 20, 20, WHITE);
            int i = ri + (mouseY - zoneCenterY)/20,  j = rj + (mouseX - zoneCenterX)/20;
            if (i <= 28 && j <= 28 && i>=0 && j>=0) {
              mat_at(canvas ,i, j) = opacity;
            }
          }
        }
      }
    }

    memcpy(nnInput(nn).s, canvas.s, 28*28*sizeof(double));
    nnForward(nn);
    int p = 0;
    float c = 0;
    for (int k =0;k<10;k++) {
      if (mat_at(nnOutput(nn), 0, k)>c) {
        p=k;
        c=mat_at(nnOutput(nn), 0, k);
      }
    }
    char text[100];
    sprintf(text,"This is : %d, confidence : %.2f\%\n", p, c*100); 
    DrawText(text, 50, 50, 32, WHITE);
    EndDrawing();
  }
  CloseWindow();

  fclose(file);
  return 0;
}
