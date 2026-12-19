#define nn_core
#include "nn.h"
#include "./include/raylib.h"

#define MODEL_PATH "mnistnn"
#define GRID 28         // canvas is GRID x GRID, like MNIST
#define CELL 20         // on-screen size of one canvas cell
#define BOX 20          // MNIST digits are scaled to fit a BOX x BOX square...
#define BRUSH_R 1.5f    // brush radius in cells (soft edge)
#define BRUSH_CORE 0.5f // ...full intensity inside this radius

static float clampf(float x, float lo, float hi){ return x < lo ? lo : (x > hi ? hi : x); }

// Soft round dab at (cx, cy) in cell units. Keeps the max of old and new value.
static void stamp(Mat canvas, float cx, float cy){
  int i0 = (int)floorf(cy - BRUSH_R), i1 = (int)ceilf(cy + BRUSH_R);
  int j0 = (int)floorf(cx - BRUSH_R), j1 = (int)ceilf(cx + BRUSH_R);
  for (int i = i0; i <= i1; i++) {
    for (int j = j0; j <= j1; j++) {
      if (i < 0 || j < 0 || i >= GRID || j >= GRID) continue;
      float dy = (i + 0.5f) - cy, dx = (j + 0.5f) - cx;
      float d = sqrtf(dx*dx + dy*dy);
      float v = clampf((BRUSH_R - d)/(BRUSH_R - BRUSH_CORE), 0, 1);
      if (v > mat_at(canvas, i, j)) mat_at(canvas, i, j) = v;
    }
  }
}

// Stamps along the segment so fast mouse movement leaves no gaps.
static void stroke(Mat canvas, Vector2 a, Vector2 b){
  float dx = b.x - a.x, dy = b.y - a.y;
  int steps = (int)(sqrtf(dx*dx + dy*dy)/0.25f) + 1;
  for (int s = 0; s <= steps; s++) {
    float t = (float)s/steps;
    stamp(canvas, a.x + t*dx, a.y + t*dy);
  }
}

// Bilinear sample of the canvas at (y, x) in pixel-centre coordinates.
static double sample(Mat c, double y, double x){
  int y0 = (int)floor(y), x0 = (int)floor(x);
  double fy = y - y0, fx = x - x0, r = 0;
  for (int dy = 0; dy <= 1; dy++) {
    for (int dx = 0; dx <= 1; dx++) {
      int yy = y0 + dy, xx = x0 + dx;
      if (yy < 0 || xx < 0 || yy >= GRID || xx >= GRID) continue;
      r += (dy ? fy : 1 - fy)*(dx ? fx : 1 - fx)*mat_at(c, yy, xx);
    }
  }
  return r;
}

// MNIST-style preprocessing: fit the bounding box into BOX x BOX (keeping the
// aspect ratio), then centre by centre of mass in the GRID x GRID input.
// Returns false if the canvas is empty.
static bool preprocess(Mat canvas, Mat out){
  int top = GRID, bot = -1, left = GRID, right = -1;
  for (int i = 0; i < GRID; i++) {
    for (int j = 0; j < GRID; j++) {
      if (mat_at(canvas, i, j) > 0.05) {
        if (i < top) top = i;
        if (i > bot) bot = i;
        if (j < left) left = j;
        if (j > right) right = j;
      }
    }
  }
  matFill(out, 0);
  if (bot < 0) return false;

  int h = bot - top + 1, w = right - left + 1;
  double scale = (double)BOX/(h > w ? h : w);
  int sh = (int)round(h*scale), sw = (int)round(w*scale);
  if (sh < 1) sh = 1;
  if (sw < 1) sw = 1;

  // resample the box into sh x sw, 4x4 supersampling per output pixel
  double small[BOX][BOX] = {{0}};
  double mass = 0, my = 0, mx = 0;
  for (int i = 0; i < sh; i++) {
    for (int j = 0; j < sw; j++) {
      double acc = 0;
      for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
          double sy = top + (i + (a + 0.5)/4)/scale - 0.5;
          double sx = left + (j + (b + 0.5)/4)/scale - 0.5;
          acc += sample(canvas, sy, sx);
        }
      }
      small[i][j] = acc/16;
      mass += small[i][j];
      my += small[i][j]*(i + 0.5);
      mx += small[i][j]*(j + 0.5);
    }
  }
  if (mass <= 0) return false;

  int oy = (int)round(GRID/2.0 - my/mass), ox = (int)round(GRID/2.0 - mx/mass);
  for (int i = 0; i < sh; i++) {
    for (int j = 0; j < sw; j++) {
      int yy = i + oy, xx = j + ox;
      if (yy < 0 || xx < 0 || yy >= GRID || xx >= GRID) continue;
      mat_at(out, yy, xx) = clampf(small[i][j], 0, 1);
    }
  }
  return true;
}

static Color gray(double v){
  unsigned char u = (unsigned char)(clampf((float)v, 0, 1)*255);
  return (Color){u, u, u, 255};
}

int main(void) {
  // nn.h does many tiny per-sample BLAS calls; OpenBLAS threading only adds overhead
  openblas_set_num_threads(1);
  FILE *file = fopen(MODEL_PATH, "rb");
  if (!file) {
    perror(MODEL_PATH);
    fprintf(stderr, "Run ./mnist_trainer first to create the model.\n");
    return EXIT_FAILURE;
  }
  nNet nn;
  bool loaded = nnLoad(file, &nn);
  fclose(file);
  if (!loaded) {
    fprintf(stderr, "%s: invalid or corrupt model file. Re-run ./mnist_trainer.\n", MODEL_PATH);
    return EXIT_FAILURE;
  }
  if (nnInput(nn).cols != GRID*GRID || nnOutput(nn).cols != 10) {
    fprintf(stderr, "%s: model shape (%zu -> %zu) is not %d -> 10\n",
            MODEL_PATH, nnInput(nn).cols, nnOutput(nn).cols, GRID*GRID);
    nnFree(nn);
    return EXIT_FAILURE;
  }

  const int screenWidth = 1280;
  const int screenHeight = 720;
  const int zoneSize = GRID*CELL;
  const int zoneX = screenWidth/2 - zoneSize/2;
  const int zoneY = 100;
  const Rectangle zone = {zoneX, zoneY, zoneSize, zoneSize};
  const Rectangle resetBtn = {50, 250, 300, 100};
  const int previewCell = 7;
  const int previewX = zoneX + zoneSize + 60, previewY = 250;

  Mat canvas = matAlloc(GRID, GRID);
  Mat input = matAlloc(GRID, GRID);
  bool dirty = true, hasDigit = false, drawing = false;
  Vector2 prev = {0};
  size_t p = 0;
  double conf = 0;

  InitWindow(screenWidth, screenHeight, "Numg");
  SetTargetFPS(60);
  while (!WindowShouldClose()) {
    Vector2 mouse = GetMousePosition();

    // reset button
    bool overReset = CheckCollisionPointRec(mouse, resetBtn);
    if (overReset && IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
      matFill(canvas, 0);
      dirty = true;
    }

    // draw (in cell coordinates), interpolating from the previous frame
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) && CheckCollisionPointRec(mouse, zone)) {
      Vector2 cur = {(mouse.x - zoneX)/CELL, (mouse.y - zoneY)/CELL};
      stroke(canvas, drawing ? prev : cur, cur);
      prev = cur;
      drawing = true;
      dirty = true;
    } else {
      drawing = false;
    }

    if (dirty) {
      hasDigit = preprocess(canvas, input);
      if (hasDigit) {
        memcpy(nnInput(nn).s, input.s, GRID*GRID*sizeof(nn_real));
        nnForward(nn);
        p = matArgmax(nnOutput(nn));
        conf = mat_at(nnOutput(nn), 0, p);
      }
      dirty = false;
    }

    BeginDrawing();
    ClearBackground(BLACK);

    for (int i = 0; i < GRID; i++) {
      DrawLine(i*CELL + zoneX, zoneY, i*CELL + zoneX, zoneSize + zoneY, DARKGRAY);
      DrawLine(zoneX, i*CELL + zoneY, zoneSize + zoneX, i*CELL + zoneY, DARKGRAY);
    }
    for (int i = 0; i < GRID; i++) {
      for (int j = 0; j < GRID; j++) {
        double v = mat_at(canvas, i, j);
        if (v > 0) DrawRectangle(j*CELL + zoneX, i*CELL + zoneY, CELL, CELL, gray(v));
      }
    }
    DrawRectangleLinesEx(zone, 1, WHITE);
    if (CheckCollisionPointRec(mouse, zone)) {
      DrawCircleLines(mouse.x, mouse.y, BRUSH_R*CELL, GRAY);
    }

    Color btn = overReset ? (IsMouseButtonDown(MOUSE_BUTTON_LEFT) ? DARKGRAY : LIGHTGRAY) : GRAY;
    DrawRectangleRec(resetBtn, btn);
    DrawText("reset", 135, 275, 50, BLACK);

    // what the network actually sees
    DrawText("network input", previewX, previewY - 30, 20, GRAY);
    for (int i = 0; i < GRID; i++) {
      for (int j = 0; j < GRID; j++) {
        DrawRectangle(previewX + j*previewCell, previewY + i*previewCell,
                      previewCell, previewCell, gray(mat_at(input, i, j)));
      }
    }
    DrawRectangleLines(previewX - 1, previewY - 1, GRID*previewCell + 2, GRID*previewCell + 2, GRAY);

    char text[100];
    if (hasDigit) {
      snprintf(text, sizeof(text), "This is : %zu, confidence : %.2f%%", p, conf*100);
    } else {
      snprintf(text, sizeof(text), "Draw a digit");
    }
    DrawText(text, 50, 50, 32, WHITE);
    EndDrawing();
  }
  CloseWindow();

  matFree(canvas);
  matFree(input);
  nnFree(nn);
  return 0;
}
