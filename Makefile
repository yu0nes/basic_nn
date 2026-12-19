CC      = gcc
CFLAGS  = -march=native -mtune=native -O3 -Wall -Wextra -g
LIBS    = -lopenblas -lm
RAYLIB  = ./lib/libraylib.a -lpthread -ldl

all: mnist_trainer mnist_tester gui

mnist_trainer: mnist_trainer.c nn.h mnist.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

mnist_tester: mnist_tester.c nn.h mnist.h
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

gui: gui.c nn.h
	$(CC) $(CFLAGS) $< -o $@ $(RAYLIB) $(LIBS)

test: tests/test_nn
	./tests/test_nn

tests/test_nn: tests/test_nn.c nn.h
	$(CC) -O0 -g -Wall -Wextra -fsanitize=address,undefined $< -o $@ $(LIBS)

clean:
	rm -f mnist_trainer mnist_tester gui tests/test_nn *.o

.PHONY: all test clean
