CC = gcc
NVCC ?= nvcc
CFLAGS ?= -O2 -Wall -Wextra
CUDA_ARCH ?= native
NVCCFLAGS ?= -O2 -std=c++11

.PHONY: all clean
all: heat heat_cuda heat_body

heat: heat.c
	$(CC) $(CFLAGS) -o $@ $< -lm

heat_cuda heat_body: %: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -o $@ $<

clean:
	$(RM) heat heat_cuda heat_body
