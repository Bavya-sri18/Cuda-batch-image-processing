
NVCC = nvcc
TARGET = batch_image_processing
SOURCE = batch_image_processing.cu
FLAGS = -O2 -std=c++17

all:
	$(NVCC) $(FLAGS) $(SOURCE) -o $(TARGET)

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET)
