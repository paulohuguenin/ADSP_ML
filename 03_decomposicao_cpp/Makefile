# Makefile para compilação do motor C++ de Decomposição Atômica (ADSP)
# Compatível com MinGW-w64 (Windows) via `mingw32-make` e GCC (Linux) via `make`.

CXX      ?= g++
CXXFLAGS ?= -O2 -Wno-write-strings -Wno-conversion-null -Wno-deprecated-declarations

INCLUDES := -Ilibadsp/src -Ilibcomtrade/src -Ithird_party/fftw64 -Ithird_party/libsndfile64/include
BUILD_DIR := build
BIN_DIR   := bin

ifeq ($(OS),Windows_NT)
  TARGET := $(BIN_DIR)/decomp.exe
  LIBS   := third_party/fftw64/libfftw3-3.lib third_party/libsndfile64/lib/libsndfile-1.lib
else
  TARGET := $(BIN_DIR)/decomp
  LIBS   := -lfftw3 -lsndfile -lm
endif

COMTRADE_SRCS := $(wildcard libcomtrade/src/*.cpp)
ADSP_SRCS     := $(wildcard libadsp/src/*.cpp)
DECOMP_SRCS   := $(wildcard program/decomp/src/*.cpp)

OBJS := \
  $(patsubst libcomtrade/src/%.cpp,$(BUILD_DIR)/ct_%.o,$(COMTRADE_SRCS)) \
  $(patsubst libadsp/src/%.cpp,$(BUILD_DIR)/adsp_%.o,$(ADSP_SRCS)) \
  $(patsubst program/decomp/src/%.cpp,$(BUILD_DIR)/dec_%.o,$(DECOMP_SRCS))

.PHONY: all clean

all: $(TARGET)

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

$(BUILD_DIR)/ct_%.o: libcomtrade/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/adsp_%.o: libadsp/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/dec_%.o: program/decomp/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(CXX) -O2 $(OBJS) $(LIBS) -o $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
