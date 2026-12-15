CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -Wpedantic
BUILD_DIR ?= build

.PHONY: all seq clean
all: seq
seq: $(BUILD_DIR)/wave_seq

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/wave_seq: wave.cpp Makefile | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -rf "$(BUILD_DIR)"
