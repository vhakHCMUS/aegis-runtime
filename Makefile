.PHONY: build build-go build-cpp probe test clean

build: build-go build-cpp

build-go:
	mkdir -p bin
	go build -o bin/aegis ./cmd/aegis
	go build -o bin/aegis-controller ./cmd/aegis-controller

build-cpp:
	cmake -S . -B build -G Ninja
	cmake --build build

probe: build
	./bin/aegis version
	./build/aegis-cpu-probe
	./build/aegis-gpu-probe

test:
	go test ./...

clean:
	rm -rf bin build
