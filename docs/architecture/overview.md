# Aegis Runtime Architecture Overview

Aegis separates decision-making (**Go Control Plane**) from OS/hardware execution (**C++ / CUDA Execution Plane**) over a versioned Unix Domain Socket IPC protocol.

- **Control Plane (`cmd/aegis-controller`, `internal/`)**: Job lifecycle, scheduling (FIFO / Priority / SJF), dynamic VRAM admission control, SQLite persistence, and worker supervision.
- **Execution Plane (`execution/cpu`, `execution/gpu`)**:
  - `cpu`: Linux namespaces (`clone`/`unshare`/`pivot_root`), `cgroups v2`, `seccomp-bpf`, and capability dropping.
  - `gpu`: CUDA context management, device memory accounting (`cudaMemGetInfo`), CUDA events timing, and predefined kernel execution.
