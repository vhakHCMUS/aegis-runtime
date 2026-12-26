# Aegis Runtime v1 — Roadmap & MR Breakdown

Tài liệu này chia **Aegis Runtime v1** thành **6 Phases · 24 MR nhỏ** theo đúng chuẩn làm việc ở công ty:
- Mỗi MR có **1 trách nhiệm duy nhất** (~100–350 LOC).
- Mỗi MR build, test và review độc lập trên 1 feature branch.
- Thứ tự ưu tiên **đào sâu OS & CUDA trước** (Execution Plane + Sandbox), rồi mới ghép Control Plane & Scheduler.

---

## Sơ đồ phụ thuộc giữa các Phases

```mermaid
flowchart LR
    P0["Phase 0: Hygiene & Docs (MR 01-02)"]
    P1["Phase 1: CUDA Kernels & Timing (MR 03-07)"]
    P2["Phase 2: C++ GPU Worker & IPC (MR 08-11)"]
    P3["Phase 3: Linux CPU Sandbox (MR 12-17)"]
    P4["Phase 4: Go Control Plane (MR 18-20)"]
    P5["Phase 5: Scheduler & Benchmarks (MR 21-24)"]

    P0 --> P1 --> P2 --> P4 --> P5
    P0 --> P3 --> P4
```

> [!TIP]
> **Phase 1–2 (GPU/CUDA)** và **Phase 3 (Linux CPU Sandbox)** hoàn toàn độc lập với nhau. Bạn có thể làm tuần tự từ MR-01 → MR-24, hoặc xen kẽ 1 MR CUDA với 1 MR Linux Sandbox nếu muốn đổi không khí.

---

## Quy ước làm việc (Company MR Workflow)

1. **Tạo branch từ `main`**:
   ```bash
   git checkout main && git pull
   git checkout -b <branch-name>
   ```
2. **Đặt tên**:
   - Branch: `feat/...`, `bench/...`, `test/...`, `chore/...`, `docs/...`
   - Commit / MR title: Conventional Commits, ví dụ `feat(gpu): add tiled matmul kernel`.
3. **Rule trước khi mở MR**:
   - Luôn chạy pass `make build && make test`.
   - Đính kèm output kiểm chứng (test log hoặc số đo benchmark) trong mô tả MR.
   - Không trộn refactor không liên quan vào cùng MR.

---

## Phase 0 — Repo Hygiene & Engineering Foundations
*Mục tiêu: Dựng CI tối thiểu, PR template, và khóa phạm vi kiến trúc/bảo mật ngay từ đầu.*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-01** | `chore/ci-and-pr-template` | `.github/workflows/ci.yml` (Go build/test + C++ CPU probe build), `.github/PULL_REQUEST_TEMPLATE.md` | Thiết kế CI tách target CPU/GPU (runner không có NVIDIA GPU) | GitHub Actions xanh trên PR |
| **MR-02** | `docs/adr-001-architecture-and-threat-model` | `docs/decisions/001-control-execution-split.md` và `docs/threat-model/v1.md` | Viết ADR & threat model trung thực (nêu rõ ranh giới bảo mật GPU) | Review rõ threat, defense, non-goals |

---

## Phase 1 — CUDA Fundamentals & Measurement (RTX 2060)
*Mục tiêu: Hiểu kiến trúc thực thi GPU, tối ưu bộ nhớ và đo latency chuẩn xác.*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-03** | `feat/gpu-cuda-error-and-timer` | `execution/gpu/include/cuda_utils.hpp`: macro check `cudaError_t`, RAII `CudaEventTimer` | Xử lý lỗi CUDA & khác biệt `cudaEventElapsedTime` vs CPU wall clock | Build + test timer cơ bản |
| **MR-04** | `feat/gpu-kernel-vector-add` | Kernel `vector_add` + đối chiếu kết quả với CPU | Grid / Block / Thread indexing | Pass test với nhiều kích thước `N` (kể cả lẻ) |
| **MR-05** | `feat/gpu-kernel-matmul-naive-vs-tiled` | `matmul` bản naive và bản tiled dùng shared memory | Memory coalescing, shared memory tiling | Sai số float `< 1e-4`, ghi nhận speedup |
| **MR-06** | `feat/gpu-kernel-reduction` | Parallel reduction (sum) dùng shared memory + warp shuffle | Warp-level primitives (`__shfl_down_sync`) | Pass test đối chiếu CPU |
| **MR-07** | `bench/gpu-latency-breakdown` | Tách đo `H2D copy`, `kernel`, `D2H copy` + peak VRAM (`cudaMemGetInfo`) | Chi phí PCIe thật vs thời gian tính toán | Lưu bảng số liệu vào `docs/benchmarks/gpu-baseline.md` |

---

## Phase 2 — C++ GPU Worker & IPC Protocol
*Mục tiêu: Đóng gói CUDA thành tiến trình worker độc lập giao tiếp qua Unix Domain Socket.*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-08** | `feat/protocol-uds-framing` | Length-prefixed framing (4-byte header + JSON payload) cho Go (`pkg/protocol`) và C++ (`execution/common/ipc`) | Stream socket vs message boundary trong UDS/TCP | Test round-trip encode/decode cả Go & C++ |
| **MR-09** | `feat/gpu-memory-manager` | RAII device buffer wrapper + theo dõi byte đã cấp phát, chặn trước khi gọi `cudaMalloc` nếu vượt budget | Memory accounting & phòng OOM chủ động | Unit test (GoogleTest) reject khi vượt budget |
| **MR-10** | `feat/gpu-workload-registry` | Registry chỉ cho chạy workload đã đăng ký (`vector_add`, `matmul`, `reduction`) | Giảm attack surface (không nạp arbitrary `.so`/`.ptx`) | Test từ chối `workload.type` không hợp lệ |
| **MR-11** | `feat/gpu-worker-daemon` | `aegis-gpu-worker` lắng nghe Unix Domain Socket, thực thi kernel, trả response + metrics | UDS server lifecycle, `accept`/`poll`, error reporting | Gửi request mẫu bằng script Python/`socat` thành công |

---

## Phase 3 — Linux CPU Sandbox (OS Deep Dive)
*Mục tiêu: Tự tay xây mini-container bằng Linux syscalls (không dùng Docker).*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-12** | `feat/cpu-cgroups-v2` | Thao tác trực tiếp `/sys/fs/cgroup/aegis/<job_id>`: `memory.max`, `memory.swap.max=0`, `cpu.max`, `pids.max`, `cgroup.procs`, đọc `memory.events` | Cách kernel enforce giới hạn RAM/CPU/PID & bắt OOM kill | Test cấp phát quá RAM bị kernel kill, fork bomb bị chặn |
| **MR-13** | `feat/cpu-namespaces-basic` | Launcher dùng `clone()` / `unshare()` tách `PID`, `UTS`, `Mount`, `IPC`, `Network` namespace | Process isolation & `MS_PRIVATE` mount propagation | Tiến trình con thấy PID của mình là `1` |
| **MR-14** | `feat/cpu-filesystem-pivot-root` | Cô lập filesystem tối thiểu bằng `pivot_root` + read-only bind mount | Khác biệt bảo mật giữa `pivot_root` và `chroot` | Tiến trình con không truy cập được `/home/khoa` |
| **MR-15** | `feat/cpu-user-ns-and-caps` | Map `uid_map`/`gid_map` (rootless) và drop toàn bộ Linux capabilities (`libcap` / `PR_CAPBSET_DROP`) | Rootless container & least-privilege capabilities | Tiến trình con không giữ quyền privileged |
| **MR-16** | `feat/cpu-seccomp-bpf` | Syscall allowlist tối thiểu bằng `libseccomp` + export rule ra dạng PFC để đọc hiểu BPF | Kernel syscall boundary & BPF filtering | Test gọi syscall cấm (vd `ptrace`, `socket`) bị chặn |
| **MR-17** | `feat/cpu-worker-daemon` | Gói sandbox launcher thành `aegis-cpu-worker` dùng chung UDS protocol với GPU worker | Hợp nhất Execution Plane dưới 1 giao thức | Chạy CPU job có limit & trả metrics qua UDS |

---

## Phase 4 — Go Control Plane & Supervision
*Mục tiêu: Xây bộ não điều phối tách rời hoàn toàn khỏi Execution Plane.*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-18** | `feat/control-job-state-machine` | `internal/jobs`: state machine (`SUBMITTED` → `QUEUED` → `SCHEDULED` → `RUNNING` → `SUCCEEDED`/`FAILED`/`CANCELLED`) + SQLite persistence | Valid state transitions & durable state | Unit test mọi transition hợp lệ và không hợp lệ |
| **MR-19** | `feat/control-uds-client-and-dispatch` | Go UDS client kết nối `aegis-gpu-worker` & `aegis-cpu-worker`, kiểm tra `SO_PEERCRED` | Cross-language IPC (Go ↔ C++) & kernel-verified peer auth | Integration test submit 1 GPU job end-to-end |
| **MR-20** | `feat/control-supervision-heartbeat` | Quản lý worker child process, heartbeat, timeout (`context.WithTimeout`), đánh dấu `WORKER_LOST` khi worker bị `SIGKILL` | Process supervision, reaping zombie (`wait`), crash recovery | Test `kill -9 <worker>` không làm sập controller |

---

## Phase 5 — GPU Scheduler, Admission Control & Benchmarks
*Mục tiêu: Hoàn thiện lõi điều phối tài nguyên và tạo bộ số liệu benchmark tái lập.*

| MR | Branch | Phạm vi | Học được | Tiêu chí hoàn thành (Verify) |
|---|---|---|---|---|
| **MR-21** | `feat/scheduler-admission-control` | Query VRAM thực tế + safety margin (`M_available = M_free - M_reserve`), queue/reject khi không đủ VRAM | Dynamic resource accounting trên GPU dùng chung | Test job xin vượt VRAM khả dụng bị queue/reject |
| **MR-22** | `feat/scheduler-policies` | Implement 3 policy qua cùng interface: `FIFO`, `Priority`, `SJF` | Trade-off giữa throughput, tail latency và starvation | Unit test thứ tự chọn job của cả 3 policy |
| **MR-23** | `feat/cli-aegis` | Hoàn thiện `cmd/aegis`: `submit`, `list`, `inspect`, `cancel`, `resources` | CLI ergonomics & wiring toàn hệ thống | Demo end-to-end 10 job xen kẽ CPU/GPU |
| **MR-24** | `bench/scheduler-and-sandbox-report` | So sánh FIFO vs Priority vs SJF (throughput, avg/p95 wait, fairness) + overhead CPU sandbox + adversarial tests | Phương pháp benchmark & viết technical report | Hoàn chỉnh `docs/benchmarks/v1-report.md` |

---

## Tiêu chí hoàn thành v1 (Release Checklist)
- [ ] Submit, queue, execute, cancel và inspect cả CPU lẫn GPU job qua `aegis` CLI.
- [ ] `aegis-gpu-worker` chạy ổn định `vector_add`, `matmul` (naive/tiled), `reduction` trên RTX 2060.
- [ ] Dynamic VRAM admission control hoạt động dựa trên `cudaMemGetInfo()`.
- [ ] CPU sandbox chặn được fork bomb, vượt RAM limit, filesystem traversal và syscall cấm.
- [ ] Controller phát hiện worker crash (`SIGKILL`) và chuyển job sang `FAILED (WORKER_LOST)` an toàn.
- [ ] Có báo cáo benchmark tái lập trong `docs/benchmarks/v1-report.md`.

