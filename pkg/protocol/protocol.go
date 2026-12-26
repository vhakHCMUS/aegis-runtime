package protocol

const Version = 1

type WorkloadSpec struct {
	Type      string `json:"type"`
	InputSize int64  `json:"input_size"`
}

type Limits struct {
	TimeoutMs            int64  `json:"timeout_ms"`
	MaxDeviceMemoryBytes uint64 `json:"max_device_memory_bytes,omitempty"`
	MaxHostMemoryBytes   uint64 `json:"max_host_memory_bytes,omitempty"`
}

type ExecuteRequest struct {
	ProtocolVersion int          `json:"protocol_version"`
	RequestID       string       `json:"request_id"`
	JobID           string       `json:"job_id"`
	Operation       string       `json:"operation"`
	Workload        WorkloadSpec `json:"workload"`
	Limits          Limits       `json:"limits"`
}

type ExecutionMetrics struct {
	ExecutionTimeMs   float64 `json:"execution_time_ms"`
	DeviceMemoryBytes uint64  `json:"device_memory_bytes,omitempty"`
	HostMemoryBytes   uint64  `json:"host_memory_bytes,omitempty"`
}

type ExecuteResponse struct {
	RequestID string            `json:"request_id"`
	JobID     string            `json:"job_id"`
	Status    string            `json:"status"`
	Metrics   *ExecutionMetrics `json:"metrics,omitempty"`
	Error     string            `json:"error,omitempty"`
}
