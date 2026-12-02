#ifndef AMOEBA_TASKFLOW_ARCHITECTURE_H
#define AMOEBA_TASKFLOW_ARCHITECTURE_H

#include "Taskflow/DataflowGraph.h"
#include "Taskflow/ResourceInterfaces.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::taskflow {

// Concrete MemoryResource loaded from an architecture spec (e.g., on-chip
// SRAM, scratchpad, register file, or off-chip DRAM/system buffer).
class HardwareMemory final : public MemoryResource {
public:
  std::string id;
  std::string kind;
  std::optional<uint64_t> capacityBytes;
  uint64_t alignmentBytes = 1;
  std::optional<double> accessCycles;
  // Peak or calibrated memory bandwidth (nullopt if unknown).
  std::optional<double> bandwidth;
  std::string bandwidthUnit;
  // Compute tiles or cores that can directly access this memory.
  llvm::SmallVector<std::string> accessPoints;

  llvm::StringRef getName() const override { return id; }
  std::optional<uint64_t> getCapacityBytes() const override {
    return capacityBytes;
  }
  std::optional<double> getAccessCycles() const override {
    return accessCycles;
  }
  std::optional<double> getBandwidth() const override { return bandwidth; }
};

enum class ChannelEndpointKind { Memory, AccessPoint };

// Concrete CommunicationChannel loaded from an architecture spec (e.g.,
// directed inter-tile link, DMA engine, or inter-card link).
class HardwareChannel final : public CommunicationChannel {
public:
  std::string id;
  std::string kind;
  std::string source;
  std::string target;
  ChannelEndpointKind endpointKind = ChannelEndpointKind::Memory;
  uint64_t minBytes = 0;
  std::optional<uint64_t> maxBytes;
  // Startup latency and transfer bandwidth from the architecture spec.
  // Uncalibrated parameters remain nullopt.
  std::optional<double> startupLatency;
  std::optional<double> bandwidth;
  std::string latencyUnit;
  std::string bandwidthUnit;

  llvm::StringRef getName() const override { return id; }
  std::optional<double> getBandwidth() const override { return bandwidth; }

  // Estimates transfer time as `startupLatency + bytes / bandwidth`, or
  // nullopt when bandwidth is unknown or non-positive.
  std::optional<double> estimateTransferCycles(uint64_t bytes) const override;
};

// Concrete placement of one TaskData object at a byte offset in a memory.
struct BufferPlacement {
  const TaskData *data = nullptr;
  const HardwareMemory *memory = nullptr;
  uint64_t offsetBytes = 0;
  uint64_t sizeBytes = 0;
};

// Target memories and communication channels loaded from an architecture file.
// Provides data placement, coexistence overlap checks, and transfer validation
// against a DataflowGraph.
class TargetArchitecture {
public:
  std::string name;
  std::vector<HardwareMemory> memories;
  std::vector<HardwareChannel> channels;

  const HardwareMemory *findMemory(llvm::StringRef id) const;
  const HardwareChannel *findChannel(llvm::StringRef id) const;

  // Places `data` at `offsetBytes` in memory `memoryId`, checking static size,
  // alignment, overflow, and capacity bounds.
  bool placeData(const TaskData &data, llvm::StringRef memoryId,
                 uint64_t offsetBytes, BufferPlacement &out,
                 std::string &error) const;

  // Verifies that all simultaneously live `buffers` fit within known memory
  // capacities without overlapping byte ranges in the same memory.
  bool verifyCoexistingBuffers(llvm::ArrayRef<BufferPlacement> buffers,
                               std::string &error) const;

  // Verifies that `channel` connects `source` to `target` for the same data
  // payload and supports its byte size.
  bool verifyTransfer(const BufferPlacement &source,
                      const BufferPlacement &target,
                      const HardwareChannel &channel, std::string &error) const;

  // Prints a stable summary of loaded memories and channels.
  void print(llvm::raw_ostream &os) const;
};

// Parses an architecture file (auto-dispatches `.json` to NPU JSON and
// `.yaml`/`.yml` to Amoeba YAML).
bool parseArchitecture(llvm::StringRef path, TargetArchitecture &out,
                       std::string &error);

// Parses tile links and optional `taskflow_memory` definitions from an Amoeba
// YAML architecture file (such as `test/archspec/architecture.yaml`).
bool parseAmoebaArchitectureYaml(llvm::StringRef path, TargetArchitecture &out,
                                 std::string &error);

// Parses memories and directed DMA channels from the
// `generic_air.memory_architecture` section of an NPU JSON architecture file.
bool parseNpuArchitectureJson(llvm::StringRef path, TargetArchitecture &out,
                              std::string &error);

// Registers `--dump-taskflow-architecture` for loading and printing an
// architecture spec in `mlir-amoeba-opt`.
void registerDumpArchitecturePass();

} // namespace mlir::taskflow

#endif // AMOEBA_TASKFLOW_ARCHITECTURE_H
