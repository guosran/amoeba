//===- TargetArchitecture.h - Declarative hardware topology graph ---------===//
//
// Defines the backend-agnostic target hardware topology graph: hierarchical
// domains (`ResourceDomain`), compute/communication/shared resources
// (`HardwareResource`), N-level memories and physical controllers
// (`HardwareMemory`, `MemoryController`), directed interconnect links
// (`HardwareChannel`), and the container (`TargetArchitecture`).
//
//===----------------------------------------------------------------------===//

#ifndef AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H
#define AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::taskflow {

// Explicit time unit for hardware cost models so cycle-accurate specs and
// wall-clock calibrated specs are never silently mixed.
enum class TimeUnit : uint8_t {
  Cycles,
  Nanoseconds,
  Microseconds,
  Milliseconds,
};

struct TransferCost {
  double value = 0.0;
  TimeUnit unit = TimeUnit::Cycles;
};

// Converts `cost` into `targetUnit` (converting between `Cycles` and
// wall-clock units requires a valid positive `clockFreqMHz`).
std::optional<TransferCost>
convertTransferCost(TransferCost cost, TimeUnit targetUnit,
                    std::optional<double> clockFreqMHz = std::nullopt);

// Hierarchical hardware ownership domain with optional spatial coordinates.
struct ResourceDomain {
  std::string id;
  std::string parent;
  std::string kind;
  std::map<std::string, int64_t> coordinates;
};

// Declarative hardware resource (compute engine, communication link resource,
// or shared spatial budget) with transitive shared-resource implications.
struct HardwareResource {
  std::string id;
  std::string kind;
  uint64_t capacity = 0;
  std::string domain;
  std::map<std::string, uint64_t> sharedResources;
  // "temporal", "spatial_static", or "spatial_temporal".
  std::string allocationMode = "temporal";
  bool enabled = true;
  std::optional<double> reconfigLatencyMs;
  std::optional<llvm::json::Value> capabilities;
};

// Declarative physical off-chip memory controller (e.g., DRAM or HBM channel
// group) with atomic (id, bindingTag, bankId) binding, port reachability,
// concurrency channels, and contention parameters.
struct MemoryController {
  std::string id;
  std::string bindingTag;
  std::optional<uint32_t> bankId;
  std::optional<uint64_t> capacityBytes;
  uint32_t reachablePorts = 0;
  uint32_t concurrencyChannels = 1;
  double bandwidthBytesPerMs = 0.0;
  double singlePortFloor = 0.5;
  double contentionPenaltyPerExtraPort = 0.0;
  double minEfficiency = 0.2;
  bool auxTrafficAllowed = true;
  bool hostCacheable = false;
  double streamingReadBwFraction = 0.70;
  std::vector<std::string> physicalPortSites;
};

// Concrete hardware memory level (on-chip SRAM, scratchpad, off-chip DRAM, or
// system buffer).
class HardwareMemory {
private:
  std::string name;
  std::string kind;
  std::optional<uint64_t> capacityBytes;
  uint64_t alignmentBytes = 1;
  std::optional<double> accessCycles;
  std::optional<double> bandwidth;
  llvm::SmallVector<std::string> accessibleComputeUnits;
  std::optional<uint32_t> numBanks;
  std::optional<uint32_t> bankWidthBytes;
  std::optional<uint32_t> readPorts;
  std::optional<uint32_t> writePorts;
  llvm::StringMap<double> computeUnitAccessCycles;
  std::string domain;
  std::vector<uint32_t> supportedPortCounts;
  std::vector<MemoryController> controllers;

public:
  HardwareMemory() = default;
  HardwareMemory(std::string name, std::string kind,
                 std::optional<uint64_t> capacityBytes = std::nullopt,
                 uint64_t alignmentBytes = 1)
      : name(std::move(name)), kind(std::move(kind)),
        capacityBytes(capacityBytes), alignmentBytes(alignmentBytes) {}

  llvm::StringRef getName() const { return name; }
  llvm::StringRef getKind() const { return kind; }
  std::optional<uint64_t> getCapacityBytes() const { return capacityBytes; }
  uint64_t getAlignmentBytes() const { return alignmentBytes; }
  std::optional<double> getAccessCycles() const { return accessCycles; }
  std::optional<double> getBandwidth() const { return bandwidth; }
  llvm::ArrayRef<std::string> getAccessibleComputeUnits() const {
    return accessibleComputeUnits;
  }
  std::optional<uint32_t> getNumBanks() const { return numBanks; }
  std::optional<uint32_t> getBankWidthBytes() const { return bankWidthBytes; }
  std::optional<uint32_t> getReadPorts() const { return readPorts; }
  std::optional<uint32_t> getWritePorts() const { return writePorts; }
  std::optional<double> getAccessCyclesFor(llvm::StringRef unitName) const {
    auto it = computeUnitAccessCycles.find(unitName);
    return it != computeUnitAccessCycles.end() ? it->second : accessCycles;
  }
  const llvm::StringMap<double> &getComputeUnitAccessCycles() const {
    return computeUnitAccessCycles;
  }
  llvm::StringRef getDomain() const { return domain; }
  llvm::ArrayRef<uint32_t> getSupportedPortCounts() const {
    return supportedPortCounts;
  }
  llvm::ArrayRef<MemoryController> getControllers() const {
    return controllers;
  }

  HardwareMemory &setName(std::string memoryName) {
    name = std::move(memoryName);
    return *this;
  }
  HardwareMemory &setKind(std::string memoryKind) {
    kind = std::move(memoryKind);
    return *this;
  }
  HardwareMemory &setCapacityBytes(std::optional<uint64_t> bytes) {
    capacityBytes = bytes;
    return *this;
  }
  HardwareMemory &setAlignmentBytes(uint64_t bytes) {
    alignmentBytes = bytes;
    return *this;
  }
  HardwareMemory &setAccessCycles(std::optional<double> cycles) {
    accessCycles = cycles;
    return *this;
  }
  HardwareMemory &setBandwidth(std::optional<double> value) {
    bandwidth = value;
    return *this;
  }
  HardwareMemory &addAccessibleComputeUnit(std::string unitName) {
    accessibleComputeUnits.push_back(std::move(unitName));
    return *this;
  }
  HardwareMemory &
  setAccessibleComputeUnits(llvm::SmallVector<std::string> units) {
    accessibleComputeUnits = std::move(units);
    return *this;
  }
  HardwareMemory &setNumBanks(std::optional<uint32_t> count) {
    numBanks = count;
    return *this;
  }
  HardwareMemory &setBankWidthBytes(std::optional<uint32_t> widthBytes) {
    bankWidthBytes = widthBytes;
    return *this;
  }
  HardwareMemory &setReadPorts(std::optional<uint32_t> count) {
    readPorts = count;
    return *this;
  }
  HardwareMemory &setWritePorts(std::optional<uint32_t> count) {
    writePorts = count;
    return *this;
  }
  HardwareMemory &setComputeUnitAccessCycles(llvm::StringRef unitName,
                                             double cycles) {
    computeUnitAccessCycles[unitName] = cycles;
    return *this;
  }
  HardwareMemory &setDomain(std::string domainId) {
    domain = std::move(domainId);
    return *this;
  }
  HardwareMemory &setSupportedPortCounts(std::vector<uint32_t> portCounts) {
    supportedPortCounts = std::move(portCounts);
    return *this;
  }
  HardwareMemory &addController(MemoryController controller) {
    controllers.push_back(std::move(controller));
    return *this;
  }
  HardwareMemory &setControllers(std::vector<MemoryController> memoryControllers) {
    controllers = std::move(memoryControllers);
    return *this;
  }
};

// On-chip / inter-memory communication primitive supported by a channel.
enum class CommunicationMode : uint8_t {
  Unicast,
  Broadcast,
  PacketMulticast,
  Cascade,
  NeighborShared,
};

// Discrete DMA vs. pipelined on-chip streaming transfer model.
enum class TransferMode : uint8_t {
  Dma,
  Streaming,
};

// Endpoint node kind for directed HardwareChannel edges in G_hw = (V, E).
enum class GraphNodeKind : uint8_t {
  Memory,
  Compute,
};

// Concrete directed interconnect link, DMA engine, or direct memory port edge.
class HardwareChannel {
private:
  std::string name;
  std::string kind;
  std::string source;
  std::string target;
  GraphNodeKind sourceNodeKind = GraphNodeKind::Memory;
  GraphNodeKind targetNodeKind = GraphNodeKind::Memory;
  uint64_t minBytes = 0;
  std::optional<uint64_t> maxBytes;
  std::optional<double> startupLatency;
  std::optional<double> bandwidth;
  TimeUnit timeUnit = TimeUnit::Cycles;
  std::optional<double> clockFreqMHz;
  CommunicationMode commMode = CommunicationMode::Unicast;
  uint32_t maxFanout = 1;
  bool supportsInFlightRelayout = false;
  uint32_t repeatCountMax = 1;
  uint32_t portsPerChannel = 1;
  std::optional<uint32_t> maxDims;
  std::optional<uint64_t> maxStrideBytes;
  TransferMode transferMode = TransferMode::Dma;
  double initiationIntervalMs = 0.0;
  uint64_t fifoDepthBytes = 0;
  std::string resource;
  std::string domain;
  std::map<std::string, uint64_t> staticResourceDemands;

public:
  HardwareChannel() = default;
  HardwareChannel(std::string name, std::string kind, std::string source,
                  std::string target)
      : name(std::move(name)), kind(std::move(kind)), source(std::move(source)),
        target(std::move(target)) {}

  llvm::StringRef getName() const { return name; }
  llvm::StringRef getKind() const { return kind; }
  llvm::StringRef getSource() const { return source; }
  llvm::StringRef getTarget() const { return target; }
  GraphNodeKind getSourceNodeKind() const { return sourceNodeKind; }
  GraphNodeKind getTargetNodeKind() const { return targetNodeKind; }
  bool isDirectMemoryAccessEdge() const {
    return sourceNodeKind != targetNodeKind;
  }
  uint64_t getMinBytes() const { return minBytes; }
  std::optional<uint64_t> getMaxBytes() const { return maxBytes; }
  std::optional<double> getStartupLatency() const { return startupLatency; }
  std::optional<double> getBandwidth() const { return bandwidth; }
  TimeUnit getTimeUnit() const { return timeUnit; }
  std::optional<double> getClockFreqMHz() const { return clockFreqMHz; }
  CommunicationMode getCommunicationMode() const { return commMode; }
  uint32_t getMaxFanout() const { return maxFanout; }
  bool getSupportsInFlightRelayout() const { return supportsInFlightRelayout; }
  uint32_t getRepeatCountMax() const { return repeatCountMax; }
  uint32_t getPortsPerChannel() const { return portsPerChannel; }
  std::optional<uint32_t> getMaxDims() const { return maxDims; }
  std::optional<uint64_t> getMaxStrideBytes() const { return maxStrideBytes; }
  TransferMode getTransferMode() const { return transferMode; }
  double getInitiationIntervalMs() const { return initiationIntervalMs; }
  uint64_t getFifoDepthBytes() const { return fifoDepthBytes; }
  llvm::StringRef getResource() const { return resource; }
  llvm::StringRef getDomain() const { return domain; }
  const std::map<std::string, uint64_t> &getStaticResourceDemands() const {
    return staticResourceDemands;
  }

  HardwareChannel &setName(std::string channelName) {
    name = std::move(channelName);
    return *this;
  }
  HardwareChannel &setKind(std::string channelKind) {
    kind = std::move(channelKind);
    return *this;
  }
  HardwareChannel &setSource(std::string sourceId) {
    source = std::move(sourceId);
    return *this;
  }
  HardwareChannel &setTarget(std::string targetId) {
    target = std::move(targetId);
    return *this;
  }
  HardwareChannel &setEndpointNodeKinds(GraphNodeKind sourceKind,
                                        GraphNodeKind targetKind) {
    sourceNodeKind = sourceKind;
    targetNodeKind = targetKind;
    return *this;
  }
  HardwareChannel &setMinBytes(uint64_t bytes) {
    minBytes = bytes;
    return *this;
  }
  HardwareChannel &setMaxBytes(std::optional<uint64_t> bytes) {
    maxBytes = bytes;
    return *this;
  }
  HardwareChannel &setStartupLatency(std::optional<double> latency) {
    startupLatency = latency;
    return *this;
  }
  HardwareChannel &setBandwidth(std::optional<double> value) {
    bandwidth = value;
    return *this;
  }
  HardwareChannel &setTimeUnit(TimeUnit unit) {
    timeUnit = unit;
    return *this;
  }
  HardwareChannel &setClockFreqMHz(std::optional<double> freqMHz) {
    clockFreqMHz = freqMHz;
    return *this;
  }
  HardwareChannel &setCommunicationMode(CommunicationMode mode) {
    commMode = mode;
    return *this;
  }
  HardwareChannel &setMaxFanout(uint32_t fanout) {
    maxFanout = fanout;
    return *this;
  }
  HardwareChannel &setSupportsInFlightRelayout(bool supported) {
    supportsInFlightRelayout = supported;
    return *this;
  }
  HardwareChannel &setRepeatCountMax(uint32_t repeatMax) {
    repeatCountMax = repeatMax;
    return *this;
  }
  HardwareChannel &setPortsPerChannel(uint32_t portCount) {
    portsPerChannel = portCount;
    return *this;
  }
  HardwareChannel &setMaxDims(std::optional<uint32_t> dims) {
    maxDims = dims;
    return *this;
  }
  HardwareChannel &setMaxStrideBytes(std::optional<uint64_t> strideBytes) {
    maxStrideBytes = strideBytes;
    return *this;
  }
  HardwareChannel &setTransferMode(TransferMode mode) {
    transferMode = mode;
    return *this;
  }
  HardwareChannel &setInitiationIntervalMs(double intervalMs) {
    initiationIntervalMs = intervalMs;
    return *this;
  }
  HardwareChannel &setFifoDepthBytes(uint64_t depthBytes) {
    fifoDepthBytes = depthBytes;
    return *this;
  }
  HardwareChannel &setResource(std::string resourceId) {
    resource = std::move(resourceId);
    return *this;
  }
  HardwareChannel &setDomain(std::string domainId) {
    domain = std::move(domainId);
    return *this;
  }
  HardwareChannel &
  setStaticResourceDemands(std::map<std::string, uint64_t> demands) {
    staticResourceDemands = std::move(demands);
    return *this;
  }

  // Streaming-aware wall-clock transfer estimator in milliseconds.
  // For TransferMode::Dma, returns `startupMs + bytes / bandwidth`.
  // For TransferMode::Streaming with `streamTiles > 1`, returns
  // `startupMs + max((streamTiles - 1) * initiationIntervalMs, bwMs)`.
  std::optional<double>
  estimateTransferMs(uint64_t bytes, double *outStartupMs = nullptr,
                     double *outBodyMs = nullptr, uint64_t streamTiles = 1,
                     std::string *error = nullptr,
                     std::optional<double> fallbackClockFreqMHz =
                         std::nullopt) const;
};

// Summary of one direct memory access path available to a compute node in G_hw.
struct MemoryAccessInfo {
  std::string memoryName;
  std::string channelName;
  std::optional<double> accessLatencyCycles;
  std::optional<double> bandwidthBytesPerMs;
};

// Minimum-latency route found across the unified hardware graph G_hw = (V, E).
struct GraphPathResult {
  GraphNodeKind sourceNodeKind = GraphNodeKind::Memory;
  GraphNodeKind targetNodeKind = GraphNodeKind::Memory;
  std::vector<std::string> channelIds;
  double totalLatencyMs = 0.0;
};

// Derived coarse-grained summary aggregated over all resources and memories
// owned by `domainId` or any descendant domain in the physical topology graph.
struct DomainSubtreeSummary {
  std::string domainId;
  uint64_t computeResourceCount = 0;
  uint64_t totalComputeCapacity = 0;
  uint64_t communicationResourceCount = 0;
  uint64_t memoryNodeCount = 0;
  std::optional<uint64_t> totalMemoryCapacityBytes;
  std::optional<uint64_t> minMemoryCapacityBytes;
};

// Container of hardware domains, resources, N-level memories, and channels for
// a target spatial dataflow architecture.
class TargetArchitecture {
private:
  std::string name;
  std::optional<double> clockFreqMHz;
  std::optional<uint32_t> arrayCols;
  std::optional<uint32_t> arrayRows;
  std::vector<HardwareMemory> memories;
  std::vector<HardwareChannel> channels;
  llvm::StringMap<uint32_t> memoryIndexByName;
  llvm::StringMap<uint32_t> channelIndexByName;
  std::vector<ResourceDomain> domains;
  std::vector<HardwareResource> resources;
  llvm::StringMap<uint32_t> domainIndexById;
  llvm::StringMap<uint32_t> resourceIndexById;
  std::optional<llvm::json::Value> computeCapabilities;
  std::optional<llvm::json::Value> layoutProfileJson;

public:
  TargetArchitecture() = default;
  explicit TargetArchitecture(
      std::string name, std::optional<double> clockFreqMHz = std::nullopt)
      : name(std::move(name)), clockFreqMHz(clockFreqMHz) {}

  llvm::StringRef getName() const { return name; }
  std::optional<double> getClockFreqMHz() const { return clockFreqMHz; }
  std::optional<uint32_t> getArrayCols() const { return arrayCols; }
  std::optional<uint32_t> getArrayRows() const { return arrayRows; }
  llvm::ArrayRef<HardwareMemory> getMemories() const { return memories; }
  llvm::ArrayRef<HardwareChannel> getChannels() const { return channels; }
  llvm::ArrayRef<ResourceDomain> getDomains() const { return domains; }
  llvm::ArrayRef<HardwareResource> getResources() const { return resources; }
  const std::optional<llvm::json::Value> &getComputeCapabilities() const {
    return computeCapabilities;
  }
  const std::optional<llvm::json::Value> &getLayoutProfileJson() const {
    return layoutProfileJson;
  }

  TargetArchitecture &setName(std::string archName) {
    name = std::move(archName);
    return *this;
  }
  TargetArchitecture &setClockFreqMHz(std::optional<double> freqMHz) {
    clockFreqMHz = freqMHz;
    return *this;
  }
  TargetArchitecture &setArrayShape(std::optional<uint32_t> cols,
                                    std::optional<uint32_t> rows) {
    arrayCols = cols;
    arrayRows = rows;
    return *this;
  }
  TargetArchitecture &
  setComputeCapabilities(std::optional<llvm::json::Value> capabilities) {
    computeCapabilities = std::move(capabilities);
    return *this;
  }
  TargetArchitecture &
  setLayoutProfileJson(std::optional<llvm::json::Value> profile) {
    layoutProfileJson = std::move(profile);
    return *this;
  }

  uint32_t addDomain(ResourceDomain domain);
  uint32_t addResource(HardwareResource resource);
  uint32_t addMemory(HardwareMemory memory);
  uint32_t addChannel(HardwareChannel channel);

  const HardwareResource *getResource(uint32_t index) const {
    return index < resources.size() ? &resources[index] : nullptr;
  }

  const ResourceDomain *findDomain(llvm::StringRef id) const;
  const HardwareResource *findResource(llvm::StringRef id) const;
  const HardwareMemory *findMemory(llvm::StringRef name) const;
  const HardwareChannel *findChannel(llvm::StringRef name) const;

  // Domain hierarchy and coordinate queries.
  bool domainContains(llvm::StringRef ancestor,
                      llvm::StringRef descendant) const;
  std::optional<llvm::StringRef> resourceOwner(llvm::StringRef resourceId) const;
  std::vector<const ResourceDomain *> findDomainsAtCoordinate(
      llvm::StringRef parentDomainId,
      const std::map<std::string, int64_t> &coordinates) const;
  std::vector<const HardwareResource *>
  findResourcesInDomain(llvm::StringRef ancestorDomainId,
                        llvm::StringRef kindFilter = "") const;
  std::vector<const HardwareMemory *>
  findMemoriesInDomain(llvm::StringRef ancestorDomainId) const;
  DomainSubtreeSummary
  summarizeDomainSubtree(llvm::StringRef ancestorDomainId) const;

  // Fail-closed validation of domains (acyclic), resources (valid kinds, modes,
  // acyclic shared_resources), memories, and channels.
  bool validate(std::string &error) const;

  // Direct memory accessibility queries across Compute <-> Memory edges and
  // HardwareMemory::accessibleComputeUnits.
  bool isMemoryAccessible(llvm::StringRef memoryId,
                          llvm::StringRef resourceId) const;
  std::vector<MemoryAccessInfo>
  getAccessibleMemories(llvm::StringRef computeId) const;

  // Dijkstra minimum-latency routing across the unified hardware graph G_hw.
  bool findMinLatencyPath(GraphNodeKind sourceKind,
                          llvm::StringRef sourceNodeId,
                          GraphNodeKind targetKind,
                          llvm::StringRef targetNodeId, uint64_t payloadBytes,
                          GraphPathResult &result, std::string &error,
                          uint64_t streamTiles = 1) const;
  bool findMinLatencyPath(llvm::StringRef sourceNodeId,
                          llvm::StringRef targetNodeId, uint64_t payloadBytes,
                          GraphPathResult &result, std::string &error,
                          uint64_t streamTiles = 1) const;

  // Transitive spatial_static and spatial_temporal budget verifiers.
  bool checkStaticSpatialBudget(
      llvm::ArrayRef<std::map<std::string, uint64_t>> activeDemands,
      std::map<std::string, uint64_t> &usedSpatial, std::string &error) const;
  bool checkSpatialTemporalBudget(
      llvm::ArrayRef<std::vector<std::map<std::string, uint64_t>>> sliceDemands,
      std::map<std::string, uint64_t> &usedSpatial, std::string &error) const;

  // Parses and validates a declarative TargetArchitecture JSON object or file.
  static bool parseJson(const llvm::json::Value &json,
                        TargetArchitecture &result, std::string &error,
                        llvm::StringRef baseDir = "");
  static bool parseJsonFile(llvm::StringRef path, TargetArchitecture &result,
                            std::string &error);
};

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_ARCHITECTURE_TARGET_ARCHITECTURE_H
