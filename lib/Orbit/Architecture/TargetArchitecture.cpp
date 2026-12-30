//===- TargetArchitecture.cpp - Declarative hardware topology graph -------===//
//
// Core runtime model for TargetArchitecture: unit conversion, domain queries,
// 4-stage fail-closed validation, memory accessibility, Dijkstra shortest-path
// routing, and transitive spatial budget verification.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Architecture/TargetArchitecture.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <set>
#include <utility>

using namespace mlir::taskflow;

namespace {

bool tracksSpatialCapacity(llvm::StringRef mode) {
  return mode == "spatial_static" || mode == "spatial_temporal";
}

bool failArch(std::string &error, const std::string &message) {
  error = "target architecture: " + message;
  return false;
}

double toNanosecondsScale(TimeUnit unit) {
  switch (unit) {
  case TimeUnit::Nanoseconds:
    return 1.0;
  case TimeUnit::Microseconds:
    return 1e3;
  case TimeUnit::Milliseconds:
    return 1e6;
  case TimeUnit::Cycles:
    return 0.0;
  }
  return 0.0;
}

// Computes the transitive closure of resource demands via sharedResources.
// Uses max per implied target within one base demand map so shared ancestors
// are not double-counted inside a single reservation.
bool expandResourceDemands(const TargetArchitecture &arch,
                           const std::map<std::string, uint64_t> &baseDemands,
                           std::map<std::string, uint64_t> &expanded,
                           std::string &error) {
  expanded = baseDemands;
  for (size_t round = 0; round <= arch.getResources().size(); ++round) {
    bool changed = false;
    std::map<std::string, uint64_t> snapshot = expanded;
    for (const auto &entry : snapshot) {
      const HardwareResource *resource = arch.findResource(entry.first);
      if (!resource || entry.second == 0 || entry.second > resource->capacity) {
        return failArch(error,
                        "invalid or over-capacity reservation: " + entry.first);
      }
      if (!resource->enabled) {
        return failArch(error, "disabled resource reservation: " + entry.first);
      }
      for (const auto &share : resource->sharedResources) {
        if (share.second == 0 ||
            entry.second >
                std::numeric_limits<uint64_t>::max() / share.second) {
          return failArch(error,
                          "shared reservation overflow on " + entry.first);
        }
        const uint64_t implied = entry.second * share.second;
        if (expanded[share.first] < implied) {
          expanded[share.first] = implied;
          changed = true;
        }
      }
    }
    if (!changed) {
      return true;
    }
  }
  return failArch(error, "resource implication closure did not converge");
}

bool accumulateSpatialModeDemands(
    const TargetArchitecture &arch,
    llvm::ArrayRef<std::map<std::string, uint64_t>> demandMaps,
    llvm::StringRef targetMode, std::map<std::string, uint64_t> &accumulated,
    std::string &error) {
  for (const auto &baseDemands : demandMaps) {
    if (baseDemands.empty()) {
      continue;
    }
    std::map<std::string, uint64_t> expanded;
    if (!expandResourceDemands(arch, baseDemands, expanded, error)) {
      return false;
    }
    for (const auto &entry : expanded) {
      const HardwareResource *resource = arch.findResource(entry.first);
      if (!resource || resource->allocationMode != targetMode) {
        continue;
      }
      uint64_t &sum = accumulated[entry.first];
      if (entry.second > std::numeric_limits<uint64_t>::max() - sum) {
        return failArch(error, targetMode.str() + " budget overflow on " +
                                   entry.first);
      }
      sum += entry.second;
      if (sum > resource->capacity) {
        return failArch(error, targetMode.str() + " budget exceeded on " +
                                   entry.first + " (" + std::to_string(sum) +
                                   " > " + std::to_string(resource->capacity) +
                                   ")");
      }
    }
  }
  return true;
}

} // namespace

//===----------------------------------------------------------------------===//
// Time Unit Conversion & HardwareChannel Methods
//===----------------------------------------------------------------------===//

std::optional<TransferCost>
mlir::taskflow::convertTransferCost(TransferCost cost, TimeUnit targetUnit,
                                    std::optional<double> clockFreqMHz) {
  if (!std::isfinite(cost.value)) {
    return std::nullopt;
  }
  if (cost.unit == targetUnit) {
    return cost;
  }
  if (cost.unit != TimeUnit::Cycles && targetUnit != TimeUnit::Cycles) {
    double result =
        cost.value *
        (toNanosecondsScale(cost.unit) / toNanosecondsScale(targetUnit));
    return TransferCost{result, targetUnit};
  }
  if (!clockFreqMHz || !std::isfinite(*clockFreqMHz) || *clockFreqMHz <= 0.0) {
    return std::nullopt;
  }
  const double nsPerCycle = 1e3 / (*clockFreqMHz);
  const double result =
      cost.unit == TimeUnit::Cycles
          ? (cost.value * nsPerCycle) / toNanosecondsScale(targetUnit)
          : (cost.value * toNanosecondsScale(cost.unit)) / nsPerCycle;
  return TransferCost{result, targetUnit};
}

std::optional<double> HardwareChannel::estimateTransferMs(
    uint64_t bytes, double *outStartupMs, double *outBodyMs,
    uint64_t streamTiles, std::string *error,
    std::optional<double> fallbackClockFreqMHz) const {
  auto failEstimate = [&](const std::string &message) -> std::optional<double> {
    if (error) {
      *error = "channel '" + name + "': " + message;
    }
    return std::nullopt;
  };
  if (streamTiles == 0) {
    return failEstimate("streamTiles must be >= 1");
  }
  const double rawStartup = startupLatency.value_or(0.0);
  if (!std::isfinite(initiationIntervalMs) || initiationIntervalMs < 0.0 ||
      !std::isfinite(rawStartup) || rawStartup < 0.0 ||
      (bandwidth && (!std::isfinite(*bandwidth) || *bandwidth < 0.0))) {
    return failEstimate("invalid non-finite or negative cost field");
  }
  if (bytes > 0 && (!bandwidth || *bandwidth <= 0.0)) {
    return failEstimate("uncalibrated bandwidth for non-zero payload");
  }

  const std::optional<double> effectiveClock =
      clockFreqMHz ? clockFreqMHz : fallbackClockFreqMHz;
  auto startupConverted = convertTransferCost(
      TransferCost{rawStartup, timeUnit}, TimeUnit::Milliseconds,
      effectiveClock);
  if (!startupConverted || !std::isfinite(startupConverted->value)) {
    return failEstimate("cannot convert startupLatency to ms");
  }
  double bandwidthMs = 0.0;
  if (bytes > 0) {
    auto bodyConverted = convertTransferCost(
        TransferCost{static_cast<double>(bytes) / *bandwidth, timeUnit},
        TimeUnit::Milliseconds, effectiveClock);
    if (!bodyConverted || !std::isfinite(bodyConverted->value)) {
      return failEstimate("cannot convert body duration to ms");
    }
    bandwidthMs = bodyConverted->value;
  }

  double bodyMs = bandwidthMs;
  if (transferMode == TransferMode::Streaming) {
    const double pipelineMs =
        (streamTiles > 1 && initiationIntervalMs > 0.0)
            ? static_cast<double>(streamTiles - 1) * initiationIntervalMs
            : bandwidthMs;
    bodyMs = std::max(pipelineMs, bandwidthMs);
  }
  const double totalMs = startupConverted->value + bodyMs;
  if (!std::isfinite(totalMs)) {
    return failEstimate("non-finite transfer time estimate");
  }
  if (outStartupMs) {
    *outStartupMs = startupConverted->value;
  }
  if (outBodyMs) {
    *outBodyMs = bodyMs;
  }
  return totalMs;
}

//===----------------------------------------------------------------------===//
// TargetArchitecture Registration, Lookups & Domain Queries
//===----------------------------------------------------------------------===//

uint32_t TargetArchitecture::addDomain(ResourceDomain domain) {
  uint32_t index = static_cast<uint32_t>(domains.size());
  domainIndexById.try_emplace(domain.id, index);
  domains.push_back(std::move(domain));
  return index;
}

uint32_t TargetArchitecture::addResource(HardwareResource resource) {
  uint32_t index = static_cast<uint32_t>(resources.size());
  resourceIndexById.try_emplace(resource.id, index);
  resources.push_back(std::move(resource));
  return index;
}

uint32_t TargetArchitecture::addMemory(HardwareMemory memory) {
  uint32_t index = static_cast<uint32_t>(memories.size());
  memoryIndexByName.try_emplace(memory.getName(), index);
  memories.push_back(std::move(memory));
  return index;
}

uint32_t TargetArchitecture::addChannel(HardwareChannel channel) {
  if (!channel.getClockFreqMHz() && clockFreqMHz) {
    channel.setClockFreqMHz(clockFreqMHz);
  }
  uint32_t index = static_cast<uint32_t>(channels.size());
  channelIndexByName.try_emplace(channel.getName(), index);
  channels.push_back(std::move(channel));
  return index;
}

const ResourceDomain *TargetArchitecture::findDomain(llvm::StringRef id) const {
  auto it = domainIndexById.find(id);
  return it != domainIndexById.end() ? &domains[it->second] : nullptr;
}

const HardwareResource *
TargetArchitecture::findResource(llvm::StringRef id) const {
  auto it = resourceIndexById.find(id);
  return it != resourceIndexById.end() ? &resources[it->second] : nullptr;
}

const HardwareMemory *
TargetArchitecture::findMemory(llvm::StringRef name) const {
  auto it = memoryIndexByName.find(name);
  return it != memoryIndexByName.end() ? &memories[it->second] : nullptr;
}

const HardwareChannel *
TargetArchitecture::findChannel(llvm::StringRef name) const {
  auto it = channelIndexByName.find(name);
  return it != channelIndexByName.end() ? &channels[it->second] : nullptr;
}

bool TargetArchitecture::domainContains(llvm::StringRef ancestor,
                                        llvm::StringRef descendant) const {
  if (ancestor.empty() || descendant.empty() || !findDomain(ancestor) ||
      !findDomain(descendant)) {
    return false;
  }
  std::set<std::string> visited;
  std::string currentDomainId = descendant.str();
  while (!currentDomainId.empty()) {
    if (currentDomainId == ancestor) {
      return true;
    }
    if (!visited.insert(currentDomainId).second) {
      return false;
    }
    const ResourceDomain *domain = findDomain(currentDomainId);
    if (!domain) {
      return false;
    }
    currentDomainId = domain->parent;
  }
  return false;
}

std::optional<llvm::StringRef>
TargetArchitecture::resourceOwner(llvm::StringRef resourceId) const {
  const HardwareResource *resource = findResource(resourceId);
  if (!resource || resource->domain.empty() || !findDomain(resource->domain)) {
    return std::nullopt;
  }
  return llvm::StringRef(resource->domain);
}

std::vector<const ResourceDomain *> TargetArchitecture::findDomainsAtCoordinate(
    llvm::StringRef parentDomainId,
    const std::map<std::string, int64_t> &coordinates) const {
  std::vector<const ResourceDomain *> matches;
  for (const ResourceDomain &domain : domains) {
    if (!parentDomainId.empty() && domain.parent != parentDomainId) {
      continue;
    }
    if (domain.coordinates == coordinates) {
      matches.push_back(&domain);
    }
  }
  return matches;
}

std::vector<const HardwareResource *>
TargetArchitecture::findResourcesInDomain(llvm::StringRef ancestorDomainId,
                                          llvm::StringRef kindFilter) const {
  std::vector<const HardwareResource *> matches;
  for (const HardwareResource &resource : resources) {
    if (!kindFilter.empty() && resource.kind != kindFilter) {
      continue;
    }
    if (!resource.domain.empty() &&
        domainContains(ancestorDomainId, resource.domain)) {
      matches.push_back(&resource);
    }
  }
  return matches;
}

std::vector<const HardwareMemory *>
TargetArchitecture::findMemoriesInDomain(llvm::StringRef ancestorDomainId) const {
  std::vector<const HardwareMemory *> matches;
  for (const HardwareMemory &memory : memories) {
    if (!memory.getDomain().empty() &&
        domainContains(ancestorDomainId, memory.getDomain())) {
      matches.push_back(&memory);
    }
  }
  return matches;
}

DomainSubtreeSummary TargetArchitecture::summarizeDomainSubtree(
    llvm::StringRef ancestorDomainId) const {
  DomainSubtreeSummary summary;
  summary.domainId = ancestorDomainId.str();
  for (const HardwareResource &resource : resources) {
    if (resource.domain.empty() ||
        !domainContains(ancestorDomainId, resource.domain)) {
      continue;
    }
    if (resource.kind == "compute") {
      ++summary.computeResourceCount;
      if (resource.capacity >
          std::numeric_limits<uint64_t>::max() - summary.totalComputeCapacity) {
        summary.totalComputeCapacity = std::numeric_limits<uint64_t>::max();
      } else {
        summary.totalComputeCapacity += resource.capacity;
      }
    } else if (resource.kind == "communication") {
      ++summary.communicationResourceCount;
    }
  }
  uint64_t totalBytes = 0;
  bool allBounded = true;
  bool overflowed = false;
  for (const HardwareMemory &memory : memories) {
    if (memory.getDomain().empty() ||
        !domainContains(ancestorDomainId, memory.getDomain())) {
      continue;
    }
    ++summary.memoryNodeCount;
    if (!memory.getCapacityBytes()) {
      allBounded = false;
      continue;
    }
    const uint64_t cap = *memory.getCapacityBytes();
    if (!summary.minMemoryCapacityBytes ||
        cap < *summary.minMemoryCapacityBytes) {
      summary.minMemoryCapacityBytes = cap;
    }
    if (cap > std::numeric_limits<uint64_t>::max() - totalBytes) {
      overflowed = true;
    } else {
      totalBytes += cap;
    }
  }
  if (summary.memoryNodeCount > 0 && allBounded && !overflowed) {
    summary.totalMemoryCapacityBytes = totalBytes;
  }
  return summary;
}

//===----------------------------------------------------------------------===//
// Fail-Closed Validation, Accessibility, Routing & Spatial Budgets
//===----------------------------------------------------------------------===//

bool TargetArchitecture::validate(std::string &error) const {
  error.clear();
  if (clockFreqMHz && (!std::isfinite(*clockFreqMHz) || *clockFreqMHz <= 0.0)) {
    return failArch(error, "clock_freq_mhz must be finite and > 0");
  }
  if ((arrayCols && *arrayCols == 0) || (arrayRows && *arrayRows == 0)) {
    return failArch(error, "array dimensions must be > 0 when set");
  }

  // 1. Validate domain DAG.
  std::map<std::string, std::string> domainParents;
  for (const ResourceDomain &domain : domains) {
    for (const auto &axis : domain.coordinates) {
      if (axis.first.empty()) {
        return failArch(error, "empty domain coordinate axis");
      }
    }
    if (domain.id.empty() || domain.kind.empty() ||
        !domainParents.emplace(domain.id, domain.parent).second) {
      return failArch(error, "invalid or duplicate domain '" + domain.id + "'");
    }
  }
  for (const ResourceDomain &domain : domains) {
    std::set<std::string> visited;
    std::string currentDomainId = domain.id;
    while (!currentDomainId.empty()) {
      auto foundParent = domainParents.find(currentDomainId);
      if (foundParent == domainParents.end() ||
          !visited.insert(currentDomainId).second) {
        return failArch(error, "unknown parent or cyclic domain ownership");
      }
      currentDomainId = foundParent->second;
    }
  }
  auto validDomain = [&](llvm::StringRef id) {
    return id.empty() || domainParents.count(id.str()) > 0;
  };

  // 2. Validate resources and acyclic shared implications.
  std::set<std::string> seenResources;
  for (const HardwareResource &resource : resources) {
    const bool validKind =
        (resource.kind == "compute" || resource.kind == "communication" ||
         resource.kind == "shared");
    const bool validMode = (resource.allocationMode == "temporal" ||
                            tracksSpatialCapacity(resource.allocationMode));
    if (resource.id.empty() || !seenResources.insert(resource.id).second ||
        resource.capacity == 0 || !validDomain(resource.domain) || !validKind ||
        !validMode ||
        (resource.reconfigLatencyMs &&
         (!std::isfinite(*resource.reconfigLatencyMs) ||
          *resource.reconfigLatencyMs < 0.0))) {
      return failArch(error, "invalid resource '" + resource.id + "'");
    }
  }
  std::map<std::string, int> visitState;
  std::function<bool(const HardwareResource &)> checkAcyclic =
      [&](const HardwareResource &resource) {
        int &state = visitState[resource.id];
        if (state == 1) {
          return false;
        }
        if (state == 2) {
          return true;
        }
        state = 1;
        for (const auto &entry : resource.sharedResources) {
          const HardwareResource *target = findResource(entry.first);
          if (!target || entry.second == 0 || entry.second > target->capacity ||
              !checkAcyclic(*target)) {
            return false;
          }
        }
        state = 2;
        return true;
      };
  for (const HardwareResource &resource : resources) {
    if (!checkAcyclic(resource)) {
      return failArch(error, "invalid or cyclic shared_resources on '" +
                                 resource.id + "'");
    }
  }

  // 3. Validate memories, controllers, and compute accessibility.
  if (memories.empty()) {
    return failArch(error, "at least one memory is required");
  }
  std::set<std::string> seenMemories;
  for (const HardwareMemory &memory : memories) {
    if (memory.getName().empty() ||
        !seenMemories.insert(memory.getName().str()).second ||
        memory.getAlignmentBytes() == 0 || !validDomain(memory.getDomain()) ||
        (memory.getCapacityBytes() && *memory.getCapacityBytes() == 0)) {
      return failArch(error, "invalid or duplicate memory '" +
                                 memory.getName().str() + "'");
    }
    if ((memory.getAccessCycles() &&
         (!std::isfinite(*memory.getAccessCycles()) ||
          *memory.getAccessCycles() < 0.0)) ||
        (memory.getBandwidth() && (!std::isfinite(*memory.getBandwidth()) ||
                                   *memory.getBandwidth() < 0.0))) {
      return failArch(error, "invalid numeric parameter on memory '" +
                                 memory.getName().str() + "'");
    }
    for (const auto &latencyEntry : memory.getComputeUnitAccessCycles()) {
      if (latencyEntry.getKey().empty() ||
          !std::isfinite(latencyEntry.getValue()) ||
          latencyEntry.getValue() < 0.0) {
        return failArch(error, "invalid accessor_latency_cycles on '" +
                                   memory.getName().str() + "'");
      }
    }
    if (!resources.empty()) {
      std::set<std::string> seenAccessors;
      for (const std::string &accessorId : memory.getAccessibleComputeUnits()) {
        const HardwareResource *accessor = findResource(accessorId);
        if (!accessor || accessor->kind != "compute" ||
            !seenAccessors.insert(accessorId).second) {
          return failArch(error, "unknown or duplicate compute accessor '" +
                                     accessorId + "' on '" +
                                     memory.getName().str() + "'");
        }
      }
    }
    std::set<uint32_t> seenPortCounts;
    for (uint32_t portCount : memory.getSupportedPortCounts()) {
      if (portCount == 0 || !seenPortCounts.insert(portCount).second) {
        return failArch(error, "invalid or duplicate supported_port_counts on '" +
                                   memory.getName().str() + "'");
      }
    }
    std::set<std::string> seenControllers;
    uint64_t totalConcurrencyChannels = 0;
    for (const MemoryController &controller : memory.getControllers()) {
      if (controller.id.empty() ||
          !seenControllers.insert(controller.id).second ||
          controller.bindingTag.empty() || controller.concurrencyChannels == 0 ||
          (controller.capacityBytes && *controller.capacityBytes == 0) ||
          !std::isfinite(controller.bandwidthBytesPerMs) ||
          controller.bandwidthBytesPerMs <= 0.0 ||
          !std::isfinite(controller.singlePortFloor) ||
          controller.singlePortFloor <= 0.0 ||
          controller.singlePortFloor > 1.0 ||
          !std::isfinite(controller.contentionPenaltyPerExtraPort) ||
          controller.contentionPenaltyPerExtraPort < 0.0 ||
          !std::isfinite(controller.minEfficiency) ||
          controller.minEfficiency <= 0.0 || controller.minEfficiency > 1.0) {
        return failArch(error, "invalid controller '" + controller.id +
                                   "' on memory '" + memory.getName().str() +
                                   "'");
      }
      totalConcurrencyChannels += controller.concurrencyChannels;
      if (totalConcurrencyChannels > std::numeric_limits<uint32_t>::max()) {
        return failArch(error, "total controller concurrency_channels exceeds "
                               "uint32_t range on memory '" +
                                   memory.getName().str() + "'");
      }
    }
  }

  // Every memory must be reachable by at least one compute unit — either
  // directly or transitively through a Memory <-> Memory DMA/streaming path.
  if (!resources.empty()) {
    std::set<std::string> reachableMemories;
    std::vector<std::string> frontier;
    for (const HardwareMemory &memory : memories) {
      if (!memory.getAccessibleComputeUnits().empty() &&
          reachableMemories.insert(memory.getName().str()).second) {
        frontier.push_back(memory.getName().str());
      }
    }
    std::map<std::string, std::vector<std::string>> memAdj;
    for (const HardwareChannel &channel : channels) {
      if (channel.isDirectMemoryAccessEdge()) {
        const std::string memId =
            channel.getSourceNodeKind() == GraphNodeKind::Memory
                ? channel.getSource().str()
                : channel.getTarget().str();
        if (seenMemories.count(memId) &&
            reachableMemories.insert(memId).second) {
          frontier.push_back(memId);
        }
      } else if (channel.getSourceNodeKind() == GraphNodeKind::Memory &&
                 channel.getTargetNodeKind() == GraphNodeKind::Memory) {
        const std::string src = channel.getSource().str();
        const std::string dst = channel.getTarget().str();
        if (seenMemories.count(src) && seenMemories.count(dst)) {
          memAdj[src].push_back(dst);
          memAdj[dst].push_back(src);
        }
      }
    }
    for (size_t head = 0; head < frontier.size(); ++head) {
      auto it = memAdj.find(frontier[head]);
      if (it == memAdj.end()) {
        continue;
      }
      for (const std::string &neighbor : it->second) {
        if (reachableMemories.insert(neighbor).second) {
          frontier.push_back(neighbor);
        }
      }
    }
    for (const HardwareMemory &memory : memories) {
      if (!reachableMemories.count(memory.getName().str())) {
        return failArch(error, "memory '" + memory.getName().str() +
                                   "' requires accessible_resources or a "
                                   "direct compute<->memory edge");
      }
    }
  }

  // 4. Validate channels/edges in the unified hardware topology graph.
  auto validateEndpoint = [&](GraphNodeKind nodeKind,
                              llvm::StringRef endpointId) -> bool {
    if (nodeKind == GraphNodeKind::Memory) {
      return findMemory(endpointId) != nullptr;
    }
    const HardwareResource *resource = findResource(endpointId);
    return resource != nullptr && resource->kind == "compute";
  };

  std::set<std::string> seenChannels;
  for (const HardwareChannel &channel : channels) {
    if (channel.getName().empty() ||
        !seenChannels.insert(channel.getName().str()).second ||
        !validDomain(channel.getDomain())) {
      return failArch(error, "invalid or duplicate channel '" +
                                 channel.getName().str() + "'");
    }
    const GraphNodeKind sourceKind = channel.getSourceNodeKind();
    const GraphNodeKind targetKind = channel.getTargetNodeKind();
    if (!resources.empty() || sourceKind == GraphNodeKind::Memory) {
      if (!validateEndpoint(sourceKind, channel.getSource())) {
        return failArch(error, "invalid channel source endpoint '" +
                                   channel.getSource().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (!resources.empty() || targetKind == GraphNodeKind::Memory) {
      if (!validateEndpoint(targetKind, channel.getTarget())) {
        return failArch(error, "invalid channel target endpoint '" +
                                   channel.getTarget().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (sourceKind == targetKind && channel.getSource() == channel.getTarget()) {
      const bool allowSelf =
          (channel.getCommunicationMode() == CommunicationMode::Cascade ||
           channel.getCommunicationMode() ==
               CommunicationMode::NeighborShared ||
           channel.getTransferMode() == TransferMode::Streaming);
      if (!allowSelf) {
        return failArch(error, "self-loop channel requires streaming/cascade "
                               "mode on '" +
                                   channel.getName().str() + "'");
      }
    }
    if (!channel.getResource().empty() ||
        (!resources.empty() && sourceKind == GraphNodeKind::Memory &&
         targetKind == GraphNodeKind::Memory)) {
      const HardwareResource *linkResource = findResource(channel.getResource());
      if (!linkResource || linkResource->kind != "communication") {
        return failArch(error, "invalid channel resource '" +
                                   channel.getResource().str() + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
    if ((channel.getMaxBytes() &&
         *channel.getMaxBytes() < channel.getMinBytes()) ||
        (channel.getStartupLatency() &&
         (!std::isfinite(*channel.getStartupLatency()) ||
          *channel.getStartupLatency() < 0.0)) ||
        (channel.getBandwidth() && (!std::isfinite(*channel.getBandwidth()) ||
                                    *channel.getBandwidth() < 0.0)) ||
        (channel.getClockFreqMHz() &&
         (!std::isfinite(*channel.getClockFreqMHz()) ||
          *channel.getClockFreqMHz() <= 0.0)) ||
        channel.getMaxFanout() == 0 || channel.getRepeatCountMax() == 0 ||
        channel.getPortsPerChannel() == 0 ||
        !std::isfinite(channel.getInitiationIntervalMs()) ||
        channel.getInitiationIntervalMs() < 0.0) {
      return failArch(error, "invalid parameter on channel '" +
                                 channel.getName().str() + "'");
    }
    for (const auto &demand : channel.getStaticResourceDemands()) {
      const HardwareResource *target = findResource(demand.first);
      if (!target || demand.second == 0 ||
          !tracksSpatialCapacity(target->allocationMode) ||
          demand.second > target->capacity) {
        return failArch(error, "invalid static_resource_demands '" +
                                   demand.first + "' on '" +
                                   channel.getName().str() + "'");
      }
    }
  }
  return true;
}

bool TargetArchitecture::isMemoryAccessible(llvm::StringRef memoryId,
                                            llvm::StringRef resourceId) const {
  const HardwareMemory *memory = findMemory(memoryId);
  const HardwareResource *resource = findResource(resourceId);
  if (!memory || !resource || resource->kind != "compute" ||
      !resource->enabled) {
    return false;
  }
  if (llvm::is_contained(memory->getAccessibleComputeUnits(), resourceId)) {
    return true;
  }
  for (const HardwareChannel &channel : channels) {
    if (!channel.isDirectMemoryAccessEdge()) {
      continue;
    }
    if ((channel.getSourceNodeKind() == GraphNodeKind::Compute &&
         channel.getSource() == resourceId &&
         channel.getTarget() == memoryId) ||
        (channel.getTargetNodeKind() == GraphNodeKind::Compute &&
         channel.getTarget() == resourceId &&
         channel.getSource() == memoryId)) {
      return true;
    }
  }
  return false;
}

std::vector<MemoryAccessInfo>
TargetArchitecture::getAccessibleMemories(llvm::StringRef computeId) const {
  std::vector<MemoryAccessInfo> result;
  const HardwareResource *resource = findResource(computeId);
  if (!resource || resource->kind != "compute" || !resource->enabled) {
    return result;
  }

  std::set<std::string> seenMemories;
  for (const HardwareChannel &channel : channels) {
    if (!channel.isDirectMemoryAccessEdge()) {
      continue;
    }
    llvm::StringRef memoryName;
    if (channel.getSourceNodeKind() == GraphNodeKind::Compute &&
        channel.getSource() == computeId) {
      memoryName = channel.getTarget();
    } else if (channel.getTargetNodeKind() == GraphNodeKind::Compute &&
               channel.getTarget() == computeId) {
      memoryName = channel.getSource();
    } else {
      continue;
    }
    const HardwareMemory *memory = findMemory(memoryName);
    if (!memory || !seenMemories.insert(memoryName.str()).second) {
      continue;
    }
    MemoryAccessInfo info;
    info.memoryName = memoryName.str();
    info.channelName = channel.getName().str();
    if (auto startup = channel.getStartupLatency()) {
      if (auto convertedCycles = convertTransferCost(
              TransferCost{*startup, channel.getTimeUnit()}, TimeUnit::Cycles,
              channel.getClockFreqMHz() ? channel.getClockFreqMHz()
                                        : clockFreqMHz)) {
        info.accessLatencyCycles = convertedCycles->value;
      }
    }
    if (!info.accessLatencyCycles) {
      info.accessLatencyCycles = memory->getAccessCyclesFor(computeId);
    }
    if (auto channelBandwidth = channel.getBandwidth();
        channelBandwidth && *channelBandwidth > 0.0) {
      double startupMs = 0.0;
      double bodyMs = 0.0;
      if (channel.estimateTransferMs(1, &startupMs, &bodyMs, 1, nullptr,
                                     clockFreqMHz) &&
          bodyMs > 0.0) {
        info.bandwidthBytesPerMs = 1.0 / bodyMs;
      }
    } else if (auto memoryBandwidth = memory->getBandwidth();
               memoryBandwidth && std::isfinite(*memoryBandwidth) &&
               *memoryBandwidth > 0.0) {
      info.bandwidthBytesPerMs = *memoryBandwidth;
    }
    result.push_back(std::move(info));
  }

  for (const HardwareMemory &memory : memories) {
    if (!llvm::is_contained(memory.getAccessibleComputeUnits(), computeId) ||
        !seenMemories.insert(memory.getName().str()).second) {
      continue;
    }
    MemoryAccessInfo info;
    info.memoryName = memory.getName().str();
    info.accessLatencyCycles = memory.getAccessCyclesFor(computeId);
    if (auto memoryBandwidth = memory.getBandwidth();
        memoryBandwidth && std::isfinite(*memoryBandwidth) &&
        *memoryBandwidth > 0.0) {
      info.bandwidthBytesPerMs = *memoryBandwidth;
    }
    result.push_back(std::move(info));
  }
  return result;
}

bool TargetArchitecture::findMinLatencyPath(
    GraphNodeKind sourceKind, llvm::StringRef sourceNodeId,
    GraphNodeKind targetKind, llvm::StringRef targetNodeId,
    uint64_t payloadBytes, GraphPathResult &result, std::string &error,
    uint64_t streamTiles) const {
  result = {};
  if (!validate(error)) {
    return false;
  }
  auto isActiveTypedNode = [&](GraphNodeKind nodeKind,
                               llvm::StringRef nodeId) -> bool {
    if (nodeKind == GraphNodeKind::Memory) {
      return findMemory(nodeId) != nullptr;
    }
    const HardwareResource *resource = findResource(nodeId);
    return resource != nullptr && resource->kind == "compute" &&
           resource->enabled;
  };
  if (!isActiveTypedNode(sourceKind, sourceNodeId) ||
      !isActiveTypedNode(targetKind, targetNodeId)) {
    return failArch(error, "unknown or disabled graph path endpoint");
  }
  result.sourceNodeKind = sourceKind;
  result.targetNodeKind = targetKind;

  using NodeKey = std::pair<GraphNodeKind, std::string>;
  const NodeKey sourceKey{sourceKind, sourceNodeId.str()};
  const NodeKey targetKey{targetKind, targetNodeId.str()};
  if (sourceKey == targetKey) {
    return true;
  }

  using QueueEntry = std::pair<double, NodeKey>;
  std::priority_queue<QueueEntry, std::vector<QueueEntry>,
                      std::greater<QueueEntry>>
      frontier;
  std::map<NodeKey, double> bestLatencyByNode;
  std::map<NodeKey, std::pair<NodeKey, std::string>> predecessors;

  bestLatencyByNode[sourceKey] = 0.0;
  frontier.push({0.0, sourceKey});

  while (!frontier.empty()) {
    const auto [currentLatencyMs, currentNode] = frontier.top();
    frontier.pop();
    if (currentLatencyMs > bestLatencyByNode[currentNode]) {
      continue;
    }
    if (currentNode == targetKey) {
      result.totalLatencyMs = currentLatencyMs;
      for (NodeKey traceNode = currentNode; traceNode != sourceKey;
           traceNode = predecessors.at(traceNode).first) {
        result.channelIds.push_back(predecessors.at(traceNode).second);
      }
      std::reverse(result.channelIds.begin(), result.channelIds.end());
      return true;
    }
    for (const HardwareChannel &channel : channels) {
      if (channel.getSourceNodeKind() != currentNode.first ||
          channel.getSource() != currentNode.second) {
        continue;
      }
      if (!channel.getResource().empty()) {
        const HardwareResource *commResource =
            findResource(channel.getResource());
        if (!commResource || !commResource->enabled) {
          continue;
        }
      }
      const NodeKey nextNode{channel.getTargetNodeKind(),
                             channel.getTarget().str()};
      if (!isActiveTypedNode(nextNode.first, nextNode.second)) {
        continue;
      }
      if (payloadBytes < channel.getMinBytes() ||
          (channel.getMaxBytes() && payloadBytes > *channel.getMaxBytes())) {
        continue;
      }
      auto edgeLatencyMs = channel.estimateTransferMs(
          payloadBytes, nullptr, nullptr, streamTiles, nullptr, clockFreqMHz);
      if (!edgeLatencyMs) {
        continue;
      }
      const double candidateLatencyMs = currentLatencyMs + *edgeLatencyMs;
      if (!std::isfinite(candidateLatencyMs)) {
        continue;
      }
      auto existing = bestLatencyByNode.find(nextNode);
      if (existing == bestLatencyByNode.end() ||
          candidateLatencyMs < existing->second) {
        bestLatencyByNode[nextNode] = candidateLatencyMs;
        predecessors[nextNode] = {currentNode, channel.getName().str()};
        frontier.push({candidateLatencyMs, nextNode});
      }
    }
  }
  result = {};
  return failArch(error, "no calibrated active graph path from '" +
                             sourceNodeId.str() + "' to '" +
                             targetNodeId.str() + "'");
}

bool TargetArchitecture::findMinLatencyPath(llvm::StringRef sourceNodeId,
                                            llvm::StringRef targetNodeId,
                                            uint64_t payloadBytes,
                                            GraphPathResult &result,
                                            std::string &error,
                                            uint64_t streamTiles) const {
  result = {};
  if (!validate(error)) {
    return false;
  }
  auto resolveNodeKind = [&](llvm::StringRef nodeId,
                             GraphNodeKind &resolvedKind) -> bool {
    const bool hasMemory = findMemory(nodeId) != nullptr;
    const HardwareResource *resource = findResource(nodeId);
    const bool hasCompute = resource != nullptr && resource->kind == "compute";
    if (hasMemory && hasCompute) {
      return failArch(error, "ambiguous graph path endpoint '" + nodeId.str() +
                                 "' matches both memory and compute; specify "
                                 "GraphNodeKind");
    }
    if (hasMemory) {
      resolvedKind = GraphNodeKind::Memory;
      return true;
    }
    if (hasCompute && resource->enabled) {
      resolvedKind = GraphNodeKind::Compute;
      return true;
    }
    return failArch(error, "unknown or disabled graph path endpoint");
  };

  GraphNodeKind sourceKind = GraphNodeKind::Memory;
  GraphNodeKind targetKind = GraphNodeKind::Memory;
  if (!resolveNodeKind(sourceNodeId, sourceKind) ||
      !resolveNodeKind(targetNodeId, targetKind)) {
    return false;
  }
  return findMinLatencyPath(sourceKind, sourceNodeId, targetKind, targetNodeId,
                            payloadBytes, result, error, streamTiles);
}

bool TargetArchitecture::checkStaticSpatialBudget(
    llvm::ArrayRef<std::map<std::string, uint64_t>> activeDemands,
    std::map<std::string, uint64_t> &usedSpatial, std::string &error) const {
  usedSpatial.clear();
  if (!validate(error)) {
    return false;
  }
  std::map<std::string, uint64_t> accumulated;
  if (!accumulateSpatialModeDemands(*this, activeDemands, "spatial_static",
                                    accumulated, error)) {
    return false;
  }
  usedSpatial = std::move(accumulated);
  return true;
}

bool TargetArchitecture::checkSpatialTemporalBudget(
    llvm::ArrayRef<std::vector<std::map<std::string, uint64_t>>> sliceDemands,
    std::map<std::string, uint64_t> &usedSpatial, std::string &error) const {
  usedSpatial.clear();
  if (!validate(error)) {
    return false;
  }
  for (const auto &demandsInSlice : sliceDemands) {
    std::map<std::string, uint64_t> sliceUsed;
    if (!accumulateSpatialModeDemands(*this, demandsInSlice, "spatial_temporal",
                                      sliceUsed, error)) {
      return false;
    }
    for (const auto &entry : sliceUsed) {
      uint64_t &peak = usedSpatial[entry.first];
      if (entry.second > peak) {
        peak = entry.second;
      }
    }
  }
  return true;
}
