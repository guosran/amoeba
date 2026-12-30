//===- target-architecture-graph.cpp - TargetArchitecture graph core tests ===//
//
// Programmatic unit tests for TargetArchitecture's unified hardware graph,
// multi-CGRA routing/masking, heterogeneous domain/spatial budgets, streaming
// vs. DMA latency modeling, controller invariants, and validation contracts.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Architecture/TargetArchitecture.h"
#include "../Common/OrbitTestBase.h"

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace mlir::taskflow;
using orbit_test::nearEqual;

namespace {

void expectError(bool succeeded, const std::string &error, const char *needle,
                 const char *label) {
  ORBIT_CHECK_MSG(
      !succeeded && error.find(needle) != std::string::npos,
      std::string(label) + ": expected '" + needle + "', got ok=" +
          std::to_string(succeeded) + " err='" + error + "'");
}

HardwareResource makeRes(std::string id, std::string kind, uint64_t capacity,
                         std::string domain = "",
                         std::string mode = "temporal", bool enabled = true) {
  HardwareResource resource;
  resource.id = std::move(id);
  resource.kind = std::move(kind);
  resource.capacity = capacity;
  resource.domain = std::move(domain);
  resource.allocationMode = std::move(mode);
  resource.enabled = enabled;
  return resource;
}

MemoryController makeCtrl(std::string id, std::string tag,
                          std::optional<uint32_t> bank, uint32_t concurrency,
                          double bandwidthBytesPerMs) {
  MemoryController controller;
  controller.id = std::move(id);
  controller.bindingTag = std::move(tag);
  controller.bankId = bank;
  controller.reachablePorts = 4;
  controller.concurrencyChannels = concurrency;
  controller.bandwidthBytesPerMs = bandwidthBytesPerMs;
  return controller;
}

TargetArchitecture buildMinimalValidArch() {
  TargetArchitecture arch("minimal", 1000.0);
  arch.addDomain(ResourceDomain{"soc", "", "device", {}});
  arch.addResource(makeRes("pe0", "compute", 4, "soc", "spatial_temporal"));
  arch.addResource(makeRes("dma0", "communication", 1, "soc"));
  arch.addMemory(HardwareMemory("dram", "dram", 1ULL << 20, 64)
                     .setDomain("soc")
                     .addAccessibleComputeUnit("pe0"));
  return arch;
}

void testMultiCgraGraph() {
  TargetArchitecture arch("multi-cgra-2x2", 1000.0);
  arch.setArrayShape(2, 2);
  arch.addDomain(ResourceDomain{"chip", "", "device", {}});
  arch.addDomain(ResourceDomain{"fabric", "chip", "spatial_array", {}});
  for (int i = 0; i < 4; ++i) {
    HardwareResource computeRes =
        makeRes("cgra_" + std::to_string(i), "compute", 1, "fabric",
                "spatial_temporal", i != 2);
    computeRes.reconfigLatencyMs = 0.05;
    arch.addResource(std::move(computeRes));
  }
  arch.addResource(makeRes("dma_engine", "communication", 1, "chip"));

  arch.addMemory(HardwareMemory("shared_sram", "sram", 1ULL << 20, 64)
                     .setDomain("fabric").setNumBanks(16).setBankWidthBytes(32)
                     .setAccessCycles(2.0).setBandwidth(32e6));
  arch.addMemory(HardwareMemory("dram", "dram", 1ULL << 30, 64)
                     .setDomain("chip").setAccessCycles(40.0)
                     .setBandwidth(16e6).addAccessibleComputeUnit("cgra_0"));

  for (int i = 0; i < 4; ++i) {
    std::string id = "cgra_" + std::to_string(i);
    arch.addChannel(HardwareChannel("edge_" + id + "_to_sram", "sram_port", id,
                                    "shared_sram")
                        .setEndpointNodeKinds(GraphNodeKind::Compute,
                                              GraphNodeKind::Memory)
                        .setTimeUnit(TimeUnit::Cycles).setStartupLatency(2.0)
                        .setBandwidth(32.0));
    arch.addChannel(HardwareChannel("edge_sram_to_" + id, "sram_port",
                                    "shared_sram", id)
                        .setEndpointNodeKinds(GraphNodeKind::Memory,
                                              GraphNodeKind::Compute)
                        .setTimeUnit(TimeUnit::Cycles).setStartupLatency(2.0)
                        .setBandwidth(32.0));
  }
  arch.addChannel(HardwareChannel("dma_sram_to_dram", "dma", "shared_sram",
                                  "dram")
                      .setResource("dma_engine")
                      .setTimeUnit(TimeUnit::Milliseconds)
                      .setStartupLatency(0.01).setBandwidth(16e6));

  auto addNoc = [&](std::string linkName, std::string sourceId,
                    std::string targetId, double latencyMs,
                    double bandwidthBytesPerMs) {
    arch.addChannel(HardwareChannel(std::move(linkName), "noc",
                                    std::move(sourceId), std::move(targetId))
                        .setEndpointNodeKinds(GraphNodeKind::Compute,
                                              GraphNodeKind::Compute)
                        .setTimeUnit(TimeUnit::Milliseconds)
                        .setStartupLatency(latencyMs)
                        .setBandwidth(bandwidthBytesPerMs));
  };
  addNoc("noc_0_to_2", "cgra_0", "cgra_2", 5e-7, 128e6);
  addNoc("noc_2_to_3", "cgra_2", "cgra_3", 5e-7, 128e6);
  addNoc("noc_0_to_1", "cgra_0", "cgra_1", 1e-6, 64e6);
  addNoc("noc_1_to_3", "cgra_1", "cgra_3", 1e-6, 64e6);

  std::string err;
  ORBIT_CHECK_ERR(arch.validate(err), err);
  ORBIT_CHECK(arch.isMemoryAccessible("shared_sram", "cgra_0") &&
              !arch.isMemoryAccessible("shared_sram", "cgra_2") &&
              arch.isMemoryAccessible("dram", "cgra_0"));

  auto mems = arch.getAccessibleMemories("cgra_0");
  ORBIT_CHECK(mems.size() == 2 && mems[0].memoryName == "shared_sram" &&
              mems[0].accessLatencyCycles &&
              nearEqual(*mems[0].accessLatencyCycles, 2.0, 1e-6) &&
              mems[0].bandwidthBytesPerMs &&
              nearEqual(*mems[0].bandwidthBytesPerMs, 32e6, 1e2));
  ORBIT_CHECK(mems[1].memoryName == "dram" && mems[1].channelName.empty() &&
              mems[1].accessLatencyCycles &&
              nearEqual(*mems[1].accessLatencyCycles, 40.0, 1e-6) &&
              mems[1].bandwidthBytesPerMs &&
              nearEqual(*mems[1].bandwidthBytesPerMs, 16e6, 1e2));
  ORBIT_CHECK(arch.getAccessibleMemories("cgra_2").empty());

  GraphPathResult path;
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("cgra_0", "cgra_3", 4096, path, err),
                  err);
  ORBIT_CHECK(path.channelIds ==
                  std::vector<std::string>({"noc_0_to_1", "noc_1_to_3"}) &&
              nearEqual(path.totalLatencyMs, 2.0 * (1e-6 + 4096.0 / 64e6), 1e-9));
  expectError(arch.findMinLatencyPath("cgra_0", "cgra_2", 1024, path, err), err,
              "disabled", "routing into disabled cgra_2");

  ORBIT_CHECK_ERR(arch.findMinLatencyPath("cgra_1", "dram", 16384, path, err),
                  err);
  ORBIT_CHECK(path.channelIds ==
                  std::vector<std::string>({"edge_cgra_1_to_sram",
                                            "dma_sram_to_dram"}) &&
              nearEqual(path.totalLatencyMs,
                        (2.0 + 16384.0 / 32.0) / 1e6 + (0.01 + 16384.0 / 16e6),
                        1e-9));
}

void testHeterogeneousDomainsBudgetsAndChannels() {
  TargetArchitecture arch("hetero-sda", 500.0);
  arch.setArrayShape(8, 4);
  arch.addDomain(ResourceDomain{"soc", "", "device", {}});
  arch.addDomain(ResourceDomain{"array", "soc", "spatial_array", {}});
  arch.addDomain(
      ResourceDomain{"tile_0_0", "array", "tile", {{"col", 0}, {"row", 0}}});
  arch.addDomain(ResourceDomain{"fabric", "soc", "fabric", {}});

  arch.addResource(makeRes("stream_ports", "shared", 16, "array", "spatial_temporal"));
  HardwareResource tiles =
      makeRes("compute_tile", "compute", 8, "tile_0_0", "spatial_temporal");
  tiles.sharedResources["stream_ports"] = 2;
  arch.addResource(std::move(tiles));

  arch.addResource(makeRes("fabric_slots", "shared", 4, "fabric", "spatial_static"));
  HardwareResource fab =
      makeRes("fabric_engine", "compute", 2, "fabric", "spatial_static");
  fab.sharedResources["fabric_slots"] = 2;
  arch.addResource(std::move(fab));

  arch.addResource(makeRes("dma_transfer", "communication", 2, "soc"));
  arch.addResource(makeRes("stream_link", "communication", 4, "array"));

  arch.addMemory(HardwareMemory("dram", "dram", 1ULL << 30, 64)
                     .setDomain("soc").addAccessibleComputeUnit("fabric_engine"));
  arch.addMemory(HardwareMemory("l2", "sram", 512ULL << 10, 64)
                     .setDomain("array").setNumBanks(16)
                     .addAccessibleComputeUnit("fabric_engine")
                     .addAccessibleComputeUnit("compute_tile"));
  arch.addMemory(HardwareMemory("l1", "sram", 64ULL << 10, 16)
                     .setDomain("tile_0_0").setNumBanks(8)
                     .addAccessibleComputeUnit("compute_tile"));

  arch.addChannel(HardwareChannel("dma_dram_to_l2", "dma", "dram", "l2")
                      .setTransferMode(TransferMode::Dma)
                      .setResource("dma_transfer")
                      .setTimeUnit(TimeUnit::Milliseconds)
                      .setStartupLatency(0.02).setBandwidth(20e6)
                      .setMinBytes(64).setMaxBytes(1ULL << 20));
  arch.addChannel(HardwareChannel("stream_l2_to_l1", "stream", "l2", "l1")
                      .setTransferMode(TransferMode::Streaming)
                      .setResource("stream_link")
                      .setTimeUnit(TimeUnit::Milliseconds)
                      .setStartupLatency(0.002).setBandwidth(40e6)
                      .setInitiationIntervalMs(0.001).setFifoDepthBytes(4096)
                      .setCommunicationMode(CommunicationMode::Broadcast)
                      .setMaxFanout(4));

  std::string err;
  ORBIT_CHECK_ERR(arch.validate(err), err);

  // Domain hierarchy, coordinate lookup, and subtree aggregation.
  ORBIT_CHECK(arch.domainContains("soc", "tile_0_0") &&
              arch.domainContains("array", "array") &&
              !arch.domainContains("fabric", "tile_0_0"));
  auto owner = arch.resourceOwner("compute_tile");
  ORBIT_CHECK(owner && *owner == "tile_0_0" &&
              !arch.resourceOwner("missing").has_value());
  auto atCoord = arch.findDomainsAtCoordinate("array", {{"col", 0}, {"row", 0}});
  ORBIT_CHECK(atCoord.size() == 1 && atCoord[0]->id == "tile_0_0");
  ORBIT_CHECK(arch.findResourcesInDomain("array", "compute").size() == 1 &&
              arch.findMemoriesInDomain("array").size() == 2);
  DomainSubtreeSummary sum = arch.summarizeDomainSubtree("array");
  ORBIT_CHECK(sum.computeResourceCount == 1 && sum.totalComputeCapacity == 8 &&
              sum.communicationResourceCount == 1 && sum.memoryNodeCount == 2 &&
              sum.totalMemoryCapacityBytes == (576ULL << 10) &&
              sum.minMemoryCapacityBytes == (64ULL << 10));

  // Transitive static & spatial_temporal budgets.
  std::map<std::string, uint64_t> used;
  ORBIT_CHECK_ERR(arch.checkStaticSpatialBudget(
                      {{{"fabric_engine", 1}}, {{"fabric_engine", 1}}}, used, err),
                  err);
  ORBIT_CHECK(used["fabric_engine"] == 2 && used["fabric_slots"] == 4);
  expectError(arch.checkStaticSpatialBudget(
                  {{{"fabric_engine", 2}}, {{"fabric_slots", 1}}}, used, err),
              err, "budget exceeded", "static spatial overflow");

  std::map<std::string, uint64_t> peak;
  ORBIT_CHECK_ERR(arch.checkSpatialTemporalBudget(
                      {{{{"compute_tile", 4}}, {{"compute_tile", 4}}},
                       {{{"compute_tile", 3}}}},
                      peak, err),
                  err);
  ORBIT_CHECK(peak["compute_tile"] == 8 && peak["stream_ports"] == 16);
  expectError(arch.checkSpatialTemporalBudget(
                  {{{{"compute_tile", 8}}, {{"stream_ports", 1}}}}, peak, err),
              err, "budget exceeded", "spatial_temporal overflow");

  // Streaming vs DMA estimateTransferMs.
  const HardwareChannel *dma = arch.findChannel("dma_dram_to_l2");
  const HardwareChannel *stream = arch.findChannel("stream_l2_to_l1");
  ORBIT_CHECK(dma != nullptr && stream != nullptr);
  double startupMs = 0.0;
  double bodyMs = 0.0;
  auto dmaMs = dma->estimateTransferMs(20000, &startupMs, &bodyMs, 16);
  ORBIT_CHECK(dmaMs && nearEqual(startupMs, 0.02, 1e-9) &&
              nearEqual(bodyMs, 0.001, 1e-9) && nearEqual(*dmaMs, 0.021, 1e-9));
  auto streamMs = stream->estimateTransferMs(20000, &startupMs, &bodyMs, 16);
  ORBIT_CHECK(streamMs && nearEqual(startupMs, 0.002, 1e-9) &&
              nearEqual(bodyMs, 0.015, 1e-9) &&
              nearEqual(*streamMs, 0.017, 1e-9));

  // Streaming vs DMA edge cases: zero payload, uncalibrated, zero tiles, no clock.
  HardwareChannel edgeCh("edge", "stream", "l2", "l1");
  edgeCh.setTransferMode(TransferMode::Streaming)
      .setTimeUnit(TimeUnit::Milliseconds).setStartupLatency(0.005);
  auto zeroPayloadMs = edgeCh.estimateTransferMs(0, nullptr, nullptr, 1, &err);
  ORBIT_CHECK(zeroPayloadMs && nearEqual(*zeroPayloadMs, 0.005, 1e-12));
  expectError(edgeCh.estimateTransferMs(64, nullptr, nullptr, 1, &err).has_value(),
              err, "uncalibrated bandwidth", "uncalibrated");
  edgeCh.setBandwidth(10e6).setInitiationIntervalMs(0.001);
  expectError(edgeCh.estimateTransferMs(64, nullptr, nullptr, 0, &err).has_value(),
              err, "streamTiles must be >= 1", "zero streamTiles");
  auto bandwidthBoundMs =
      edgeCh.estimateTransferMs(100000, nullptr, &bodyMs, 4, &err);
  ORBIT_CHECK(bandwidthBoundMs && nearEqual(bodyMs, 0.01, 1e-12));

  HardwareChannel noClock("no_clock", "dma", "l2", "l1");
  noClock.setTimeUnit(TimeUnit::Cycles).setStartupLatency(2.0).setBandwidth(4.0);
  expectError(noClock.estimateTransferMs(16, nullptr, nullptr, 1, &err).has_value(),
              err, "cannot convert startupLatency to ms", "missing clock");

  // Multi-hop Dijkstra path dram -> l2 -> l1.
  GraphPathResult path;
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("dram", "l1", 1024, path, err), err);
  ORBIT_CHECK(path.channelIds ==
              std::vector<std::string>({"dma_dram_to_l2", "stream_l2_to_l1"}));
}

void testValidationContracts() {
  std::string err;
  ORBIT_CHECK_ERR(buildMinimalValidArch().validate(err), err);

  struct BadCase {
    const char *label;
    const char *needle;
    std::function<void(TargetArchitecture &)> mutate;
  };
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  auto withCtrlMem =
      [](TargetArchitecture &arch,
         std::function<void(std::vector<MemoryController> &)> mutateControllers) {
        HardwareMemory mem("ddr2", "dram", 1ULL << 30, 64);
        mem.addAccessibleComputeUnit("pe0").setSupportedPortCounts({2, 4});
        std::vector<MemoryController> controllers = {
            makeCtrl("mc0", "MC0", 0, 2, 16e6),
            makeCtrl("mc1", "MC1", 1, 2, 32e6)};
        mutateControllers(controllers);
        mem.setControllers(std::move(controllers));
        arch.addMemory(std::move(mem));
      };

  const std::vector<BadCase> cases = {
      {"zero clock", "clock_freq_mhz must be finite",
       [](auto &arch) { arch.setClockFreqMHz(0.0); }},
      {"NaN clock", "clock_freq_mhz must be finite",
       [=](auto &arch) { arch.setClockFreqMHz(kNaN); }},
      {"zero arrayCols", "array dimensions must be > 0",
       [](auto &arch) { arch.setArrayShape(0, 2); }},
      {"zero arrayRows", "array dimensions must be > 0",
       [](auto &arch) { arch.setArrayShape(2, 0); }},
      {"empty coord axis", "empty domain coordinate axis",
       [](auto &arch) { arch.addDomain({"t", "soc", "tile", {{"", 0}}}); }},
      {"empty domain id", "invalid or duplicate domain",
       [](auto &arch) { arch.addDomain({"", "soc", "tile", {}}); }},
      {"dup domain", "invalid or duplicate domain",
       [](auto &arch) { arch.addDomain({"soc", "", "device", {}}); }},
      {"missing parent", "unknown parent or cyclic domain",
       [](auto &arch) { arch.addDomain({"o", "missing", "tile", {}}); }},
      {"domain cycle", "unknown parent or cyclic domain",
       [](auto &arch) {
         arch.addDomain({"a", "b", "tile", {}});
         arch.addDomain({"b", "a", "tile", {}});
       }},
      {"dup resource", "invalid resource 'pe0'",
       [](auto &arch) { arch.addResource(makeRes("pe0", "compute", 1)); }},
      {"zero cap", "invalid resource 'z'",
       [](auto &arch) { arch.addResource(makeRes("z", "compute", 0)); }},
      {"bad kind", "invalid resource 'rk'",
       [](auto &arch) { arch.addResource(makeRes("rk", "transfer", 1)); }},
      {"legacy mode", "invalid resource 'rm'",
       [](auto &arch) {
         arch.addResource(makeRes("rm", "shared", 1, "", "spatial_per_slice"));
       }},
      {"unknown owner", "invalid resource 'ro'",
       [](auto &arch) { arch.addResource(makeRes("ro", "shared", 1, "ghost")); }},
      {"neg reconfig", "invalid resource 'rr'",
       [](auto &arch) {
         auto res = makeRes("rr", "shared", 1);
         res.reconfigLatencyMs = -0.1;
         arch.addResource(res);
       }},
      {"unknown shared", "invalid or cyclic shared_resources",
       [](auto &arch) {
         auto res = makeRes("rs", "shared", 2);
         res.sharedResources["missing"] = 1;
         arch.addResource(res);
       }},
      {"zero shared mult", "invalid or cyclic shared_resources",
       [](auto &arch) {
         auto res = makeRes("rs0", "shared", 2);
         res.sharedResources["pe0"] = 0;
         arch.addResource(res);
       }},
      {"cyclic shared", "invalid or cyclic shared_resources",
       [](auto &arch) {
         auto cycleA = makeRes("ca", "shared", 4);
         auto cycleB = makeRes("cb", "shared", 4);
         cycleA.sharedResources["cb"] = 1;
         cycleB.sharedResources["ca"] = 1;
         arch.addResource(cycleA);
         arch.addResource(cycleB);
       }},
      {"zero align", "invalid or duplicate memory",
       [](auto &arch) {
         arch.addMemory(
             HardwareMemory("m", "sram", 1024, 0).addAccessibleComputeUnit("pe0"));
       }},
      {"zero mem cap", "invalid or duplicate memory",
       [](auto &arch) {
         arch.addMemory(
             HardwareMemory("m", "sram", 0, 16).addAccessibleComputeUnit("pe0"));
       }},
      {"neg mem bw", "invalid numeric parameter",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "sram", 1024, 16)
                            .setBandwidth(-1.0)
                            .addAccessibleComputeUnit("pe0"));
       }},
      {"neg accessor lat", "invalid accessor_latency_cycles",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "sram", 1024, 16)
                            .setComputeUnitAccessCycles("pe0", -2.0)
                            .addAccessibleComputeUnit("pe0"));
       }},
      {"non-compute accessor", "unknown or duplicate compute accessor",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "sram", 1024, 16)
                            .addAccessibleComputeUnit("dma0"));
       }},
      {"dup accessor", "unknown or duplicate compute accessor",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "sram", 1024, 16)
                            .addAccessibleComputeUnit("pe0")
                            .addAccessibleComputeUnit("pe0"));
       }},
      {"inaccessible mem",
       "requires accessible_resources or a direct compute<->memory",
       [](auto &arch) { arch.addMemory(HardwareMemory("iso", "sram", 1024, 16)); }},
      {"zero port count", "invalid or duplicate supported_port_counts",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "dram", 1024, 64)
                            .addAccessibleComputeUnit("pe0")
                            .setSupportedPortCounts({0, 2}));
       }},
      {"dup port count", "invalid or duplicate supported_port_counts",
       [](auto &arch) {
         arch.addMemory(HardwareMemory("m", "dram", 1024, 64)
                            .addAccessibleComputeUnit("pe0")
                            .setSupportedPortCounts({2, 2}));
       }},
      {"empty ctrl id", "invalid controller ''",
       [&](auto &arch) {
         withCtrlMem(arch, [](auto &controllers) { controllers[0].id.clear(); });
       }},
      {"dup ctrl id", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(arch, [](auto &controllers) { controllers[1].id = "mc0"; });
       }},
      {"empty bindingTag", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(arch,
                     [](auto &controllers) { controllers[0].bindingTag.clear(); });
       }},
      {"zero ctrl cap", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(arch,
                     [](auto &controllers) { controllers[0].capacityBytes = 0; });
       }},
      {"zero ctrl conc", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(
             arch, [](auto &controllers) { controllers[0].concurrencyChannels = 0; });
       }},
      {"ctrl conc overflow", "concurrency_channels exceeds uint32_t",
       [&](auto &arch) {
         withCtrlMem(arch, [](auto &controllers) {
           controllers[0].concurrencyChannels =
               std::numeric_limits<uint32_t>::max();
           controllers[1].concurrencyChannels = 1;
         });
       }},
      {"inf ctrl bw", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(arch, [=](auto &controllers) {
           controllers[0].bandwidthBytesPerMs = kInf;
         });
       }},
      {"bad singlePortFloor", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(
             arch, [](auto &controllers) { controllers[0].singlePortFloor = 1.5; });
       }},
      {"bad minEfficiency", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(
             arch, [](auto &controllers) { controllers[0].minEfficiency = 0.0; });
       }},
      {"neg ctrl penalty", "invalid controller 'mc0'",
       [&](auto &arch) {
         withCtrlMem(arch, [](auto &controllers) {
           controllers[0].contentionPenaltyPerExtraPort = -0.1;
         });
       }},
      {"bad src endpoint", "invalid channel source endpoint",
       [](auto &arch) {
         arch.addChannel(
             HardwareChannel("c", "dma", "ghost", "dram").setResource("dma0"));
       }},
      {"DMA self-loop", "self-loop channel requires streaming/cascade",
       [](auto &arch) {
         arch.addChannel(
             HardwareChannel("c", "dma", "dram", "dram").setResource("dma0"));
       }},
      {"wrong channel res", "invalid channel resource",
       [](auto &arch) {
         arch.addMemory(
             HardwareMemory("s", "sram", 1024, 16).addAccessibleComputeUnit("pe0"));
         arch.addChannel(
             HardwareChannel("c", "dma", "dram", "s").setResource("pe0"));
       }},
      {"maxBytes < minBytes", "invalid parameter on channel",
       [](auto &arch) {
         arch.addChannel(HardwareChannel("c", "stream", "pe0", "pe0")
                             .setEndpointNodeKinds(GraphNodeKind::Compute,
                                                   GraphNodeKind::Compute)
                             .setTransferMode(TransferMode::Streaming)
                             .setMinBytes(128)
                             .setMaxBytes(64));
       }},
      {"zero portsPerChannel", "invalid parameter on channel",
       [](auto &arch) {
         arch.addChannel(HardwareChannel("c", "stream", "dram", "dram")
                             .setResource("dma0")
                             .setTransferMode(TransferMode::Streaming)
                             .setPortsPerChannel(0));
       }},
      {"static demand on temporal res", "invalid static_resource_demands",
       [](auto &arch) {
         arch.addChannel(HardwareChannel("c", "stream", "pe0", "pe0")
                             .setEndpointNodeKinds(GraphNodeKind::Compute,
                                                   GraphNodeKind::Compute)
                             .setTransferMode(TransferMode::Streaming)
                             .setStaticResourceDemands({{"dma0", 1}}));
       }},
      {"static demand over spatial cap", "invalid static_resource_demands",
       [](auto &arch) {
         arch.addChannel(HardwareChannel("c", "stream", "pe0", "pe0")
                             .setEndpointNodeKinds(GraphNodeKind::Compute,
                                                   GraphNodeKind::Compute)
                             .setTransferMode(TransferMode::Streaming)
                             .setStaticResourceDemands({{"pe0", 5}}));
       }},
  };

  for (const BadCase &testCase : cases) {
    TargetArchitecture arch = buildMinimalValidArch();
    testCase.mutate(arch);
    expectError(arch.validate(err), err, testCase.needle, testCase.label);
  }
  expectError(TargetArchitecture("no-mems").validate(err), err,
              "at least one memory is required", "no memories");

  // Streaming and cascade self-loops, valid channel staticResourceDemands on
  // spatial_static/spatial_temporal resources, and transitive Memory <-> Memory
  // BFS reachability for off-chip memories without direct compute accessors.
  TargetArchitecture positiveValid = buildMinimalValidArch();
  positiveValid.addResource(
      makeRes("lut_pool", "shared", 100, "soc", "spatial_static"));
  positiveValid.addChannel(HardwareChannel("ss", "stream", "dram", "dram")
                               .setResource("dma0")
                               .setTransferMode(TransferMode::Streaming)
                               .setStaticResourceDemands(
                                   {{"lut_pool", 40}, {"pe0", 2}}));
  positiveValid.addChannel(
      HardwareChannel("cs", "cascade", "pe0", "pe0")
          .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
          .setCommunicationMode(CommunicationMode::Cascade));
  ORBIT_CHECK_ERR(positiveValid.validate(err), err);

  // Transitive reachability: offchip_dram <-> l2 <-> l1 (only l1 is directly
  // accessible by compute `pe0`; offchip_dram and l2 have no direct compute
  // accessors or Compute <-> Memory edges).
  TargetArchitecture transitiveArch("transitive-mem", 1000.0);
  transitiveArch.addDomain(ResourceDomain{"soc", "", "device", {}});
  transitiveArch.addResource(makeRes("pe0", "compute", 2, "soc"));
  transitiveArch.addResource(makeRes("dma0", "communication", 2, "soc"));
  transitiveArch.addMemory(HardwareMemory("l1", "sram", 64ULL << 10, 16)
                               .setDomain("soc")
                               .addAccessibleComputeUnit("pe0"));
  transitiveArch.addMemory(
      HardwareMemory("l2", "sram", 512ULL << 10, 32).setDomain("soc"));
  transitiveArch.addMemory(
      HardwareMemory("offchip_dram", "dram", 1ULL << 30, 64).setDomain("soc"));
  transitiveArch.addChannel(HardwareChannel("dram_to_l2", "dma", "offchip_dram",
                                            "l2")
                                .setResource("dma0")
                                .setTimeUnit(TimeUnit::Milliseconds)
                                .setStartupLatency(0.01)
                                .setBandwidth(16e6));
  transitiveArch.addChannel(HardwareChannel("l2_to_l1", "dma", "l2", "l1")
                                .setResource("dma0")
                                .setTimeUnit(TimeUnit::Milliseconds)
                                .setStartupLatency(0.002)
                                .setBandwidth(32e6));
  ORBIT_CHECK_ERR(transitiveArch.validate(err), err);
  GraphPathResult transitivePath;
  ORBIT_CHECK_ERR(transitiveArch.findMinLatencyPath("offchip_dram", "l1", 1024,
                                                    transitivePath, err),
                  err);
  ORBIT_CHECK(transitivePath.channelIds ==
              std::vector<std::string>({"dram_to_l2", "l2_to_l1"}));
}

void testRoutingCollisionOverflowAndClosure() {
  std::string err;

  // 1. Memory/compute ID collision ("node_x") + disabled compute node.
  {
    TargetArchitecture arch("collision", 1000.0);
    arch.addResource(makeRes("pe_src", "compute", 1));
    arch.addResource(makeRes("node_x", "compute", 1, "", "temporal", false));
    arch.addResource(makeRes("pe_dst", "compute", 1));
    arch.addResource(makeRes("dma", "communication", 1));
    arch.addMemory(HardwareMemory("node_x", "sram", 4096, 64).addAccessibleComputeUnit("pe_src"));
    arch.addMemory(HardwareMemory("mem_dst", "sram", 4096, 64).addAccessibleComputeUnit("pe_dst"));
    arch.addChannel(HardwareChannel("c1", "noc", "pe_src", "node_x")
                        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
                        .setTimeUnit(TimeUnit::Milliseconds).setBandwidth(100e6));
    arch.addChannel(HardwareChannel("c2", "noc", "node_x", "pe_dst")
                        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
                        .setTimeUnit(TimeUnit::Milliseconds).setBandwidth(100e6));
    arch.addChannel(HardwareChannel("m1", "dma", "node_x", "mem_dst")
                        .setResource("dma").setTimeUnit(TimeUnit::Milliseconds)
                        .setStartupLatency(0.01).setBandwidth(10e6));

    GraphPathResult path;
    expectError(arch.findMinLatencyPath("pe_src", "pe_dst", 1024, path, err),
                err, "no calibrated active graph path", "disabled compute skipped");
    expectError(arch.findMinLatencyPath("node_x", "mem_dst", 1024, path, err),
                err, "ambiguous graph path endpoint", "ambiguous untyped");
    ORBIT_CHECK_ERR(arch.findMinLatencyPath(GraphNodeKind::Memory, "node_x",
                                            GraphNodeKind::Memory, "mem_dst",
                                            1000, path, err),
                    err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"m1"}));
    expectError(arch.findMinLatencyPath(GraphNodeKind::Memory, "node_x",
                                        GraphNodeKind::Compute, "pe_dst", 1000,
                                        path, err),
                err, "no calibrated active graph path", "kind mismatch");
    expectError(arch.findMinLatencyPath(GraphNodeKind::Compute, "node_x",
                                        GraphNodeKind::Compute, "pe_dst", 1000,
                                        path, err),
                err, "unknown or disabled graph path endpoint", "disabled typed");
  }

  // 2. Overflowing finite sum rejected; finite alternative wins.
  {
    TargetArchitecture arch = buildMinimalValidArch();
    for (const char *memName : {"m0", "m1", "m2"}) {
      arch.addMemory(
          HardwareMemory(memName, "sram", 4096, 64).addAccessibleComputeUnit("pe0"));
    }
    arch.addChannel(HardwareChannel("h1", "dma", "m0", "m1").setResource("dma0")
                        .setTimeUnit(TimeUnit::Milliseconds).setStartupLatency(1e308).setBandwidth(1e9));
    arch.addChannel(HardwareChannel("h2", "dma", "m1", "m2").setResource("dma0")
                        .setTimeUnit(TimeUnit::Milliseconds).setStartupLatency(1e308).setBandwidth(1e9));
    GraphPathResult path;
    expectError(arch.findMinLatencyPath("m0", "m2", 64, path, err), err,
                "no calibrated active graph path", "overflowing sum rejected");
    arch.addChannel(HardwareChannel("fin", "dma", "m0", "m2").setResource("dma0")
                        .setTimeUnit(TimeUnit::Milliseconds).setStartupLatency(1e100).setBandwidth(1e9));
    ORBIT_CHECK_ERR(arch.findMinLatencyPath("m0", "m2", 64, path, err), err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"fin"}) &&
                std::isfinite(path.totalLatencyMs));
  }

  // 3. Competing routes: uncalibrated skip, payload bounds, streamTiles flip.
  {
    TargetArchitecture arch = buildMinimalValidArch();
    for (const char *memName : {"src", "mid", "dst"}) {
      arch.addMemory(HardwareMemory(memName, "sram", 65536, 64)
                         .addAccessibleComputeUnit("pe0"));
    }
    arch.addChannel(HardwareChannel("uncal", "dma", "src", "dst")
                        .setResource("dma0").setTimeUnit(TimeUnit::Milliseconds));
    arch.addChannel(HardwareChannel("bounded", "dma", "src", "dst")
                        .setResource("dma0").setTimeUnit(TimeUnit::Milliseconds)
                        .setMinBytes(64).setMaxBytes(512)
                        .setStartupLatency(0.001).setBandwidth(100e6));
    arch.addChannel(HardwareChannel("slow", "dma", "src", "dst")
                        .setResource("dma0").setTimeUnit(TimeUnit::Milliseconds)
                        .setStartupLatency(0.10).setBandwidth(10e6));
    arch.addChannel(HardwareChannel("f1", "stream", "src", "mid")
                        .setResource("dma0").setTransferMode(TransferMode::Streaming)
                        .setTimeUnit(TimeUnit::Milliseconds)
                        .setStartupLatency(0.01).setBandwidth(100e6)
                        .setInitiationIntervalMs(0.01));
    arch.addChannel(HardwareChannel("f2", "stream", "mid", "dst")
                        .setResource("dma0").setTransferMode(TransferMode::Streaming)
                        .setTimeUnit(TimeUnit::Milliseconds)
                        .setStartupLatency(0.01).setBandwidth(100e6)
                        .setInitiationIntervalMs(0.01));

    GraphPathResult path;
    ORBIT_CHECK_ERR(arch.findMinLatencyPath("src", "dst", 512, path, err), err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"bounded"}));
    ORBIT_CHECK_ERR(arch.findMinLatencyPath("src", "dst", 1024, path, err, 1), err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"f1", "f2"}) &&
                nearEqual(path.totalLatencyMs, 2.0 * (0.01 + 1024.0 / 100e6), 1e-12));
    ORBIT_CHECK_ERR(arch.findMinLatencyPath("src", "dst", 1024, path, err, 50), err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"slow"}) &&
                nearEqual(path.totalLatencyMs, 0.10 + 1024.0 / 10e6, 1e-12));
    ORBIT_CHECK_ERR(arch.findMinLatencyPath("src", "src", 1024, path, err), err);
    ORBIT_CHECK(path.channelIds.empty() && path.totalLatencyMs == 0.0);
    expectError(arch.findMinLatencyPath("dst", "src", 1024, path, err), err,
                "no calibrated active graph path", "reverse unreachable");
  }

  // 4. Converging transitive closure (max without double-counting) & edge precedence.
  {
    TargetArchitecture arch("closure", 1000.0);
    arch.addResource(makeRes("leaf", "shared", 20, "", "spatial_static"));
    auto mid = makeRes("mid", "shared", 10, "", "spatial_static");
    mid.sharedResources["leaf"] = 2;
    arch.addResource(mid);
    auto top = makeRes("top", "compute", 4, "", "spatial_static");
    top.sharedResources["mid"] = 2;
    top.sharedResources["leaf"] = 3; // max(2*2, 3) = 4 per unit
    arch.addResource(top);
    arch.addResource(makeRes("temp", "communication", 2));
    arch.addMemory(HardwareMemory("mem_a", "sram", 4096, 64)
                       .setAccessCycles(5.0).setComputeUnitAccessCycles("top", 3.0)
                       .setBandwidth(12e6).addAccessibleComputeUnit("top"));
    arch.addChannel(HardwareChannel("rev", "port", "mem_a", "top")
                        .setEndpointNodeKinds(GraphNodeKind::Memory, GraphNodeKind::Compute)
                        .setTimeUnit(TimeUnit::Cycles).setStartupLatency(1.0).setBandwidth(64.0));
    arch.addChannel(HardwareChannel("dup", "port", "top", "mem_a")
                        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Memory)
                        .setTimeUnit(TimeUnit::Cycles).setStartupLatency(9.0).setBandwidth(16.0));

    std::map<std::string, uint64_t> used;
    ORBIT_CHECK_ERR(arch.checkStaticSpatialBudget({{{"top", 2}}}, used, err), err);
    ORBIT_CHECK(used["top"] == 2 && used["mid"] == 4 && used["leaf"] == 8);
    ORBIT_CHECK_ERR(arch.checkStaticSpatialBudget({{{"temp", 2}}}, used, err), err);
    ORBIT_CHECK(used.empty());
    expectError(arch.checkStaticSpatialBudget({{{"missing", 1}}}, used, err),
                err, "invalid or over-capacity", "unknown spatial res");
    expectError(arch.checkStaticSpatialBudget({{{"top", 0}}}, used, err),
                err, "invalid or over-capacity", "zero spatial demand");

    auto acc = arch.getAccessibleMemories("top");
    ORBIT_CHECK(acc.size() == 1 && acc[0].channelName == "rev" &&
                nearEqual(*acc[0].accessLatencyCycles, 1.0, 1e-9));
    ORBIT_CHECK(arch.findDomain("missing") == nullptr &&
                arch.findResource("missing") == nullptr &&
                arch.getResource(999) == nullptr &&
                !arch.resourceOwner("top").has_value());
  }

  // 5. Positive wall-clock <-> wall-clock and wall-clock -> Cycles conversions,
  //    late setClockFreqMHz fallback, zero-bandwidth memory, disabled
  //    resources in budgets/routing, and invalid convertTransferCost clocks.
  {
    // Wall-clock <-> wall-clock conversions succeed without a clock frequency.
    auto nsToUs = convertTransferCost({1500.0, TimeUnit::Nanoseconds},
                                      TimeUnit::Microseconds);
    ORBIT_CHECK(nsToUs && nsToUs->unit == TimeUnit::Microseconds &&
                nearEqual(nsToUs->value, 1.5, 1e-12));
    auto msToUs = convertTransferCost({2.5, TimeUnit::Milliseconds},
                                      TimeUnit::Microseconds);
    ORBIT_CHECK(msToUs && msToUs->unit == TimeUnit::Microseconds &&
                nearEqual(msToUs->value, 2500.0, 1e-12));
    auto usToNs = convertTransferCost({1.0, TimeUnit::Microseconds},
                                      TimeUnit::Nanoseconds);
    ORBIT_CHECK(usToNs && usToNs->unit == TimeUnit::Nanoseconds &&
                nearEqual(usToNs->value, 1000.0, 1e-12));
    // Wall-clock -> Cycles conversions use clockFreqMHz.
    auto msToCycles = convertTransferCost({0.002, TimeUnit::Milliseconds},
                                          TimeUnit::Cycles, 1000.0);
    ORBIT_CHECK(msToCycles && msToCycles->unit == TimeUnit::Cycles &&
                nearEqual(msToCycles->value, 2000.0, 1e-9));
    auto nsToCycles = convertTransferCost({50.0, TimeUnit::Nanoseconds},
                                          TimeUnit::Cycles, 500.0);
    ORBIT_CHECK(nsToCycles && nsToCycles->unit == TimeUnit::Cycles &&
                nearEqual(nsToCycles->value, 25.0, 1e-9));

    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    ORBIT_CHECK(!convertTransferCost({10.0, TimeUnit::Cycles},
                                     TimeUnit::Milliseconds, 0.0)
                     .has_value());
    ORBIT_CHECK(!convertTransferCost({10.0, TimeUnit::Cycles},
                                     TimeUnit::Milliseconds, -500.0)
                     .has_value());
    ORBIT_CHECK(!convertTransferCost({10.0, TimeUnit::Cycles},
                                     TimeUnit::Milliseconds, kNaN)
                     .has_value());
    ORBIT_CHECK(!convertTransferCost({kNaN, TimeUnit::Milliseconds},
                                     TimeUnit::Milliseconds, 1000.0)
                     .has_value());

    TargetArchitecture lateClock("late-clock");
    lateClock.addResource(makeRes("pe0", "compute", 2, "", "spatial_static"));
    lateClock.addResource(
        makeRes("pe_off", "compute", 2, "", "spatial_static", false));
    lateClock.addResource(
        makeRes("dma_off", "communication", 1, "", "temporal", false));
    lateClock.addResource(makeRes("dma_on", "communication", 1));
    lateClock.addMemory(HardwareMemory("sram", "sram", 4096, 16)
                            .setBandwidth(0.0)
                            .addAccessibleComputeUnit("pe0"));
    lateClock.addMemory(HardwareMemory("dram", "dram", 1ULL << 20, 64)
                            .setBandwidth(0.0)
                            .addAccessibleComputeUnit("pe0"));
    // Add Cycles channels BEFORE setClockFreqMHz is called.
    lateClock.addChannel(HardwareChannel("port_cyc", "port", "pe0", "sram")
                             .setEndpointNodeKinds(GraphNodeKind::Compute,
                                                   GraphNodeKind::Memory)
                             .setTimeUnit(TimeUnit::Cycles)
                             .setStartupLatency(2.0)
                             .setBandwidth(16.0));
    lateClock.addChannel(HardwareChannel("fast_off", "dma", "sram", "dram")
                             .setResource("dma_off")
                             .setTimeUnit(TimeUnit::Cycles)
                             .setStartupLatency(1.0)
                             .setBandwidth(64.0));
    lateClock.addChannel(HardwareChannel("slow_on", "dma", "sram", "dram")
                             .setResource("dma_on")
                             .setTimeUnit(TimeUnit::Cycles)
                             .setStartupLatency(4.0)
                             .setBandwidth(8.0));
    lateClock.setClockFreqMHz(1000.0);

    ORBIT_CHECK_ERR(lateClock.validate(err), err);
    auto acc = lateClock.getAccessibleMemories("pe0");
    ORBIT_CHECK(acc.size() == 2 && acc[0].memoryName == "sram" &&
                acc[0].bandwidthBytesPerMs &&
                nearEqual(*acc[0].bandwidthBytesPerMs, 16e6, 1e2) &&
                acc[1].memoryName == "dram" &&
                !acc[1].bandwidthBytesPerMs.has_value());

    // Disabled communication resource `dma_off` is skipped; `dma_on` wins with
    // architecture-level fallback clockFreqMHz.
    GraphPathResult path;
    ORBIT_CHECK_ERR(lateClock.findMinLatencyPath("sram", "dram", 80, path, err),
                    err);
    ORBIT_CHECK(path.channelIds == std::vector<std::string>({"slow_on"}) &&
                nearEqual(path.totalLatencyMs, (4.0 + 80.0 / 8.0) / 1e6, 1e-12));

    std::map<std::string, uint64_t> used;
    expectError(lateClock.checkStaticSpatialBudget({{{"pe_off", 1}}}, used, err),
                err, "disabled resource reservation", "disabled spatial res");
  }
}

} // namespace

int main() {
  testMultiCgraGraph();
  testHeterogeneousDomainsBudgetsAndChannels();
  testValidationContracts();
  testRoutingCollisionOverflowAndClosure();
  return orbit_test::finishTest("target-architecture-graph");
}
