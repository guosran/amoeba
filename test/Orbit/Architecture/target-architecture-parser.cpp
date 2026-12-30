//===- target-architecture-parser.cpp - Unified TargetArchitecture tests --===//

#include "Orbit/Architecture/TargetArchitecture.h"
#include "../Common/OrbitTestBase.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace mlir::taskflow;
using orbit_test::nearEqual;
namespace json = llvm::json;

namespace {

void expectError(bool succeeded, const std::string &error, const char *needle,
                 const char *label) {
  ORBIT_CHECK_MSG(
      !succeeded && error.find(needle) != std::string::npos,
      std::string(label) + ": expected '" + needle + "', got ok=" +
          std::to_string(succeeded) + " err='" + error + "'");
}

void writeFile(llvm::StringRef path, llvm::StringRef contents) {
  std::ofstream out(path.str());
  out << contents.str();
}

void writeJsonFile(llvm::StringRef path, json::Value val) {
  std::string str;
  llvm::raw_string_ostream stream(str);
  stream << val;
  writeFile(path, stream.str());
}

json::Object makeLayoutProfileJson() {
  return json::Object{
      {"name", "synthetic-sda-layout"},
      {"array_cols", 8},
      {"array_rows", 4},
      {"local_sram_banks", 8},
      {"vector_bus_bytes", 32},
      {"shared_sram_banks", 16},
      {"ddr_bandwidth_gbs", 32.0},
      {"host_pack_bandwidth_gbs", 8.0},
      {"bd_setup_us", 1.5},
      {"burst_efficiency_floor", 0.25},
      {"allow_asymmetric_slices", true},
      {"microtile_candidates", json::Array{json::Array{4, 8, 4}}},
  };
}

json::Object makeFullArchJson() {
  return json::Object{
      {"name", "synthetic-sda-target"},
      {"clock_freq_mhz", 1000.0},
      {"array_cols", 8},
      {"array_rows", 4},
      {"layout_profile", makeLayoutProfileJson()},
      {"compute_capabilities",
       json::Object{{"engines", json::Array{json::Object{
                                    {"resource", "host_cpu"},
                                    {"memory", "ddr"},
                                    {"operations_per_cycle", 16.0}}}}}},
      {"domains",
       json::Array{
           json::Object{{"id", "chip"}, {"kind", "system"}},
           json::Object{{"id", "host"}, {"parent", "chip"}, {"kind", "host"}},
           json::Object{{"id", "fabric"}, {"parent", "chip"}, {"kind", "device"}},
           json::Object{{"id", "array"},
                        {"parent", "chip"},
                        {"kind", "spatial_array"},
                        {"coordinates", json::Object{{"col", 0}, {"row", 1}}}},
       }},
      {"resources",
       json::Array{
           json::Object{{"id", "host_cpu"}, {"kind", "compute"}, {"capacity", 2},
                        {"domain", "host"}, {"allocation_mode", "temporal"}},
           json::Object{{"id", "fabric_lut"}, {"kind", "shared"}, {"capacity", 10000},
                        {"domain", "fabric"}, {"allocation_mode", "spatial_static"}},
           json::Object{{"id", "fabric_engine"}, {"kind", "compute"}, {"capacity", 4},
                        {"domain", "fabric"},
                        {"shared_resources", json::Object{{"fabric_lut", 2000}}}},
           json::Object{{"id", "array_cores_budget"}, {"kind", "shared"}, {"capacity", 32},
                        {"domain", "array"}, {"allocation_mode", "spatial_temporal"}},
           json::Object{{"id", "array_core"}, {"kind", "compute"}, {"capacity", 32},
                        {"domain", "array"},
                        {"shared_resources", json::Object{{"array_cores_budget", 1}}}},
           json::Object{{"id", "dma"}, {"kind", "communication"}, {"capacity", 4},
                        {"domain", "chip"}},
       }},
      {"memories",
       json::Array{
           json::Object{
               {"id", "ddr"}, {"kind", "dram"}, {"domain", "host"},
               {"capacity_bytes", int64_t(1LL << 30)}, {"alignment_bytes", 64},
               {"accessible_resources", json::Array{"host_cpu"}},
               {"supported_port_counts", json::Array{2, 4}},
               {"controllers",
                json::Array{
                    json::Object{
                        {"id", "mc0"}, {"binding_tag", "MC0"}, {"bank_id", 0},
                        {"capacity_bytes", int64_t(512LL << 20)},
                        {"reachable_ports", 2}, {"concurrency_channels", 2},
                        {"host_cacheable", true},
                        {"streaming_read_bw_fraction", 0.75},
                        {"physical_port_sites", json::Array{"NOC_NMU_X0Y0", "NOC_NMU_X1Y0"}},
                        {"bandwidth_bytes_per_ms", 16.0e6}},
                    json::Object{
                        {"id", "mc1"},
                        {"capacity_bytes", int64_t(512LL << 20)},
                        {"reachable_ports", 2}, {"concurrency_channels", 2},
                        {"bandwidth_bytes_per_ms", 16.0e6}},
                }}},
           json::Object{{"id", "host_bo"}, {"kind", "system-bo"}, {"domain", "host"},
                        {"capacity_bytes", nullptr},
                        {"accessible_resources", json::Array{"host_cpu"}}},
           json::Object{{"id", "l2"}, {"kind", "shared-sram"}, {"domain", "array"},
                        {"capacity_bytes", 524288}, {"num_banks", 16},
                        {"accessible_resources", json::Array{"array_core"}}},
           json::Object{
               {"id", "l1"}, {"kind", "local-sram"}, {"domain", "array"},
               {"capacity_bytes", 65536}, {"alignment_bytes", 16},
               {"num_banks", 8}, {"bank_width_bytes", 16},
               {"read_ports", 2}, {"write_ports", 1},
               {"access_cycles", 1.5}, {"bandwidth_bytes_per_ms", 64.0e6},
               {"accessor_latency_cycles",
                json::Object{{"array_core", 0.0}, {"neighbor", 1.0}}},
               {"accessible_resources", json::Array{"array_core"}}},
       }},
      {"links",
       json::Array{
           json::Object{{"id", "ddr_to_l2"}, {"source", "ddr"}, {"target", "l2"},
                        {"resource", "dma"}, {"domain", "chip"},
                        {"latency_ms", 0.01}, {"bandwidth_bytes_per_ms", 10.0e6},
                        {"min_bytes", 64}, {"max_bytes", int64_t(4LL * 1024 * 1024)},
                        {"max_dims", 4}, {"max_stride_bytes", int64_t(1048576)},
                        {"transfer_mode", "dma"},
                        {"static_resource_demands", json::Object{{"fabric_lut", 2500}}}},
           json::Object{{"id", "l2_to_l1"}, {"source", "l2"}, {"target", "l1"},
                        {"resource", "dma"}, {"domain", "array"},
                        {"latency_ms", 0.002}, {"bandwidth_bytes_per_ms", 20.0e6},
                        {"transfer_mode", "streaming"}, {"comm_mode", "broadcast"},
                        {"max_fanout", 4}, {"ports_per_channel", 8},
                        {"initiation_interval_ms", 0.001}, {"fifo_depth_bytes", 4096},
                        {"supports_in_flight_relayout", true}},
           json::Object{{"id", "l1_cascade"}, {"source", "l1"}, {"target", "l1"},
                        {"resource", "dma"}, {"domain", "array"},
                        {"latency_ms", 0.0005}, {"bandwidth_bytes_per_ms", 64.0e6},
                        {"transfer_mode", "streaming"}, {"comm_mode", "cascade"}},
           json::Object{{"id", "l1_to_ddr"}, {"source", "l1"}, {"target", "ddr"},
                        {"resource", "dma"}, {"domain", "chip"},
                        {"latency_ms", 0.02}, {"bandwidth_bytes_per_ms", 5.0e6},
                        {"transfer_mode", "dma"}},
       }},
  };
}

void testPositiveParseAndQueries() {
  TargetArchitecture arch;
  std::string err;
  ORBIT_CHECK_ERR(TargetArchitecture::parseJson(makeFullArchJson(), arch, err), err);

  ORBIT_CHECK(arch.getName() == "synthetic-sda-target" &&
              arch.getClockFreqMHz() && nearEqual(*arch.getClockFreqMHz(), 1000.0, 1e-6) &&
              arch.getArrayCols() == 8u && arch.getArrayRows() == 4u &&
              arch.getComputeCapabilities().has_value() &&
              arch.getLayoutProfileJson().has_value() &&
              arch.getLayoutProfileJson()->getAsObject()->getBoolean("allow_asymmetric_slices") == true);

  const ResourceDomain *arrayDom = arch.findDomain("array");
  ORBIT_CHECK(arrayDom && arrayDom->parent == "chip" &&
              arrayDom->coordinates.at("row") == 1 &&
              arch.domainContains("chip", "array") &&
              !arch.domainContains("host", "array"));
  auto owner = arch.resourceOwner("array_core");
  ORBIT_CHECK(owner && *owner == "array" && !arch.resourceOwner("ghost").has_value());

  const HardwareMemory *ddr = arch.findMemory("ddr");
  ORBIT_CHECK(ddr && ddr->getCapacityBytes() == (1ULL << 30) &&
              ddr->getControllers().size() == 2 &&
              ddr->getControllers()[0].bindingTag == "MC0" &&
              ddr->getControllers()[0].bankId == 0u &&
              ddr->getControllers()[0].hostCacheable &&
              nearEqual(ddr->getControllers()[0].streamingReadBwFraction, 0.75, 1e-9) &&
              ddr->getControllers()[0].physicalPortSites ==
                  std::vector<std::string>({"NOC_NMU_X0Y0", "NOC_NMU_X1Y0"}) &&
              ddr->getControllers()[1].bindingTag == "mc1" &&
              !ddr->getControllers()[1].bankId.has_value() &&
              !ddr->getControllers()[1].hostCacheable &&
              nearEqual(ddr->getControllers()[1].streamingReadBwFraction, 0.70, 1e-9));

  const HardwareMemory *hostBo = arch.findMemory("host_bo");
  ORBIT_CHECK(hostBo && !hostBo->getCapacityBytes().has_value());
  auto hostSummary = arch.summarizeDomainSubtree("host");
  ORBIT_CHECK(hostSummary.memoryNodeCount == 2 &&
              !hostSummary.totalMemoryCapacityBytes.has_value() &&
              hostSummary.minMemoryCapacityBytes == (1ULL << 30));
  const HardwareMemory *localMem = arch.findMemory("l1");
  ORBIT_CHECK(localMem && localMem->getNumBanks() == 8u &&
              localMem->getAccessCyclesFor("array_core") == 0.0 &&
              localMem->getAccessCyclesFor("neighbor") == 1.0 &&
              localMem->getAccessCyclesFor("other") == 1.5);

  ORBIT_CHECK(arch.isMemoryAccessible("ddr", "host_cpu") &&
              !arch.isMemoryAccessible("l1", "host_cpu") &&
              !arch.isMemoryAccessible("ddr", "dma"));

  GraphPathResult path;
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("ddr", "l1", 1024, path, err), err);
  ORBIT_CHECK(path.channelIds == std::vector<std::string>({"ddr_to_l2", "l2_to_l1"}));
  expectError(arch.findMinLatencyPath("ddr", "host_bo", 1024, path, err), err,
              "no calibrated active graph path", "unreachable memory");

  const HardwareChannel *dma = arch.findChannel("ddr_to_l2");
  const HardwareChannel *stream = arch.findChannel("l2_to_l1");
  ORBIT_CHECK(dma && dma->getTransferMode() == TransferMode::Dma &&
              dma->getStaticResourceDemands().at("fabric_lut") == 2500 &&
              stream && stream->getTransferMode() == TransferMode::Streaming &&
              stream->getCommunicationMode() == CommunicationMode::Broadcast &&
              stream->getMaxFanout() == 4u && stream->getPortsPerChannel() == 8u &&
              stream->getFifoDepthBytes() == 4096u &&
              stream->getSupportsInFlightRelayout());

  double startupMs = 0.0;
  double bodyMs = 0.0;
  auto dmaMs = dma->estimateTransferMs(100000, &startupMs, &bodyMs);
  ORBIT_CHECK(dmaMs && nearEqual(startupMs, 0.01, 1e-9) &&
              nearEqual(bodyMs, 0.01, 1e-9) && nearEqual(*dmaMs, 0.02, 1e-9));
  auto strII = stream->estimateTransferMs(20000, &startupMs, &bodyMs, 16, &err);
  ORBIT_CHECK(strII && nearEqual(bodyMs, 0.015, 1e-9) &&
              nearEqual(*strII, 0.017, 1e-9));
  auto strBw =
      stream->estimateTransferMs(1000000, &startupMs, &bodyMs, 16, &err);
  ORBIT_CHECK(strBw && nearEqual(bodyMs, 0.05, 1e-9) &&
              nearEqual(*strBw, 0.052, 1e-9));

  std::map<std::string, uint64_t> used;
  ORBIT_CHECK_ERR(arch.checkStaticSpatialBudget(
                      {{{"fabric_engine", 3}}, {{"fabric_lut", 4000}}}, used, err),
                  err);
  ORBIT_CHECK(used.at("fabric_lut") == 10000);
  expectError(arch.checkStaticSpatialBudget(
                  {{{"fabric_engine", 4}}, {{"fabric_lut", 2500}}}, used, err),
              err, "spatial_static budget exceeded", "static overflow");

  std::map<std::string, uint64_t> peak;
  ORBIT_CHECK_ERR(arch.checkSpatialTemporalBudget(
                      {{{{"array_core", 24}}}, {{{"array_core", 28}}}}, peak, err),
                  err);
  ORBIT_CHECK(peak.at("array_cores_budget") == 28);
  expectError(arch.checkSpatialTemporalBudget(
                  {{{{"array_core", 20}}, {{"array_core", 16}}}}, peak, err),
              err, "spatial_temporal budget exceeded", "slice overflow");
}

void testMultiCgraHardwareGraphAndRouting() {
  auto caps = []() {
    return json::Object{{"cost_model", "ml_ii_predictor"}, {"pe_rows", 4}, {"pe_cols", 4}};
  };
  auto nocLink = [](const char *id, const char *sourceId, const char *targetId,
                    int latencyCycles, int bandwidthBytesPerCycle) {
    return json::Object{{"id", id},
                        {"source", sourceId},
                        {"target", targetId},
                        {"source_kind", "compute"},
                        {"target_kind", "compute"},
                        {"latency_cycles", latencyCycles},
                        {"bandwidth_bytes_per_cycle", bandwidthBytesPerCycle},
                        {"bidirectional", true}};
  };
  auto memLink = [](const char *id, const char *computeId, const char *memoryId,
                    int latencyCycles) {
    return json::Object{{"id", id},
                        {"source", computeId},
                        {"target", memoryId},
                        {"source_kind", "compute"},
                        {"target_kind", "memory"},
                        {"latency_cycles", latencyCycles},
                        {"bandwidth_bytes_per_cycle", 32},
                        {"bidirectional", true}};
  };

  json::Object root{
      {"name", "multi-cgra-2x2"}, {"clock_freq_mhz", 1000.0},
      {"array_cols", 2}, {"array_rows", 2},
      {"domains", json::Array{json::Object{{"id", "chip"}, {"kind", "device"}}}},
      {"resources",
       json::Array{
           json::Object{{"id", "cgra_0"}, {"kind", "compute"}, {"capacity", 1},
                        {"domain", "chip"}, {"allocation_mode", "spatial_temporal"},
                        {"reconfig_latency_ms", 0.02}, {"capabilities", caps()}},
           json::Object{{"id", "cgra_1"}, {"kind", "compute"}, {"capacity", 1},
                        {"domain", "chip"}, {"allocation_mode", "spatial_temporal"},
                        {"capabilities", caps()}},
           json::Object{{"id", "cgra_2"}, {"kind", "compute"}, {"capacity", 1},
                        {"domain", "chip"}, {"allocation_mode", "spatial_temporal"},
                        {"enabled", false}, {"capabilities", caps()}},
           json::Object{{"id", "cgra_3"}, {"kind", "compute"}, {"capacity", 1},
                        {"domain", "chip"}, {"allocation_mode", "spatial_temporal"},
                        {"capabilities", caps()}},
           json::Object{{"id", "dma"}, {"kind", "communication"}, {"capacity", 2},
                        {"domain", "chip"}},
       }},
      {"memories",
       json::Array{
           json::Object{{"id", "sram_top"}, {"kind", "sram"}, {"domain", "chip"},
                        {"capacity_bytes", 131072}, {"alignment_bytes", 4}, {"num_banks", 4}},
           json::Object{{"id", "sram_bot"}, {"kind", "sram"}, {"domain", "chip"},
                        {"capacity_bytes", 131072}, {"alignment_bytes", 4}, {"num_banks", 4}},
           json::Object{{"id", "dram"}, {"kind", "dram"}, {"domain", "chip"},
                        {"capacity_bytes", 1073741824LL}, {"alignment_bytes", 64},
                        {"accessible_resources", json::Array{"cgra_0"}}},
       }},
      {"links",
       json::Array{
           memLink("c0_sram_top", "cgra_0", "sram_top", 1),
           memLink("c1_sram_top", "cgra_1", "sram_top", 2),
           memLink("c3_sram_bot", "cgra_3", "sram_bot", 1),
           nocLink("noc_0_1", "cgra_0", "cgra_1", 2, 16),
           nocLink("noc_1_3", "cgra_1", "cgra_3", 2, 16),
           nocLink("noc_0_2", "cgra_0", "cgra_2", 1, 64),
           nocLink("noc_2_3", "cgra_2", "cgra_3", 1, 64),
           json::Object{{"id", "dma_top_dram"}, {"source", "sram_top"}, {"target", "dram"},
                        {"resource", "dma"}, {"latency_ms", 0.005},
                        {"bandwidth_bytes_per_ms", 16.0e6}, {"bidirectional", true}},
       }},
  };

  TargetArchitecture arch;
  std::string err;
  ORBIT_CHECK_ERR(TargetArchitecture::parseJson(std::move(root), arch, err), err);

  const HardwareResource *cgra0 = arch.findResource("cgra_0");
  ORBIT_CHECK(
      cgra0 && cgra0->enabled && cgra0->reconfigLatencyMs &&
      nearEqual(*cgra0->reconfigLatencyMs, 0.02, 1e-9) &&
      cgra0->capabilities &&
      cgra0->capabilities->getAsObject()->getString("cost_model") ==
          "ml_ii_predictor");
  ORBIT_CHECK(arch.isMemoryAccessible("sram_top", "cgra_0") &&
              arch.isMemoryAccessible("sram_top", "cgra_1") &&
              !arch.isMemoryAccessible("sram_bot", "cgra_0") &&
              !arch.isMemoryAccessible("sram_top", "cgra_2"));

  auto c1Mems = arch.getAccessibleMemories("cgra_1");
  ORBIT_CHECK(c1Mems.size() == 1 && c1Mems[0].channelName == "c1_sram_top" &&
              nearEqual(*c1Mems[0].accessLatencyCycles, 2.0, 1e-9));

  GraphPathResult path;
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("cgra_0", "cgra_3", 1024, path, err), err);
  ORBIT_CHECK(path.channelIds == std::vector<std::string>({"noc_0_1", "noc_1_3"}) &&
              nearEqual(path.totalLatencyMs, 0.000132, 1e-9));
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("cgra_0", "dram", 4096, path, err), err);
  ORBIT_CHECK(path.channelIds == std::vector<std::string>({"c0_sram_top", "dma_top_dram"}));
  expectError(arch.findMinLatencyPath("cgra_2", "cgra_3", 64, path, err), err,
              "unknown or disabled", "disabled endpoint rejected");
}

void testExternalLayoutProfileAndPrecedence() {
  std::string err;
  llvm::SmallString<256> tmp;
  ORBIT_CHECK(!llvm::sys::fs::createUniqueDirectory("orbit-arch-test", tmp));
  auto join = [&](llvm::StringRef first, llvm::StringRef second = "",
                  llvm::StringRef third = "") {
    llvm::SmallString<256> part = tmp;
    llvm::sys::path::append(part, first);
    if (!second.empty()) {
      llvm::sys::path::append(part, second);
    }
    if (!third.empty()) {
      llvm::sys::path::append(part, third);
    }
    return part;
  };

  auto envDir = join("env_layouts");
  auto ancDir = join("targets", "layout");
  auto nestedDir = join("configs", "nested");
  ORBIT_CHECK(!llvm::sys::fs::create_directories(envDir) &&
              !llvm::sys::fs::create_directories(ancDir) &&
              !llvm::sys::fs::create_directories(nestedDir));

  // Relative external layout file.
  writeJsonFile(join("layout.json"), makeLayoutProfileJson());
  {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = "layout.json";
    writeJsonFile(join("target.json"), std::move(root));
  }
  TargetArchitecture loaded;
  ORBIT_CHECK_ERR(TargetArchitecture::parseJsonFile(join("target.json"), loaded, err), err);
  ORBIT_CHECK(loaded.getLayoutProfileJson()->getAsObject()->getString("name") ==
              "synthetic-sda-layout");

  // Ancestor targets/layout/ aliases.json resolution.
  writeJsonFile(join("targets", "layout", "generic_sda.json"), makeLayoutProfileJson());
  writeFile(join("targets", "layout", "aliases.json"), R"({"sda_alias": "generic_sda"})");
  {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = "sda_alias";
    writeJsonFile(join("configs", "nested", "target_named.json"), std::move(root));
  }
  ORBIT_CHECK_ERR(TargetArchitecture::parseJsonFile(
                      join("configs", "nested", "target_named.json"), loaded, err),
                  err);
  ORBIT_CHECK(loaded.getLayoutProfileJson()->getAsObject()->getString("name") ==
              "synthetic-sda-layout");

  // Env dir precedence, raw filename, traversal block, and malformed/empty files.
  writeFile(join("env_layouts", "from_env.json"), R"({"name": "env-profile"})");
  writeFile(join("env_layouts", "aliases.json"),
            R"({"aliases": {"shared_alias": "from_env", "bad_alias": "../escape"}})");
  writeFile(join("env_layouts", "raw_profile"), R"({"name": "raw-no-ext"})");
  writeFile(join("env_layouts", "broken.json"), "{not valid json");
  writeFile(join("env_layouts", "array_root.json"), "[1, 2, 3]");
  writeFile(join("env_layouts", "empty_obj.json"), "{}");
  writeFile(join("targets", "layout", "shared_alias.json"), R"({"name": "anc"})");
  writeFile(join("configs", "bad_arch.json"), "{invalid");

  const char *priorEnv = std::getenv("ORBIT_LAYOUT_TARGET_DIR");
  std::string savedEnv = priorEnv ? std::string(priorEnv) : "";
  setenv("ORBIT_LAYOUT_TARGET_DIR", envDir.c_str(), 1);

  auto parseLayout = [&](llvm::StringRef ref) {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = ref.str();
    return TargetArchitecture::parseJson(std::move(root), loaded, err, nestedDir);
  };
  ORBIT_CHECK_ERR(parseLayout("shared_alias"), err);
  ORBIT_CHECK(loaded.getLayoutProfileJson()->getAsObject()->getString("name") == "env-profile");
  ORBIT_CHECK_ERR(parseLayout("raw_profile"), err);
  ORBIT_CHECK(loaded.getLayoutProfileJson()->getAsObject()->getString("name") == "raw-no-ext");

  expectError(parseLayout("bad_alias"), err, "cannot read layout profile", "unsafe alias");
  expectError(parseLayout("broken"), err, "invalid JSON in layout profile", "broken layout");
  expectError(parseLayout("array_root"), err, "must be a JSON object", "array layout");
  expectError(parseLayout("empty_obj"), err, "object cannot be empty", "empty layout file");
  expectError(parseLayout("nonexistent"), err, "cannot read layout profile", "missing layout");
  expectError(TargetArchitecture::parseJsonFile(join("configs", "bad_arch.json"), loaded, err),
              err, "invalid JSON in", "malformed arch JSON");

  if (priorEnv) {
    setenv("ORBIT_LAYOUT_TARGET_DIR", savedEnv.c_str(), 1);
  } else {
    unsetenv("ORBIT_LAYOUT_TARGET_DIR");
  }
  llvm::sys::fs::remove_directories(tmp);
}

void testFailClosedNegativeCases() {
  std::string err;
  TargetArchitecture out;

  // Unknown keys across all 6 scopes (including removed legacy memory keys).
  struct ScopeKeys {
    const char *scope;
    std::vector<const char *> keys;
    std::function<json::Object *(json::Object &)> locate;
  };
  const std::vector<ScopeKeys> unknownTables = {
      {"target architecture root",
       {"target", "channels", "extensions", "clok_freq_mhz"},
       [](json::Object &root) { return &root; }},
      {"domain",
       {"role", "typo_domain_key"},
       [](json::Object &root) {
         return (*root.getArray("domains"))[0].getAsObject();
       }},
      {"resource",
       {"device", "role", "capcity"},
       [](json::Object &root) {
         return (*root.getArray("resources"))[0].getAsObject();
       }},
      {"memory",
       {"accessible_compute_units", "physical_channels", "shared_bandwidth",
        "contention_penalty_per_extra_port", "num_bankz"},
       [](json::Object &root) {
         return (*root.getArray("memories"))[0].getAsObject();
       }},
      {"controller",
       {"sp_tag", "reachable_axi_ports", "bank_idx"},
       [](json::Object &root) {
         return (*(*root.getArray("memories"))[0].getAsObject()->getArray(
             "controllers"))[0]
             .getAsObject();
       }},
      {"link",
       {"memory", "source_layout", "latncy_ms"},
       [](json::Object &root) {
         return (*root.getArray("links"))[0].getAsObject();
       }},
  };
  for (const ScopeKeys &scopeEntry : unknownTables) {
    for (const char *key : scopeEntry.keys) {
      json::Object bad = makeFullArchJson();
      scopeEntry.locate(bad)->try_emplace(key, "unexpected");
      std::string exp =
          std::string("unknown key '") + key + "' in " + scopeEntry.scope;
      expectError(TargetArchitecture::parseJson(std::move(bad), out, err), err,
                  exp.c_str(), key);
    }
  }

  // Table-driven schema, type, enum, time-unit, and structural negative cases.
  auto ctrl0 = [](json::Object &root) {
    return (*(*root.getArray("memories"))[0].getAsObject()->getArray(
        "controllers"))[0]
        .getAsObject();
  };
  auto link0 = [](json::Object &root) {
    return (*root.getArray("links"))[0].getAsObject();
  };
  auto mem0 = [](json::Object &root) {
    return (*root.getArray("memories"))[0].getAsObject();
  };
  auto res0 = [](json::Object &root) {
    return (*root.getArray("resources"))[0].getAsObject();
  };

  struct NegCase {
    const char *label;
    const char *needle;
    std::function<void(json::Object &)> mutate;
  };
  const std::vector<NegCase> negCases = {
      {"non-string name", "'name' must be a string",
       [](auto &root) { root["name"] = 42; }},
      {"missing resources", "'resources', 'memories', and 'links'",
       [](auto &root) { root.erase("resources"); }},
      {"empty resources", "must be non-empty",
       [](auto &root) { root["resources"] = json::Array{}; }},
      {"bad compute_capabilities", "'compute_capabilities' must be a JSON object",
       [](auto &root) { root["compute_capabilities"] = json::Array{}; }},
      {"cyclic domains", "cyclic domain",
       [](auto &root) {
         (*root.getArray("domains"))[0].getAsObject()->try_emplace("parent",
                                                                   "host");
       }},
      {"non-canonical kind", "invalid resource 'dma'",
       [](auto &root) {
         (*(*root.getArray("resources"))[5].getAsObject())["kind"] = "transfer";
       }},
      {"non-canonical mode", "invalid resource 'array_cores_budget'",
       [](auto &root) {
         (*(*root.getArray("resources"))[3].getAsObject())["allocation_mode"] =
             "spatial_per_slice";
       }},
      {"missing capacity", "missing required integer 'capacity'",
       [&](auto &root) { res0(root)->erase("capacity"); }},
      {"negative capacity", "invalid integer for 'capacity'",
       [&](auto &root) { (*res0(root))["capacity"] = -5; }},
      {"non-bool enabled", "expected boolean for 'enabled'",
       [&](auto &root) { (*res0(root))["enabled"] = "yes"; }},
      {"non-obj shared_resources", "expected integer object for 'shared_resources'",
       [](auto &root) {
         (*(*root.getArray("resources"))[1].getAsObject())["shared_resources"] =
             json::Array{};
       }},
      {"zero shared_resources", "invalid entry in 'shared_resources'",
       [](auto &root) {
         (*(*root.getArray("resources"))[1].getAsObject())["shared_resources"] =
             json::Object{{"dma", 0}};
       }},
      {"non-string mem id", "expected string for 'id'",
       [&](auto &root) { (*mem0(root))["id"] = 99; }},
      {"non-array accessors", "expected array for 'accessible_resources'",
       [&](auto &root) { (*mem0(root))["accessible_resources"] = "host_cpu"; }},
      {"empty accessor entry", "invalid string entry in 'accessible_resources'",
       [&](auto &root) {
         (*mem0(root))["accessible_resources"] = json::Array{""};
       }},
      {"non-array port counts", "expected array for 'supported_port_counts'",
       [&](auto &root) { (*mem0(root))["supported_port_counts"] = 4; }},
      {"zero port count", "invalid integer entry in 'supported_port_counts'",
       [&](auto &root) {
         (*mem0(root))["supported_port_counts"] = json::Array{0};
       }},
      {"empty controllers", "'controllers' must be a non-empty array",
       [&](auto &root) { (*mem0(root))["controllers"] = json::Array{}; }},
      {"empty binding_tag", "'binding_tag' must be a non-empty string",
       [&](auto &root) { (*ctrl0(root))["binding_tag"] = ""; }},
      {"non-string binding_tag", "expected string for 'binding_tag'",
       [&](auto &root) { (*ctrl0(root))["binding_tag"] = 7; }},
      {"negative bank_id", "invalid integer for 'bank_id'",
       [&](auto &root) { (*ctrl0(root))["bank_id"] = -1; }},
      {"non-bool host_cacheable", "host_cacheable",
       [&](auto &root) { (*ctrl0(root))["host_cacheable"] = "yes"; }},
      {"missing ctrl bw", "missing required number 'bandwidth_bytes_per_ms'",
       [&](auto &root) { ctrl0(root)->erase("bandwidth_bytes_per_ms"); }},
      {"zero ctrl bw", "invalid number for 'bandwidth_bytes_per_ms'",
       [&](auto &root) { (*ctrl0(root))["bandwidth_bytes_per_ms"] = 0.0; }},
      {"bad streaming_read_bw_fraction",
       "invalid number for 'streaming_read_bw_fraction'",
       [&](auto &root) { (*ctrl0(root))["streaming_read_bw_fraction"] = 1.5; }},
      {"non-number latency_ms", "invalid number for 'latency_ms'",
       [&](auto &root) { (*link0(root))["latency_ms"] = "fast"; }},
      {"zero ports_per_channel", "ports_per_channel",
       [&](auto &root) { (*link0(root))["ports_per_channel"] = 0; }},
      {"bad transfer_mode", "invalid transfer_mode 'materialized'",
       [&](auto &root) { (*link0(root))["transfer_mode"] = "materialized"; }},
      {"bad source_kind", "invalid source_kind 'compute_unit'",
       [&](auto &root) { (*link0(root))["source_kind"] = "compute_unit"; }},
      {"bad target_kind", "invalid target_kind 'compute_unit'",
       [&](auto &root) { (*link0(root))["target_kind"] = "compute_unit"; }},
      {"bad comm_mode", "invalid comm_mode",
       [&](auto &root) { (*link0(root))["comm_mode"] = "telepathy"; }},
      {"DMA self-link", "self-loop channel requires streaming/cascade",
       [](auto &root) {
         (*(*root.getArray("links"))[3].getAsObject())["target"] = "l1";
       }},
      {"mixed time-unit keys", "mixed channel time-unit keys",
       [&](auto &root) { (*link0(root))["latency_cycles"] = 4.0; }},
      {"contradicting time_unit", "contradicts latency/bandwidth suffixes",
       [&](auto &root) { (*link0(root))["time_unit"] = "us"; }},
      {"invalid time_unit", "invalid time_unit",
       [&](auto &root) { (*link0(root))["time_unit"] = "minutes"; }},
      {"bad layout_profile type", "'layout_profile' must be object or path",
       [](auto &root) { root["layout_profile"] = 123; }},
      {"empty layout path", "layout profile path cannot be empty",
       [](auto &root) { root["layout_profile"] = ""; }},
      {"empty layout object", "'layout_profile' object cannot be empty",
       [](auto &root) { root["layout_profile"] = json::Object{}; }},
      {"non-object domain entry", "invalid domain entry",
       [](auto &root) { (*root.getArray("domains"))[0] = 42; }},
      {"non-object resource entry", "invalid resource entry",
       [](auto &root) { (*root.getArray("resources"))[0] = "bad"; }},
      {"non-object memory entry", "invalid memory entry",
       [](auto &root) { (*root.getArray("memories"))[0] = false; }},
      {"non-object controller entry", "invalid memory controller entry",
       [&](auto &root) { (*mem0(root)->getArray("controllers"))[0] = 7; }},
      {"non-object link entry", "invalid channel entry",
       [](auto &root) { (*root.getArray("links"))[0] = 123; }},
  };
  for (const NegCase &testCase : negCases) {
    json::Object bad = makeFullArchJson();
    testCase.mutate(bad);
    expectError(TargetArchitecture::parseJson(std::move(bad), out, err), err,
                testCase.needle, testCase.label);
  }

  // Output reset on failed parseJson / parseJsonFile.
  {
    TargetArchitecture dirty("stale");
    expectError(TargetArchitecture::parseJson(json::Value(42), dirty, err), err,
                "expected top-level JSON object", "non-object root");
    ORBIT_CHECK(dirty.getName().empty());
    dirty.setName("stale2");
    expectError(TargetArchitecture::parseJsonFile("/nonexistent/arch.json", dirty, err),
                err, "cannot read file", "missing file");
    ORBIT_CHECK(dirty.getName().empty());
  }

  // Unit-variant `us` / `ns` positive parse + zero-as-unset max_dims/max_stride.
  {
    json::Object alt = makeFullArchJson();
    auto *link0Obj = (*alt.getArray("links"))[0].getAsObject();
    link0Obj->erase("latency_ms");
    link0Obj->erase("bandwidth_bytes_per_ms");
    (*link0Obj)["time_unit"] = "us";
    (*link0Obj)["latency_us"] = 10.0;
    (*link0Obj)["bandwidth_bytes_per_us"] = 1000.0;
    (*link0Obj)["max_dims"] = 0;
    (*link0Obj)["max_stride_bytes"] = 0;
    auto *link3Obj = (*alt.getArray("links"))[3].getAsObject();
    link3Obj->erase("latency_ms");
    link3Obj->erase("bandwidth_bytes_per_ms");
    (*link3Obj)["time_unit"] = "ns";
    (*link3Obj)["latency_ns"] = 500.0;
    (*link3Obj)["bandwidth_bytes_per_ns"] = 4.0;
    TargetArchitecture parsed;
    ORBIT_CHECK_ERR(TargetArchitecture::parseJson(std::move(alt), parsed, err), err);
    auto usEst = parsed.findChannel("ddr_to_l2")->estimateTransferMs(2000);
    auto nsEst = parsed.findChannel("l1_to_ddr")->estimateTransferMs(2000);
    ORBIT_CHECK(parsed.findChannel("ddr_to_l2")->getTimeUnit() == TimeUnit::Microseconds &&
                !parsed.findChannel("ddr_to_l2")->getMaxDims().has_value() &&
                !parsed.findChannel("ddr_to_l2")->getMaxStrideBytes().has_value() &&
                usEst && nearEqual(*usEst, 0.012, 1e-12) &&
                nsEst && nearEqual(*nsEst, 0.001, 1e-12));
  }
}

void testPhysicalArrayExpansionAndNegativeCases() {
  std::string err;

  // 4x2 core grid (excluding (3,1)), 4x1 DMA-only scratchpads, sparse shims [0,3].
  json::Value spec = json::Object{
      {"name", "SparseSpatialArray"}, {"clock_freq_mhz", 1000.0},
      {"array_cols", 4}, {"array_rows", 2},
      {"domains",
       json::Array{
           json::Object{{"id", "chip"}, {"kind", "chip"}},
           json::Object{{"id", "core_grid"}, {"parent", "chip"}, {"kind", "array"}},
           json::Object{{"id", "scratch_row"}, {"parent", "chip"}, {"kind", "scratchpad_row"}},
           json::Object{{"id", "shim_row"}, {"parent", "chip"}, {"kind", "io_row"}}}},
      {"resources",
       json::Array{json::Object{{"id", "host_cpu"}, {"kind", "compute"},
                                {"capacity", 2}, {"domain", "chip"}}}},
      {"memories",
       json::Array{json::Object{{"id", "dram"}, {"kind", "dram"}, {"domain", "chip"},
                                {"capacity_bytes", 1073741824}, {"alignment_bytes", 64},
                                {"accessible_resources", json::Array{"host_cpu"}}}}},
      {"links", json::Array{}},
      {"arrays",
       json::Array{
           json::Object{
               {"id", "sparse_shim"}, {"domain", "shim_row"},
               {"domain_template", json::Object{{"id", "shim_{col}"}, {"kind", "io_tile"}}},
               {"axes", json::Array{json::Object{{"name", "col"}, {"values", json::Array{0, 3}}}}},
               {"resources", json::Array{json::Object{{"id", "shim_dma_{col}"},
                                                      {"kind", "communication"}, {"capacity", 2}}}}},
           json::Object{
               {"id", "scratchpads"}, {"domain", "scratch_row"},
               {"domain_template", json::Object{{"id", "scratch_tile_{col}"}, {"kind", "scratchpad_tile"}}},
               {"axes", json::Array{json::Object{{"name", "col"}, {"start", 0}, {"count", 4}}}},
               {"resources", json::Array{json::Object{{"id", "scratch_dma_{col}"},
                                                      {"kind", "communication"}, {"capacity", 4}}}},
               {"memories", json::Array{json::Object{{"id", "scratch_{col}"}, {"kind", "scratchpad"},
                                                     {"capacity_bytes", 524288}, {"alignment_bytes", 16},
                                                     {"num_banks", 16}}}}},
           json::Object{
               {"id", "cores"}, {"domain", "core_grid"},
               {"domain_template", json::Object{{"id", "core_tile_{col}_{row}"}, {"kind", "compute_tile"}}},
               {"axes", json::Array{
                            json::Object{{"name", "col"}, {"start", 0}, {"count", 4}},
                            json::Object{{"name", "row"}, {"start", 0}, {"count", 2}}}},
               {"exclude_coordinates", json::Array{json::Object{{"col", 3}, {"row", 1}}}},
               {"resources", json::Array{json::Object{{"id", "core_{col}_{row}"}, {"kind", "compute"},
                                                      {"capacity", 1}, {"allocation_mode", "spatial_static"}}}},
               {"memories", json::Array{json::Object{
                                {"id", "l1_{col}_{row}"}, {"kind", "local_sram"},
                                {"capacity_bytes", 65536}, {"alignment_bytes", 32}, {"num_banks", 8},
                                {"accessible_resources", json::Array{"core_{col}_{row}"}}}}}}}},
      {"link_patterns",
       json::Array{
           json::Object{
               {"id", "dram_to_scratch"},
               {"axes", json::Array{json::Object{{"name", "col"}, {"values", json::Array{0, 3}}}}},
               {"link", json::Object{{"id", "dram_to_scratch_{col}"}, {"source", "dram"},
                                     {"target", "scratch_{col}"}, {"resource", "shim_dma_{col}"},
                                     {"latency_us", 2.0}, {"bandwidth_bytes_per_us", 16000.0},
                                     {"bidirectional", true}}}},
           json::Object{
               {"id", "scratch_ew"},
               {"axes", json::Array{json::Object{{"name", "col"}, {"start", 0}, {"count", 4}}}},
               {"skip_missing_endpoints", true},
               {"link", json::Object{{"id", "scratch_ew_{col}"}, {"source", "scratch_{col}"},
                                     {"target", "scratch_{col+1}"}, {"resource", "scratch_dma_{col}"},
                                     {"transfer_mode", "streaming"}, {"comm_mode", "neighbor_shared"},
                                     {"latency_cycles", 4.0}, {"bandwidth_bytes_per_cycle", 16.0},
                                     {"bidirectional", true}}}},
           json::Object{
               {"id", "scratch_to_l1_bc"},
               {"axes", json::Array{
                            json::Object{{"name", "col"}, {"start", 0}, {"count", 4}},
                            json::Object{{"name", "row"}, {"start", 0}, {"count", 2}}}},
               {"skip_missing_endpoints", true},
               {"link", json::Object{{"id", "scratch_to_l1_{col}_{row}"}, {"source", "scratch_{col}"},
                                     {"target", "l1_{col}_{row}"}, {"resource", "scratch_dma_{col}"},
                                     {"transfer_mode", "streaming"}, {"comm_mode", "broadcast"},
                                     {"max_fanout", 4}, {"latency_cycles", 10.0},
                                     {"bandwidth_bytes_per_cycle", 4.0}}}}}}};

  TargetArchitecture arch;
  ORBIT_CHECK_ERR(TargetArchitecture::parseJson(spec, arch, err), err);
  ORBIT_CHECK(arch.findMemory("scratch_1") &&
              arch.findMemory("scratch_1")->getAccessibleComputeUnits().empty() &&
              arch.findMemory("l1_3_0") && !arch.findMemory("l1_3_1") &&
              arch.findResource("shim_dma_0") && arch.findResource("shim_dma_3") &&
              !arch.findResource("shim_dma_1") && !arch.findChannel("scratch_to_l1_3_1"));

  auto coordHit = arch.findDomainsAtCoordinate("core_grid", {{"col", 1}, {"row", 0}});
  ORBIT_CHECK(coordHit.size() == 1 && coordHit[0]->id == "core_tile_1_0" &&
              arch.findDomainsAtCoordinate("core_grid", {{"col", 3}, {"row", 1}}).empty() &&
              arch.findResourcesInDomain("core_grid", "compute").size() == 7 &&
              arch.findMemoriesInDomain("scratch_row").size() == 4);

  auto coreSum = arch.summarizeDomainSubtree("core_grid");
  ORBIT_CHECK(coreSum.computeResourceCount == 7 && coreSum.totalComputeCapacity == 7 &&
              coreSum.memoryNodeCount == 7 &&
              coreSum.totalMemoryCapacityBytes == 7ULL * 65536ULL &&
              coreSum.minMemoryCapacityBytes == 65536ULL);
  auto scratchSum = arch.summarizeDomainSubtree("scratch_row");
  ORBIT_CHECK(scratchSum.computeResourceCount == 0 &&
              scratchSum.communicationResourceCount == 4 &&
              scratchSum.totalMemoryCapacityBytes == 4ULL * 524288ULL);

  GraphPathResult path;
  ORBIT_CHECK_ERR(arch.findMinLatencyPath("dram", "l1_1_0", 4096, path, err), err);
  ORBIT_CHECK(path.channelIds == std::vector<std::string>(
                                     {"dram_to_scratch_0", "scratch_ew_0",
                                      "scratch_to_l1_1_0"}));

  // Torus wrap_axes on 2x2 PE mesh.
  json::Value torus = json::Object{
      {"name", "Torus2x2"}, {"clock_freq_mhz", 1000.0},
      {"domains", json::Array{json::Object{{"id", "mesh"}, {"kind", "array"}}}},
      {"resources", json::Array{}}, {"memories", json::Array{}}, {"links", json::Array{}},
      {"arrays",
       json::Array{json::Object{
           {"id", "pes"}, {"domain", "mesh"},
           {"axes", json::Array{
                        json::Object{{"name", "x"}, {"start", 0}, {"count", 2}},
                        json::Object{{"name", "y"}, {"start", 0}, {"count", 2}}}},
           {"resources", json::Array{
                             json::Object{{"id", "pe_{x}_{y}"}, {"kind", "compute"}, {"capacity", 1}},
                             json::Object{{"id", "r_{x}_{y}"}, {"kind", "communication"}, {"capacity", 4}}}},
           {"memories", json::Array{json::Object{
                            {"id", "m_{x}_{y}"}, {"capacity_bytes", 16384},
                            {"accessible_resources", json::Array{"pe_{x}_{y}"}}}}}}}},
      {"link_patterns",
       json::Array{json::Object{
           {"id", "east"}, {"wrap_axes", json::Array{"x"}},
           {"axes", json::Array{
                        json::Object{{"name", "x"}, {"start", 0}, {"count", 2}},
                        json::Object{{"name", "y"}, {"start", 0}, {"count", 2}}}},
           {"link", json::Object{{"id", "e_{x}_{y}"}, {"source", "m_{x}_{y}"},
                                 {"target", "m_{x+1}_{y}"}, {"resource", "r_{x}_{y}"},
                                 {"latency_cycles", 1.0}, {"bandwidth_bytes_per_cycle", 8.0}}}}}}};
  TargetArchitecture torusArch;
  ORBIT_CHECK_ERR(TargetArchitecture::parseJson(torus, torusArch, err), err);
  ORBIT_CHECK(torusArch.findChannel("e_1_0") &&
              torusArch.findChannel("e_1_0")->getTarget() == "m_0_0");

  // Torus wrap_axes with step == 2, step == -1, and negative wrap {x-1} at x=0.
  auto makeRingSpec = [](int64_t start, int64_t count, int64_t step,
                         const char *targetExpr) {
    return json::Object{
        {"name", "RingStep"}, {"clock_freq_mhz", 1000.0},
        {"domains", json::Array{json::Object{{"id", "ring"}, {"kind", "array"}}}},
        {"resources", json::Array{}}, {"memories", json::Array{}}, {"links", json::Array{}},
        {"arrays",
         json::Array{json::Object{
             {"id", "nodes"}, {"domain", "ring"},
             {"axes", json::Array{json::Object{{"name", "x"}, {"start", start},
                                               {"count", count}, {"step", step}}}},
             {"resources", json::Array{
                               json::Object{{"id", "pe_{x}"}, {"kind", "compute"}, {"capacity", 1}},
                               json::Object{{"id", "dma_{x}"}, {"kind", "communication"}, {"capacity", 2}}}},
             {"memories", json::Array{json::Object{
                              {"id", "m_{x}"}, {"capacity_bytes", 16384},
                              {"accessible_resources", json::Array{"pe_{x}"}}}}}}}},
        {"link_patterns",
         json::Array{json::Object{
             {"id", "hop"}, {"wrap_axes", json::Array{"x"}},
             {"axes", json::Array{json::Object{{"name", "x"}, {"start", start},
                                               {"count", count}, {"step", step}}}},
             {"link", json::Object{{"id", "hop_{x}"}, {"source", "m_{x}"},
                                   {"target", targetExpr}, {"resource", "dma_{x}"},
                                   {"latency_cycles", 1.0}, {"bandwidth_bytes_per_cycle", 8.0}}}}}}};
  };
  {
    TargetArchitecture step2Arch;
    ORBIT_CHECK_ERR(TargetArchitecture::parseJson(
                        makeRingSpec(0, 3, 2, "m_{x+2}"), step2Arch, err),
                    err);
    ORBIT_CHECK(step2Arch.findChannel("hop_4") &&
                step2Arch.findChannel("hop_4")->getTarget() == "m_0");

    TargetArchitecture stepNeg1Arch;
    ORBIT_CHECK_ERR(TargetArchitecture::parseJson(
                        makeRingSpec(2, 3, -1, "m_{x-1}"), stepNeg1Arch, err),
                    err);
    ORBIT_CHECK(stepNeg1Arch.findChannel("hop_0") &&
                stepNeg1Arch.findChannel("hop_0")->getTarget() == "m_2");

    TargetArchitecture negWrapArch;
    ORBIT_CHECK_ERR(TargetArchitecture::parseJson(
                        makeRingSpec(0, 3, 1, "m_{x-1}"), negWrapArch, err),
                    err);
    ORBIT_CHECK(negWrapArch.findChannel("hop_0") &&
                negWrapArch.findChannel("hop_0")->getTarget() == "m_2");

    TargetArchitecture badStepWrap;
    expectError(TargetArchitecture::parseJson(
                    makeRingSpec(0, 3, 2, "m_{x+1}"), badStepWrap, err),
                err, "not a multiple of axis step", "step 2 wrap +1");
  }

  // Table-driven array & link_pattern fail-closed negative cases.
  auto makeBase = []() {
    return json::Object{
        {"name", "NegArrayBase"},
        {"domains", json::Array{json::Object{{"id", "root"}, {"kind", "chip"}}}},
        {"resources", json::Array{
                          json::Object{{"id", "cpu"}, {"kind", "compute"}, {"capacity", 1}, {"domain", "root"}},
                          json::Object{{"id", "dma"}, {"kind", "communication"}, {"capacity", 1}, {"domain", "root"}}}},
        {"memories", json::Array{json::Object{
                         {"id", "dram"}, {"capacity_bytes", 1048576}, {"domain", "root"},
                         {"accessible_resources", json::Array{"cpu"}}}}},
        {"links", json::Array{}}};
  };
  struct ArrNeg {
    const char *label;
    const char *needle;
    std::function<void(json::Object &)> mutate;
  };
  const std::vector<ArrNeg> arrNegs = {
      {"unknown key in array", "unknown key 'bogus' in array",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"bogus", 1},
             {"axes",
              json::Array{json::Object{{"name", "x"}, {"start", 0}, {"count", 2}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{x}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"axis mixes values and range", "cannot mix 'values' with range",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"axes",
              json::Array{json::Object{{"name", "x"},
                                       {"start", 0},
                                       {"count", 2},
                                       {"values", json::Array{0, 1}}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{x}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"unknown placeholder", "unknown axis placeholder '{cl}'",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"axes",
              json::Array{
                  json::Object{{"name", "col"}, {"start", 0}, {"count", 2}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{cl}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"runaway grid limit", "exceeds limit",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "huge"},
             {"axes",
              json::Array{
                  json::Object{{"name", "x"}, {"start", 0}, {"count", 1000}},
                  json::Object{{"name", "y"}, {"start", 0}, {"count", 1000}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{x}_{y}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"wrap_axes non-range", "non-range axis 'c'",
       [](auto &root) {
         root["link_patterns"] = json::Array{json::Object{
             {"axes",
              json::Array{json::Object{{"name", "c"},
                                       {"values", json::Array{0, 2}}}}},
             {"wrap_axes", json::Array{"c"}},
             {"link",
              json::Object{{"id", "l_{c}"},
                           {"source", "dram"},
                           {"target", "dram"},
                           {"resource", "dma"},
                           {"transfer_mode", "streaming"}}}}};
       }},
      {"missing boundary endpoint", "invalid channel target endpoint 'm_2'",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "m"},
             {"axes",
              json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 2}}}},
             {"memories",
              json::Array{json::Object{
                  {"id", "m_{c}"},
                  {"capacity_bytes", 1024},
                  {"accessible_resources", json::Array{"cpu"}}}}}}};
         root["link_patterns"] = json::Array{json::Object{
             {"axes",
              json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 2}}}},
             {"skip_missing_endpoints", false},
             {"link",
              json::Object{{"id", "e_{c}"},
                           {"source", "m_{c}"},
                           {"target", "m_{c+1}"},
                           {"resource", "dma"}}}}};
       }},
      {"unknown key in skipped link", "unknown key 'bad_key' in link",
       [](auto &root) {
         root["link_patterns"] = json::Array{json::Object{
             {"axes",
              json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 1}}}},
             {"skip_missing_endpoints", true},
             {"link",
              json::Object{{"id", "e_{c}"},
                           {"source", "missing_{c}"},
                           {"target", "dram"},
                           {"resource", "dma"},
                           {"bad_key", 1}}}}};
       }},
      {"disconnected memory island",
       "requires accessible_resources or a direct compute<->memory",
       [](auto &root) {
         root["memories"].getAsArray()->push_back(
             json::Object{{"id", "ia"}, {"capacity_bytes", 1024}});
         root["memories"].getAsArray()->push_back(
             json::Object{{"id", "ib"}, {"capacity_bytes", 1024}});
         root["links"] = json::Array{json::Object{
             {"id", "il"}, {"source", "ia"}, {"target", "ib"}, {"resource", "dma"}}};
       }},
      {"zero axis step", "invalid non-zero integer for 'step'",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"axes",
              json::Array{json::Object{
                  {"name", "x"}, {"start", 0}, {"count", 2}, {"step", 0}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{x}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"unclosed template brace", "unclosed '{' in template",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"axes",
              json::Array{json::Object{{"name", "x"}, {"start", 0}, {"count", 2}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_{x"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"unmatched closing brace", "unmatched '}' in template",
       [](auto &root) {
         root["arrays"] = json::Array{json::Object{
             {"id", "a0"},
             {"axes",
              json::Array{json::Object{{"name", "x"}, {"start", 0}, {"count", 2}}}},
             {"resources",
              json::Array{json::Object{
                  {"id", "r_x}"}, {"kind", "shared"}, {"capacity", 1}}}}}};
       }},
      {"skip_missing_endpoints rejects compute resource",
       "invalid channel resource 'cpu'",
       [](auto &root) {
         root["link_patterns"] = json::Array{json::Object{
             {"axes",
              json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 1}}}},
             {"skip_missing_endpoints", true},
             {"link",
              json::Object{{"id", "e_{c}"},
                           {"source", "dram"},
                           {"target", "dram"},
                           {"resource", "cpu"},
                           {"transfer_mode", "streaming"}}}}};
       }},
      {"compute target endpoint rejected when skip_missing_endpoints is false",
       "invalid channel target endpoint 'dma'",
       [](auto &root) {
         root["link_patterns"] = json::Array{json::Object{
             {"axes",
              json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 1}}}},
             {"skip_missing_endpoints", false},
             {"link",
              json::Object{{"id", "compute_to_dma_{c}"},
                           {"source", "cpu"},
                           {"target", "dma"},
                           {"source_kind", "compute"},
                           {"target_kind", "compute"},
                           {"latency_cycles", 1.0},
                           {"bandwidth_bytes_per_cycle", 8.0}}}}};
       }},
  };
  for (const ArrNeg &testCase : arrNegs) {
    json::Object root = makeBase();
    testCase.mutate(root);
    TargetArchitecture badOut;
    expectError(TargetArchitecture::parseJson(std::move(root), badOut, err),
                err, testCase.needle, testCase.label);
  }

  // Positive test for `skip_missing_endpoints: true` with `source_kind` and
  // `target_kind: "compute"`: keeps valid compute-to-compute edges, skips
  // out-of-bounds compute endpoints, and skips non-compute targets (e.g. `dma`).
  {
    json::Object computeSkipSpec = makeBase();
    computeSkipSpec["clock_freq_mhz"] = 1000.0;
    computeSkipSpec["arrays"] = json::Array{json::Object{
        {"id", "pe_row"},
        {"domain", "root"},
        {"axes",
         json::Array{
             json::Object{{"name", "col"}, {"start", 0}, {"count", 2}}}},
        {"resources",
         json::Array{json::Object{
             {"id", "pe_{col}"}, {"kind", "compute"}, {"capacity", 1}}}}}};
    computeSkipSpec["link_patterns"] = json::Array{
        json::Object{
            {"id", "pe_chain"},
            {"axes",
             json::Array{
                 json::Object{{"name", "col"}, {"start", 0}, {"count", 2}}}},
            {"skip_missing_endpoints", true},
            {"link",
             json::Object{{"id", "pe_link_{col}"},
                          {"source", "pe_{col}"},
                          {"target", "pe_{col+1}"},
                          {"source_kind", "compute"},
                          {"target_kind", "compute"},
                          {"latency_cycles", 2.0},
                          {"bandwidth_bytes_per_cycle", 16.0}}}},
        json::Object{
            {"id", "skip_non_compute_target"},
            {"axes",
             json::Array{
                 json::Object{{"name", "col"}, {"start", 0}, {"count", 1}}}},
            {"skip_missing_endpoints", true},
            {"link",
             json::Object{{"id", "pe_to_dma_{col}"},
                          {"source", "pe_{col}"},
                          {"target", "dma"},
                          {"source_kind", "compute"},
                          {"target_kind", "compute"},
                          {"latency_cycles", 2.0},
                          {"bandwidth_bytes_per_cycle", 16.0}}}}};
    TargetArchitecture computeSkipArch;
    ORBIT_CHECK_ERR(TargetArchitecture::parseJson(std::move(computeSkipSpec),
                                                  computeSkipArch, err),
                    err);
    const HardwareChannel *peLink0 = computeSkipArch.findChannel("pe_link_0");
    ORBIT_CHECK(peLink0 != nullptr && peLink0->getSource() == "pe_0" &&
                peLink0->getTarget() == "pe_1" &&
                peLink0->getSourceNodeKind() == GraphNodeKind::Compute &&
                peLink0->getTargetNodeKind() == GraphNodeKind::Compute &&
                computeSkipArch.findChannel("pe_link_1") == nullptr &&
                computeSkipArch.findChannel("pe_to_dma_0") == nullptr);
  }
}

} // namespace

int main() {
  testPositiveParseAndQueries();
  testMultiCgraHardwareGraphAndRouting();
  testExternalLayoutProfileAndPrecedence();
  testFailClosedNegativeCases();
  testPhysicalArrayExpansionAndNegativeCases();
  return orbit_test::finishTest("target-architecture-parser");
}
