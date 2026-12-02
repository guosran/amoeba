#include "Taskflow/Architecture.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/YAMLParser.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::taskflow;

//===----------------------------------------------------------------------===//
// HardwareChannel & TargetArchitecture Methods
//===----------------------------------------------------------------------===//

std::optional<double>
HardwareChannel::estimateTransferCycles(uint64_t bytes) const {
  if (!bandwidth || !std::isfinite(*bandwidth) || *bandwidth <= 0.0) {
    return std::nullopt;
  }
  double startup = startupLatency.value_or(0.0);
  if (!std::isfinite(startup) || startup < 0.0) {
    return std::nullopt;
  }
  double total = startup + static_cast<double>(bytes) / *bandwidth;
  if (!std::isfinite(total) || total < 0.0) {
    return std::nullopt;
  }
  return total;
}

const HardwareMemory *TargetArchitecture::findMemory(llvm::StringRef id) const {
  for (const HardwareMemory &memory : memories) {
    if (memory.id == id) {
      return &memory;
    }
  }
  return nullptr;
}

const HardwareChannel *
TargetArchitecture::findChannel(llvm::StringRef id) const {
  for (const HardwareChannel &channel : channels) {
    if (channel.id == id) {
      return &channel;
    }
  }
  return nullptr;
}

bool TargetArchitecture::placeData(const TaskData &data,
                                   llvm::StringRef memoryId,
                                   uint64_t offsetBytes, BufferPlacement &out,
                                   std::string &error) const {
  error.clear();
  const HardwareMemory *memory = findMemory(memoryId);
  if (!memory) {
    error = "unknown memory instance";
    return false;
  }
  auto size = data.getSizeBytes();
  if (!data.getValue() || !size) {
    error = "data size must be statically known for buffer placement";
    return false;
  }
  if (memory->alignmentBytes == 0 ||
      offsetBytes % memory->alignmentBytes != 0) {
    error = "buffer offset violates memory alignment";
    return false;
  }
  if (*size > UINT64_MAX - offsetBytes) {
    error = "buffer offset + size overflows uint64";
    return false;
  }
  if (memory->capacityBytes && offsetBytes + *size > *memory->capacityBytes) {
    error = "buffer exceeds memory capacity";
    return false;
  }

  out = BufferPlacement{&data, memory, offsetBytes, *size};
  return true;
}

bool TargetArchitecture::verifyCoexistingBuffers(
    llvm::ArrayRef<BufferPlacement> buffers, std::string &error) const {
  error.clear();
  for (unsigned i = 0; i < buffers.size(); ++i) {
    const BufferPlacement &a = buffers[i];
    if (!a.data || !a.memory || findMemory(a.memory->id) != a.memory) {
      error = "buffer does not belong to this architecture";
      return false;
    }
    if (!a.memory->capacityBytes) {
      error = "coexisting buffer check requires known memory capacity";
      return false;
    }
    if (a.sizeBytes > UINT64_MAX - a.offsetBytes ||
        a.offsetBytes + a.sizeBytes > *a.memory->capacityBytes) {
      error = "buffer exceeds memory capacity";
      return false;
    }
    for (unsigned j = 0; j < i; ++j) {
      const BufferPlacement &b = buffers[j];
      if (a.memory != b.memory) {
        continue;
      }
      if (a.sizeBytes > 0 && b.sizeBytes > 0 &&
          a.offsetBytes < b.offsetBytes + b.sizeBytes &&
          b.offsetBytes < a.offsetBytes + a.sizeBytes) {
        error = "coexisting buffers overlap in one memory";
        return false;
      }
    }
  }
  return true;
}

bool TargetArchitecture::verifyTransfer(const BufferPlacement &source,
                                        const BufferPlacement &target,
                                        const HardwareChannel &channel,
                                        std::string &error) const {
  error.clear();
  if (!source.data || !target.data || !source.memory || !target.memory ||
      findMemory(source.memory->id) != source.memory ||
      findMemory(target.memory->id) != target.memory ||
      findChannel(channel.id) != &channel) {
    error = "transfer objects do not belong to this architecture";
    return false;
  }
  if (source.data->getValue() != target.data->getValue() ||
      source.sizeBytes != target.sizeBytes) {
    error = "source and target buffers hold different data or sizes";
    return false;
  }
  auto matchesEndpoint = [&](const HardwareMemory &memory, llvm::StringRef id) {
    if (channel.endpointKind == ChannelEndpointKind::Memory) {
      return memory.id == id;
    }
    return llvm::is_contained(memory.accessPoints, id.str());
  };
  if (!matchesEndpoint(*source.memory, channel.source) ||
      !matchesEndpoint(*target.memory, channel.target)) {
    error = "channel endpoints do not match source/target memories";
    return false;
  }
  if (source.sizeBytes < channel.minBytes ||
      (channel.maxBytes && source.sizeBytes > *channel.maxBytes)) {
    error = "transfer size outside channel [minBytes, maxBytes] range";
    return false;
  }
  return true;
}

void TargetArchitecture::print(llvm::raw_ostream &os) const {
  os << "architecture " << (name.empty() ? "<unnamed>" : name)
     << " memories=" << memories.size() << " channels=" << channels.size()
     << "\n";

  for (const HardwareMemory &memory : memories) {
    os << "  memory " << memory.id << ": kind=" << memory.kind << " capacity=";
    if (memory.capacityBytes) {
      os << *memory.capacityBytes;
    } else {
      os << "unknown";
    }
    os << " align=" << memory.alignmentBytes;
    if (memory.bandwidth) {
      os << " bandwidth=" << llvm::format("%g", *memory.bandwidth);
    }
    if (!memory.accessPoints.empty()) {
      os << " access=[";
      for (unsigned i = 0; i < memory.accessPoints.size(); ++i) {
        if (i > 0) {
          os << ",";
        }
        os << memory.accessPoints[i];
      }
      os << "]";
    }
    os << "\n";
  }

  for (const HardwareChannel &channel : channels) {
    os << "  channel " << channel.id << ": kind=" << channel.kind << " "
       << channel.source << " -> " << channel.target;
    if (channel.maxBytes) {
      os << " max_bytes=" << *channel.maxBytes;
    }
    os << " latency=";
    if (channel.startupLatency) {
      os << llvm::format("%g", *channel.startupLatency);
    } else {
      os << "unknown";
    }
    os << " bandwidth=";
    if (channel.bandwidth) {
      os << llvm::format("%g", *channel.bandwidth);
    } else {
      os << "unknown";
    }
    os << "\n";
  }
}

//===----------------------------------------------------------------------===//
// Shared YAML / JSON Reading Helpers
//===----------------------------------------------------------------------===//

namespace {

std::optional<std::string> readNonEmptyString(const llvm::json::Object &obj,
                                              llvm::StringRef key) {
  auto value = obj.getString(key);
  if (!value || value->empty()) {
    return std::nullopt;
  }
  return value->str();
}

bool readOptionalBytes(const llvm::json::Object &obj, llvm::StringRef key,
                       std::optional<uint64_t> &out, std::string &error) {
  out.reset();
  const llvm::json::Value *field = obj.get(key);
  if (!field || field->getAsNull()) {
    return true;
  }
  auto number = field->getAsInteger();
  if (!number || *number < 0) {
    error = "byte count field must be a nonnegative integer or null";
    return false;
  }
  out = static_cast<uint64_t>(*number);
  return true;
}

// Parses a `memories` JSON/YAML array and checks that every access point exists
// in `validEndpoints`.
bool parseMemoriesArray(const llvm::json::Object &section,
                        const std::set<std::string> &validEndpoints,
                        std::vector<HardwareMemory> &out, std::string &error) {
  const llvm::json::Array *array = section.getArray("memories");
  if (!array) {
    error = "memories array required";
    return false;
  }
  std::set<std::string> seenIds;
  for (const llvm::json::Value &entry : *array) {
    const llvm::json::Object *obj = entry.getAsObject();
    if (!obj) {
      error = "each memory entry must be an object";
      return false;
    }
    auto id = readNonEmptyString(*obj, "id");
    auto kind = readNonEmptyString(*obj, "kind");
    if (!id || !kind || !seenIds.insert(*id).second) {
      error = "invalid or duplicate memory id/kind";
      return false;
    }

    HardwareMemory memory;
    memory.id = *id;
    memory.kind = *kind;
    if (!readOptionalBytes(*obj, "capacity_bytes", memory.capacityBytes,
                           error)) {
      return false;
    }
    if (const llvm::json::Value *known = obj->get("capacity_known")) {
      auto flag = known->getAsBoolean();
      if (!flag || *flag != memory.capacityBytes.has_value()) {
        error = "capacity_known contradicts capacity_bytes";
        return false;
      }
    }
    auto align = obj->getInteger("alignment_bytes");
    if (!align || *align <= 0) {
      error = "positive alignment_bytes required";
      return false;
    }
    memory.alignmentBytes = static_cast<uint64_t>(*align);

    // Optional memory bandwidth (zero or null means unknown/uncalibrated).
    if (auto bw = obj->getNumber("bandwidth_bytes_per_cycle")) {
      if (*bw > 0.0) {
        memory.bandwidth = *bw;
        memory.bandwidthUnit = "bytes/cycle";
      }
    } else if (auto bw = obj->getNumber("bandwidth_bytes_per_ms")) {
      if (*bw > 0.0) {
        memory.bandwidth = *bw;
        memory.bandwidthUnit = "bytes/ms";
      }
    } else if (auto bw = obj->getNumber("bandwidth")) {
      if (*bw > 0.0) {
        memory.bandwidth = *bw;
      }
    }

    const llvm::json::Array *access = obj->getArray("accessible_resources");
    if (!access || access->empty()) {
      error = "accessible_resources array required for memory";
      return false;
    }
    std::set<std::string> seenAccess;
    for (const llvm::json::Value &pointVal : *access) {
      auto point = pointVal.getAsString();
      if (!point || !validEndpoints.count(point->str()) ||
          !seenAccess.insert(point->str()).second) {
        error = "unknown or duplicate memory access point";
        return false;
      }
      memory.accessPoints.push_back(point->str());
    }
    out.push_back(std::move(memory));
  }
  return true;
}

// Converts an LLVM YAML AST into `llvm::json::Value` so YAML and JSON specs
// share the same field-reading logic.
std::optional<llvm::json::Value>
convertYamlNode(llvm::yaml::Node *node, std::string &error, unsigned depth) {
  if (depth > 64) {
    error = "architecture YAML nesting exceeds 64";
    return std::nullopt;
  }
  if (!node || llvm::isa<llvm::yaml::NullNode>(node)) {
    return llvm::json::Value(nullptr);
  }
  if (auto *scalar = llvm::dyn_cast<llvm::yaml::ScalarNode>(node)) {
    llvm::SmallString<128> storage;
    llvm::StringRef text = scalar->getValue(storage);
    llvm::StringRef raw = scalar->getRawValue();
    if (raw.starts_with("\"") || raw.starts_with("'")) {
      return llvm::json::Value(text.str());
    }
    if (text == "true" || text == "false") {
      return llvm::json::Value(text == "true");
    }
    if (text == "null" || text == "~") {
      return llvm::json::Value(nullptr);
    }
    int64_t intVal = 0;
    if (!text.getAsInteger(10, intVal)) {
      return llvm::json::Value(intVal);
    }
    double doubleVal = 0.0;
    if (!text.getAsDouble(doubleVal) && std::isfinite(doubleVal)) {
      return llvm::json::Value(doubleVal);
    }
    return llvm::json::Value(text.str());
  }
  if (auto *mapping = llvm::dyn_cast<llvm::yaml::MappingNode>(node)) {
    llvm::json::Object obj;
    for (auto &entry : *mapping) {
      auto *key = llvm::dyn_cast<llvm::yaml::ScalarNode>(entry.getKey());
      if (!key) {
        error = "YAML keys must be scalar strings";
        return std::nullopt;
      }
      llvm::SmallString<128> storage;
      std::string keyName = key->getValue(storage).str();
      if (obj.get(keyName)) {
        error = "duplicate YAML key";
        return std::nullopt;
      }
      auto val = convertYamlNode(entry.getValue(), error, depth + 1);
      if (!val) {
        return std::nullopt;
      }
      obj[keyName] = std::move(*val);
    }
    return llvm::json::Value(std::move(obj));
  }
  if (auto *seq = llvm::dyn_cast<llvm::yaml::SequenceNode>(node)) {
    llvm::json::Array arr;
    for (auto &entry : *seq) {
      auto val = convertYamlNode(&entry, error, depth + 1);
      if (!val) {
        return std::nullopt;
      }
      arr.push_back(std::move(*val));
    }
    return llvm::json::Value(std::move(arr));
  }
  error = "unsupported YAML node";
  return std::nullopt;
}

std::optional<llvm::json::Value> parseYamlFile(llvm::StringRef path,
                                               std::string &error) {
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file) {
    error = file.getError().message();
    return std::nullopt;
  }
  llvm::SourceMgr sourceMgr;
  llvm::yaml::Stream stream((*file)->getBuffer(), sourceMgr);
  auto doc = stream.begin();
  if (doc == stream.end()) {
    error = "empty architecture YAML";
    return std::nullopt;
  }
  auto parsed = convertYamlNode(doc->getRoot(), error, /*depth=*/0);
  if (!parsed || stream.failed()) {
    if (error.empty()) {
      error = "invalid architecture YAML";
    }
    return std::nullopt;
  }
  return parsed;
}

std::string formatTileId(int64_t x, int64_t y) {
  return "tile(" + std::to_string(x) + "," + std::to_string(y) + ")";
}

} // namespace

//===----------------------------------------------------------------------===//
// Amoeba YAML Parser
//===----------------------------------------------------------------------===//

bool mlir::taskflow::parseAmoebaArchitectureYaml(llvm::StringRef path,
                                                 TargetArchitecture &out,
                                                 std::string &error) {
  out = {};
  error.clear();

  auto doc = parseYamlFile(path, error);
  const llvm::json::Object *root = doc ? doc->getAsObject() : nullptr;
  if (!root) {
    if (error.empty()) {
      error = "architecture YAML root must be an object";
    }
    return false;
  }

  if (const llvm::json::Object *archInfo = root->getObject("architecture")) {
    if (auto archName = readNonEmptyString(*archInfo, "name")) {
      out.name = *archName;
    }
  }

  // Read per-CGRA tile grid dimensions and base topology.
  const llvm::json::Object *perCgra = root->getObject("per_cgra_defaults");
  if (!perCgra) {
    error = "per_cgra_defaults object required";
    return false;
  }
  auto rows = perCgra->getInteger("rows");
  auto cols = perCgra->getInteger("columns");
  auto topology = perCgra->getString("base_topology");
  if (!rows || !cols || *rows <= 0 || *cols <= 0 || !topology ||
      (*topology != "mesh" && *topology != "king_mesh" &&
       *topology != "ring")) {
    error = "invalid per_cgra_defaults rows/columns/base_topology";
    return false;
  }

  // Track active tiles after applying `tile_overrides` existence flags.
  std::set<std::pair<int64_t, int64_t>> activeTiles;
  for (int64_t y = 0; y < *rows; ++y) {
    for (int64_t x = 0; x < *cols; ++x) {
      activeTiles.insert({x, y});
    }
  }
  if (const llvm::json::Array *tileOverrides =
          root->getArray("tile_overrides")) {
    for (const llvm::json::Value &entry : *tileOverrides) {
      const llvm::json::Object *obj = entry.getAsObject();
      if (!obj) {
        continue;
      }
      auto tx = obj->getInteger("tile_x");
      auto ty = obj->getInteger("tile_y");
      auto exists = obj->getBoolean("existence");
      if (tx && ty && exists) {
        if (*exists) {
          activeTiles.insert({*tx, *ty});
        } else {
          activeTiles.erase({*tx, *ty});
        }
      }
    }
  }

  std::set<std::string> tileEndpoints;
  for (const auto &[x, y] : activeTiles) {
    tileEndpoints.insert(formatTileId(x, y));
  }

  // Optional `taskflow_memory` section attaches explicit on-chip memories.
  if (const llvm::json::Value *memSection = root->get("taskflow_memory")) {
    const llvm::json::Object *memObj = memSection->getAsObject();
    if (!memObj ||
        !parseMemoriesArray(*memObj, tileEndpoints, out.memories, error)) {
      return false;
    }
  }

  // Read default link latency and bandwidth (if explicitly provided).
  std::optional<double> defaultLatency;
  std::optional<double> defaultBandwidth;
  if (const llvm::json::Object *linkDefaults =
          root->getObject("link_defaults")) {
    if (auto lat = linkDefaults->getNumber("latency")) {
      defaultLatency = *lat;
    }
    if (auto bw = linkDefaults->getNumber("bandwidth")) {
      defaultBandwidth = *bw;
    }
  }

  // Build directed inter-tile links from the base topology.
  using LinkKey = std::tuple<int64_t, int64_t, int64_t, int64_t>;
  struct LinkCost {
    std::optional<double> latency;
    std::optional<double> bandwidth;
  };
  std::map<LinkKey, LinkCost> links;
  auto addLink = [&](int64_t sx, int64_t sy, int64_t dx, int64_t dy) {
    if (sx == dx && sy == dy) {
      return;
    }
    if (!activeTiles.count({sx, sy}) || !activeTiles.count({dx, dy})) {
      return;
    }
    links[{sx, sy, dx, dy}] = LinkCost{defaultLatency, defaultBandwidth};
  };

  for (const auto &[x, y] : activeTiles) {
    if (*topology == "mesh" || *topology == "king_mesh") {
      addLink(x, y, x + 1, y);
      addLink(x, y, x - 1, y);
      addLink(x, y, x, y + 1);
      addLink(x, y, x, y - 1);
      if (*topology == "king_mesh") {
        addLink(x, y, x + 1, y + 1);
        addLink(x, y, x + 1, y - 1);
        addLink(x, y, x - 1, y + 1);
        addLink(x, y, x - 1, y - 1);
      }
    } else if (*topology == "ring") {
      addLink(x, y, (x + 1) % *cols, y);
      addLink(x, y, (x + *cols - 1) % *cols, y);
      addLink(x, y, x, (y + 1) % *rows);
      addLink(x, y, x, (y + *rows - 1) % *rows);
    }
  }

  // Apply `link_overrides` (removals, additions, and cost overrides).
  if (const llvm::json::Array *linkOverrides =
          root->getArray("link_overrides")) {
    for (const llvm::json::Value &entry : *linkOverrides) {
      const llvm::json::Object *obj = entry.getAsObject();
      if (!obj) {
        continue;
      }
      auto sx = obj->getInteger("src_tile_x");
      auto sy = obj->getInteger("src_tile_y");
      auto dx = obj->getInteger("dst_tile_x");
      auto dy = obj->getInteger("dst_tile_y");
      if (!sx || !sy || !dx || !dy) {
        continue;
      }
      LinkKey key{*sx, *sy, *dx, *dy};
      if (obj->getBoolean("existence") == false) {
        links.erase(key);
        continue;
      }
      LinkCost &cost = links[key];
      if (!cost.latency) {
        cost.latency = defaultLatency;
      }
      if (!cost.bandwidth) {
        cost.bandwidth = defaultBandwidth;
      }
      if (auto lat = obj->getNumber("latency")) {
        cost.latency = *lat;
      }
      if (auto bw = obj->getNumber("bandwidth")) {
        cost.bandwidth = *bw;
      }
    }
  }

  unsigned linkId = 0;
  for (const auto &[key, cost] : links) {
    HardwareChannel channel;
    channel.id = "link." + std::to_string(linkId++);
    channel.kind = "tile-link";
    channel.endpointKind = ChannelEndpointKind::AccessPoint;
    channel.source = formatTileId(std::get<0>(key), std::get<1>(key));
    channel.target = formatTileId(std::get<2>(key), std::get<3>(key));
    channel.startupLatency = cost.latency;
    channel.bandwidth = cost.bandwidth;
    channel.latencyUnit = "cycles";
    channel.bandwidthUnit = "bytes/cycle";
    out.channels.push_back(std::move(channel));
  }
  return true;
}

//===----------------------------------------------------------------------===//
// NPU JSON Parser
//===----------------------------------------------------------------------===//

bool mlir::taskflow::parseNpuArchitectureJson(llvm::StringRef path,
                                              TargetArchitecture &out,
                                              std::string &error) {
  out = {};
  out.name = "npu";
  error.clear();

  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file) {
    error = file.getError().message();
    return false;
  }
  auto doc = llvm::json::parse((*file)->getBuffer());
  if (!doc) {
    error = llvm::toString(doc.takeError());
    return false;
  }
  const llvm::json::Object *root = doc->getAsObject();
  const llvm::json::Object *air =
      root ? root->getObject("generic_air") : nullptr;
  const llvm::json::Object *desc =
      air ? air->getObject("memory_architecture") : nullptr;
  if (!desc) {
    error = "generic_air.memory_architecture object required";
    return false;
  }

  const llvm::json::Array *resources = desc->getArray("resources");
  const llvm::json::Array *links = desc->getArray("links");
  if (!resources || !links) {
    error = "resources and links arrays required";
    return false;
  }

  std::set<std::string> computeIds;
  std::set<std::string> transferIds;
  for (const llvm::json::Value &entry : *resources) {
    const llvm::json::Object *obj = entry.getAsObject();
    auto id = obj ? readNonEmptyString(*obj, "id") : std::nullopt;
    auto kind = obj ? readNonEmptyString(*obj, "kind") : std::nullopt;
    if (!id || !kind) {
      error = "invalid resource entry";
      return false;
    }
    if (*kind == "compute") {
      computeIds.insert(*id);
    } else if (*kind == "transfer" || *kind == "communication") {
      transferIds.insert(*id);
    }
  }

  if (!parseMemoriesArray(*desc, computeIds, out.memories, error)) {
    return false;
  }
  std::set<std::string> memoryIds;
  for (const HardwareMemory &memory : out.memories) {
    memoryIds.insert(memory.id);
  }

  std::set<std::string> seenLinks;
  for (const llvm::json::Value &entry : *links) {
    const llvm::json::Object *obj = entry.getAsObject();
    if (!obj) {
      error = "link entry must be an object";
      return false;
    }
    auto id = readNonEmptyString(*obj, "id");
    auto src = readNonEmptyString(*obj, "source");
    auto dst = readNonEmptyString(*obj, "target");
    auto res = readNonEmptyString(*obj, "resource");
    if (!id || !src || !dst || !res || !seenLinks.insert(*id).second ||
        *src == *dst || !memoryIds.count(*src) || !memoryIds.count(*dst) ||
        !transferIds.count(*res)) {
      error = "invalid directed DMA link endpoints or resource";
      return false;
    }

    HardwareChannel channel;
    channel.id = *id;
    channel.kind = "dma";
    channel.endpointKind = ChannelEndpointKind::Memory;
    channel.source = *src;
    channel.target = *dst;
    if (!readOptionalBytes(*obj, "max_bytes", channel.maxBytes, error)) {
      return false;
    }
    std::optional<uint64_t> minBytes;
    if (!readOptionalBytes(*obj, "min_bytes", minBytes, error)) {
      return false;
    }
    channel.minBytes = minBytes.value_or(0);
    if (channel.maxBytes && *channel.maxBytes < channel.minBytes) {
      error = "channel max_bytes is smaller than min_bytes";
      return false;
    }

    if (auto lat = obj->getNumber("latency_ms")) {
      channel.startupLatency = *lat;
    }
    // Zero bandwidth in NPU specs means uncalibrated/unknown.
    if (auto bw = obj->getNumber("bandwidth_bytes_per_ms")) {
      if (*bw > 0.0) {
        channel.bandwidth = *bw;
      }
    }
    channel.latencyUnit = "ms";
    channel.bandwidthUnit = "bytes/ms";
    out.channels.push_back(std::move(channel));
  }
  return true;
}

bool mlir::taskflow::parseArchitecture(llvm::StringRef path,
                                       TargetArchitecture &out,
                                       std::string &error) {
  if (path.ends_with(".json")) {
    return parseNpuArchitectureJson(path, out, error);
  }
  return parseAmoebaArchitectureYaml(path, out, error);
}

//===----------------------------------------------------------------------===//
// Dump Architecture Pass
//===----------------------------------------------------------------------===//

namespace {

struct DumpArchitecturePass
    : public PassWrapper<DumpArchitecturePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DumpArchitecturePass)

  DumpArchitecturePass() = default;
  DumpArchitecturePass(const DumpArchitecturePass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const override {
    return "dump-taskflow-architecture";
  }

  StringRef getDescription() const override {
    return "Parses and prints a Taskflow TargetArchitecture (YAML or JSON)";
  }

  Option<std::string> archSpec{
      *this, "arch-spec",
      llvm::cl::desc("Path to Amoeba YAML or NPU JSON architecture spec"),
      llvm::cl::init("")};

  void runOnOperation() override {
    llvm::StringRef path(archSpec.getValue());
    if (path.empty()) {
      getOperation()->emitError("arch-spec option is required");
      signalPassFailure();
      return;
    }
    TargetArchitecture arch;
    std::string error;
    if (!parseArchitecture(path, arch, error)) {
      getOperation()->emitError() << error;
      signalPassFailure();
      return;
    }
    arch.print(llvm::errs());
  }
};

} // namespace

void mlir::taskflow::registerDumpArchitecturePass() {
  PassRegistration<DumpArchitecturePass>();
}
