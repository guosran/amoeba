#include "Orbit/Graph/DataflowGraph.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include <cstdint>
#include <limits>

using namespace mlir;
using namespace mlir::taskflow;

// Computes total logical byte size of a statically shaped type or scalar
// integer/float (packing sub-byte integer types with ceil(elements * bits / 8)).
// Example: tensor<2x3xf32> -> 24, memref<4xi32> -> 16, tensor<10xi1> -> 2.
// Returns nullopt for dynamic/unranked shapes, non-integer/non-float types
// (e.g., `index`), zero-bit types, or uint64_t overflow.
std::optional<uint64_t> mlir::taskflow::taskDataBytes(Type type) {
  uint64_t count = 1;
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    if (!shaped.hasStaticShape()) {
      return std::nullopt;
    }
    // Multiply all static dimensions with overflow check.
    for (int64_t extent : shaped.getShape()) {
      if (extent < 0 || (extent && count > UINT64_MAX / uint64_t(extent))) {
        return std::nullopt;
      }
      count *= uint64_t(extent);
    }
    type = shaped.getElementType();
  }

  if (!type.isIntOrFloat()) {
    return std::nullopt;
  }
  unsigned bits = type.getIntOrFloatBitWidth();
  if (bits == 0) {
    return std::nullopt;
  }
  if (bits % 8 == 0) {
    uint64_t elemBytes = bits / 8;
    if (count > UINT64_MAX / elemBytes) {
      return std::nullopt;
    }
    return count * elemBytes;
  }
  // Packed sub-byte integer types (e.g., i4 quantized weights): ceil(count * bits / 8).
  if (count > (UINT64_MAX - 7u) / uint64_t(bits)) {
    return std::nullopt;
  }
  return (count * uint64_t(bits) + 7u) / 8u;
}

namespace {

struct ChannelMetadata {
  bool streamingTiled = false;
  uint32_t streamDepth = 0;
  std::vector<int64_t> streamTileShape;
};

bool parseStreamDepth(Attribute attr, uint32_t &depth) {
  auto depthAttr = dyn_cast<IntegerAttr>(attr);
  if (!depthAttr || isa<BoolAttr>(attr)) {
    return false;
  }
  const llvm::APInt val = depthAttr.getValue();
  if (!depthAttr.getType().isUnsignedInteger() && val.isNegative()) {
    return false;
  }
  const uint64_t limited = val.getLimitedValue();
  if (limited == 0 || limited > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  depth = static_cast<uint32_t>(limited);
  return true;
}

// Returns `value` after skipping intermediate `taskflow.channel` and
// `memref.cast` ops (normal values are returned unchanged immediately).
// When `meta` is non-null, captures streaming pipeline attributes
// (`taskflow.streaming_tiled`, `taskflow.stream_depth`, `taskflow.tile_shape`)
// from any peeled `taskflow.channel` op.
//
// Why this is needed: `taskIndexOf` only records `taskflow.task` ops (such as
// @A and @B), not `taskflow.channel`. Given:
//   %a  = taskflow.task @A ...
//   %ch = taskflow.channel %a : ...
//   %b  = taskflow.task @B ins(%ch : ...) ...
// looking up `%ch`'s defining op would find `taskflow.channel` instead of @A.
// Skipping past `%ch` returns `%a`, whose defining op is @A, so edge A -> B
// can be connected. Returns null if malformed IR forms a cycle or carries an
// out-of-range `taskflow.stream_depth` attribute.
Value skipChannelAndCast(Value value, ChannelMetadata *meta = nullptr,
                         std::string *error = nullptr) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto channel = value.getDefiningOp<TaskflowChannelOp>()) {
      if (meta) {
        if (auto tiledAttr =
                channel->getAttrOfType<BoolAttr>("taskflow.streaming_tiled");
            tiledAttr && tiledAttr.getValue()) {
          meta->streamingTiled = true;
        }
        if (Attribute rawDepth = channel->getAttr("taskflow.stream_depth")) {
          uint32_t parsedDepth = 0;
          if (!parseStreamDepth(rawDepth, parsedDepth)) {
            if (error) {
              *error = "invalid taskflow.stream_depth on taskflow.channel "
                       "(expected integer in [1, 4294967295])";
            }
            return {};
          }
          if (meta->streamDepth == 0) {
            meta->streamDepth = parsedDepth;
          }
        }
        if (auto tileAttr = channel->getAttrOfType<DenseI64ArrayAttr>(
                "taskflow.tile_shape");
            tileAttr && meta->streamTileShape.empty()) {
          meta->streamTileShape.assign(tileAttr.asArrayRef().begin(),
                                       tileAttr.asArrayRef().end());
        }
      }
      value = channel.getSource();
    } else if (auto cast = value.getDefiningOp<memref::CastOp>()) {
      value = cast.getSource();
    } else {
      return value;
    }
  }
  return {};
}

// Traces a memref value back to its underlying storage-owning buffer
// (`memref.alloc`, `memref.alloca`, `memref.get_global`, or function argument)
// by peeling `taskflow.channel`, `memref.cast`, `memref.memory_space_cast`,
// and `ViewLikeOpInterface` views (`subview`, `expand_shape`, `collapse_shape`,
// `reinterpret_cast`, `transpose`, etc.). Distinct `memref.get_global` ops
// naming the same symbol are canonicalized to a single root `Value` via
// `canonicalGlobals` so RAW/WAR/WAW dependencies are preserved across handles.
//
// Under the ins/outs Taskflow semantics, post-bufferized tasks never return
// memref SSA values; every memref operand directly references its physical
// buffer (or a cast/channel/view of it). Returns null on non-memref or cycle.
Value resolveBuffer(Value value, llvm::StringMap<Value> &canonicalGlobals) {
  llvm::DenseSet<Value> seen;
  while (value && seen.insert(value).second) {
    if (auto channel = value.getDefiningOp<TaskflowChannelOp>()) {
      value = channel.getSource();
    } else if (auto cast = value.getDefiningOp<memref::CastOp>()) {
      value = cast.getSource();
    } else if (auto spaceCast =
                   value.getDefiningOp<memref::MemorySpaceCastOp>()) {
      value = spaceCast.getSource();
    } else if (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      value = view.getViewSource();
    } else if (auto getGlobal = value.getDefiningOp<memref::GetGlobalOp>()) {
      auto [it, inserted] =
          canonicalGlobals.try_emplace(getGlobal.getName(), value);
      return it->second;
    } else {
      return isa<BaseMemRefType>(value.getType()) ? value : Value();
    }
  }
  return {};
}

// Top-level memref management and view ops exempt from the side-effect check.
bool isAllowedTopLevelOp(Operation &op) {
  if (isa<memref::AllocOp, memref::AllocaOp, memref::DeallocOp,
          memref::GetGlobalOp, memref::CastOp, memref::MemorySpaceCastOp,
          memref::DimOp>(&op)) {
    return true;
  }
  if (isa<ViewLikeOpInterface>(&op) && op.getNumResults() == 1 &&
      isa<BaseMemRefType>(op.getResult(0).getType())) {
    return true;
  }
  return false;
}

} // namespace

bool DataflowGraph::build(func::FuncOp sourceFunction, std::string &error) {
  function = sourceFunction;
  tasks.clear();
  data.clear();
  communications.clear();
  error.clear();

  auto failBuild = [&](std::string message) -> bool {
    tasks.clear();
    data.clear();
    communications.clear();
    error = std::move(message);
    return false;
  };

  // Step 1: Verify `sourceFunction` is a single-block function with no nested
  // tasks.
  if (!sourceFunction || sourceFunction.isExternal() ||
      !sourceFunction.getBody().hasOneBlock()) {
    return failBuild("dataflow graph requires one defined function block");
  }
  Block &entryBlock = sourceFunction.front();
  bool hasNestedTask = false;
  sourceFunction.walk([&](TaskflowTaskOp task) {
    if (task->getBlock() != &entryBlock) {
      hasNestedTask = true;
    }
  });
  if (hasNestedTask) {
    return failBuild("nested tasks are not supported in DataflowGraph");
  }

  // Step 2: Create one TaskflowTaskNode per top-level `taskflow.task`.
  llvm::DenseMap<Operation *, unsigned> taskIndexOf;
  for (TaskflowTaskOp task : entryBlock.getOps<TaskflowTaskOp>()) {
    taskIndexOf[task.getOperation()] = tasks.size();
    tasks.emplace_back(task);
    if (auto onlineAttr = task->getAttrOfType<DenseI64ArrayAttr>(
            "taskflow.online_reduction_axes")) {
      tasks.back().onlineReductionAxes.assign(onlineAttr.asArrayRef().begin(),
                                              onlineAttr.asArrayRef().end());
    }
  }

  // Step 2b: Fail closed on intervening non-task operations that hide SSA
  // dependencies from tasks or perform untracked side effects in `entryBlock`.
  for (Operation &op : entryBlock) {
    if (isa<TaskflowTaskOp, TaskflowChannelOp, func::ReturnOp>(&op)) {
      continue;
    }
    bool consumesTaskResult = false;
    op.walk([&](Operation *nested) {
      if (consumesTaskResult) {
        return;
      }
      for (Value operand : nested->getOperands()) {
        Value resolved = skipChannelAndCast(operand);
        if (Operation *defOp = resolved ? resolved.getDefiningOp() : nullptr;
            defOp && taskIndexOf.contains(defOp)) {
          consumesTaskResult = true;
          return;
        }
      }
    });
    if (consumesTaskResult) {
      return failBuild("intervening non-task op '" +
                       op.getName().getStringRef().str() +
                       "' consumes a task result in DataflowGraph");
    }
    if (!isAllowedTopLevelOp(op) && !isMemoryEffectFree(&op)) {
      return failBuild("unsupported side-effecting non-task op '" +
                       op.getName().getStringRef().str() +
                       "' in DataflowGraph");
    }
  }

  // Step 3: Build the `data` node table.
  // - For pre-bufferized (tensor/scalar SSA) values, each unique SSA value gets
  //   one deduplicated `TaskData` entry so fanout edges share the same data
  //   object.
  // - For post-bufferized memref buffers, each `outs(...)` write produces a new
  //   buffer version (`TaskData` with `producer = writerTaskIdx` and
  //   `baseMemref = rootBuffer`), while external read-only buffers get a single
  //   external `TaskData` entry.
  llvm::StringMap<Value> canonicalGlobals;
  llvm::DenseMap<Value, unsigned> dataIndexOf;
  auto getOrAddSsaData = [&](Value rawValue) -> unsigned {
    Value value = skipChannelAndCast(rawValue);
    if (auto it = dataIndexOf.find(value); it != dataIndexOf.end()) {
      return it->second;
    }

    TaskData entry;
    entry.dataValue = value;
    if (isa<BaseMemRefType>(value.getType())) {
      entry.baseMemref = resolveBuffer(value, canonicalGlobals);
    }
    if (Operation *defOp = value.getDefiningOp()) {
      if (auto it = taskIndexOf.find(defOp); it != taskIndexOf.end()) {
        entry.producer = it->second;
      }
    }

    unsigned index = data.size();
    data.push_back(entry);
    dataIndexOf[value] = index;
    return index;
  };

  // Register every task SSA result first (tensor and scalar outputs) so unused
  // results still appear in `data` in task order.
  for (const TaskflowTaskNode &node : tasks) {
    for (Value result : node.getOperation()->getResults()) {
      getOrAddSsaData(result);
    }
  }

  // Step 4: Walk tasks in program order to connect SSA edges and post-bufferized
  // memref RAW/WAR/WAW buffer dependencies.
  llvm::DenseMap<Value, unsigned> latestBufferData;
  llvm::DenseMap<Value, llvm::SmallVector<std::pair<unsigned, unsigned>>>
      readersSinceLastWrite;

  for (unsigned consumerIdx = 0; consumerIdx < tasks.size(); ++consumerIdx) {
    TaskflowTaskOp task = tasks[consumerIdx].getTaskOp();
    unsigned operandIdx = 0;

    // 4a. Process `ins(...)` (tensor inputs, scalar inputs, and read memrefs).
    for (Value input : task.getInputs()) {
      ChannelMetadata chanMeta;
      Value resolved = skipChannelAndCast(input, &chanMeta, &error);
      if (!resolved) {
        return failBuild(
            error.empty()
                ? "cyclic taskflow.channel or memref.cast chain in DataflowGraph"
                : error);
      }
      if (isa<BaseMemRefType>(resolved.getType())) {
        Value rootBuf = resolveBuffer(resolved, canonicalGlobals);
        unsigned dataIdx = 0;
        if (auto it = latestBufferData.find(rootBuf);
            it != latestBufferData.end()) {
          dataIdx = it->second;
        } else {
          dataIdx = getOrAddSsaData(resolved);
        }
        communications.emplace_back(data[dataIdx].producer, consumerIdx,
                                    dataIdx, operandIdx++,
                                    /*requiresData=*/true);
        TaskCommunication &edge = communications.back();
        edge.streamingTiled = chanMeta.streamingTiled;
        edge.streamDepth = chanMeta.streamDepth;
        edge.streamTileShape = std::move(chanMeta.streamTileShape);
        readersSinceLastWrite[rootBuf].push_back({consumerIdx, dataIdx});
      } else {
        unsigned dataIdx = getOrAddSsaData(resolved);
        communications.emplace_back(data[dataIdx].producer, consumerIdx,
                                    dataIdx, operandIdx++,
                                    /*requiresData=*/true);
        TaskCommunication &edge = communications.back();
        edge.streamingTiled = chanMeta.streamingTiled;
        edge.streamDepth = chanMeta.streamDepth;
        edge.streamTileShape = std::move(chanMeta.streamTileShape);
      }
    }

    // 4b. Process `outs(...)` (post-bufferized written memrefs).
    for (Value outputMemref : task.getOutputs()) {
      Value rootBuf = resolveBuffer(outputMemref, canonicalGlobals);
      auto &readers = readersSinceLastWrite[rootBuf];
      if (!readers.empty()) {
        // WAR ordering-only dependencies from readers since the last write.
        llvm::DenseSet<unsigned> seenReaders;
        for (auto [readerTask, readDataIdx] : readers) {
          if (readerTask != consumerIdx &&
              seenReaders.insert(readerTask).second) {
            communications.emplace_back(readerTask, consumerIdx, readDataIdx,
                                        operandIdx, /*requiresData=*/false);
          }
        }
        readers.clear();
      } else if (auto it = latestBufferData.find(rootBuf);
                 it != latestBufferData.end()) {
        // WAW ordering-only dependency from the previous writer.
        unsigned prevDataIdx = it->second;
        if (data[prevDataIdx].producer != consumerIdx) {
          communications.emplace_back(data[prevDataIdx].producer, consumerIdx,
                                      prevDataIdx, operandIdx,
                                      /*requiresData=*/false);
        }
      }

      TaskData outEntry;
      outEntry.dataValue = skipChannelAndCast(outputMemref);
      outEntry.baseMemref = rootBuf;
      outEntry.producer = consumerIdx;
      unsigned outDataIdx = data.size();
      data.push_back(outEntry);
      latestBufferData[rootBuf] = outDataIdx;
      ++operandIdx;
    }
  }

  return true;
}

// Prints tasks, data objects, and communication edges in a stable, readable
// format for debugging and FileCheck tests.
void DataflowGraph::print(llvm::raw_ostream &os) const {
  func::FuncOp fn = function;
  os << "dataflow_graph @" << (fn ? fn.getSymName() : "<null>") << "\n";

  for (unsigned i = 0; i < tasks.size(); ++i) {
    os << "  task " << i << ": @" << tasks[i].getTaskOp().getTaskName();
    if (!tasks[i].onlineReductionAxes.empty()) {
      os << " online_reduction_axes=[";
      for (size_t axisIdx = 0; axisIdx < tasks[i].onlineReductionAxes.size();
           ++axisIdx) {
        if (axisIdx > 0) {
          os << ",";
        }
        os << tasks[i].onlineReductionAxes[axisIdx];
      }
      os << "]";
    }
    os << "\n";
  }

  for (unsigned i = 0; i < data.size(); ++i) {
    const TaskData &entry = data[i];
    os << "  data " << i << ": type=" << entry.getType() << " bytes=";
    if (auto bytes = entry.getSizeBytes()) {
      os << *bytes;
    } else {
      os << "unknown";
    }
    os << " producer=";
    if (entry.producer) {
      os << *entry.producer;
    } else {
      os << "external";
    }
    if (Value buf = entry.getBuffer()) {
      os << " buffer=";
      if (auto arg = dyn_cast<BlockArgument>(buf)) {
        os << "arg" << arg.getArgNumber();
      } else if (Operation *defOp = buf.getDefiningOp()) {
        os << defOp->getName().getStringRef();
      } else {
        os << "unknown";
      }
    }
    os << "\n";
  }

  for (unsigned i = 0; i < communications.size(); ++i) {
    const TaskCommunication &edge = communications[i];
    os << "  comm " << i << ": producer=";
    if (edge.producer) {
      os << *edge.producer;
    } else {
      os << "external";
    }
    os << " -> consumer=" << edge.consumer
       << " operand=" << edge.consumerOperand << " data=" << edge.data
       << " carries_data=" << (edge.carriesData() ? 1 : 0);
    if (edge.streamingTiled) {
      os << " streaming_tiled=1";
      if (edge.streamDepth > 0) {
        os << " stream_depth=" << edge.streamDepth;
      }
      if (!edge.streamTileShape.empty()) {
        os << " tile_shape=[";
        for (size_t d = 0; d < edge.streamTileShape.size(); ++d) {
          if (d > 0) {
            os << ",";
          }
          os << edge.streamTileShape[d];
        }
        os << "]";
      }
    }
    os << "\n";
  }
}

namespace {

struct DumpDataflowGraphPass
    : public PassWrapper<DumpDataflowGraphPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DumpDataflowGraphPass)

  StringRef getArgument() const override {
    return "dump-taskflow-dataflow-graph";
  }

  StringRef getDescription() const override {
    return "Builds and prints the Taskflow DataflowGraph for each function";
  }

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      if (func.isExternal()) {
        continue;
      }
      DataflowGraph graph;
      std::string error;
      if (!graph.build(func, error)) {
        func->emitError() << error;
        signalPassFailure();
        return;
      }
      graph.print(llvm::errs());
    }
  }
};

} // namespace

void mlir::taskflow::registerDumpDataflowGraphPass() {
  PassRegistration<DumpDataflowGraphPass>();
}
