#ifndef AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H
#define AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H

#include "TaskflowDialect/TaskflowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::taskflow {

// Computes the total logical payload size in bytes for a statically shaped
// tensor/memref/vector or scalar integer/float `type` (packing sub-byte
// integer types with ceil(elements * bitwidth / 8)).
// Example: tensor<2x3xf32> -> 24, memref<4xi32> -> 16, tensor<10xi1> -> 2.
// Returns nullopt for dynamic/unranked shapes, non-integer/non-float types
// (e.g., `index`), zero-bit types, or uint64_t overflow.
std::optional<uint64_t> taskDataBytes(Type type);

// Graph node representing one top-level `taskflow.task` operation.
class TaskflowTaskNode {
public:
  explicit TaskflowTaskNode(TaskflowTaskOp operation) : operation(operation) {}

  Operation *getOperation() const { return getTaskOp().getOperation(); }
  TaskflowTaskOp getTaskOp() const { return operation; }

  llvm::ArrayRef<int64_t> getOnlineReductionAxes() const {
    return onlineReductionAxes;
  }

  // Reduction loop axes marked for online tile-level streaming execution
  // (populated from `taskflow.online_reduction_axes` during build).
  std::vector<int64_t> onlineReductionAxes;

private:
  friend class DataflowGraph;
  TaskflowTaskOp operation;
};

// One complete data object (tensor, buffer, or scalar) in a DataflowGraph.
class TaskData {
public:
  // Returns the MLIR SSA value for this data entry.
  Value getValue() const { return dataValue; }

  // Returns the MLIR type of getValue().
  Type getType() const { return dataValue ? dataValue.getType() : Type(); }

  // Returns the dimension extents for ranked shaped types, or nullopt for
  // scalars and unranked types.
  std::optional<llvm::ArrayRef<int64_t>> getShape() const {
    auto shaped = dyn_cast_or_null<ShapedType>(getType());
    if (!shaped || !shaped.hasRank()) {
      return std::nullopt;
    }
    return shaped.getShape();
  }

  // Returns the element type for shaped types, or getType() for scalars.
  Type getElementType() const {
    if (auto shaped = dyn_cast_or_null<ShapedType>(getType())) {
      return shaped.getElementType();
    }
    return getType();
  }

  // Returns the total byte size of the whole tensor/buffer/scalar
  // (e.g., memref<4xi32> -> 16 bytes, tensor<2x3xf32> -> 24 bytes).
  std::optional<uint64_t> getSizeBytes() const {
    return dataValue ? taskDataBytes(getType()) : std::nullopt;
  }

  // For memory-backed data, returns the original memref allocation or function
  // argument that owns the storage. Multiple tasks reading/writing the same
  // memory (via `ins`/`outs` memref operands) share the same getBuffer().
  // Returns a null Value for non-memref data (scalars or tensors).
  Value getBuffer() const { return baseMemref; }

  // Index in DataflowGraph::getTasks() of the task producing this entry,
  // or nullopt for function arguments, constants, and allocations.
  std::optional<unsigned> producer;

private:
  friend class DataflowGraph;
  Value dataValue;
  Value baseMemref;
};

// One dependency edge from a producer (or external input) to a consumer input.
struct TaskCommunication {
  TaskCommunication(std::optional<unsigned> producer, unsigned consumer,
                    unsigned data, unsigned operand, bool requiresData)
      : producer(producer), consumer(consumer), data(data),
        consumerOperand(operand), requiresData(requiresData) {}

  // Producer task index in DataflowGraph::getTasks(), or nullopt for external
  // inputs (function arguments, constants, allocations).
  std::optional<unsigned> producer;

  // Consumer task index in DataflowGraph::getTasks().
  unsigned consumer;

  // Data index in DataflowGraph::getData().
  unsigned data;

  // Operand index on the consumer's TaskflowTaskOp.
  unsigned consumerOperand;

  // True when payload data is needed; false for ordering-only synchronization.
  bool requiresData;

  // Streaming tile-pipeline metadata captured from any intermediate
  // `taskflow.channel` op on this edge during `DataflowGraph::build`.
  bool streamingTiled = false;
  uint32_t streamDepth = 0;
  std::vector<int64_t> streamTileShape;

  bool carriesData() const { return requiresData; }
};

// Owns the task, data, and communication tables for one `func.func`.
// The MLIR operations remain owned by the source function.
class DataflowGraph {
public:
  // Builds the task, data, and communication tables from top-level
  // `taskflow.task` operations in `source`. On failure, clears all tables
  // while retaining `source` so callers can retry `rebuild()`.
  bool build(func::FuncOp source, std::string &error);

  // Rebuilds the graph from the previously bound function.
  bool rebuild(std::string &error) { return build(function, error); }

  func::FuncOp getFunction() const { return function; }
  llvm::ArrayRef<TaskflowTaskNode> getTasks() const { return tasks; }
  llvm::ArrayRef<TaskData> getData() const { return data; }
  llvm::ArrayRef<TaskCommunication> getCommunications() const {
    return communications;
  }

  // Prints a human-readable summary of tasks, data, and communications.
  void print(llvm::raw_ostream &os) const;

private:
  func::FuncOp function;
  llvm::SmallVector<TaskflowTaskNode> tasks;
  llvm::SmallVector<TaskData> data;
  llvm::SmallVector<TaskCommunication> communications;
};

// Registers `--dump-taskflow-dataflow-graph` for printing built graphs in opt.
void registerDumpDataflowGraphPass();

} // namespace mlir::taskflow

#endif // AMOEBA_ORBIT_GRAPH_DATAFLOW_GRAPH_H
