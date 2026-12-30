// RUN: mlir-amoeba-opt %s \
// RUN:   --construct-hyperblock-from-task \
// RUN:   --classify-task-and-counter \
// RUN:   -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// (i) memref.dim on a static dimension of a task entry BlockArgument -> constant_bound.
// CHECK-LABEL: func.func @dim_static_constant_bound(%arg0: memref<?x16xf32>, %arg1: memref<?x16xf32>) {
// CHECK-NEXT:    taskflow.task @StaticDim ins(%arg0 : memref<?x16xf32>) outs(%arg1 : memref<?x16xf32>) {dlp_replicable = true} : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<?x16xf32>, %arg3: memref<?x16xf32>):
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %dim = memref.dim %arg2, %c1 : memref<?x16xf32>
// CHECK-NEXT:      %c0_0 = arith.constant 0 : index
// CHECK-NEXT:      %c1_1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0_0 to %dim step %c1_1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%arg4: index):
// CHECK-NEXT:        %1 = memref.load %arg2[%c0, %arg4] : memref<?x16xf32>
// CHECK-NEXT:        memref.store %1, %arg3[%c0, %arg4] : memref<?x16xf32>
// CHECK-NEXT:        taskflow.hyperblock.yield
// CHECK-NEXT:      }) : (index) -> ()
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @dim_static_constant_bound(%buf: memref<?x16xf32>, %out: memref<?x16xf32>) {
  taskflow.task @StaticDim ins(%buf : memref<?x16xf32>) outs(%out : memref<?x16xf32>) : (memref<?x16xf32>, memref<?x16xf32>) -> () {
  ^bb0(%in_buf: memref<?x16xf32>, %out_buf: memref<?x16xf32>):
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %d1 = memref.dim %in_buf, %c1 : memref<?x16xf32>
    affine.for %i = 0 to %d1 {
      %v = memref.load %in_buf[%c0, %i] : memref<?x16xf32>
      memref.store %v, %out_buf[%c0, %i] : memref<?x16xf32>
    }
    taskflow.yield
  }
  return
}

// (ii) memref.dim through memref.cast of a task entry BlockArgument -> symbol_bound.
// CHECK-LABEL: func.func @dim_cast_symbol_bound(%arg0: memref<?x16xf32>, %arg1: memref<?x16xf32>) {
// CHECK-NEXT:    taskflow.task @CastSymbolDim ins(%arg0 : memref<?x16xf32>) outs(%arg1 : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<?x16xf32>, %arg3: memref<?x16xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %cast = memref.cast %arg2 : memref<?x16xf32> to memref<?x?xf32>
// CHECK-NEXT:      %dim = memref.dim %cast, %c0 : memref<?x?xf32>
// CHECK-NEXT:      %c0_0 = arith.constant 0 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %0 = taskflow.counter from %c0_0 to %dim step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      "taskflow.hyperblock"(%0) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%arg4: index):
// CHECK-NEXT:        %1 = memref.load %arg2[%arg4, %c0] : memref<?x16xf32>
// CHECK-NEXT:        memref.store %1, %arg3[%arg4, %c0] : memref<?x16xf32>
// CHECK-NEXT:        taskflow.hyperblock.yield
// CHECK-NEXT:      }) : (index) -> ()
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @dim_cast_symbol_bound(%buf: memref<?x16xf32>, %out: memref<?x16xf32>) {
  taskflow.task @CastSymbolDim ins(%buf : memref<?x16xf32>) outs(%out : memref<?x16xf32>) : (memref<?x16xf32>, memref<?x16xf32>) -> () {
  ^bb0(%in_buf: memref<?x16xf32>, %out_buf: memref<?x16xf32>):
    %c0 = arith.constant 0 : index
    %cast = memref.cast %in_buf : memref<?x16xf32> to memref<?x?xf32>
    %d0 = memref.dim %cast, %c0 : memref<?x?xf32>
    affine.for %i = 0 to %d0 {
      %v = memref.load %in_buf[%i, %c0] : memref<?x16xf32>
      memref.store %v, %out_buf[%i, %c0] : memref<?x16xf32>
    }
    taskflow.yield
  }
  return
}

// (iii) memref.dim with a DynamicBound index operand (loaded inside task body) -> dynamic_bound.
// CHECK-LABEL: func.func @dim_dynamic_index_bound(%arg0: memref<?x?xf32>, %arg1: memref<1xindex>, %arg2: memref<?xf32>) {
// CHECK-NEXT:    taskflow.task @DynamicIdxDim ins(%arg0, %arg1 : memref<?x?xf32>, memref<1xindex>) outs(%arg2 : memref<?xf32>) {dlp_replicable = true} : (memref<?x?xf32>, memref<1xindex>, memref<?xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<?x?xf32>, %arg4: memref<1xindex>, %arg5: memref<?xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %0 = memref.load %arg4[%c0] : memref<1xindex>
// CHECK-NEXT:      %dim = memref.dim %arg3, %0 : memref<?x?xf32>
// CHECK-NEXT:      %c0_0 = arith.constant 0 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %1 = taskflow.counter from %c0_0 to %dim step %c1 attributes {counter_dynamism = "dynamic_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// CHECK-NEXT:      "taskflow.hyperblock"(%1) <{operandSegmentSizes = array<i32: 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%arg6: index):
// CHECK-NEXT:        %2 = memref.load %arg3[%c0, %arg6] : memref<?x?xf32>
// CHECK-NEXT:        memref.store %2, %arg5[%arg6] : memref<?xf32>
// CHECK-NEXT:        taskflow.hyperblock.yield
// CHECK-NEXT:      }) : (index) -> ()
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @dim_dynamic_index_bound(%buf: memref<?x?xf32>, %dim_idx_buf: memref<1xindex>, %out: memref<?xf32>) {
  taskflow.task @DynamicIdxDim ins(%buf, %dim_idx_buf : memref<?x?xf32>, memref<1xindex>) outs(%out : memref<?xf32>) : (memref<?x?xf32>, memref<1xindex>, memref<?xf32>) -> () {
  ^bb0(%in_buf: memref<?x?xf32>, %idx_buf: memref<1xindex>, %out_buf: memref<?xf32>):
    %c0 = arith.constant 0 : index
    %dyn_idx = memref.load %idx_buf[%c0] : memref<1xindex>
    %d = memref.dim %in_buf, %dyn_idx : memref<?x?xf32>
    affine.for %i = 0 to %d {
      %v = memref.load %in_buf[%c0, %i] : memref<?x?xf32>
      memref.store %v, %out_buf[%i] : memref<?xf32>
    }
    taskflow.yield
  }
  return
}
