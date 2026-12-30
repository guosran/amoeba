// RUN: mlir-amoeba-opt --linalg-to-taskflow-pipeline %s -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir
// RUN: mlir-amoeba-opt %t.mlir \
// RUN:   --construct-hyperblock-from-task --cse --classify-task-and-counter \
// RUN:   --convert-taskflow-to-neura -o %t.neura.mlir
// RUN: FileCheck %s --input-file=%t.neura.mlir --check-prefix=NEURA

// Exercises --linalg-to-taskflow-pipeline end-to-end:
//   linalg-on-tensors -> tensor taskflow -> pre-bufferize fusion
//                     -> one-shot bufferization -> affine loops
//                     -> hyperblock/counter classification -> Neura.

// CHECK-LABEL: func.func @linalg_pipeline_add_mul(%arg0: memref<16xf32>, %arg1: memref<16xf32>, %arg2: memref<16xf32>) -> memref<16xf32> {
// CHECK-NEXT:    %alloc = memref.alloc() {alignment = 64 : i64} : memref<16xf32>
// CHECK-NEXT:    taskflow.task @Task_0_Task_1_fused ins(%arg0, %arg1, %arg2 : memref<16xf32>, memref<16xf32>, memref<16xf32>) outs(%alloc : memref<16xf32>) : (memref<16xf32>, memref<16xf32>, memref<16xf32>, memref<16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<16xf32>, %arg4: memref<16xf32>, %arg5: memref<16xf32>, %arg6: memref<16xf32>):
// CHECK-NEXT:      affine.for %arg7 = 0 to 16 {
// CHECK-NEXT:        %0 = affine.load %arg3[%arg7] : memref<16xf32>
// CHECK-NEXT:        %1 = affine.load %arg4[%arg7] : memref<16xf32>
// CHECK-NEXT:        %2 = affine.load %arg5[%arg7] : memref<16xf32>
// CHECK-NEXT:        %3 = arith.addf %0, %1 : f32
// CHECK-NEXT:        %4 = arith.mulf %3, %2 : f32
// CHECK-NEXT:        affine.store %4, %arg6[%arg7] : memref<16xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return %alloc : memref<16xf32>
// CHECK-NEXT:  }
func.func @linalg_pipeline_add_mul(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %arg2: tensor<16xf32>)
    -> tensor<16xf32> {
  %e0 = tensor.empty() : tensor<16xf32>
  %sum = linalg.add ins(%arg0, %arg1 : tensor<16xf32>, tensor<16xf32>)
                    outs(%e0 : tensor<16xf32>) -> tensor<16xf32>
  %e1 = tensor.empty() : tensor<16xf32>
  %prod = linalg.mul ins(%sum, %arg2 : tensor<16xf32>, tensor<16xf32>)
                     outs(%e1 : tensor<16xf32>) -> tensor<16xf32>
  return %prod : tensor<16xf32>
}

// Exercises a shared dynamic-shape init tensor consumed by two matmuls:
// 1. Out-of-place bufferization inserts a leading memref.copy that must be
//    split into its own preceding taskflow.task so every task retains a single
//    top-level loop nest for hyperblock construction.
// 2. Dynamic bounds derived from memref.dim on task entry block arguments must
//    be classified as symbol_bound with runtime_managable = true.
//
// CHECK-LABEL: func.func @shared_dynamic_init_copy_split(%arg0: memref<?x8xf32>, %arg1: memref<8x16xf32>, %arg2: memref<8x16xf32>) -> (memref<?x16xf32>, memref<?x16xf32>) {
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %dim = memref.dim %arg0, %c0 : memref<?x8xf32>
// CHECK-NEXT:    %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// CHECK-NEXT:    taskflow.task @Task_0 ins(%cst, %dim : f32, index) outs(%alloc : memref<?x16xf32>) : (f32, index, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: f32, %arg4: index, %arg5: memref<?x16xf32>):
// CHECK-NEXT:      %c0_2 = arith.constant 0 : index
// CHECK-NEXT:      %dim_3 = memref.dim %arg5, %c0_2 : memref<?x16xf32>
// CHECK-NEXT:      affine.for %arg6 = 0 to %dim_3 {
// CHECK-NEXT:        affine.for %arg7 = 0 to 16 {
// CHECK-NEXT:          affine.store %arg3, %arg5[%arg6, %arg7] : memref<?x16xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    %alloc_0 = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// CHECK-NEXT:    taskflow.task @Task_1_copy ins(%alloc : memref<?x16xf32>) outs(%alloc_0 : memref<?x16xf32>) : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<?x16xf32>, %arg4: memref<?x16xf32>):
// CHECK-NEXT:      %c0_2 = arith.constant 0 : index
// CHECK-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x16xf32>
// CHECK-NEXT:      affine.for %arg5 = 0 to %dim_3 {
// CHECK-NEXT:        affine.for %arg6 = 0 to 16 {
// CHECK-NEXT:          %0 = affine.load %arg3[%arg5, %arg6] : memref<?x16xf32>
// CHECK-NEXT:          affine.store %0, %arg4[%arg5, %arg6] : memref<?x16xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Task_1 ins(%arg0, %arg1, %alloc_0 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>) outs(%alloc_0 : memref<?x16xf32>) : (memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<?x8xf32>, %arg4: memref<8x16xf32>, %arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>):
// CHECK-NEXT:      %c0_2 = arith.constant 0 : index
// CHECK-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x8xf32>
// CHECK-NEXT:      affine.for %arg7 = 0 to %dim_3 {
// CHECK-NEXT:        affine.for %arg8 = 0 to 16 {
// CHECK-NEXT:          affine.for %arg9 = 0 to 8 {
// CHECK-NEXT:            %0 = affine.load %arg3[%arg7, %arg9] : memref<?x8xf32>
// CHECK-NEXT:            %1 = affine.load %arg4[%arg9, %arg8] : memref<8x16xf32>
// CHECK-NEXT:            %2 = affine.load %arg6[%arg7, %arg8] : memref<?x16xf32>
// CHECK-NEXT:            %3 = arith.mulf %0, %1 : f32
// CHECK-NEXT:            %4 = arith.addf %2, %3 : f32
// CHECK-NEXT:            affine.store %4, %arg6[%arg7, %arg8] : memref<?x16xf32>
// CHECK-NEXT:          }
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    %alloc_1 = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// CHECK-NEXT:    taskflow.task @Task_2_copy ins(%alloc : memref<?x16xf32>) outs(%alloc_1 : memref<?x16xf32>) : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<?x16xf32>, %arg4: memref<?x16xf32>):
// CHECK-NEXT:      %c0_2 = arith.constant 0 : index
// CHECK-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x16xf32>
// CHECK-NEXT:      affine.for %arg5 = 0 to %dim_3 {
// CHECK-NEXT:        affine.for %arg6 = 0 to 16 {
// CHECK-NEXT:          %0 = affine.load %arg3[%arg5, %arg6] : memref<?x16xf32>
// CHECK-NEXT:          affine.store %0, %arg4[%arg5, %arg6] : memref<?x16xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Task_2 ins(%arg0, %arg2, %alloc_1 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>) outs(%alloc_1 : memref<?x16xf32>) : (memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, memref<?x16xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<?x8xf32>, %arg4: memref<8x16xf32>, %arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>):
// CHECK-NEXT:      %c0_2 = arith.constant 0 : index
// CHECK-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x8xf32>
// CHECK-NEXT:      affine.for %arg7 = 0 to %dim_3 {
// CHECK-NEXT:        affine.for %arg8 = 0 to 16 {
// CHECK-NEXT:          affine.for %arg9 = 0 to 8 {
// CHECK-NEXT:            %0 = affine.load %arg3[%arg7, %arg9] : memref<?x8xf32>
// CHECK-NEXT:            %1 = affine.load %arg4[%arg9, %arg8] : memref<8x16xf32>
// CHECK-NEXT:            %2 = affine.load %arg6[%arg7, %arg8] : memref<?x16xf32>
// CHECK-NEXT:            %3 = arith.mulf %0, %1 : f32
// CHECK-NEXT:            %4 = arith.addf %2, %3 : f32
// CHECK-NEXT:            affine.store %4, %arg6[%arg7, %arg8] : memref<?x16xf32>
// CHECK-NEXT:          }
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return %alloc_0, %alloc_1 : memref<?x16xf32>, memref<?x16xf32>
// CHECK-NEXT:  }
//
// NEURA-LABEL: func.func @shared_dynamic_init_copy_split(%arg0: memref<?x8xf32>, %arg1: memref<8x16xf32>, %arg2: memref<8x16xf32>) -> (memref<?x16xf32>, memref<?x16xf32>) {
// NEURA-NEXT:    %c0 = arith.constant 0 : index
// NEURA-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// NEURA-NEXT:    %dim = memref.dim %arg0, %c0 : memref<?x8xf32>
// NEURA-NEXT:    %alloc = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// NEURA-NEXT:    taskflow.task @Task_0 ins(%cst, %dim : f32, index) outs(%alloc : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (f32, index, memref<?x16xf32>) -> () {
// NEURA-NEXT:    ^bb0(%arg3: f32, %arg4: index, %arg5: memref<?x16xf32>):
// NEURA-NEXT:      %c16 = arith.constant 16 : index
// NEURA-NEXT:      %c1 = arith.constant 1 : index
// NEURA-NEXT:      %c0_2 = arith.constant 0 : index
// NEURA-NEXT:      %dim_3 = memref.dim %arg5, %c0_2 : memref<?x16xf32>
// NEURA-NEXT:      %0 = taskflow.counter from %c0_2 to %dim_3 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0_2 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// NEURA-NEXT:      neura.kernel inputs(%arg3, %arg5, %dim_3 : f32, memref<?x16xf32>, index) {
// NEURA-NEXT:      ^bb0(%arg6: f32, %arg7: memref<?x16xf32>, %arg8: index):
// NEURA-NEXT:        %c16_4 = arith.constant 16 : index
// NEURA-NEXT:        %c0_5 = arith.constant 0 : index
// NEURA-NEXT:        %c1_6 = arith.constant 1 : index
// NEURA-NEXT:        %2 = neura.counter from %c0_5 : index to %arg8 : index step %c1_6 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:        %3 = neura.counter from %c0_5 : index to %c16_4 : index step %c1_6 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} -> index
// NEURA-NEXT:        memref.store %arg6, %arg7[%2, %3] : memref<?x16xf32>
// NEURA-NEXT:        neura.yield
// NEURA-NEXT:      }
// NEURA-NEXT:      taskflow.yield
// NEURA-NEXT:    }
// NEURA-NEXT:    %alloc_0 = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// NEURA-NEXT:    taskflow.task @Task_1_copy ins(%alloc : memref<?x16xf32>) outs(%alloc_0 : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// NEURA-NEXT:    ^bb0(%arg3: memref<?x16xf32>, %arg4: memref<?x16xf32>):
// NEURA-NEXT:      %c16 = arith.constant 16 : index
// NEURA-NEXT:      %c1 = arith.constant 1 : index
// NEURA-NEXT:      %c0_2 = arith.constant 0 : index
// NEURA-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x16xf32>
// NEURA-NEXT:      %0 = taskflow.counter from %c0_2 to %dim_3 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0_2 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// NEURA-NEXT:      neura.kernel inputs(%arg3, %arg4, %dim_3 : memref<?x16xf32>, memref<?x16xf32>, index) {
// NEURA-NEXT:      ^bb0(%arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>, %arg7: index):
// NEURA-NEXT:        %c16_4 = arith.constant 16 : index
// NEURA-NEXT:        %c0_5 = arith.constant 0 : index
// NEURA-NEXT:        %c1_6 = arith.constant 1 : index
// NEURA-NEXT:        %2 = neura.counter from %c0_5 : index to %arg7 : index step %c1_6 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:        %3 = neura.counter from %c0_5 : index to %c16_4 : index step %c1_6 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} -> index
// NEURA-NEXT:        %4 = memref.load %arg5[%2, %3] : memref<?x16xf32>
// NEURA-NEXT:        memref.store %4, %arg6[%2, %3] : memref<?x16xf32>
// NEURA-NEXT:        neura.yield
// NEURA-NEXT:      }
// NEURA-NEXT:      taskflow.yield
// NEURA-NEXT:    }
// NEURA-NEXT:    taskflow.task @Task_1 ins(%arg0, %arg1, %alloc_0 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>) outs(%alloc_0 : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, memref<?x16xf32>) -> () {
// NEURA-NEXT:    ^bb0(%arg3: memref<?x8xf32>, %arg4: memref<8x16xf32>, %arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>):
// NEURA-NEXT:      %c8 = arith.constant 8 : index
// NEURA-NEXT:      %c16 = arith.constant 16 : index
// NEURA-NEXT:      %c1 = arith.constant 1 : index
// NEURA-NEXT:      %c0_2 = arith.constant 0 : index
// NEURA-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x8xf32>
// NEURA-NEXT:      %0 = taskflow.counter from %c0_2 to %dim_3 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0_2 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:      %2 = taskflow.counter parent(%1 : index) from %c0_2 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:      neura.kernel inputs(%arg3, %arg4, %arg6, %dim_3 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, index) {
// NEURA-NEXT:      ^bb0(%arg7: memref<?x8xf32>, %arg8: memref<8x16xf32>, %arg9: memref<?x16xf32>, %arg10: index):
// NEURA-NEXT:        %c8_4 = arith.constant 8 : index
// NEURA-NEXT:        %c16_5 = arith.constant 16 : index
// NEURA-NEXT:        %c0_6 = arith.constant 0 : index
// NEURA-NEXT:        %c1_7 = arith.constant 1 : index
// NEURA-NEXT:        %3 = neura.counter from %c0_6 : index to %arg10 : index step %c1_7 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:        %4 = neura.counter from %c0_6 : index to %c16_5 : index step %c1_7 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:        %5 = neura.counter from %c0_6 : index to %c8_4 : index step %c1_7 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:        %6 = memref.load %arg7[%3, %5] : memref<?x8xf32>
// NEURA-NEXT:        %7 = memref.load %arg8[%5, %4] : memref<8x16xf32>
// NEURA-NEXT:        %8 = memref.load %arg9[%3, %4] : memref<?x16xf32>
// NEURA-NEXT:        %9 = arith.mulf %6, %7 : f32
// NEURA-NEXT:        %10 = arith.addf %8, %9 : f32
// NEURA-NEXT:        memref.store %10, %arg9[%3, %4] : memref<?x16xf32>
// NEURA-NEXT:        neura.yield
// NEURA-NEXT:      }
// NEURA-NEXT:      taskflow.yield
// NEURA-NEXT:    }
// NEURA-NEXT:    %alloc_1 = memref.alloc(%dim) {alignment = 64 : i64} : memref<?x16xf32>
// NEURA-NEXT:    taskflow.task @Task_2_copy ins(%alloc : memref<?x16xf32>) outs(%alloc_1 : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x16xf32>, memref<?x16xf32>) -> () {
// NEURA-NEXT:    ^bb0(%arg3: memref<?x16xf32>, %arg4: memref<?x16xf32>):
// NEURA-NEXT:      %c16 = arith.constant 16 : index
// NEURA-NEXT:      %c1 = arith.constant 1 : index
// NEURA-NEXT:      %c0_2 = arith.constant 0 : index
// NEURA-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x16xf32>
// NEURA-NEXT:      %0 = taskflow.counter from %c0_2 to %dim_3 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0_2 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// NEURA-NEXT:      neura.kernel inputs(%arg3, %arg4, %dim_3 : memref<?x16xf32>, memref<?x16xf32>, index) {
// NEURA-NEXT:      ^bb0(%arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>, %arg7: index):
// NEURA-NEXT:        %c16_4 = arith.constant 16 : index
// NEURA-NEXT:        %c0_5 = arith.constant 0 : index
// NEURA-NEXT:        %c1_6 = arith.constant 1 : index
// NEURA-NEXT:        %2 = neura.counter from %c0_5 : index to %arg7 : index step %c1_6 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:        %3 = neura.counter from %c0_5 : index to %c16_4 : index step %c1_6 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} -> index
// NEURA-NEXT:        %4 = memref.load %arg5[%2, %3] : memref<?x16xf32>
// NEURA-NEXT:        memref.store %4, %arg6[%2, %3] : memref<?x16xf32>
// NEURA-NEXT:        neura.yield
// NEURA-NEXT:      }
// NEURA-NEXT:      taskflow.yield
// NEURA-NEXT:    }
// NEURA-NEXT:    taskflow.task @Task_2 ins(%arg0, %arg2, %alloc_1 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>) outs(%alloc_1 : memref<?x16xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, memref<?x16xf32>) -> () {
// NEURA-NEXT:    ^bb0(%arg3: memref<?x8xf32>, %arg4: memref<8x16xf32>, %arg5: memref<?x16xf32>, %arg6: memref<?x16xf32>):
// NEURA-NEXT:      %c8 = arith.constant 8 : index
// NEURA-NEXT:      %c16 = arith.constant 16 : index
// NEURA-NEXT:      %c1 = arith.constant 1 : index
// NEURA-NEXT:      %c0_2 = arith.constant 0 : index
// NEURA-NEXT:      %dim_3 = memref.dim %arg3, %c0_2 : memref<?x8xf32>
// NEURA-NEXT:      %0 = taskflow.counter from %c0_2 to %dim_3 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0_2 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:      %2 = taskflow.counter parent(%1 : index) from %c0_2 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:      neura.kernel inputs(%arg3, %arg4, %arg6, %dim_3 : memref<?x8xf32>, memref<8x16xf32>, memref<?x16xf32>, index) {
// NEURA-NEXT:      ^bb0(%arg7: memref<?x8xf32>, %arg8: memref<8x16xf32>, %arg9: memref<?x16xf32>, %arg10: index):
// NEURA-NEXT:        %c8_4 = arith.constant 8 : index
// NEURA-NEXT:        %c16_5 = arith.constant 16 : index
// NEURA-NEXT:        %c0_6 = arith.constant 0 : index
// NEURA-NEXT:        %c1_7 = arith.constant 1 : index
// NEURA-NEXT:        %3 = neura.counter from %c0_6 : index to %arg10 : index step %c1_7 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:        %4 = neura.counter from %c0_6 : index to %c16_5 : index step %c1_7 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:        %5 = neura.counter from %c0_6 : index to %c8_4 : index step %c1_7 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:        %6 = memref.load %arg7[%3, %5] : memref<?x8xf32>
// NEURA-NEXT:        %7 = memref.load %arg8[%5, %4] : memref<8x16xf32>
// NEURA-NEXT:        %8 = memref.load %arg9[%3, %4] : memref<?x16xf32>
// NEURA-NEXT:        %9 = arith.mulf %6, %7 : f32
// NEURA-NEXT:        %10 = arith.addf %8, %9 : f32
// NEURA-NEXT:        memref.store %10, %arg9[%3, %4] : memref<?x16xf32>
// NEURA-NEXT:        neura.yield
// NEURA-NEXT:      }
// NEURA-NEXT:      taskflow.yield
// NEURA-NEXT:    }
// NEURA-NEXT:    return %alloc_0, %alloc_1 : memref<?x16xf32>, memref<?x16xf32>
// NEURA-NEXT:  }
func.func @shared_dynamic_init_copy_split(
    %arg0: tensor<?x8xf32>, %arg1: tensor<8x16xf32>, %arg2: tensor<8x16xf32>)
    -> (tensor<?x16xf32>, tensor<?x16xf32>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %dim = tensor.dim %arg0, %c0 : tensor<?x8xf32>
  %empty = tensor.empty(%dim) : tensor<?x16xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<?x16xf32>) -> tensor<?x16xf32>
  %mm0 = linalg.matmul ins(%arg0, %arg1 : tensor<?x8xf32>, tensor<8x16xf32>)
                       outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
  %mm1 = linalg.matmul ins(%arg0, %arg2 : tensor<?x8xf32>, tensor<8x16xf32>)
                       outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
  return %mm0, %mm1 : tensor<?x16xf32>, tensor<?x16xf32>
}
