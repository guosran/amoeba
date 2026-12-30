// RUN: python3 %S/gcn_dynamic.py %t.linalg.mlir

// RUN: mlir-amoeba-opt %t.linalg.mlir \
// RUN:   --linalg-to-taskflow-pipeline \
// RUN:   -o %t.taskflow.mlir
// RUN: FileCheck --input-file=%t.taskflow.mlir %s --check-prefix=TASKFLOW

// RUN: mlir-amoeba-opt %t.taskflow.mlir \
// RUN:   --construct-hyperblock-from-task \
// RUN:   --cse \
// RUN:   --classify-task-and-counter \
// RUN:   --convert-taskflow-to-neura \
// RUN:   -o %t.neura.mlir
// RUN: FileCheck --input-file=%t.neura.mlir %s --check-prefix=NEURA

// TASKFLOW:      taskflow.task @Task_1 ins(%arg1, %arg0, %alloc : memref<?x?xf32>, memref<?x8xf32>, memref<?x8xf32>) outs(%alloc : memref<?x8xf32>) : (memref<?x?xf32>, memref<?x8xf32>, memref<?x8xf32>, memref<?x8xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg2: memref<?x?xf32>, %arg3: memref<?x8xf32>, %arg4: memref<?x8xf32>, %arg5: memref<?x8xf32>):
// TASKFLOW-NEXT:   %c1_7 = arith.constant 1 : index
// TASKFLOW-NEXT:   %c0_8 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_9 = memref.dim %arg2, %c0_8 : memref<?x?xf32>
// TASKFLOW-NEXT:   %dim_10 = memref.dim %arg2, %c1_7 : memref<?x?xf32>
// TASKFLOW-NEXT:   affine.for %arg6 = 0 to %dim_9 {
// TASKFLOW-NEXT:     affine.for %arg7 = 0 to 8 {
// TASKFLOW-NEXT:       affine.for %arg8 = 0 to %dim_10 {
// TASKFLOW-NEXT:         %4 = affine.load %arg2[%arg6, %arg8] : memref<?x?xf32>
// TASKFLOW-NEXT:         %5 = affine.load %arg3[%arg8, %arg7] : memref<?x8xf32>
// TASKFLOW-NEXT:         %6 = affine.load %arg5[%arg6, %arg7] : memref<?x8xf32>
// TASKFLOW-NEXT:         %7 = arith.mulf %4, %5 : f32
// TASKFLOW-NEXT:         %8 = arith.addf %6, %7 : f32
// TASKFLOW-NEXT:         affine.store %8, %arg5[%arg6, %arg7] : memref<?x8xf32>
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT:   taskflow.yield
// TASKFLOW-NEXT: }

// NEURA:      taskflow.task @Task_1 ins(%arg1, %arg0, %alloc : memref<?x?xf32>, memref<?x8xf32>, memref<?x8xf32>) outs(%alloc : memref<?x8xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<?x?xf32>, memref<?x8xf32>, memref<?x8xf32>, memref<?x8xf32>) -> () {
// NEURA-NEXT: ^bb0(%arg2: memref<?x?xf32>, %arg3: memref<?x8xf32>, %arg4: memref<?x8xf32>, %arg5: memref<?x8xf32>):
// NEURA-NEXT:   %c8 = arith.constant 8 : index
// NEURA-NEXT:   %c1_7 = arith.constant 1 : index
// NEURA-NEXT:   %c0_8 = arith.constant 0 : index
// NEURA-NEXT:   %dim_9 = memref.dim %arg2, %c0_8 : memref<?x?xf32>
// NEURA-NEXT:   %dim_10 = memref.dim %arg2, %c1_7 : memref<?x?xf32>
// NEURA-NEXT:   %4 = taskflow.counter from %c0_8 to %dim_9 step %c1_7 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:   %5 = taskflow.counter parent(%4 : index) from %c0_8 to %c8 step %c1_7 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:   %6 = taskflow.counter parent(%5 : index) from %c0_8 to %dim_10 step %c1_7 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:   neura.kernel inputs(%arg2, %arg3, %arg5, %dim_9, %dim_10 : memref<?x?xf32>, memref<?x8xf32>, memref<?x8xf32>, index, index) {
// NEURA-NEXT:   ^bb0(%arg6: memref<?x?xf32>, %arg7: memref<?x8xf32>, %arg8: memref<?x8xf32>, %arg9: index, %arg10: index):
// NEURA-NEXT:     %c8_11 = arith.constant 8 : index
// NEURA-NEXT:     %c0_12 = arith.constant 0 : index
// NEURA-NEXT:     %c1_13 = arith.constant 1 : index
// NEURA-NEXT:     %7 = neura.counter from %c0_12 : index to %arg9 : index step %c1_13 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:     %8 = neura.counter from %c0_12 : index to %c8_11 : index step %c1_13 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:     %9 = neura.counter from %c0_12 : index to %arg10 : index step %c1_13 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:     %10 = memref.load %arg6[%7, %9] : memref<?x?xf32>
// NEURA-NEXT:     %11 = memref.load %arg7[%9, %8] : memref<?x8xf32>
// NEURA-NEXT:     %12 = memref.load %arg8[%7, %8] : memref<?x8xf32>
// NEURA-NEXT:     %13 = arith.mulf %10, %11 : f32
// NEURA-NEXT:     %14 = arith.addf %12, %13 : f32
// NEURA-NEXT:     memref.store %14, %arg8[%7, %8] : memref<?x8xf32>
// NEURA-NEXT:     neura.yield
// NEURA-NEXT:   }
// NEURA-NEXT:   taskflow.yield
// NEURA-NEXT: }
