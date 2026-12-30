// RUN: python3 %S/cross_attention.py %t.linalg.mlir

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

// TASKFLOW:      taskflow.task @Task_0_Task_2_fused ins(%0, %arg0, %alloc_2 : memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>) outs(%alloc_2 : memref<?x64xf32>) : (memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>, memref<?x64xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg2: memref<64x64xf32>, %arg3: memref<?x64xf32>, %arg4: memref<?x64xf32>, %arg5: memref<?x64xf32>):
// TASKFLOW-NEXT:   %c0_16 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_17 = memref.dim %arg3, %c0_16 : memref<?x64xf32>
// TASKFLOW-NEXT:   affine.for %arg6 = 0 to %dim_17 {
// TASKFLOW-NEXT:     affine.for %arg7 = 0 to 64 {
// TASKFLOW-NEXT:       affine.for %arg8 = 0 to 64 {
// TASKFLOW-NEXT:         %4 = affine.load %arg3[%arg6, %arg8] : memref<?x64xf32>
// TASKFLOW-NEXT:         %5 = affine.load %arg2[%arg7, %arg8] : memref<64x64xf32>
// TASKFLOW-NEXT:         %6 = affine.load %arg5[%arg6, %arg7] : memref<?x64xf32>
// TASKFLOW-NEXT:         %7 = arith.mulf %4, %5 : f32
// TASKFLOW-NEXT:         %8 = arith.addf %6, %7 : f32
// TASKFLOW-NEXT:         affine.store %8, %arg5[%arg6, %arg7] : memref<?x64xf32>
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT:   taskflow.yield
// TASKFLOW-NEXT: }

// NEURA:      taskflow.task @Task_0_Task_2_fused ins(%0, %arg0, %alloc_2 : memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>) outs(%alloc_2 : memref<?x64xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>, memref<?x64xf32>) -> () {
// NEURA-NEXT: ^bb0(%arg2: memref<64x64xf32>, %arg3: memref<?x64xf32>, %arg4: memref<?x64xf32>, %arg5: memref<?x64xf32>):
// NEURA-NEXT:   %c64 = arith.constant 64 : index
// NEURA-NEXT:   %c1 = arith.constant 1 : index
// NEURA-NEXT:   %c0_16 = arith.constant 0 : index
// NEURA-NEXT:   %dim_17 = memref.dim %arg3, %c0_16 : memref<?x64xf32>
// NEURA-NEXT:   %4 = taskflow.counter from %c0_16 to %dim_17 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:   %5 = taskflow.counter parent(%4 : index) from %c0_16 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:   %6 = taskflow.counter parent(%5 : index) from %c0_16 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:   neura.kernel inputs(%arg3, %arg2, %arg5, %dim_17 : memref<?x64xf32>, memref<64x64xf32>, memref<?x64xf32>, index) {
// NEURA-NEXT:   ^bb0(%arg6: memref<?x64xf32>, %arg7: memref<64x64xf32>, %arg8: memref<?x64xf32>, %arg9: index):
// NEURA-NEXT:     %c64_18 = arith.constant 64 : index
// NEURA-NEXT:     %c0_19 = arith.constant 0 : index
// NEURA-NEXT:     %c1_20 = arith.constant 1 : index
// NEURA-NEXT:     %7 = neura.counter from %c0_19 : index to %arg9 : index step %c1_20 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:     %8 = neura.counter from %c0_19 : index to %c64_18 : index step %c1_20 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:     %9 = neura.counter from %c0_19 : index to %c64_18 : index step %c1_20 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:     %10 = memref.load %arg6[%7, %9] : memref<?x64xf32>
// NEURA-NEXT:     %11 = memref.load %arg7[%8, %9] : memref<64x64xf32>
// NEURA-NEXT:     %12 = memref.load %arg8[%7, %8] : memref<?x64xf32>
// NEURA-NEXT:     %13 = arith.mulf %10, %11 : f32
// NEURA-NEXT:     %14 = arith.addf %12, %13 : f32
// NEURA-NEXT:     memref.store %14, %arg8[%7, %8] : memref<?x64xf32>
// NEURA-NEXT:     neura.yield
// NEURA-NEXT:   }
// NEURA-NEXT:   taskflow.yield
// NEURA-NEXT: }
