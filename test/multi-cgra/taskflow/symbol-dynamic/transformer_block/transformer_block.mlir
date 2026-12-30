// RUN: python3 %S/transformer_block.py %t.linalg.mlir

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
// TASKFLOW-NEXT: ^bb0(%arg1: memref<64x64xf32>, %arg2: memref<?x64xf32>, %arg3: memref<?x64xf32>, %arg4: memref<?x64xf32>):
// TASKFLOW-NEXT:   %c0_18 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_19 = memref.dim %arg2, %c0_18 : memref<?x64xf32>
// TASKFLOW-NEXT:   affine.for %arg5 = 0 to %dim_19 {
// TASKFLOW-NEXT:     affine.for %arg6 = 0 to 64 {
// TASKFLOW-NEXT:       affine.for %arg7 = 0 to 64 {
// TASKFLOW-NEXT:         %6 = affine.load %arg2[%arg5, %arg7] : memref<?x64xf32>
// TASKFLOW-NEXT:         %7 = affine.load %arg1[%arg6, %arg7] : memref<64x64xf32>
// TASKFLOW-NEXT:         %8 = affine.load %arg4[%arg5, %arg6] : memref<?x64xf32>
// TASKFLOW-NEXT:         %9 = arith.mulf %6, %7 : f32
// TASKFLOW-NEXT:         %10 = arith.addf %8, %9 : f32
// TASKFLOW-NEXT:         affine.store %10, %arg4[%arg5, %arg6] : memref<?x64xf32>
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT:   taskflow.yield
// TASKFLOW-NEXT: }

// NEURA:      taskflow.task @Task_0_Task_2_fused ins(%0, %arg0, %alloc_2 : memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>) outs(%alloc_2 : memref<?x64xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<64x64xf32>, memref<?x64xf32>, memref<?x64xf32>, memref<?x64xf32>) -> () {
// NEURA-NEXT: ^bb0(%arg1: memref<64x64xf32>, %arg2: memref<?x64xf32>, %arg3: memref<?x64xf32>, %arg4: memref<?x64xf32>):
// NEURA-NEXT:   %c64 = arith.constant 64 : index
// NEURA-NEXT:   %c1 = arith.constant 1 : index
// NEURA-NEXT:   %c0_18 = arith.constant 0 : index
// NEURA-NEXT:   %dim_19 = memref.dim %arg2, %c0_18 : memref<?x64xf32>
// NEURA-NEXT:   %6 = taskflow.counter from %c0_18 to %dim_19 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:   %7 = taskflow.counter parent(%6 : index) from %c0_18 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:   %8 = taskflow.counter parent(%7 : index) from %c0_18 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:   neura.kernel inputs(%arg2, %arg1, %arg4, %dim_19 : memref<?x64xf32>, memref<64x64xf32>, memref<?x64xf32>, index) {
// NEURA-NEXT:   ^bb0(%arg5: memref<?x64xf32>, %arg6: memref<64x64xf32>, %arg7: memref<?x64xf32>, %arg8: index):
// NEURA-NEXT:     %c64_20 = arith.constant 64 : index
// NEURA-NEXT:     %c0_21 = arith.constant 0 : index
// NEURA-NEXT:     %c1_22 = arith.constant 1 : index
// NEURA-NEXT:     %9 = neura.counter from %c0_21 : index to %arg8 : index step %c1_22 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:     %10 = neura.counter from %c0_21 : index to %c64_20 : index step %c1_22 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:     %11 = neura.counter from %c0_21 : index to %c64_20 : index step %c1_22 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:     %12 = memref.load %arg5[%9, %11] : memref<?x64xf32>
// NEURA-NEXT:     %13 = memref.load %arg6[%10, %11] : memref<64x64xf32>
// NEURA-NEXT:     %14 = memref.load %arg7[%9, %10] : memref<?x64xf32>
// NEURA-NEXT:     %15 = arith.mulf %12, %13 : f32
// NEURA-NEXT:     %16 = arith.addf %14, %15 : f32
// NEURA-NEXT:     memref.store %16, %arg7[%9, %10] : memref<?x64xf32>
// NEURA-NEXT:     neura.yield
// NEURA-NEXT:   }
// NEURA-NEXT:   taskflow.yield
// NEURA-NEXT: }
