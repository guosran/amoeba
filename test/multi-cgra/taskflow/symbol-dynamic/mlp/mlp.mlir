// RUN: python3 %S/mlp_pipeline.py %t.linalg.mlir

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

// TASKFLOW:      taskflow.task @Task_0_Task_2_fused ins(%0, %arg0, %alloc_0 : memref<128x64xf32>, memref<?x64xf32>, memref<?x128xf32>) outs(%alloc_0 : memref<?x128xf32>) : (memref<128x64xf32>, memref<?x64xf32>, memref<?x128xf32>, memref<?x128xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg1: memref<128x64xf32>, %arg2: memref<?x64xf32>, %arg3: memref<?x128xf32>, %arg4: memref<?x128xf32>):
// TASKFLOW-NEXT:   %c0_3 = arith.constant 0 : index
// TASKFLOW-NEXT:   %dim_4 = memref.dim %arg2, %c0_3 : memref<?x64xf32>
// TASKFLOW-NEXT:   affine.for %arg5 = 0 to %dim_4 {
// TASKFLOW-NEXT:     affine.for %arg6 = 0 to 128 {
// TASKFLOW-NEXT:       affine.for %arg7 = 0 to 64 {
// TASKFLOW-NEXT:         %3 = affine.load %arg2[%arg5, %arg7] : memref<?x64xf32>
// TASKFLOW-NEXT:         %4 = affine.load %arg1[%arg6, %arg7] : memref<128x64xf32>
// TASKFLOW-NEXT:         %5 = affine.load %arg4[%arg5, %arg6] : memref<?x128xf32>
// TASKFLOW-NEXT:         %6 = arith.mulf %3, %4 : f32
// TASKFLOW-NEXT:         %7 = arith.addf %5, %6 : f32
// TASKFLOW-NEXT:         affine.store %7, %arg4[%arg5, %arg6] : memref<?x128xf32>
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT:   taskflow.yield
// TASKFLOW-NEXT: }

// NEURA:      taskflow.task @Task_0_Task_2_fused ins(%0, %arg0, %alloc_0 : memref<128x64xf32>, memref<?x64xf32>, memref<?x128xf32>) outs(%alloc_0 : memref<?x128xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<128x64xf32>, memref<?x64xf32>, memref<?x128xf32>, memref<?x128xf32>) -> () {
// NEURA-NEXT: ^bb0(%arg1: memref<128x64xf32>, %arg2: memref<?x64xf32>, %arg3: memref<?x128xf32>, %arg4: memref<?x128xf32>):
// NEURA-NEXT:   %c64 = arith.constant 64 : index
// NEURA-NEXT:   %c128 = arith.constant 128 : index
// NEURA-NEXT:   %c1 = arith.constant 1 : index
// NEURA-NEXT:   %c0_3 = arith.constant 0 : index
// NEURA-NEXT:   %dim_4 = memref.dim %arg2, %c0_3 : memref<?x64xf32>
// NEURA-NEXT:   %3 = taskflow.counter from %c0_3 to %dim_4 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:   %4 = taskflow.counter parent(%3 : index) from %c0_3 to %c128 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:   %5 = taskflow.counter parent(%4 : index) from %c0_3 to %c64 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} : index
// NEURA-NEXT:   neura.kernel inputs(%arg2, %arg1, %arg4, %dim_4 : memref<?x64xf32>, memref<128x64xf32>, memref<?x128xf32>, index) {
// NEURA-NEXT:   ^bb0(%arg5: memref<?x64xf32>, %arg6: memref<128x64xf32>, %arg7: memref<?x128xf32>, %arg8: index):
// NEURA-NEXT:     %c64_5 = arith.constant 64 : index
// NEURA-NEXT:     %c128_6 = arith.constant 128 : index
// NEURA-NEXT:     %c0_7 = arith.constant 0 : index
// NEURA-NEXT:     %c1_8 = arith.constant 1 : index
// NEURA-NEXT:     %6 = neura.counter from %c0_7 : index to %arg8 : index step %c1_8 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:     %7 = neura.counter from %c0_7 : index to %c128_6 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:     %8 = neura.counter from %c0_7 : index to %c64_5 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 2 : i32} -> index
// NEURA-NEXT:     %9 = memref.load %arg5[%6, %8] : memref<?x64xf32>
// NEURA-NEXT:     %10 = memref.load %arg6[%7, %8] : memref<128x64xf32>
// NEURA-NEXT:     %11 = memref.load %arg7[%6, %7] : memref<?x128xf32>
// NEURA-NEXT:     %12 = arith.mulf %9, %10 : f32
// NEURA-NEXT:     %13 = arith.addf %11, %12 : f32
// NEURA-NEXT:     memref.store %13, %arg7[%6, %7] : memref<?x128xf32>
// NEURA-NEXT:     neura.yield
// NEURA-NEXT:   }
// NEURA-NEXT:   taskflow.yield
// NEURA-NEXT: }
