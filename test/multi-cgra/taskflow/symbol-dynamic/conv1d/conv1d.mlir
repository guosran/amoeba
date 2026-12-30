// RUN: python3 %S/conv1d_pipeline.py %t.linalg.mlir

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

// TASKFLOW:      taskflow.task @Task_1 ins(%arg0, %0, %alloc : memref<1x1x?xf32>, memref<16x1x3xf32>, memref<1x16x?xf32>) outs(%alloc : memref<1x16x?xf32>) : (memref<1x1x?xf32>, memref<16x1x3xf32>, memref<1x16x?xf32>, memref<1x16x?xf32>) -> () {
// TASKFLOW-NEXT: ^bb0(%arg1: memref<1x1x?xf32>, %arg2: memref<16x1x3xf32>, %arg3: memref<1x16x?xf32>, %arg4: memref<1x16x?xf32>):
// TASKFLOW-NEXT:   %c2_3 = arith.constant 2 : index
// TASKFLOW-NEXT:   %dim_4 = memref.dim %arg4, %c2_3 : memref<1x16x?xf32>
// TASKFLOW-NEXT:   affine.for %arg5 = 0 to 1 {
// TASKFLOW-NEXT:     affine.for %arg6 = 0 to 16 {
// TASKFLOW-NEXT:       affine.for %arg7 = 0 to %dim_4 {
// TASKFLOW-NEXT:         affine.for %arg8 = 0 to 1 {
// TASKFLOW-NEXT:           affine.for %arg9 = 0 to 3 {
// TASKFLOW-NEXT:             %8 = affine.load %arg1[%arg5, %arg8, %arg7 + %arg9] : memref<1x1x?xf32>
// TASKFLOW-NEXT:             %9 = affine.load %arg2[%arg6, %arg8, %arg9] : memref<16x1x3xf32>
// TASKFLOW-NEXT:             %10 = affine.load %arg4[%arg5, %arg6, %arg7] : memref<1x16x?xf32>
// TASKFLOW-NEXT:             %11 = arith.mulf %8, %9 : f32
// TASKFLOW-NEXT:             %12 = arith.addf %10, %11 : f32
// TASKFLOW-NEXT:             affine.store %12, %arg4[%arg5, %arg6, %arg7] : memref<1x16x?xf32>
// TASKFLOW-NEXT:           }
// TASKFLOW-NEXT:         }
// TASKFLOW-NEXT:       }
// TASKFLOW-NEXT:     }
// TASKFLOW-NEXT:   }
// TASKFLOW-NEXT:   taskflow.yield
// TASKFLOW-NEXT: }

// NEURA:      taskflow.task @Task_1 ins(%arg0, %0, %alloc : memref<1x1x?xf32>, memref<16x1x3xf32>, memref<1x16x?xf32>) outs(%alloc : memref<1x16x?xf32>) {dlp_replicable = true, runtime_managable = true} : (memref<1x1x?xf32>, memref<16x1x3xf32>, memref<1x16x?xf32>, memref<1x16x?xf32>) -> () {
// NEURA-NEXT: ^bb0(%arg1: memref<1x1x?xf32>, %arg2: memref<16x1x3xf32>, %arg3: memref<1x16x?xf32>, %arg4: memref<1x16x?xf32>):
// NEURA-NEXT:   %c3 = arith.constant 3 : index
// NEURA-NEXT:   %c16 = arith.constant 16 : index
// NEURA-NEXT:   %c1 = arith.constant 1 : index
// NEURA-NEXT:   %c0 = arith.constant 0 : index
// NEURA-NEXT:   %c2_3 = arith.constant 2 : index
// NEURA-NEXT:   %dim_4 = memref.dim %arg4, %c2_3 : memref<1x16x?xf32>
// NEURA-NEXT:   %8 = taskflow.counter from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// NEURA-NEXT:   %9 = taskflow.counter parent(%8 : index) from %c0 to %c16 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} : index
// NEURA-NEXT:   %10 = taskflow.counter parent(%9 : index) from %c0 to %dim_4 step %c1 attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "relay", counter_id = 2 : i32} : index
// NEURA-NEXT:   %11 = taskflow.counter parent(%10 : index) from %c0 to %c1 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} : index
// NEURA-NEXT:   %12 = taskflow.counter parent(%11 : index) from %c0 to %c3 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 4 : i32} : index
// NEURA-NEXT:   neura.kernel inputs(%arg1, %arg2, %arg4, %dim_4 : memref<1x1x?xf32>, memref<16x1x3xf32>, memref<1x16x?xf32>, index) {
// NEURA-NEXT:   ^bb0(%arg5: memref<1x1x?xf32>, %arg6: memref<16x1x3xf32>, %arg7: memref<1x16x?xf32>, %arg8: index):
// NEURA-NEXT:     %c3_5 = arith.constant 3 : index
// NEURA-NEXT:     %c16_6 = arith.constant 16 : index
// NEURA-NEXT:     %c0_7 = arith.constant 0 : index
// NEURA-NEXT:     %c1_8 = arith.constant 1 : index
// NEURA-NEXT:     %13 = neura.counter from %c0_7 : index to %c1_8 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} -> index
// NEURA-NEXT:     %14 = neura.counter from %c0_7 : index to %c16_6 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 1 : i32} -> index
// NEURA-NEXT:     %15 = neura.counter from %c0_7 : index to %arg8 : index step %c1_8 : index attributes {counter_dynamism = "symbol_bound", counter_hierarchy = "relay", counter_id = 2 : i32} -> index
// NEURA-NEXT:     %16 = neura.counter from %c0_7 : index to %c1_8 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "relay", counter_id = 3 : i32} -> index
// NEURA-NEXT:     %17 = neura.counter from %c0_7 : index to %c3_5 : index step %c1_8 : index attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 4 : i32} -> index
// NEURA-NEXT:     %18 = arith.addi %15, %17 : index
// NEURA-NEXT:     %19 = memref.load %arg5[%13, %16, %18] : memref<1x1x?xf32>
// NEURA-NEXT:     %20 = memref.load %arg6[%14, %16, %17] : memref<16x1x3xf32>
// NEURA-NEXT:     %21 = memref.load %arg7[%13, %14, %15] : memref<1x16x?xf32>
// NEURA-NEXT:     %22 = arith.mulf %19, %20 : f32
// NEURA-NEXT:     %23 = arith.addf %21, %22 : f32
// NEURA-NEXT:     memref.store %23, %arg7[%13, %14, %15] : memref<1x16x?xf32>
// NEURA-NEXT:     neura.yield
// NEURA-NEXT:   }
// NEURA-NEXT:   taskflow.yield
// NEURA-NEXT: }
