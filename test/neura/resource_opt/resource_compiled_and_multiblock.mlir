// RUN: mlir-amoeba-opt %s \
// RUN:   '--resource-aware-task-optimization=estimation-mode=compiled balance-skip-mapper=true' \
// RUN:   --architecture-spec=%S/../../archspec/architecture_with_counter.yaml \
// RUN:   -o %t.skip_true.mlir
// RUN: FileCheck %s --input-file=%t.skip_true.mlir --check-prefixes=COMMON,SKIP-TRUE
// RUN: mlir-amoeba-opt %s \
// RUN:   '--resource-aware-task-optimization=estimation-mode=compiled balance-skip-mapper=false' \
// RUN:   --architecture-spec=%S/../../archspec/architecture_with_counter.yaml \
// RUN:   -o %t.skip_false.mlir
// RUN: FileCheck %s --input-file=%t.skip_false.mlir --check-prefixes=COMMON,SKIP-FALSE

// 1. Compiled mode with balance-skip-mapper=true vs balance-skip-mapper=false:
//    - @MapperBound2D has analytical ResMII=1 on 1x1, while the full Neura
//      mapper produces compiled_ii=2. Both modes must stamp compiled_ii=2
//      (proving balance-skip-mapper=true still runs final mapping in compiled
//      mode rather than stamping analytical estimates).
//    - @FourLaneHeavy has analytical ResMII=2 on 1x1 and ResMII=1 on 1x2, while
//      the full Neura mapper produces II=2 on both 1x1 and 1x2. With
//      balance-skip-mapper=true, analytical probes expand it to 1x2 before
//      final mapping stamps compiled_ii=2; with balance-skip-mapper=false,
//      mapped probes see II=2 on both shapes and reject expanding past 1x1.
// COMMON-LABEL: func.func @compiled_balance_modes(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>, %arg2: memref<8x8xf32>) {
// COMMON-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_3 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_4 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_5 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_6 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    taskflow.task @MapperBound2D ins(%arg0, %arg1 : memref<8x8xf32>, memref<8x8xf32>) outs(%arg2 : memref<8x8xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 4 : i32}, trip_count = 64 : i32} : (memref<8x8xf32>, memref<8x8xf32>, memref<8x8xf32>) -> () {
// COMMON-NEXT:    ^bb0(%arg3: memref<8x8xf32>, %arg4: memref<8x8xf32>, %arg5: memref<8x8xf32>):
// COMMON-NEXT:      %c0 = arith.constant 0 : index
// COMMON-NEXT:      %c8 = arith.constant 8 : index
// COMMON-NEXT:      %c1 = arith.constant 1 : index
// COMMON-NEXT:      %0 = taskflow.counter from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
// COMMON-NEXT:      %1 = taskflow.counter parent(%0 : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
// COMMON-NEXT:      neura.kernel inputs(%arg3, %arg4, %arg5 : memref<8x8xf32>, memref<8x8xf32>, memref<8x8xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// COMMON-NEXT:      ^bb0(%arg6: !neura.data<memref<8x8xf32>, i1>, %arg7: !neura.data<memref<8x8xf32>, i1>, %arg8: !neura.data<memref<8x8xf32>, i1>):
// COMMON-NEXT:        %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// COMMON-NEXT:        %3 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
// COMMON-NEXT:        %4 = neura.load_indexed [%2, %3 : !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// COMMON-NEXT:        %5 = neura.load_indexed [%2, %3 : !neura.data<index, i1>, !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// COMMON-NEXT:        %6 = "neura.fmul"(%4, %5) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        neura.store_indexed %6 to [%2, %3 : !neura.data<index, i1>, !neura.data<index, i1>]  {rhs_value = "%input2"} : !neura.data<f32, i1>
// COMMON-NEXT:        neura.yield {yield_type = "void"}
// COMMON-NEXT:      }
// COMMON-NEXT:      taskflow.yield
// COMMON-NEXT:    }
// SKIP-TRUE-NEXT: taskflow.task @FourLaneHeavy ins(%alloc, %alloc_0, %alloc_1, %alloc_2 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) outs(%alloc_3, %alloc_4, %alloc_5, %alloc_6 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) {cgra_count = 2 : i32, cgra_shape = "1x2", compiled_ii = 2 : i32, profile_info = {duration = 5 : i32}, trip_count = 256 : i32} : (memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) -> () {
// SKIP-FALSE-NEXT: taskflow.task @FourLaneHeavy ins(%alloc, %alloc_0, %alloc_1, %alloc_2 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) outs(%alloc_3, %alloc_4, %alloc_5, %alloc_6 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 5 : i32}, trip_count = 256 : i32} : (memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) -> () {
// COMMON-NEXT:    ^bb0(%arg3: memref<256xf32>, %arg4: memref<256xf32>, %arg5: memref<256xf32>, %arg6: memref<256xf32>, %arg7: memref<256xf32>, %arg8: memref<256xf32>, %arg9: memref<256xf32>, %arg10: memref<256xf32>):
// COMMON-NEXT:      %c0 = arith.constant 0 : index
// COMMON-NEXT:      %c256 = arith.constant 256 : index
// COMMON-NEXT:      %c1 = arith.constant 1 : index
// COMMON-NEXT:      %0 = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// COMMON-NEXT:      neura.kernel inputs(%arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// COMMON-NEXT:      ^bb0(%arg11: !neura.data<memref<256xf32>, i1>, %arg12: !neura.data<memref<256xf32>, i1>, %arg13: !neura.data<memref<256xf32>, i1>, %arg14: !neura.data<memref<256xf32>, i1>, %arg15: !neura.data<memref<256xf32>, i1>, %arg16: !neura.data<memref<256xf32>, i1>, %arg17: !neura.data<memref<256xf32>, i1>, %arg18: !neura.data<memref<256xf32>, i1>):
// COMMON-NEXT:        %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// COMMON-NEXT:        %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// COMMON-NEXT:        %3 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// COMMON-NEXT:        %4 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// COMMON-NEXT:        %5 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input2"} : !neura.data<f32, i1>
// COMMON-NEXT:        %6 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input3"} : !neura.data<f32, i1>
// COMMON-NEXT:        %7 = "neura.fadd"(%3) {rhs_value = 1.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %8 = "neura.fadd"(%4) {rhs_value = 2.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %9 = "neura.fadd"(%5) {rhs_value = 3.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %10 = "neura.fadd"(%6) {rhs_value = 4.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %11 = "neura.fmul"(%7) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %12 = "neura.fmul"(%8) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %13 = "neura.fmul"(%9) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        %14 = "neura.fmul"(%10) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:        neura.store_indexed %11 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input4"} : !neura.data<f32, i1>
// COMMON-NEXT:        neura.store_indexed %12 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input5"} : !neura.data<f32, i1>
// COMMON-NEXT:        neura.store_indexed %13 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input6"} : !neura.data<f32, i1>
// COMMON-NEXT:        neura.store_indexed %14 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input7"} : !neura.data<f32, i1>
// COMMON-NEXT:        neura.yield {yield_type = "void"}
// COMMON-NEXT:      }
// COMMON-NEXT:      taskflow.yield
// COMMON-NEXT:    }
// COMMON-NEXT:    return
// COMMON-NEXT:  }
func.func @compiled_balance_modes(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>, %arg2: memref<8x8xf32>) {
  %in0 = memref.alloc() : memref<256xf32>
  %in1 = memref.alloc() : memref<256xf32>
  %in2 = memref.alloc() : memref<256xf32>
  %in3 = memref.alloc() : memref<256xf32>
  %out0 = memref.alloc() : memref<256xf32>
  %out1 = memref.alloc() : memref<256xf32>
  %out2 = memref.alloc() : memref<256xf32>
  %out3 = memref.alloc() : memref<256xf32>
  taskflow.task @MapperBound2D ins(%arg0, %arg1 : memref<8x8xf32>, memref<8x8xf32>) outs(%arg2 : memref<8x8xf32>) : (memref<8x8xf32>, memref<8x8xf32>, memref<8x8xf32>) -> () {
  ^bb0(%a: memref<8x8xf32>, %b: memref<8x8xf32>, %c: memref<8x8xf32>):
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %r = taskflow.counter from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32} : index
    %l = taskflow.counter parent(%r : index) from %c0 to %c8 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32} : index
    neura.kernel inputs(%a, %b, %c : memref<8x8xf32>, memref<8x8xf32>, memref<8x8xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k0: !neura.data<memref<8x8xf32>, i1>, %k1: !neura.data<memref<8x8xf32>, i1>, %k2: !neura.data<memref<8x8xf32>, i1>):
      %c_r = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "root", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
      %c_l = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 8 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%c_r, %c_l : !neura.data<index, i1>, !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = neura.load_indexed [%c_r, %c_l : !neura.data<index, i1>, !neura.data<index, i1>] {lhs_value = "%input1"} : !neura.data<f32, i1>
      %m = "neura.fmul"(%v0, %v1) : (!neura.data<f32, i1>, !neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %m to [%c_r, %c_l : !neura.data<index, i1>, !neura.data<index, i1>] {rhs_value = "%input2"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  taskflow.task @FourLaneHeavy ins(%in0, %in1, %in2, %in3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) outs(%out0, %out1, %out2, %out3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) : (memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) -> () {
  ^bb0(%a0: memref<256xf32>, %a1: memref<256xf32>, %a2: memref<256xf32>, %a3: memref<256xf32>, %b0: memref<256xf32>, %b1: memref<256xf32>, %b2: memref<256xf32>, %b3: memref<256xf32>):
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %idx = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
    neura.kernel inputs(%a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
    ^bb0(%k0: !neura.data<memref<256xf32>, i1>, %k1: !neura.data<memref<256xf32>, i1>, %k2: !neura.data<memref<256xf32>, i1>, %k3: !neura.data<memref<256xf32>, i1>, %k4: !neura.data<memref<256xf32>, i1>, %k5: !neura.data<memref<256xf32>, i1>, %k6: !neura.data<memref<256xf32>, i1>, %k7: !neura.data<memref<256xf32>, i1>):
      %cnt0 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
      %cnt1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
      %v0 = neura.load_indexed [%cnt0 : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
      %v1 = neura.load_indexed [%cnt0 : !neura.data<index, i1>] {lhs_value = "%input1"} : !neura.data<f32, i1>
      %v2 = neura.load_indexed [%cnt1 : !neura.data<index, i1>] {lhs_value = "%input2"} : !neura.data<f32, i1>
      %v3 = neura.load_indexed [%cnt1 : !neura.data<index, i1>] {lhs_value = "%input3"} : !neura.data<f32, i1>
      %p0 = "neura.fadd"(%v0) {rhs_value = 1.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %p1 = "neura.fadd"(%v1) {rhs_value = 2.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %p2 = "neura.fadd"(%v2) {rhs_value = 3.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %p3 = "neura.fadd"(%v3) {rhs_value = 4.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %q0 = "neura.fmul"(%p0) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %q1 = "neura.fmul"(%p1) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %q2 = "neura.fmul"(%p2) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      %q3 = "neura.fmul"(%p3) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
      neura.store_indexed %q0 to [%cnt0 : !neura.data<index, i1>] {rhs_value = "%input4"} : !neura.data<f32, i1>
      neura.store_indexed %q1 to [%cnt0 : !neura.data<index, i1>] {rhs_value = "%input5"} : !neura.data<f32, i1>
      neura.store_indexed %q2 to [%cnt1 : !neura.data<index, i1>] {rhs_value = "%input6"} : !neura.data<f32, i1>
      neura.store_indexed %q3 to [%cnt1 : !neura.data<index, i1>] {rhs_value = "%input7"} : !neura.data<f32, i1>
      neura.yield {yield_type = "void"}
    }
    taskflow.yield
  }
  return
}

// 2. Multi-block task graph (TaskDependencyGraph::spans_multiple_blocks == true):
//    Even with balance-skip-mapper=true (where @FourLaneHeavy expands to 1x2 in
//    a single block above), placing @ThenHeavy and @ElseLight across scf.if
//    branches skips spatial expansion cleanly (both remain 1x1) while still
//    running compiled baseline profiling on each task.
// COMMON-LABEL: func.func @multiblock_skips_spatial_expansion(%arg0: i1) {
// COMMON-NEXT:    %alloc = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_0 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_1 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_2 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_3 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_4 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_5 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    %alloc_6 = memref.alloc() : memref<256xf32>
// COMMON-NEXT:    scf.if %arg0 {
// COMMON-NEXT:      taskflow.task @ThenHeavy ins(%alloc, %alloc_0, %alloc_1, %alloc_2 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) outs(%alloc_3, %alloc_4, %alloc_5, %alloc_6 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 2 : i32, profile_info = {duration = 5 : i32}, trip_count = 256 : i32} : (memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) -> () {
// COMMON-NEXT:      ^bb0(%arg1: memref<256xf32>, %arg2: memref<256xf32>, %arg3: memref<256xf32>, %arg4: memref<256xf32>, %arg5: memref<256xf32>, %arg6: memref<256xf32>, %arg7: memref<256xf32>, %arg8: memref<256xf32>):
// COMMON-NEXT:        %c0 = arith.constant 0 : index
// COMMON-NEXT:        %c256 = arith.constant 256 : index
// COMMON-NEXT:        %c1 = arith.constant 1 : index
// COMMON-NEXT:        %0 = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// COMMON-NEXT:        neura.kernel inputs(%arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// COMMON-NEXT:        ^bb0(%arg9: !neura.data<memref<256xf32>, i1>, %arg10: !neura.data<memref<256xf32>, i1>, %arg11: !neura.data<memref<256xf32>, i1>, %arg12: !neura.data<memref<256xf32>, i1>, %arg13: !neura.data<memref<256xf32>, i1>, %arg14: !neura.data<memref<256xf32>, i1>, %arg15: !neura.data<memref<256xf32>, i1>, %arg16: !neura.data<memref<256xf32>, i1>):
// COMMON-NEXT:          %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// COMMON-NEXT:          %2 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// COMMON-NEXT:          %3 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// COMMON-NEXT:          %4 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input1"} : !neura.data<f32, i1>
// COMMON-NEXT:          %5 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input2"} : !neura.data<f32, i1>
// COMMON-NEXT:          %6 = neura.load_indexed [%2 : !neura.data<index, i1>]  {lhs_value = "%input3"} : !neura.data<f32, i1>
// COMMON-NEXT:          %7 = "neura.fadd"(%3) {rhs_value = 1.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %8 = "neura.fadd"(%4) {rhs_value = 2.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %9 = "neura.fadd"(%5) {rhs_value = 3.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %10 = "neura.fadd"(%6) {rhs_value = 4.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %11 = "neura.fmul"(%7) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %12 = "neura.fmul"(%8) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %13 = "neura.fmul"(%9) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          %14 = "neura.fmul"(%10) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          neura.store_indexed %11 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input4"} : !neura.data<f32, i1>
// COMMON-NEXT:          neura.store_indexed %12 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input5"} : !neura.data<f32, i1>
// COMMON-NEXT:          neura.store_indexed %13 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input6"} : !neura.data<f32, i1>
// COMMON-NEXT:          neura.store_indexed %14 to [%2 : !neura.data<index, i1>]  {rhs_value = "%input7"} : !neura.data<f32, i1>
// COMMON-NEXT:          neura.yield {yield_type = "void"}
// COMMON-NEXT:        }
// COMMON-NEXT:        taskflow.yield
// COMMON-NEXT:      }
// COMMON-NEXT:    } else {
// COMMON-NEXT:      taskflow.task @ElseLight ins(%alloc : memref<256xf32>) outs(%alloc_3 : memref<256xf32>) {cgra_count = 1 : i32, cgra_shape = "1x1", compiled_ii = 1 : i32, profile_info = {duration = 4 : i32}, trip_count = 256 : i32} : (memref<256xf32>, memref<256xf32>) -> () {
// COMMON-NEXT:      ^bb0(%arg1: memref<256xf32>, %arg2: memref<256xf32>):
// COMMON-NEXT:        %c0 = arith.constant 0 : index
// COMMON-NEXT:        %c256 = arith.constant 256 : index
// COMMON-NEXT:        %c1 = arith.constant 1 : index
// COMMON-NEXT:        %0 = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
// COMMON-NEXT:        neura.kernel inputs(%arg1, %arg2 : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
// COMMON-NEXT:        ^bb0(%arg3: !neura.data<memref<256xf32>, i1>, %arg4: !neura.data<memref<256xf32>, i1>):
// COMMON-NEXT:          %1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
// COMMON-NEXT:          %2 = neura.load_indexed [%1 : !neura.data<index, i1>]  {lhs_value = "%input0"} : !neura.data<f32, i1>
// COMMON-NEXT:          %3 = "neura.fadd"(%2) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
// COMMON-NEXT:          neura.store_indexed %3 to [%1 : !neura.data<index, i1>]  {rhs_value = "%input1"} : !neura.data<f32, i1>
// COMMON-NEXT:          neura.yield {yield_type = "void"}
// COMMON-NEXT:        }
// COMMON-NEXT:        taskflow.yield
// COMMON-NEXT:      }
// COMMON-NEXT:    }
// COMMON-NEXT:    return
// COMMON-NEXT:  }
func.func @multiblock_skips_spatial_expansion(%cond: i1) {
  %in0 = memref.alloc() : memref<256xf32>
  %in1 = memref.alloc() : memref<256xf32>
  %in2 = memref.alloc() : memref<256xf32>
  %in3 = memref.alloc() : memref<256xf32>
  %out0 = memref.alloc() : memref<256xf32>
  %out1 = memref.alloc() : memref<256xf32>
  %out2 = memref.alloc() : memref<256xf32>
  %out3 = memref.alloc() : memref<256xf32>
  scf.if %cond {
    taskflow.task @ThenHeavy ins(%in0, %in1, %in2, %in3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) outs(%out0, %out1, %out2, %out3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) : (memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) -> () {
    ^bb0(%a0: memref<256xf32>, %a1: memref<256xf32>, %a2: memref<256xf32>, %a3: memref<256xf32>, %b0: memref<256xf32>, %b1: memref<256xf32>, %b2: memref<256xf32>, %b3: memref<256xf32>):
      %c0 = arith.constant 0 : index
      %c256 = arith.constant 256 : index
      %c1 = arith.constant 1 : index
      %idx = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3 : memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%k0: !neura.data<memref<256xf32>, i1>, %k1: !neura.data<memref<256xf32>, i1>, %k2: !neura.data<memref<256xf32>, i1>, %k3: !neura.data<memref<256xf32>, i1>, %k4: !neura.data<memref<256xf32>, i1>, %k5: !neura.data<memref<256xf32>, i1>, %k6: !neura.data<memref<256xf32>, i1>, %k7: !neura.data<memref<256xf32>, i1>):
        %cnt0 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
        %cnt1 = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 1 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
        %v0 = neura.load_indexed [%cnt0 : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        %v1 = neura.load_indexed [%cnt0 : !neura.data<index, i1>] {lhs_value = "%input1"} : !neura.data<f32, i1>
        %v2 = neura.load_indexed [%cnt1 : !neura.data<index, i1>] {lhs_value = "%input2"} : !neura.data<f32, i1>
        %v3 = neura.load_indexed [%cnt1 : !neura.data<index, i1>] {lhs_value = "%input3"} : !neura.data<f32, i1>
        %p0 = "neura.fadd"(%v0) {rhs_value = 1.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %p1 = "neura.fadd"(%v1) {rhs_value = 2.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %p2 = "neura.fadd"(%v2) {rhs_value = 3.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %p3 = "neura.fadd"(%v3) {rhs_value = 4.000000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %q0 = "neura.fmul"(%p0) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %q1 = "neura.fmul"(%p1) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %q2 = "neura.fmul"(%p2) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        %q3 = "neura.fmul"(%p3) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        neura.store_indexed %q0 to [%cnt0 : !neura.data<index, i1>] {rhs_value = "%input4"} : !neura.data<f32, i1>
        neura.store_indexed %q1 to [%cnt0 : !neura.data<index, i1>] {rhs_value = "%input5"} : !neura.data<f32, i1>
        neura.store_indexed %q2 to [%cnt1 : !neura.data<index, i1>] {rhs_value = "%input6"} : !neura.data<f32, i1>
        neura.store_indexed %q3 to [%cnt1 : !neura.data<index, i1>] {rhs_value = "%input7"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
  } else {
    taskflow.task @ElseLight ins(%in0 : memref<256xf32>) outs(%out0 : memref<256xf32>) : (memref<256xf32>, memref<256xf32>) -> () {
    ^bb0(%a: memref<256xf32>, %b: memref<256xf32>):
      %c0 = arith.constant 0 : index
      %c256 = arith.constant 256 : index
      %c1 = arith.constant 1 : index
      %idx = taskflow.counter from %c0 to %c256 step %c1 attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32} : index
      neura.kernel inputs(%a, %b : memref<256xf32>, memref<256xf32>) attributes {accelerator = "neura", dataflow_mode = "predicate"} {
      ^bb0(%k0: !neura.data<memref<256xf32>, i1>, %k1: !neura.data<memref<256xf32>, i1>):
        %cnt = neura.counter attributes {counter_dynamism = "constant_bound", counter_hierarchy = "leaf", counter_id = 0 : i32, lower_bound_value = 0 : index, step_value = 1 : index, upper_bound_value = 256 : index} -> !neura.data<index, i1>
        %v = neura.load_indexed [%cnt : !neura.data<index, i1>] {lhs_value = "%input0"} : !neura.data<f32, i1>
        %s1 = "neura.fadd"(%v) {rhs_value = 1.500000e+00 : f32} : (!neura.data<f32, i1>) -> !neura.data<f32, i1>
        neura.store_indexed %s1 to [%cnt : !neura.data<index, i1>] {rhs_value = "%input1"} : !neura.data<f32, i1>
        neura.yield {yield_type = "void"}
      }
      taskflow.yield
    }
  }
  return
}
