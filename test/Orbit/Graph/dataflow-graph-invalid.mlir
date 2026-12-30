// RUN: mlir-amoeba-opt %s --dump-taskflow-dataflow-graph --split-input-file --verify-diagnostics

// 1. Multi-block function is rejected fail-closed.
// expected-error @+1 {{dataflow graph requires one defined function block}}
func.func @multi_block(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  return
^bb2:
  return
}

// -----

// 2. Nested `taskflow.task` is rejected fail-closed.
// expected-error @+1 {{nested tasks are not supported in DataflowGraph}}
func.func @nested_task(%x: i32) -> i32 {
  %out = taskflow.task @Outer ins(%x : i32) : (i32) -> (i32) {
  ^bb0(%in: i32):
    %inner = taskflow.task @Inner ins(%in : i32) : (i32) -> (i32) {
    ^bb0(%y: i32):
      taskflow.yield %y : i32
    }
    taskflow.yield %inner : i32
  }
  return %out : i32
}

// -----

// 3. Intervening non-task compute op consuming a task SSA result is rejected.
// expected-error @+1 {{intervening non-task op 'arith.addi' consumes a task result in DataflowGraph}}
func.func @intervening_compute(%seed: i32) -> i32 {
  %a = taskflow.task @Task_0 ins(%seed : i32) : (i32) -> (i32) {
  ^bb0(%x: i32):
    taskflow.yield %x : i32
  }
  %one = arith.constant 1 : i32
  %hidden = arith.addi %a, %one : i32
  %b = taskflow.task @Task_1 ins(%hidden : i32) : (i32) -> (i32) {
  ^bb0(%x: i32):
    taskflow.yield %x : i32
  }
  return %b : i32
}

// -----

// 4. Intervening side-effecting `memref.store` between tasks is rejected.
// expected-error @+1 {{unsupported side-effecting non-task op 'memref.store' in DataflowGraph}}
func.func @intervening_store(%buf: memref<4xi32>) {
  taskflow.task @Task_0 outs(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  memref.store %c1, %buf[%c0] : memref<4xi32>
  taskflow.task @Task_1 ins(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>):
    taskflow.yield
  }
  return
}

// -----

// 5. Intervening side-effecting `func.call` between tasks is rejected.
func.func private @side_effect(memref<4xi32>)
// expected-error @+1 {{unsupported side-effecting non-task op 'func.call' in DataflowGraph}}
func.func @intervening_call(%buf: memref<4xi32>) {
  taskflow.task @Task_0 outs(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  func.call @side_effect(%buf) : (memref<4xi32>) -> ()
  taskflow.task @Task_1 ins(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>):
    taskflow.yield
  }
  return
}

// -----

// 6. `memref.alloc` consuming a task index result is rejected fail-closed.
// expected-error @+1 {{intervening non-task op 'memref.alloc' consumes a task result in DataflowGraph}}
func.func @alloc_consumes_task_result(%seed: index) {
  %sz = taskflow.task @Task_0 ins(%seed : index) : (index) -> (index) {
  ^bb0(%x: index):
    taskflow.yield %x : index
  }
  %buf = memref.alloc(%sz) : memref<?xi32>
  taskflow.task @Task_1 ins(%buf : memref<?xi32>) : (memref<?xi32>) -> () {
  ^bb0(%in: memref<?xi32>):
    taskflow.yield
  }
  return
}

// -----

// 7. `memref.subview` consuming a task index offset is rejected fail-closed.
// expected-error @+1 {{intervening non-task op 'memref.subview' consumes a task result in DataflowGraph}}
func.func @subview_consumes_task_result(%buf: memref<8xi32>, %seed: index) {
  %off = taskflow.task @Task_0 ins(%seed : index) : (index) -> (index) {
  ^bb0(%x: index):
    taskflow.yield %x : index
  }
  %sub = memref.subview %buf[%off] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1], offset: ?>>
  taskflow.task @Task_1 ins(%sub : memref<4xi32, strided<[1], offset: ?>>)
      : (memref<4xi32, strided<[1], offset: ?>>) -> () {
  ^bb0(%in: memref<4xi32, strided<[1], offset: ?>>):
    taskflow.yield
  }
  return
}

// -----

// 8. Wide >64-bit `taskflow.stream_depth` exceeding uint32_t is rejected safely
// without crashing `APInt` extraction.
// expected-error @+1 {{invalid taskflow.stream_depth on taskflow.channel (expected integer in [1, 4294967295])}}
func.func @wide_stream_depth(%input: tensor<4xf32>) -> tensor<4xf32> {
  %mid = taskflow.task @Task_0 ins(%input : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%x: tensor<4xf32>):
    taskflow.yield %x : tensor<4xf32>
  }
  %ch = taskflow.channel %mid {
    taskflow.streaming_tiled = true,
    taskflow.stream_depth = 18446744073709551616 : i128
  } : tensor<4xf32> -> tensor<4xf32>
  %out = taskflow.task @Task_1 ins(%ch : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%x: tensor<4xf32>):
    taskflow.yield %x : tensor<4xf32>
  }
  return %out : tensor<4xf32>
}

// -----

// 9. Out-of-range `taskflow.stream_depth` (> UINT32_MAX) is rejected instead of
// silently truncating to uint32_t.
// expected-error @+1 {{invalid taskflow.stream_depth on taskflow.channel (expected integer in [1, 4294967295])}}
func.func @overflow_stream_depth(%input: tensor<4xf32>) -> tensor<4xf32> {
  %mid = taskflow.task @Task_0 ins(%input : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%x: tensor<4xf32>):
    taskflow.yield %x : tensor<4xf32>
  }
  %ch = taskflow.channel %mid {
    taskflow.streaming_tiled = true,
    taskflow.stream_depth = 4294967296 : i64
  } : tensor<4xf32> -> tensor<4xf32>
  %out = taskflow.task @Task_1 ins(%ch : tensor<4xf32>)
      : (tensor<4xf32>) -> (tensor<4xf32>) {
  ^bb0(%x: tensor<4xf32>):
    taskflow.yield %x : tensor<4xf32>
  }
  return %out : tensor<4xf32>
}
