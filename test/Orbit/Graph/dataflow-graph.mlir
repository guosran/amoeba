// RUN: mlir-amoeba-opt %s --dump-taskflow-dataflow-graph -o /dev/null 2>%t
// RUN: FileCheck %s --input-file=%t

// External declarations must be skipped without failing the pass.
func.func private @external_helper(memref<4xi32>)
// CHECK-NOT: dataflow_graph @external_helper

// Tests channel skipping, fanout, duplicate operand edges, and WAR buffer
// ordering across read/write tasks using ins/outs Taskflow semantics.
func.func @fanout(%seed: i32, %buffer: memref<4xi32>) -> i32 {
  %a = taskflow.task @Task_0 ins(%seed : i32) : (i32) -> (i32) {
  ^bb0(%x: i32):
    taskflow.yield %x : i32
  }
  %forward = taskflow.channel %a : i32 -> i32
  %b = taskflow.task @Task_1 ins(%forward, %a : i32, i32) : (i32, i32) -> (i32) {
  ^bb0(%x: i32, %y: i32):
    %sum = arith.addi %x, %y : i32
    taskflow.yield %sum : i32
  }
  %c = taskflow.task @Task_2 ins(%a : i32) : (i32) -> (i32) {
  ^bb0(%x: i32):
    taskflow.yield %x : i32
  }
  taskflow.task @Task_3 ins(%buffer : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%in: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_4 outs(%buffer : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%out: memref<4xi32>):
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : i32
    memref.store %one, %out[%zero] : memref<4xi32>
    taskflow.yield
  }
  return %b : i32
}
// CHECK-LABEL: dataflow_graph @fanout
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   task 3: @Task_3
// CHECK-NEXT:   task 4: @Task_4
// CHECK-NEXT:   data 0: type=i32 bytes=4 producer=0
// CHECK-NEXT:   data 1: type=i32 bytes=4 producer=1
// CHECK-NEXT:   data 2: type=i32 bytes=4 producer=2
// CHECK-NEXT:   data 3: type=i32 bytes=4 producer=external
// CHECK-NEXT:   data 4: type=memref<4xi32> bytes=16 producer=external buffer=arg1
// CHECK-NEXT:   data 5: type=memref<4xi32> bytes=16 producer=4 buffer=arg1
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=3 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 2: producer=0 -> consumer=1 operand=1 data=0 carries_data=1
// CHECK-NEXT:   comm 3: producer=0 -> consumer=2 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 4: producer=external -> consumer=3 operand=0 data=4 carries_data=1
// CHECK-NEXT:   comm 5: producer=3 -> consumer=4 operand=0 data=4 carries_data=0

// Tests pre-bufferized whole-tensor Data object byte size (2 * 3 * 4 = 24 bytes)
// and tensor producer -> consumer SSA edge.
func.func @whole_tensor(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %mid = taskflow.task @Task_0 ins(%input : tensor<2x3xf32>)
      : (tensor<2x3xf32>) -> (tensor<2x3xf32>) {
  ^bb0(%x: tensor<2x3xf32>):
    taskflow.yield %x : tensor<2x3xf32>
  }
  %result = taskflow.task @Task_1 ins(%mid : tensor<2x3xf32>)
      : (tensor<2x3xf32>) -> (tensor<2x3xf32>) {
  ^bb0(%y: tensor<2x3xf32>):
    taskflow.yield %y : tensor<2x3xf32>
  }
  return %result : tensor<2x3xf32>
}
// CHECK-LABEL: dataflow_graph @whole_tensor
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   data 0: type=tensor<2x3xf32> bytes=24 producer=0
// CHECK-NEXT:   data 1: type=tensor<2x3xf32> bytes=24 producer=1
// CHECK-NEXT:   data 2: type=tensor<2x3xf32> bytes=24 producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=2 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=0 carries_data=1

// Tests dynamic tensor shape reports unknown static byte size.
func.func @dynamic_tensor(%input: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %result = taskflow.task @Task_0 ins(%input : tensor<?x3xf32>)
      : (tensor<?x3xf32>) -> (tensor<?x3xf32>) {
  ^bb0(%x: tensor<?x3xf32>):
    taskflow.yield %x : tensor<?x3xf32>
  }
  return %result : tensor<?x3xf32>
}
// CHECK-LABEL: dataflow_graph @dynamic_tensor
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   data 0: type=tensor<?x3xf32> bytes=unknown producer=0
// CHECK-NEXT:   data 1: type=tensor<?x3xf32> bytes=unknown producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=1 carries_data=1

// Tests post-bufferized local `memref.alloc` RAW dataflow (`outs` -> `ins`)
// and WAW ordering-only dependency (`outs` -> `outs`).
func.func @buffer_raw_waw_and_alloc(%in: memref<4xi32>, %out: memref<4xi32>) {
  %buf = memref.alloc() : memref<4xi32>
  taskflow.task @Task_0 ins(%in : memref<4xi32>) outs(%buf : memref<4xi32>)
      : (memref<4xi32>, memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>, %dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_1 ins(%buf : memref<4xi32>) outs(%out : memref<4xi32>)
      : (memref<4xi32>, memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>, %dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_2 outs(%out : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @buffer_raw_waw_and_alloc
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   data 0: type=memref<4xi32> bytes=16 producer=external buffer=arg0
// CHECK-NEXT:   data 1: type=memref<4xi32> bytes=16 producer=0 buffer=memref.alloc
// CHECK-NEXT:   data 2: type=memref<4xi32> bytes=16 producer=1 buffer=arg1
// CHECK-NEXT:   data 3: type=memref<4xi32> bytes=16 producer=2 buffer=arg1
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=1 carries_data=1
// CHECK-NEXT:   comm 2: producer=1 -> consumer=2 operand=0 data=2 carries_data=0

// Tests `memref.subview` (ViewLikeOpInterface) and `memref.cast` peeling so
// RAW and WAR dependencies resolve back to the same base buffer.
func.func @subview_and_cast_aliasing(%buf: memref<8xi32>) {
  %sub = memref.subview %buf[0] [4] [1] : memref<8xi32> to memref<4xi32>
  %dyn = memref.cast %buf : memref<8xi32> to memref<?xi32>
  taskflow.task @Task_0 outs(%sub : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_1 ins(%dyn : memref<?xi32>) : (memref<?xi32>) -> () {
  ^bb0(%src: memref<?xi32>):
    taskflow.yield
  }
  taskflow.task @Task_2 outs(%buf : memref<8xi32>) : (memref<8xi32>) -> () {
  ^bb0(%dst: memref<8xi32>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @subview_and_cast_aliasing
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   data 0: type=memref<4xi32> bytes=16 producer=0 buffer=arg0
// CHECK-NEXT:   data 1: type=memref<8xi32> bytes=32 producer=2 buffer=arg0
// CHECK-NEXT:   comm 0: producer=0 -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 1: producer=1 -> consumer=2 operand=0 data=0 carries_data=0

// Tests aliasing across distinct `memref.get_global` handles to the same symbol
// (RAW, WAR, and WAW ordering preserved).
memref.global @shared_weights : memref<4xi32> = dense<0>
func.func @get_global_aliasing() {
  %g0 = memref.get_global @shared_weights : memref<4xi32>
  %g1 = memref.get_global @shared_weights : memref<4xi32>
  %g2 = memref.get_global @shared_weights : memref<4xi32>
  %g3 = memref.get_global @shared_weights : memref<4xi32>
  taskflow.task @Task_0 outs(%g0 : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_1 ins(%g1 : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_2 outs(%g2 : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_3 outs(%g3 : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @get_global_aliasing
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   task 3: @Task_3
// CHECK-NEXT:   data 0: type=memref<4xi32> bytes=16 producer=0 buffer=memref.get_global
// CHECK-NEXT:   data 1: type=memref<4xi32> bytes=16 producer=2 buffer=memref.get_global
// CHECK-NEXT:   data 2: type=memref<4xi32> bytes=16 producer=3 buffer=memref.get_global
// CHECK-NEXT:   comm 0: producer=0 -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 1: producer=1 -> consumer=2 operand=0 data=0 carries_data=0
// CHECK-NEXT:   comm 2: producer=2 -> consumer=3 operand=0 data=1 carries_data=0

// Tests multi-reader WAR deduplication and same-task ins+outs self-dep
// suppression.
func.func @war_dedup_and_self_dep(%buf: memref<4xi32>) {
  taskflow.task @Task_0 ins(%buf, %buf : memref<4xi32>, memref<4xi32>)
      : (memref<4xi32>, memref<4xi32>) -> () {
  ^bb0(%in0: memref<4xi32>, %in1: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_1 ins(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%in0: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_2 outs(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%dst: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_3 ins(%buf : memref<4xi32>) outs(%buf : memref<4xi32>)
      : (memref<4xi32>, memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>, %dst: memref<4xi32>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @war_dedup_and_self_dep
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   task 3: @Task_3
// CHECK-NEXT:   data 0: type=memref<4xi32> bytes=16 producer=external buffer=arg0
// CHECK-NEXT:   data 1: type=memref<4xi32> bytes=16 producer=2 buffer=arg0
// CHECK-NEXT:   data 2: type=memref<4xi32> bytes=16 producer=3 buffer=arg0
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 1: producer=external -> consumer=0 operand=1 data=0 carries_data=1
// CHECK-NEXT:   comm 2: producer=external -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 3: producer=0 -> consumer=2 operand=0 data=0 carries_data=0
// CHECK-NEXT:   comm 4: producer=1 -> consumer=2 operand=0 data=0 carries_data=0
// CHECK-NEXT:   comm 5: producer=2 -> consumer=3 operand=0 data=1 carries_data=1
// CHECK-NOT:    producer=3 -> consumer=3

// Tests packed sub-byte (`i1`, `tensor<10xi1>`) and non-numeric (`index`)
// byte-size calculations.
func.func @subbyte_and_index_types(%flag: i1, %mask: tensor<10xi1>,
                                     %idx: index) -> (i1, tensor<10xi1>, index) {
  %r0, %r1, %r2 = taskflow.task @Task_0
      ins(%flag, %mask, %idx : i1, tensor<10xi1>, index)
      : (i1, tensor<10xi1>, index) -> (i1, tensor<10xi1>, index) {
  ^bb0(%f: i1, %m: tensor<10xi1>, %k: index):
    taskflow.yield %f, %m, %k : i1, tensor<10xi1>, index
  }
  return %r0, %r1, %r2 : i1, tensor<10xi1>, index
}
// CHECK-LABEL: dataflow_graph @subbyte_and_index_types
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   data 0: type=i1 bytes=1 producer=0
// CHECK-NEXT:   data 1: type=tensor<10xi1> bytes=2 producer=0
// CHECK-NEXT:   data 2: type=index bytes=unknown producer=0
// CHECK-NEXT:   data 3: type=i1 bytes=1 producer=external
// CHECK-NEXT:   data 4: type=tensor<10xi1> bytes=2 producer=external
// CHECK-NEXT:   data 5: type=index bytes=unknown producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=3 carries_data=1
// CHECK-NEXT:   comm 1: producer=external -> consumer=0 operand=1 data=4 carries_data=1
// CHECK-NEXT:   comm 2: producer=external -> consumer=0 operand=2 data=5 carries_data=1

// Tests `taskflow.channel` streaming metadata (`streaming_tiled`,
// `stream_depth` including valid wide i128 integer, `tile_shape`) and
// `taskflow.online_reduction_axes` capture.
func.func @streaming_channel_and_online_reduction(
    %input: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %mid = taskflow.task @Task_0 ins(%input : tensor<16x16xf32>)
      {taskflow.online_reduction_axes = array<i64: 1, 2>}
      : (tensor<16x16xf32>) -> (tensor<16x16xf32>) {
  ^bb0(%x: tensor<16x16xf32>):
    taskflow.yield %x : tensor<16x16xf32>
  }
  %ch0 = taskflow.channel %mid {
    taskflow.streaming_tiled = true,
    taskflow.stream_depth = 2 : i64,
    taskflow.tile_shape = array<i64: 8, 8>
  } : tensor<16x16xf32> -> tensor<16x16xf32>
  %mid2 = taskflow.task @Task_1 ins(%ch0 : tensor<16x16xf32>)
      : (tensor<16x16xf32>) -> (tensor<16x16xf32>) {
  ^bb0(%x: tensor<16x16xf32>):
    taskflow.yield %x : tensor<16x16xf32>
  }
  %ch1 = taskflow.channel %mid2 {
    taskflow.streaming_tiled = true,
    taskflow.stream_depth = 4 : i128,
    taskflow.tile_shape = array<i64: 4, 8>
  } : tensor<16x16xf32> -> tensor<16x16xf32>
  %out = taskflow.task @Task_2 ins(%ch1 : tensor<16x16xf32>)
      : (tensor<16x16xf32>) -> (tensor<16x16xf32>) {
  ^bb0(%x: tensor<16x16xf32>):
    taskflow.yield %x : tensor<16x16xf32>
  }
  return %out : tensor<16x16xf32>
}
// CHECK-LABEL: dataflow_graph @streaming_channel_and_online_reduction
// CHECK-NEXT:   task 0: @Task_0 online_reduction_axes=[1,2]
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   data 0: type=tensor<16x16xf32> bytes=1024 producer=0
// CHECK-NEXT:   data 1: type=tensor<16x16xf32> bytes=1024 producer=1
// CHECK-NEXT:   data 2: type=tensor<16x16xf32> bytes=1024 producer=2
// CHECK-NEXT:   data 3: type=tensor<16x16xf32> bytes=1024 producer=external
// CHECK-NEXT:   comm 0: producer=external -> consumer=0 operand=0 data=3 carries_data=1
// CHECK-NEXT:   comm 1: producer=0 -> consumer=1 operand=0 data=0 carries_data=1 streaming_tiled=1 stream_depth=2 tile_shape=[8,8]
// CHECK-NEXT:   comm 2: producer=1 -> consumer=2 operand=0 data=1 carries_data=1 streaming_tiled=1 stream_depth=4 tile_shape=[4,8]

// Tests `memref.memory_space_cast` peeling in `resolveBuffer` so RAW and WAR
// dependencies resolve back to the underlying base buffer.
func.func @memory_space_cast_aliasing(%buf: memref<4xi32>) {
  %cast = memref.memory_space_cast %buf : memref<4xi32> to memref<4xi32, 1>
  taskflow.task @Task_0 outs(%cast : memref<4xi32, 1>) : (memref<4xi32, 1>) -> () {
  ^bb0(%dst: memref<4xi32, 1>):
    taskflow.yield
  }
  taskflow.task @Task_1 ins(%buf : memref<4xi32>) : (memref<4xi32>) -> () {
  ^bb0(%src: memref<4xi32>):
    taskflow.yield
  }
  taskflow.task @Task_2 outs(%cast : memref<4xi32, 1>) : (memref<4xi32, 1>) -> () {
  ^bb0(%dst: memref<4xi32, 1>):
    taskflow.yield
  }
  return
}
// CHECK-LABEL: dataflow_graph @memory_space_cast_aliasing
// CHECK-NEXT:   task 0: @Task_0
// CHECK-NEXT:   task 1: @Task_1
// CHECK-NEXT:   task 2: @Task_2
// CHECK-NEXT:   data 0: type=memref<4xi32, 1> bytes=16 producer=0 buffer=arg0
// CHECK-NEXT:   data 1: type=memref<4xi32, 1> bytes=16 producer=2 buffer=arg0
// CHECK-NEXT:   comm 0: producer=0 -> consumer=1 operand=0 data=0 carries_data=1
// CHECK-NEXT:   comm 1: producer=1 -> consumer=2 operand=0 data=0 carries_data=0
