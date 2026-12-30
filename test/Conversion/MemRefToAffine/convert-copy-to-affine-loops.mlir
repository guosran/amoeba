// RUN: mlir-amoeba-opt %s --convert-copy-to-affine-loops -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// (i-a) Leading memref.copy split out of taskflow.task with unused src_arg pruned.
// CHECK-LABEL: func.func @split_leading_copy_prune_src(%arg0: memref<?x8xf32>, %arg1: memref<?x8xf32>) {
// CHECK-NEXT:    taskflow.task @Compute_copy ins(%arg0 : memref<?x8xf32>) outs(%arg1 : memref<?x8xf32>) : (memref<?x8xf32>, memref<?x8xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<?x8xf32>, %arg3: memref<?x8xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %dim = memref.dim %arg2, %c0 : memref<?x8xf32>
// CHECK-NEXT:      affine.for %arg4 = 0 to %dim {
// CHECK-NEXT:        affine.for %arg5 = 0 to 8 {
// CHECK-NEXT:          %0 = affine.load %arg2[%arg4, %arg5] : memref<?x8xf32>
// CHECK-NEXT:          affine.store %0, %arg3[%arg4, %arg5] : memref<?x8xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Compute ins(%arg1 : memref<?x8xf32>) outs(%arg1 : memref<?x8xf32>) : (memref<?x8xf32>, memref<?x8xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<?x8xf32>, %arg3: memref<?x8xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %dim = memref.dim %arg3, %c0 : memref<?x8xf32>
// CHECK-NEXT:      affine.for %arg4 = 0 to %dim {
// CHECK-NEXT:        affine.for %arg5 = 0 to 8 {
// CHECK-NEXT:          %0 = affine.load %arg3[%arg4, %arg5] : memref<?x8xf32>
// CHECK-NEXT:          %1 = arith.addf %0, %0 : f32
// CHECK-NEXT:          affine.store %1, %arg3[%arg4, %arg5] : memref<?x8xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @split_leading_copy_prune_src(%src: memref<?x8xf32>, %dst: memref<?x8xf32>) {
  taskflow.task @Compute ins(%src : memref<?x8xf32>) outs(%dst : memref<?x8xf32>) : (memref<?x8xf32>, memref<?x8xf32>) -> () {
  ^bb0(%in_src: memref<?x8xf32>, %out_dst: memref<?x8xf32>):
    memref.copy %in_src, %out_dst : memref<?x8xf32> to memref<?x8xf32>
    %c0 = arith.constant 0 : index
    %dim = memref.dim %out_dst, %c0 : memref<?x8xf32>
    affine.for %i = 0 to %dim {
      affine.for %j = 0 to 8 {
        %v = affine.load %out_dst[%i, %j] : memref<?x8xf32>
        %r = arith.addf %v, %v : f32
        affine.store %r, %out_dst[%i, %j] : memref<?x8xf32>
      }
    }
    taskflow.yield
  }
  return
}

// (i-b) Leading memref.copy split out while retaining src_arg when the loop body still reads it.
// CHECK-LABEL: func.func @split_leading_copy_retain_src(%arg0: memref<4x8xf32>, %arg1: memref<4x8xf32>) {
// CHECK-NEXT:    taskflow.task @ComputeKeepSrc_copy ins(%arg0 : memref<4x8xf32>) outs(%arg1 : memref<4x8xf32>) : (memref<4x8xf32>, memref<4x8xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4x8xf32>, %arg3: memref<4x8xf32>):
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        affine.for %arg5 = 0 to 8 {
// CHECK-NEXT:          %0 = affine.load %arg2[%arg4, %arg5] : memref<4x8xf32>
// CHECK-NEXT:          affine.store %0, %arg3[%arg4, %arg5] : memref<4x8xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @ComputeKeepSrc ins(%arg0, %arg1 : memref<4x8xf32>, memref<4x8xf32>) outs(%arg1 : memref<4x8xf32>) : (memref<4x8xf32>, memref<4x8xf32>, memref<4x8xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4x8xf32>, %arg3: memref<4x8xf32>, %arg4: memref<4x8xf32>):
// CHECK-NEXT:      affine.for %arg5 = 0 to 4 {
// CHECK-NEXT:        affine.for %arg6 = 0 to 8 {
// CHECK-NEXT:          %0 = affine.load %arg2[%arg5, %arg6] : memref<4x8xf32>
// CHECK-NEXT:          %1 = affine.load %arg4[%arg5, %arg6] : memref<4x8xf32>
// CHECK-NEXT:          %2 = arith.addf %0, %1 : f32
// CHECK-NEXT:          affine.store %2, %arg4[%arg5, %arg6] : memref<4x8xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @split_leading_copy_retain_src(%src: memref<4x8xf32>, %dst: memref<4x8xf32>) {
  taskflow.task @ComputeKeepSrc ins(%src : memref<4x8xf32>) outs(%dst : memref<4x8xf32>) : (memref<4x8xf32>, memref<4x8xf32>) -> () {
  ^bb0(%in_src: memref<4x8xf32>, %out_dst: memref<4x8xf32>):
    memref.copy %in_src, %out_dst : memref<4x8xf32> to memref<4x8xf32>
    affine.for %i = 0 to 4 {
      affine.for %j = 0 to 8 {
        %a = affine.load %in_src[%i, %j] : memref<4x8xf32>
        %b = affine.load %out_dst[%i, %j] : memref<4x8xf32>
        %r = arith.addf %a, %b : f32
        affine.store %r, %out_dst[%i, %j] : memref<4x8xf32>
      }
    }
    taskflow.yield
  }
  return
}

// (ii-a) Negative guard: memref.copy preceded by a memory write is NOT split.
// CHECK-LABEL: func.func @no_split_after_preceding_write(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %arg2: f32) {
// CHECK-NEXT:    taskflow.task @WriteBeforeCopy ins(%arg0, %arg2 : memref<4xf32>, f32) outs(%arg1 : memref<4xf32>) : (memref<4xf32>, f32, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg3: memref<4xf32>, %arg4: f32, %arg5: memref<4xf32>):
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      memref.store %arg4, %arg3[%c0] : memref<4xf32>
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg3[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @no_split_after_preceding_write(%src: memref<4xf32>, %dst: memref<4xf32>, %val: f32) {
  taskflow.task @WriteBeforeCopy ins(%src, %val : memref<4xf32>, f32) outs(%dst : memref<4xf32>) : (memref<4xf32>, f32, memref<4xf32>) -> () {
  ^bb0(%in_src: memref<4xf32>, %v: f32, %out_dst: memref<4xf32>):
    %c0 = arith.constant 0 : index
    memref.store %v, %in_src[%c0] : memref<4xf32>
    memref.copy %in_src, %out_dst : memref<4xf32> to memref<4xf32>
    affine.for %i = 0 to 4 {
      %x = affine.load %out_dst[%i] : memref<4xf32>
      affine.store %x, %out_dst[%i] : memref<4xf32>
    }
    taskflow.yield
  }
  return
}

// (ii-b) Negative guard: memref.copy appearing after first_loop is NOT split.
// CHECK-LABEL: func.func @no_split_copy_after_loop(%arg0: memref<4xf32>, %arg1: memref<4xf32>) {
// CHECK-NEXT:    taskflow.task @CopyAfterLoop ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32>, %arg3: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg4] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg4] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @no_split_copy_after_loop(%src: memref<4xf32>, %dst: memref<4xf32>) {
  taskflow.task @CopyAfterLoop ins(%src : memref<4xf32>) outs(%dst : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%in_src: memref<4xf32>, %out_dst: memref<4xf32>):
    affine.for %i = 0 to 4 {
      %x = affine.load %in_src[%i] : memref<4xf32>
      affine.store %x, %out_dst[%i] : memref<4xf32>
    }
    memref.copy %in_src, %out_dst : memref<4xf32> to memref<4xf32>
    taskflow.yield
  }
  return
}

// (ii-c) Negative guard: leading memref.copy whose outer_src is also written by
// task_op (in outs) is NOT split (prevents untracked WAR hazard).
// CHECK-LABEL: func.func @no_split_copy_war_hazard(%arg0: memref<4xf32>, %arg1: memref<4xf32>) {
// CHECK-NEXT:    taskflow.task @WarTask ins(%arg0 : memref<4xf32>) outs(%arg0, %arg1 : memref<4xf32>, memref<4xf32>) : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32>, %arg3: memref<4xf32>, %arg4: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg5 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg5] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg4[%arg5] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.for %arg5 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg5] : memref<4xf32>
// CHECK-NEXT:        %1 = arith.addf %0, %0 : f32
// CHECK-NEXT:        affine.store %1, %arg3[%arg5] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @no_split_copy_war_hazard(%buf: memref<4xf32>, %dst: memref<4xf32>) {
  taskflow.task @WarTask ins(%buf : memref<4xf32>) outs(%buf, %dst : memref<4xf32>, memref<4xf32>) : (memref<4xf32>, memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%in_buf: memref<4xf32>, %out_buf: memref<4xf32>, %out_dst: memref<4xf32>):
    memref.copy %in_buf, %out_dst : memref<4xf32> to memref<4xf32>
    affine.for %i = 0 to 4 {
      %x = affine.load %out_dst[%i] : memref<4xf32>
      %y = arith.addf %x, %x : f32
      affine.store %y, %out_buf[%i] : memref<4xf32>
    }
    taskflow.yield
  }
  return
}

// (ii-d) Negative guard: leading memref.copy whose outer_src is a subview aliasing
// an output buffer of task_op is NOT split (prevents untracked WAR hazard).
// CHECK-LABEL: func.func @no_split_copy_war_hazard_subview(%arg0: memref<8xf32>, %arg1: memref<4xf32>) {
// CHECK-NEXT:    %subview = memref.subview %arg0[0] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1]>>
// CHECK-NEXT:    taskflow.task @WarSubviewTask ins(%subview : memref<4xf32, strided<[1]>>) outs(%arg0, %arg1 : memref<8xf32>, memref<4xf32>) : (memref<4xf32, strided<[1]>>, memref<8xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32, strided<[1]>>, %arg3: memref<8xf32>, %arg4: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg5 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg5] : memref<4xf32, strided<[1]>>
// CHECK-NEXT:        affine.store %0, %arg4[%arg5] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.for %arg5 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg5] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg5] : memref<8xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @no_split_copy_war_hazard_subview(%buf: memref<8xf32>, %dst: memref<4xf32>) {
  %sub = memref.subview %buf[0] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1]>>
  taskflow.task @WarSubviewTask ins(%sub : memref<4xf32, strided<[1]>>) outs(%buf, %dst : memref<8xf32>, memref<4xf32>) : (memref<4xf32, strided<[1]>>, memref<8xf32>, memref<4xf32>) -> () {
  ^bb0(%in_sub: memref<4xf32, strided<[1]>>, %out_buf: memref<8xf32>, %out_dst: memref<4xf32>):
    memref.copy %in_sub, %out_dst : memref<4xf32, strided<[1]>> to memref<4xf32>
    affine.for %i = 0 to 4 {
      %x = affine.load %out_dst[%i] : memref<4xf32>
      affine.store %x, %out_buf[%i] : memref<8xf32>
    }
    taskflow.yield
  }
  return
}

// (iii) makeUniqueCopyTaskName collision suffix (_copy_1) when @Work_copy already exists.
// CHECK-LABEL: func.func @unique_copy_task_name_collision(%arg0: memref<4xf32>, %arg1: memref<4xf32>) {
// CHECK-NEXT:    taskflow.task @Work_copy ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32>, %arg3: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg4] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Work_copy_1 ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32>, %arg3: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg2[%arg4] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @Work ins(%arg1 : memref<4xf32>) outs(%arg1 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg2: memref<4xf32>, %arg3: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg4 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg3[%arg4] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @unique_copy_task_name_collision(%src: memref<4xf32>, %dst: memref<4xf32>) {
  taskflow.task @Work_copy ins(%src : memref<4xf32>) outs(%dst : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%in_src: memref<4xf32>, %out_dst: memref<4xf32>):
    memref.copy %in_src, %out_dst : memref<4xf32> to memref<4xf32>
    taskflow.yield
  }
  taskflow.task @Work ins(%src : memref<4xf32>) outs(%dst : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%in_src: memref<4xf32>, %out_dst: memref<4xf32>):
    memref.copy %in_src, %out_dst : memref<4xf32> to memref<4xf32>
    affine.for %i = 0 to 4 {
      %x = affine.load %out_dst[%i] : memref<4xf32>
      affine.store %x, %out_dst[%i] : memref<4xf32>
    }
    taskflow.yield
  }
  return
}

// (iv-a) Multiple leading copies with a following affine.for: both copies split out.
// CHECK-LABEL: func.func @multi_leading_copies_with_loop(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %arg2: memref<4xf32>, %arg3: memref<4xf32>) {
// CHECK-NEXT:    taskflow.task @TwoCopiesWithLoop_copy ins(%arg0 : memref<4xf32>) outs(%arg2 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg4: memref<4xf32>, %arg5: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @TwoCopiesWithLoop_copy_1 ins(%arg1 : memref<4xf32>) outs(%arg3 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg4: memref<4xf32>, %arg5: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @TwoCopiesWithLoop ins(%arg2, %arg3 : memref<4xf32>, memref<4xf32>) outs(%arg2, %arg3 : memref<4xf32>, memref<4xf32>) : (memref<4xf32>, memref<4xf32>, memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg4: memref<4xf32>, %arg5: memref<4xf32>, %arg6: memref<4xf32>, %arg7: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg8 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg6[%arg8] : memref<4xf32>
// CHECK-NEXT:        %1 = affine.load %arg7[%arg8] : memref<4xf32>
// CHECK-NEXT:        %2 = arith.addf %0, %1 : f32
// CHECK-NEXT:        affine.store %2, %arg6[%arg8] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @multi_leading_copies_with_loop(%src0: memref<4xf32>, %src1: memref<4xf32>, %dst0: memref<4xf32>, %dst1: memref<4xf32>) {
  taskflow.task @TwoCopiesWithLoop ins(%src0, %src1 : memref<4xf32>, memref<4xf32>) outs(%dst0, %dst1 : memref<4xf32>, memref<4xf32>) : (memref<4xf32>, memref<4xf32>, memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%s0: memref<4xf32>, %s1: memref<4xf32>, %d0: memref<4xf32>, %d1: memref<4xf32>):
    memref.copy %s0, %d0 : memref<4xf32> to memref<4xf32>
    memref.copy %s1, %d1 : memref<4xf32> to memref<4xf32>
    affine.for %i = 0 to 4 {
      %a = affine.load %d0[%i] : memref<4xf32>
      %b = affine.load %d1[%i] : memref<4xf32>
      %r = arith.addf %a, %b : f32
      affine.store %r, %d0[%i] : memref<4xf32>
    }
    taskflow.yield
  }
  return
}

// (iv-b) Multiple copies with ZERO affine.for loops: first splits out and its
// now-dead dst_arg is pruned from the original task's outs(...); last copy
// stays inside the original task.
// CHECK-LABEL: func.func @multi_copies_without_loop(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %arg2: memref<4xf32>, %arg3: memref<4xf32>) {
// CHECK-NEXT:    taskflow.task @CopyOnly_copy ins(%arg0 : memref<4xf32>) outs(%arg2 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg4: memref<4xf32>, %arg5: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    taskflow.task @CopyOnly ins(%arg1 : memref<4xf32>) outs(%arg3 : memref<4xf32>) : (memref<4xf32>, memref<4xf32>) -> () {
// CHECK-NEXT:    ^bb0(%arg4: memref<4xf32>, %arg5: memref<4xf32>):
// CHECK-NEXT:      affine.for %arg6 = 0 to 4 {
// CHECK-NEXT:        %0 = affine.load %arg4[%arg6] : memref<4xf32>
// CHECK-NEXT:        affine.store %0, %arg5[%arg6] : memref<4xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      taskflow.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @multi_copies_without_loop(%src0: memref<4xf32>, %src1: memref<4xf32>, %dst0: memref<4xf32>, %dst1: memref<4xf32>) {
  taskflow.task @CopyOnly ins(%src0, %src1 : memref<4xf32>, memref<4xf32>) outs(%dst0, %dst1 : memref<4xf32>, memref<4xf32>) : (memref<4xf32>, memref<4xf32>, memref<4xf32>, memref<4xf32>) -> () {
  ^bb0(%s0: memref<4xf32>, %s1: memref<4xf32>, %d0: memref<4xf32>, %d1: memref<4xf32>):
    memref.copy %s0, %d0 : memref<4xf32> to memref<4xf32>
    memref.copy %s1, %d1 : memref<4xf32> to memref<4xf32>
    taskflow.yield
  }
  return
}

// (v) CopyOpLoweringPattern dead-copy safety:
//     - preserves copy into BlockArgument target
//     - preserves copy into memref.subview of a BlockArgument
//     - erases copy into a dead local memref.alloc with no other users
// CHECK-LABEL: func.func @copy_target_liveness(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %arg2: memref<8xf32>) {
// CHECK-NEXT:    affine.for %arg3 = 0 to 4 {
// CHECK-NEXT:      %0 = affine.load %arg0[%arg3] : memref<4xf32>
// CHECK-NEXT:      affine.store %0, %arg1[%arg3] : memref<4xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %subview = memref.subview %arg2[2] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
// CHECK-NEXT:    affine.for %arg3 = 0 to 4 {
// CHECK-NEXT:      %0 = affine.load %arg0[%arg3] : memref<4xf32>
// CHECK-NEXT:      affine.store %0, %subview[%arg3] : memref<4xf32, strided<[1], offset: 2>>
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }
func.func @copy_target_liveness(%src: memref<4xf32>, %dst_arg: memref<4xf32>, %dst_big: memref<8xf32>) {
  memref.copy %src, %dst_arg : memref<4xf32> to memref<4xf32>
  %sub = memref.subview %dst_big[2] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
  memref.copy %src, %sub : memref<4xf32> to memref<4xf32, strided<[1], offset: 2>>
  %dead = memref.alloc() : memref<4xf32>
  memref.copy %src, %dead : memref<4xf32> to memref<4xf32>
  return
}
