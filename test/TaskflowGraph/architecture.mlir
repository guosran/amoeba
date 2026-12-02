// RUN: mlir-amoeba-opt %s --dump-taskflow-architecture="arch-spec=%S/../archspec/architecture.yaml" -o /dev/null 2>&1 | FileCheck %s --check-prefix=UPSTREAM
// RUN: mlir-amoeba-opt %s --dump-taskflow-architecture="arch-spec=%S/architecture/amoeba.yaml" -o /dev/null 2>&1 | FileCheck %s --check-prefix=AMOEBA
// RUN: mlir-amoeba-opt %s --dump-taskflow-architecture="arch-spec=%S/architecture/npu.json" -o /dev/null 2>&1 | FileCheck %s --check-prefix=NPU

module {}

// Upstream 4x4 mesh architecture.yaml yields 48 directed tile links and does
// not fabricate on-chip memories when `taskflow_memory` is absent.
// UPSTREAM: architecture NeuraMultiCgra memories=0 channels=48
// UPSTREAM-NEXT:   channel link.0: kind=tile-link tile(0,0) -> tile(0,1) latency=1 bandwidth=32

// Synthetic 1x2 Amoeba YAML with link removal and two explicit SRAMs.
// AMOEBA: architecture GraphTest memories=2 channels=1
// AMOEBA-NEXT:   memory left: kind=sram capacity=32 align=4 bandwidth=32 access=[tile(0,0)]
// AMOEBA-NEXT:   memory right: kind=sram capacity=16 align=4 access=[tile(1,0)]
// AMOEBA-NEXT:   channel link.0: kind=tile-link tile(0,0) -> tile(1,0) latency=1 bandwidth=32

// NPU JSON with unknown host capacity, local SRAM, and uncalibrated DMA link.
// NPU: architecture npu memories=2 channels=1
// NPU-NEXT:   memory host.bo: kind=system-bo capacity=unknown align=4 access=[host.worker]
// NPU-NEXT:   memory local: kind=local-sram capacity=32 align=4 access=[npu.core]
// NPU-NEXT:   channel upload: kind=dma host.bo -> local max_bytes=16 latency=unknown bandwidth=unknown
