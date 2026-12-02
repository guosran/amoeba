add_mlir_library(MLIRTaskflowGraph DataflowGraph.cpp
  LINK_LIBS PUBLIC MLIRTaskflow MLIRFuncDialect MLIRMemRefDialect
  MLIRPass MLIRIR MLIRSupport)
