add_mlir_conversion_library(MLIRMemRefToAffinePass
  FoldSubViewPass.cpp
  ConvertCopyToAffineLoopsPass.cpp

  DEPENDS
  MLIRAmoebaConversionIncGen

  LINK_LIBS PUBLIC
  MLIRTaskflow
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
)
