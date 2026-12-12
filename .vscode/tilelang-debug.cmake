# Add source-level debugging to the CUDA reduction path in the local macOS build.
set_property(SOURCE
  src/transform/lower_tile_op.cc
  src/op/reduce.cc
  src/cuda/op/reduce.cc
  APPEND PROPERTY COMPILE_OPTIONS -O0 -g)
