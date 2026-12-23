// The accelerator for the backbone of YOLOv8n in C++ for Vitis HLS: the same words in, the same words out as rtl/mx_core.v (see y8mix/program.py).
// ARRAY chooses the arithmetic: 0 fixed, 1 packed, 2 planes.
#pragma once
#include "types.h"

#ifndef ARRAY
#define ARRAY 1
#endif

void backbone(hls::stream<axis_t> &in, hls::stream<axis_t> &out);

#if !defined(__SYNTHESIS__)
extern long iterations;                   // of the pipelined loops: the clocks of a design that never waits
#endif
