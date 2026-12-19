# writes the kernel sources of the NemoChonk decode engine into a header of raw string literals
file(READ ${SRC_SHARED} NEMO_SHARED)
file(READ ${SRC_METAL}  NEMO_METAL)
file(WRITE ${OUT} "static const char nemo_src_shared[] = R\"NEMOSRC(${NEMO_SHARED})NEMOSRC\";\nstatic const char nemo_src_metal[] = R\"NEMOSRC(${NEMO_METAL})NEMOSRC\";\n")
