# ~~~~~~~~~~~~~~~~~
# PFLARE - Steven Dargaville
# Makefile for tests
# Copied from $PETSC_DIR/share/petsc/Makefile.basic.user
# This uses the compilers and flags defined in the PETSc configuration
# ~~~~~~~~~~~~~~~~~

# Get the flags we have on input
# These are appended to the flags set by PETSc
# so that users can add their own flags
# but not override the PETSc ones which we use for our builds
CFLAGS_INPUT := $(CFLAGS)
FFLAGS_INPUT := $(FFLAGS)
FPPFLAGS_INPUT := $(FPPFLAGS)
CPPFLAGS_INPUT := $(CPPFLAGS)
CXXPPFLAGS_INPUT := $(CXXPPFLAGS)
CXXFLAGS_INPUT := $(CXXFLAGS)
CUDAC_FLAGS_INPUT := $(CUDAC_FLAGS)
MPICXX_INCLUDES_INPUT := $(MPICXX_INCLUDES)
HIPC_FLAGS_INPUT := $(HIPC_FLAGS)
SYCLC_FLAGS_INPUT := $(SYCLC_FLAGS)

# ~~~~~~~~~~~
# PFLARE specific changes
# ~~~~~~~~~~~
# Include directories - include top level directory in case compilers output modules there
INCLUDE := -I$(CURDIR)/../ -I../include

# Read in the petsc compile/linking variables and makefile rules
include ${PETSC_DIR}/lib/petsc/conf/variables
include ${PETSC_DIR}/lib/petsc/conf/rules

# Precision-aware KSP relative tolerance for the test drivers.
KSP_RTOL := $(if $(filter 1,$(PETSC_USE_REAL_SINGLE)),1e-5,1e-10)

# Prefix for individual test commands that must be skipped under single precision.
# Prepending $(SKIP_SINGLE) turns the recipe line into an echo (the command is
# printed, not run) under single precision, and is empty (runs normally) otherwise;
# double precision always runs these. Only the specific commands that actually fail
# under single are gated, not whole classes. Recurring reasons a command needs it:
#   * Power / Arnoldi GMRES-polynomial bases: their coefficients grow large enough
#     to exceed single-precision range, so those bases are numerically unusable in
#     single. The Newton basis is stable by design and is not gated.
#   * -pc_air_reuse_sparsity across a PC regeneration: that optimisation reuses the
#     first setup's sparsity pattern, but single-precision roundoff can shift which
#     polynomial terms survive between setups, leaving the reused pattern stale.
#   * -pc_air_diag_update with assembled smoothers once the diagonal has dropped a
#     long way below the one the hierarchy was built with: in single the frozen
#     restrictor no longer gives a good enough coarse correction (matrix-free
#     smoothers are fine).
SKIP_SINGLE := $(if $(filter 1,$(PETSC_USE_REAL_SINGLE)),@echo "  [skipped under single precision]:",)

# Same skip mechanism for kokkos builds - only for the specific commands that hit
# an existing gap in petsc's kokkos capability, not whole classes
SKIP_KOKKOS := $(if $(filter 1,$(PETSC_HAVE_KOKKOS)),@echo "  [skipped under kokkos]:",)

# We then have to add the flags back in after the petsc rules/variables
# have overwritten
override CFLAGS += $(CFLAGS_INPUT) $(INCLUDE)
override FFLAGS += $(FFLAGS_INPUT) $(INCLUDE)
override FPPFLAGS += $(FPPFLAGS_INPUT) $(INCLUDE)
override CPPFLAGS += $(CPPFLAGS_INPUT) $(INCLUDE)
override CXXPPFLAGS += $(CXXPPFLAGS_INPUT) $(INCLUDE)
override CXXFLAGS += $(CXXFLAGS_INPUT) $(INCLUDE)
override CUDAC_FLAGS += $(CUDAC_FLAGS_INPUT) $(INCLUDE)
override MPICXX_INCLUDES += $(MPICXX_INCLUDES_INPUT) $(INCLUDE)
override HIPC_FLAGS += $(HIPC_FLAGS_INPUT) $(INCLUDE)
override SYCLC_FLAGS += $(SYCLC_FLAGS_INPUT) $(INCLUDE)

# Link to pflare - order is important 
# pflare must be first for static linking
LDFLAGS += -Wl,-rpath,$(LIBDIR)
LDLIBS  := -L$(LIBDIR) -lpflare $(LDLIBS)

EXISTING_LD := $(LD_LIBRARY_PATH)
EXISTING_DYLD := $(DYLD_FALLBACK_LIBRARY_PATH)

ifeq ($(shell uname -s 2>/dev/null),Darwin)
  export DYLD_FALLBACK_LIBRARY_PATH=$(LIBDIR)$(if $(EXISTING_DYLD),:$(EXISTING_DYLD))
else
  export LD_LIBRARY_PATH=$(LIBDIR)$(if $(EXISTING_LD),:$(EXISTING_LD))
endif

clean::
	$(RM) -f $(TEST_TARGETS)

# ~~~~~~~~~~~
# Run PFLARE tests
# ~~~~~~~~~~~

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_load_serial:
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem with default options"
	./ex12f -f data/mat_stream_2364 -ksp_max_it 5	
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 5
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem with fcf smoothing"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 5 -pc_air_smooth_type fcf
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem, matrix-free smoothing"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_matrix_free_polys -ksp_max_it 5
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem in C"
	./ex6 -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 5
#
	@echo ""
	@echo "Test two concurrent AIRG solves"
	./ex6_two_airg -f data/mat_stream_2364 -air1_mg_coarse_ksp_type richardson -air1_mg_coarse_ksp_max_it 3 \
	 -air2_mg_coarse_ksp_type richardson -air2_mg_coarse_ksp_max_it 2 -mg_coarse_ksp_max_it 5
#
	@echo ""
	@echo "Test AIRG can solve triangle factors from ILU factorisations"
	./ilu_factors -f data/mat_stream_2364
	@echo "Test AIRG can solve triangle factors from ILU factorisations with local reordering"
	./ilu_factors -f data/mat_stream_2364 -mat_ordering_type rcm
#
	@echo ""
	@echo "Test lAIR with GMRES polynomial smoothing for hyperbolic streaming problem"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_z_type lair -ksp_max_it 5
	@echo "Test lAIR with strong R tolerance with GMRES polynomial smoothing for hyperbolic streaming problem"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_z_type lair -pc_air_strong_r_threshold 0.01 -ksp_max_it 5
# 
	@echo ""
	@echo "Test single level GMRES polynomial preconditioning for hyperbolic streaming problem in C with default options"
	./ex6 -f data/mat_stream_2364 -pc_type pflareinv -ksp_max_it 21		
	@echo "Test single level GMRES polynomial preconditioning for hyperbolic streaming problem in C"
	./ex6 -f data/mat_stream_2364 -pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 21	
	@echo "Test single level Newton GMRES polynomial preconditioning for hyperbolic streaming problem in C"
	./ex6 -f data/mat_stream_2364 -pc_type pflareinv -pc_pflareinv_type newton -ksp_max_it 21		
# 
	@echo ""
	@echo "Test single level GMRES polynomial preconditioning with the Newton basis matrix-free for hyperbolic streaming problem in C"
	./ex6 -f data/mat_stream_2364 -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_matrix_free -ksp_max_it 13
#
	@echo ""	 
	@echo "Test AIRG as an exact solver, truncating hierarchy and using high order mf GMRES poly in the\
	 Arnoldi basis as a coarse solver for hyperbolic streaming"
	./ex12f -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -mg_coarse_ksp_type richardson -mg_coarse_ksp_max_it 5 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 30 -pc_air_coarsest_poly_order 18 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type arnoldi -ksp_max_it 1
# 
	@echo ""		 
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 Newton basis as a coarse solver for hyperbolic streaming"
	./ex12f -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton -pc_air_max_luby_steps 3 -ksp_max_it 1
#
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 adaptive Newton basis as a coarse solver for hyperbolic streaming"
	./ex12f -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton_adaptive -pc_air_max_luby_steps 3 -ksp_max_it 1
#
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 Newton basis built with an s-step Arnoldi as a coarse solver for hyperbolic streaming"
	./ex12f -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton -pc_air_max_luby_steps 3 -ksp_max_it 1 \
	 -pc_air_coarsest_arnoldi_block_size 20
#
	@echo ""
	@echo "Test exact two-level AIRG in a difficult problem which requires exact coarse solve"
	./ex12f -f data/spring_chain_40 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -pc_air_max_levels 2 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -mg_coarse_pc_type lu -ksp_max_it 1
#
	@echo ""
	@echo "Test PMISR DDC CF splitting and diagonal dominance extract in C"
	./ex6_cf_splitting  -f data/mat_stream_2364
#
	@echo ""
	@echo "Test PMISR DDC keeps F points when Aff is diagonal to round-off"
	./ex6 -f data/annulus_rot_dg1 -b_in_f 0 -ksp_pc_side right -ksp_max_it 3
	@echo "Test PMISR DDC only swaps the given fraction when every F point has the same diagonal dominance ratio"
	./ex6 -f data/pairs_uniform_400 -b_in_f 0 -ksp_pc_side right -ksp_max_it 5
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials in indefinite problem with zero diagonals"
	./ex6 -f data/e05r0100_petsc -b_in_f 0 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 26
	@echo "Test AIRG with Newton GMRES polynomials in indefinite problem with zero diagonals"
	./ex6 -f data/e05r0100_petsc -b_in_f 0 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -ksp_max_it 26			
	@echo "Test single level ISAI in indefinite problem with zero diagonals (Jacobi local solves hit zero diagonals, direct local solves need pivoting)"
	./ex6 -f data/e05r0100_petsc -b_in_f 0 -pc_type pflareinv -pc_pflareinv_type isai \
	 -ksp_max_it 20 -ksp_converged_maxits
#
	@echo ""
	@echo "Test AIRG with assembled Newton GMRES polynomials for hyperbolic streaming problem for 2nd order"
	./ex12f -f data/mat_stream_2364 -ksp_max_it 5 -pc_air_inverse_type newton -pc_air_poly_order 2
	@echo "Test AIRG with assembled Newton GMRES polynomials for hyperbolic streaming problem for 3rd order"
	./ex12f -f data/mat_stream_2364 -ksp_max_it 5 -pc_air_inverse_type newton -pc_air_poly_order 3	
#
	@echo ""
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders"
	@set -e; for order in 0 1 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$order; \
	done
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders and fixed sparsity"
	@set -e; for order in 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		for sparsity in $$(seq 1 $$(($$order - 1))); do \
			echo "  --- Testing sparsity order = $$sparsity ---"; \
				./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$sparsity; \
		done; \
	done
#
	@echo ""
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders with diag scaling"
	@set -e; for order in 0 1 2 3; do \
		echo "--- Testing order = $$order ---"; \
		./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_diag_scale_polys -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$order; \
	done
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders and fixed sparsity with diag scaling"
	@set -e; for order in 2 3; do \
		echo "--- Testing order = $$order ---"; \
		for sparsity in $$(seq 1 $$(($$order - 1))); do \
			echo "  --- Testing sparsity order = $$sparsity ---"; \
				./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_diag_scale_polys -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$sparsity; \
		done; \
	done	
#
	@echo ""
	@echo "Test Newton GMRES polynomials order 60 matrix-free with added roots in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv  -pc_pflareinv_type newton -pc_pflareinv_poly_order 60 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 6
	@echo "Test Newton GMRES polynomials order 60 with fixed sparsity with added roots in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv  -pc_pflareinv_type newton -pc_pflareinv_poly_order 60 -ksp_norm_type unpreconditioned -ksp_max_it 6
	@echo "Test Newton GMRES polynomials order 120 matrix-free with added roots in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv  -pc_pflareinv_type newton -pc_pflareinv_poly_order 120 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 5
	@echo "Test Newton GMRES polynomials order 120 with fixed sparsity with added roots in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv  -pc_pflareinv_type newton -pc_pflareinv_poly_order 120 -ksp_norm_type unpreconditioned -ksp_max_it 5		
	@echo "Test Newton GMRES polynomials order 80 matrix-free on the badly scaled market matrix problem bcsstk19"
	./ex6 -b_in_f 0 -f data/bcsstk19 -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_poly_order 80 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 5
	@echo "Test Newton GMRES polynomials order 60 matrix-free built with an s-step Arnoldi in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_poly_order 60 -pc_pflareinv_matrix_free -ksp_pc_side right -ksp_norm_type unpreconditioned -ksp_max_it 6 -pc_pflareinv_arnoldi_block_size 20
	@echo "Test adaptive Newton GMRES polynomials order 120 matrix-free in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 120 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 3 -true_residual_factor 10
	@echo "Test adaptive Newton GMRES polynomials order 120 with fixed sparsity in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 120 -ksp_norm_type unpreconditioned -ksp_max_it 5
	@echo "Test adaptive Newton GMRES polynomials order 200 matrix-free lowers the degree and returns the true residual it reports in market matrix problem 1138"
	@echo "  (with a leja ordering of the roots, right preconditioned GMRES reports convergence with a true residual 16 times larger)"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 200 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 3 -true_residual_factor 10
	@echo "Test adaptive Newton GMRES polynomials order 60 matrix-free on a diagonal matrix with small isolated eigenvalues"
	./ex6 -b_in_f 0 -f data/diag7_small500 -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 60 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 4
	@echo "Test adaptive Newton GMRES polynomials order 80 matrix-free on the badly scaled market matrix problem bcsstk19"
	./ex6 -b_in_f 0 -f data/bcsstk19 -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 80 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 12
	@echo "Test two-level composite Newton GMRES polynomials, orders 35 and 3, in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 35 -pc_pflareinv_composite_outer_order 3 -ksp_norm_type unpreconditioned -ksp_max_it 5
	@echo "Test two-level composite Newton GMRES polynomials, orders 35 and 3, with an s-step Arnoldi in market matrix problem 1138"
	./ex6 -b_in_f 0 -f data/1138_bus -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 35 -pc_pflareinv_composite_outer_order 3 -pc_pflareinv_arnoldi_block_size 6 -ksp_norm_type unpreconditioned -ksp_max_it 5
	@echo "Test two-level composite Newton GMRES polynomials, orders 7 and 8, on a diagonal matrix with small isolated eigenvalues"
	./ex6 -b_in_f 0 -f data/diag7_small500 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 7 -pc_pflareinv_composite_outer_order 8 -ksp_norm_type unpreconditioned -ksp_max_it 3
	@echo "Test the two-level composite with a zero order inner or outer polynomial"
	./ex6 -b_in_f 0 -f data/diag7_small500 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 5 -pc_pflareinv_composite_outer_order 0 -ksp_max_it 15
	./ex6 -b_in_f 0 -f data/diag7_small500 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 0 -pc_pflareinv_composite_outer_order 5 -ksp_max_it 15
	./ex6 -b_in_f 0 -f data/diag7_small500 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 0 -pc_pflareinv_composite_outer_order 0 -ksp_max_it 30
	@echo "Test power basis GMRES polynomials order 10 matrix-free on the badly scaled market matrix problem bcsstk19"
	./ex6 -b_in_f 0 -f data/bcsstk19 -pc_type pflareinv -pc_pflareinv_type power -pc_pflareinv_poly_order 10 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 30
	@echo "Test power basis GMRES polynomials order 10 with fixed sparsity on the badly scaled market matrix problem bcsstk19"
	./ex6 -b_in_f 0 -f data/bcsstk19 -pc_type pflareinv -pc_pflareinv_type power -pc_pflareinv_poly_order 10 -ksp_norm_type unpreconditioned -ksp_max_it 30
#
	@echo "Test Newton AIRG with GMRES polynomials for hyperbolic streaming problem, matrix-free smoothing"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -pc_air_matrix_free_polys -ksp_max_it 5	
	@echo "Test Newton AIRG with high order GMRES polynomials built with an s-step Arnoldi for hyperbolic streaming problem, matrix-free smoothing"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -pc_air_matrix_free_polys -pc_air_poly_order 30 -pc_air_arnoldi_block_size 6 -ksp_max_it 5
	@echo "Test Newton AIRG with high order GMRES polynomials built with an s-step Arnoldi for hyperbolic streaming problem, matrix-free FC smoothing"
	./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -pc_air_matrix_free_polys -pc_air_poly_order 30 -pc_air_arnoldi_block_size 6 \
	 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_c_arnoldi_block_size 4 -ksp_max_it 5

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_load_parallel:
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "Load parallel tests skipped (PETSc configured without MPI)"
else
#
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem, matrix-free smoothing in C in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_matrix_free_polys -ksp_max_it 5
#
	@echo "Test PMISR DDC keeps F points when Aff is diagonal to round-off in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/annulus_rot_dg1 -b_in_f 0 -ksp_pc_side right -ksp_max_it 3
	@echo "Test PMISR DDC only swaps the given fraction when every F point has the same diagonal dominance ratio in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/pairs_uniform_400 -b_in_f 0 -ksp_pc_side right -ksp_max_it 5
#
	@echo "Test power basis GMRES polynomials order 10 matrix-free on the badly scaled market matrix problem bcsstk19 in parallel"
	$(MPIEXEC) -n 2 ./ex6 -b_in_f 0 -f data/bcsstk19 -mat_partitioning_type current -pc_type pflareinv -pc_pflareinv_type power -pc_pflareinv_poly_order 10 -pc_pflareinv_matrix_free -ksp_norm_type unpreconditioned -ksp_max_it 25
	@echo "Test two-level composite Newton GMRES polynomials, orders 35 and 3, in market matrix problem 1138 in parallel"
	$(MPIEXEC) -n 2 ./ex6 -b_in_f 0 -f data/1138_bus -mat_partitioning_type current -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 35 -pc_pflareinv_composite_outer_order 3 -ksp_norm_type unpreconditioned -ksp_max_it 5
#
	@echo "Test two concurrent AIRG solves in parallel"
	$(MPIEXEC) -n 2 ./ex6_two_airg -f data/mat_stream_2364 -air1_mg_coarse_ksp_type richardson -air1_mg_coarse_ksp_max_it 3 \
	 -air2_mg_coarse_ksp_type richardson -air2_mg_coarse_ksp_max_it 2 -mg_coarse_ksp_max_it 5
#
	@echo "Test AIRG can solve triangle factors from ILU factorisations in parallel"
	$(MPIEXEC) -n 2 ./ilu_factors -f data/mat_stream_2364
	@echo "Test AIRG can solve triangle factors from ILU factorisations with local reordering in parallel"
	$(MPIEXEC) -n 2 ./ilu_factors -f data/mat_stream_2364 -mat_ordering_type rcm	
#
	@echo "Test single level GMRES polynomial preconditioning for hyperbolic streaming problem in C in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364	-pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 21
# 
	@echo "Test single level GMRES polynomial preconditioning with the Newton basis matrix-free for hyperbolic streaming problem in C in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364	-pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_matrix_free -ksp_max_it 13
#
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 Newton basis as a coarse solver for hyperbolic streaming in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton -pc_air_max_luby_steps 3 -ksp_max_it 1
#
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 adaptive Newton basis as a coarse solver for hyperbolic streaming in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton_adaptive -pc_air_max_luby_steps 3 -ksp_max_it 1
#
	@echo "Test AIRG as an exact solver, heavily truncating hierarchy and using high order mf GMRES poly in the\
	 Newton basis built with an s-step Arnoldi as a coarse solver for hyperbolic streaming in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/mat_stream_2364 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 \
	 -pc_air_inverse_type jacobi -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -pc_air_max_levels 10 -pc_air_coarsest_poly_order 60 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton -pc_air_max_luby_steps 3 -ksp_max_it 1 \
	 -pc_air_coarsest_arnoldi_block_size 20
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem with coefficients calculated on subcomms serial"
	$(MPIEXEC) -n 2 ./ex12f -f data/mat_stream_2364 -pc_air_subcomm -pc_air_inverse_type arnoldi -pc_air_coarsest_subcomm \
	 -pc_air_coarsest_inverse_type arnoldi -ksp_max_it 5 -pc_air_a_drop 1e-3
	@echo "Test AIRG with GMRES polynomials for hyperbolic streaming problem with coefficients calculated on subcomms parallel"
	$(MPIEXEC) -n 4 ./ex12f -f data/mat_stream_2364 -pc_air_subcomm -pc_air_inverse_type arnoldi -pc_air_coarsest_subcomm \
	 -pc_air_coarsest_inverse_type arnoldi -ksp_max_it 5 -pc_air_a_drop 1e-3	 
# 
	@echo "Test PMISR DDC CF splitting and diagonal dominance extract in C in parallel"
	$(MPIEXEC) -n 2 ./ex6_cf_splitting  -f data/mat_stream_2364
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials in indefinite problem with zero diagonals in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/e05r0100_petsc -b_in_f 0 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 26		
	@echo "Test single level ISAI in indefinite problem with zero diagonals (Jacobi local solves hit zero diagonals, direct local solves need pivoting) in parallel"
	$(MPIEXEC) -n 2 ./ex6 -f data/e05r0100_petsc -b_in_f 0 -pc_type pflareinv -pc_pflareinv_type isai \
	 -ksp_max_it 20 -ksp_converged_maxits
#
	@echo ""
	@echo "Test AIRG with assembled Newton GMRES polynomials for hyperbolic streaming problem for 2nd order in parallel"
	$(MPIEXEC) -n 2 ./ex12f -f data/mat_stream_2364 -ksp_max_it 5 -pc_air_inverse_type newton -pc_air_poly_order 2
	@echo "Test AIRG with assembled Newton GMRES polynomials for hyperbolic streaming problem for 3rd order in parallel"
	$(MPIEXEC) -n 2 ./ex12f -f data/mat_stream_2364 -ksp_max_it 5 -pc_air_inverse_type newton -pc_air_poly_order 3		
#
	@echo ""
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders in parallel"
	@set -e; for order in 0 1 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		$(MPIEXEC) -n 2 ./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$order; \
	done
	@echo "Test difference between GMRES polynomial forms for hyperbolic streaming problem for different orders and fixed sparsity in parallel"
	@set -e; for order in 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		for sparsity in $$(seq 1 $$(($$order - 1))); do \
			echo "  --- Testing sparsity order = $$sparsity ---"; \
			$(MPIEXEC) -n 2 ./ex12f_gmres_poly -f data/mat_stream_2364 -pc_air_poly_order $$order -pc_air_inverse_sparsity_order $$sparsity; \
		done; \
	done
#
	@echo "Test Newton AIRG with GMRES polynomials for hyperbolic streaming problem, matrix-free smoothing in parallel"
	$(MPIEXEC) -n 2 ./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -pc_air_matrix_free_polys -ksp_max_it 5
	@echo "Test Newton AIRG with high order GMRES polynomials built with an s-step Arnoldi for hyperbolic streaming problem, matrix-free smoothing in parallel"
	$(MPIEXEC) -n 2 ./ex12f -f data/mat_stream_2364 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -pc_air_matrix_free_polys -pc_air_poly_order 30 -pc_air_arnoldi_block_size 6 -ksp_max_it 5
endif

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_no_load_short_serial:
#
	@echo ""
	@echo "Test AIRG with random diagonally dominant matrix"
	./matrandom -ksp_max_it 5
	@echo ""
	@echo "Test AIRG with parameter resets on random diagonally dominant matrix"
	./matrandom_check_reset -ksp_max_it 7
	@echo "Test PCPFLAREINV with parameter resets on random diagonally dominant matrix"
	./matrandom_check_reset -ksp_max_it 12 -check_airg 0
#
	@echo ""
	@echo "Test PCAIR honours KSPSetReusePreconditioner when the pmat values change in place"
	./reuse_preconditioner
#
	@echo ""
	@echo "Test assembled PCPFLAREINV and PCAIR set up on PETSC_COMM_SELF and then on PETSC_COMM_WORLD, with re-setups"
	./comm_self_then_world -pc_type pflareinv -pc_pflareinv_type arnoldi -pc_pflareinv_sparsity_order 1
	./comm_self_then_world -pc_type air -pc_air_inverse_type newton -pc_air_reuse_sparsity
#
	@echo ""
	@echo "Test PCAIR gives back the operators it was given with their reference counts intact"
	./operator_refcount -ksp_max_it 3
	./operator_refcount -ksp_max_it 3 -pc_air_full_smoothing_up_and_down
	@echo "Test operator reference counts with only one level - the jacobi fallback"
	./operator_refcount -ksp_max_it 3 -pc_air_max_levels 1
	./operator_refcount -ksp_max_it 3 -pc_air_max_levels 1 -pc_air_full_smoothing_up_and_down
	@echo "Test operator reference counts with only one level - auto truncated with a tolerance that always truncates"
	./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10
	./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10 \
	 -pc_air_full_smoothing_up_and_down
	@echo "Test the hierarchy stats with only one level are finite - jacobi fallback and auto truncated"
	./operator_refcount -ksp_max_it 3 -pc_air_max_levels 1 -pc_air_print_stats_timings -fp_trap
	./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10 \
	 -pc_air_print_stats_timings -fp_trap
	./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10 \
	 -pc_air_coarsest_matrix_free_polys -pc_air_print_stats_timings -fp_trap
#
	@echo ""
	@echo "Test PCAIR rejects a reuse amount outside 1, 2 or 3 and a DDC fraction > 1"
	./pcair_reuse_amount_range
#
	@echo ""
	@echo "Test AIRG with advection and fc smoothing"
	./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_smooth_type fc
	@echo ""
	@echo "Test AIRG with a few steps of adaptive backward-Euler TS with upwind FD advection and a diagonal update"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_max_steps 10 -pc_air_diag_update
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, stored coefficients for bands of the time step and a different number of Newton roots in each band"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton -pc_air_coarsest_inverse_type newton \
	 -pc_air_poly_order 20 -pc_air_coarsest_poly_order 20 \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo ""
	@echo "Test AIRG with auto truncation that fails before a coarsest grid smaller than the coarse polynomial order"
	./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 \
	 -pc_air_auto_truncate_tol 1e-14 -pc_air_coarsest_inverse_type power -pc_air_coarsest_poly_order 10
	./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 \
	 -pc_air_auto_truncate_tol 1e-14 -pc_air_coarsest_inverse_type newton_no_extra -pc_air_coarsest_poly_order 10
	@echo ""
	@echo "Test AIRG with advection and fc smoothing with diagonal sparsity C smoothing"
	./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_smooth_type fc -pc_air_c_inverse_sparsity_order 0		
	@echo ""
	@echo "Test AIRG with advection and fixed dd ratio"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 4 -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.9
	@echo "Test AIRG with advection and a red-black CF splitting given on the top grid"
	./adv_diff_fd -da_grid_x 17 -da_grid_y 17 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	@echo "Test AIRG with coefficients calculated on subcomms with diagonal Aff"
	./adv_diff_fd -da_grid_x 4 -da_grid_y 4 -pc_type air -ksp_max_it 2 -pc_air_subcomm -pc_air_strong_threshold 0 -pc_air_inverse_type arnoldi
	@echo "Test AIRG improving W and Z with matrix-free and full smoothing inverses"
	./adv_diff_fd -da_grid_x 4 -da_grid_y 4 -pc_type air -ksp_max_it 3 -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_z_its 1 -pc_air_improve_w_its 1 -pc_air_matrix_free_polys
	./adv_diff_fd -da_grid_x 4 -da_grid_y 4 -pc_type air -ksp_max_it 3 -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_z_its 1 -pc_air_improve_w_its 1 -pc_air_full_smoothing_up_and_down
#
	@echo ""
	@echo "Test AIRG with advection and compatible relaxation CF splitting"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 4 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1
	@echo ""
	@echo "Test AIRG with advection and PMIS then aggregation CF splitting"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 5 -pc_air_cf_splitting_type pmis_agg
	@echo ""
	@echo "Test AIRG with advection and distance 2 PMIS CF splitting"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 6 -pc_air_cf_splitting_type pmis_dist2
#
	@echo ""
	@echo "Test AIRG with advection, zero strong threshold and PMIS CF splitting (Aff not diagonal)"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 5 -pc_air_cf_splitting_type pmis -pc_air_strong_threshold 0.0
	@echo ""
	@echo "Test AIRG with advection, zero strong threshold and aggregation CF splitting (Aff not diagonal)"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 5 -pc_air_cf_splitting_type agg -pc_air_strong_threshold 0.0
#
	@echo ""
	@echo "Test AIRG with SUPG CG FEM in 2D"
	./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_lump
	@echo "Test AIRG with SUPG CG FEM in 2D with curved velocity"
	./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity -pc_air_a_lump
	@echo "Test AIRG with SUPG CG FEM in 3D"
	./adv_diff_cg_supg -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 5,5,5 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_lump -u 1 -v 1 -w 0 -unit_velocity 1
#	
	@echo ""
	@echo "Test AIR with SAI with SUPG CG FEM in 2D"	 
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
	 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -ksp_max_it 6 -pc_air_inverse_type sai -dm_refine 1
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with quads"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
	@echo "Test AIRG with upwind DG FEM in 2D with quads with curved velocity"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity
#	 
	@echo "Test backward-Euler TS with upwind DG FEM in 2D with quads"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_diag_scale_polys \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -time_depend -ts_time_step 0.01 -ts_max_steps 5 -bottom_only_inflow_one
	@echo "Test a few steps of adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, and a diagonal update"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 0.01 -ts_max_steps 5 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured triangles"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured triangles with curved velocity"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity	  
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with hexs"
	./adv_dg_upwind -dm_plex_dim 3 -dm_plex_box_faces 8,8,8 \
	 -dm_plex_simplex 0 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with hexs and cycles"
	./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 4 \
	-dm_plex_filename data/annulus_twisted.msh -u 0 -v 0 -w 1
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with tets"
	./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh \
	 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4		 
#	 
	@echo ""
	@echo "Verify solution of upwind DG FEM in 2D with quads"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution
	@echo ""
	@echo "Verify solution of upwind DG FEM in 2D with unstructured triangles"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution
	@echo ""
	@echo "Verify solution of upwind DG FEM in 3D with hexs"
	./adv_dg_upwind -dm_plex_dim 3 -dm_plex_box_faces 8,8,8 \
	 -dm_plex_simplex 0 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution	 	
	@echo ""
	@echo "Verify solution of upwind DG FEM in 3D with hexs and cycles"
	./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 1 \
	-dm_plex_filename data/annulus_twisted.msh -verify_solution	  
#
	@echo ""
	@echo "Test the advection-diffusion finite difference matrix keeps both stencils in 2D"
	./adv_diff_fd -alpha 1.0 -da_grid_x 5 -da_grid_y 5 -pc_type air -ksp_max_it 5
	@echo "Test the advection-diffusion finite difference matrix keeps both stencils in 3D"
	./adv_diff_fd -dim 3 -alpha 1.0 -da_grid_x 4 -da_grid_y 4 -da_grid_z 4 -pc_type air -ksp_max_it 5
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 5
	@echo "Test AIRG with GMRES polynomials Arnoldi basis for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type arnoldi \
	 -pc_air_coarsest_inverse_type arnoldi -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test single level GMRES polynomial preconditioning for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 8
#
	@echo ""
	@echo "Test AIRG with Neumann polynomials for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type neumann -ksp_max_it 5 -pc_air_a_drop 1e-3
	@echo "Test AIRG with Neumann polynomials for 2D finite difference stencil, matrix-free smoothing"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type neumann \
	 -pc_air_matrix_free_polys -ksp_max_it 5 -pc_air_a_drop 1e-3
#
	@echo ""
	@echo "Test AIRG with SAIs for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type sai -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with ISAIs for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type isai -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with Weighted Jacobi for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type wjacobi -ksp_max_it 8 -pc_air_a_drop 1e-3
	@echo "Test AIRG with l1 Jacobi for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type l1jacobi -ksp_max_it 6 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with Unweighted Jacobi for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type jacobi -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG as an exact solver for 2D finite difference stencil"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air \
	 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 -pc_air_inverse_type jacobi \
	 -mg_coarse_ksp_type richardson -mg_coarse_ksp_max_it 10 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1
# 
	@echo ""
	@echo "Test AIRG with GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 10
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3	
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and not classical prolong"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3	-pc_air_one_point_classical_prolong 0
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and strong R threshold"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -pc_air_strong_r_threshold 0.01 -ksp_max_it 3
	@echo "Test lAIR with GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_z_type lair -pc_air_reuse_sparsity -ksp_max_it 3
	@echo "Test lAIR SAI with GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_z_type lair_sai -pc_air_reuse_sparsity -ksp_max_it 3
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change with constrain z"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 4 -pc_air_constrain_z	
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change with constrain w"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_constrain_w
	@echo "Test AIRG with constrain z and w with the hierarchy capped by max levels"
	./ex6f -m 10 -n 10 -pc_air_constrain_z -pc_air_constrain_w -pc_air_max_levels 2
	@echo "Test AIRG with constrain z and w with one level"
	./ex6f -m 10 -n 10 -pc_air_constrain_z -pc_air_constrain_w -pc_air_max_levels 1
	@echo "Test AIRG with symmetric and constrain w, which is ignored"
	./ex6f -m 10 -n 10 -pc_air_symmetric -pc_air_constrain_w
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and 0 strong threshold"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_strong_threshold 0.0
#
	@echo ""
	@echo "Test constrain z on grid-aligned advection returns to the unconstrained iteration count"
	./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -u 1 -v 0 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 8 \
	 -pc_air_constrain_z -ksp_converged_reason
	@echo "Test constrain z on isotropic diffusion with fast coarsening"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 50 -da_grid_y 50 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 8 \
	 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 \
	 -pc_air_constrain_z -ksp_converged_reason
#
	@echo ""
	@echo "Test AIRG with 0th order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 10 -pc_air_poly_order 0
	@echo "Test AIRG with 0th order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 0
# 
	@echo ""
	@echo "Test AIRG with 1st order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 10 -pc_air_poly_order 1
	@echo "Test AIRG with 1st order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 1	
# 
	@echo ""
	@echo "Test AIRG with 2nd order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 10 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2
	@echo "Test AIRG with 2nd order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2
	@echo "Test AIRG with 2nd order fixed sparsity GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 2	
# 
	@echo ""
	@echo "Test AIRG with GMRES polynomials with PC reused with no sparsity change with 0th order fixed sparsity"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 10 -pc_air_inverse_sparsity_order 0
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change with 0th order fixed sparsity"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type power -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 0
# 
	@echo ""
	@echo "Test AIRG Newton with 0th order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -ksp_max_it 10 -pc_air_poly_order 0
	@echo "Test AIRG Newton with 0th order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 0	
# 
	@echo ""
	@echo "Test AIRG Newton with 1st order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -ksp_max_it 10 -pc_air_poly_order 1
	@echo "Test AIRG Newton with 1st order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 1		
# 
	@echo ""
	@echo "Test AIRG Newton with 2nd order GMRES polynomials with PC reused with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -ksp_max_it 10 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2
	@echo "Test AIRG Newton with 2nd order GMRES polynomials with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2
	@echo "Test AIRG Newton with 2nd order fixed sparsity GMRES polynomials with PC regenerated with no sparsity change"
	$(SKIP_SINGLE) ./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 2
# 
	@echo ""
	@echo "Test AIRG Newton with GMRES polynomials with PC reused with no sparsity change with 0th order fixed sparsity"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -ksp_max_it 10 -pc_air_inverse_sparsity_order 0
	@echo "Test AIRG Newton with GMRES polynomials with PC regenerated with no sparsity change with 0th order fixed sparsity"
	./ex6f -m 10 -n 10 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 0	
# 
	@echo ""
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and polynomial coeffs stored"
	$(SKIP_SINGLE) ./ex6f_getcoeffs -m 10 -n 10 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 3
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and polynomial coeffs stored and lumping"
	$(SKIP_SINGLE) ./ex6f_getcoeffs -m 10 -n 10 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_a_lump -ksp_max_it 3
	@echo "Test PCPFLAREINV get/set polynomial coefficients - arnoldi basis"
	./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type arnoldi
	@echo "Test PCPFLAREINV get/set polynomial coefficients - power basis"
	$(SKIP_SINGLE) ./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type power
	@echo "Test PCPFLAREINV get/set polynomial coefficients - newton basis"
	./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton
	@echo "Test PCPFLAREINV get/set polynomial coefficients - adaptive newton basis"
	./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton_adaptive
	@echo "Test PCPFLAREINV get/set polynomial coefficients - newton basis built with an s-step Arnoldi"
	./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_poly_order 20 -pc_pflareinv_matrix_free \
	 -pc_pflareinv_arnoldi_block_size 4
	@echo "Test AIRG set polynomial coefficients in Fortran with a different number of Newton roots"
	./ex6f_getcoeffs -m 10 -n 10 -pc_type air -pc_air_inverse_type newton -pc_air_coarsest_inverse_type newton \
	 -pc_air_matrix_free_polys -grow_newton_roots
#
	@echo ""
	@echo "Test AIRG get/set polynomial coefficients in C with PC regenerated and no sparsity change"
	$(SKIP_SINGLE) ./ex6_getcoeffs -m 10 -n 10 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power -ksp_max_it 3
	@echo "Test AIRG get/set polynomial coefficients in C with PC regenerated and no sparsity change and lumping"
	$(SKIP_SINGLE) ./ex6_getcoeffs -m 10 -n 10 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power -pc_air_a_lump -ksp_max_it 3
	@echo "Test PCPFLAREINV get/set polynomial coefficients in C - arnoldi basis"
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type arnoldi
	@echo "Test PCPFLAREINV get/set polynomial coefficients in C - power basis"
	$(SKIP_SINGLE) ./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type power
	@echo "Test PCPFLAREINV get/set polynomial coefficients in C - newton basis"
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton
	@echo "Test PCPFLAREINV with fewer rows than the polynomial order + 1 clamps the order, with get/set coefficients - arnoldi basis"
	./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type arnoldi
	@echo "Test PCPFLAREINV with fewer rows than the polynomial order + 1 clamps the order, with get/set coefficients - power basis"
	$(SKIP_SINGLE) ./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type power
	@echo "Test PCPFLAREINV with fewer rows than the polynomial order + 1 clamps the order, with get/set coefficients - newton basis"
	./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type newton
	@echo "Test PCPFLAREINV with fewer rows than the polynomial order + 1 clamps the order, with get/set coefficients - matrix-free newton basis"
	./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_matrix_free
	@echo "Test PCPFLAREINV returns no polynomial coefficients in C for non-polynomial types"
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type sai
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type isai
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type wjacobi
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type jacobi
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type l1jacobi
	@echo "Test PCAIR set polynomial coefficients with a different number of Newton roots, Aff, Acc and coarse grid, rebuilt with reuse sparsity"
	./ex6_setcoeffs_resize -pc_air_reuse_sparsity -pc_air_smooth_type fc -test_acc -pc_air_coarsest_inverse_type newton -test_coarse
	@echo "Test PCAIR set polynomial coefficients with a different number of Newton roots, Aff, Acc and coarse grid, diagonal update, matrix-free"
	./ex6_setcoeffs_resize -pc_air_diag_update -pc_air_smooth_type fc -test_acc -pc_air_coarsest_inverse_type newton -test_coarse \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys
	@echo "Test PCAIR set polynomial coefficients rejects a different number of rows for the Arnoldi basis"
	./ex6_setcoeffs_resize -pc_air_reuse_sparsity -pc_air_inverse_type arnoldi
	@echo "Test PCAIR replaying recorded Newton roots whose number changes between Pmats, diagonal update, matrix-free, Acc and AIRG dropped"
	./ex6_setcoeffs_replay -require_resize -pc_air_diag_update -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys \
	 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_c_poly_order 16 -pc_air_strong_r_threshold 0.1
	@echo "Test rebuilding Newton polynomial inverses from more or fewer roots, matrix-free and assembled with fixed sparsity"
	./ex6_newton_roots_rebuild -pc_pflareinv_matrix_free
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 4 -pc_pflareinv_sparsity_order 2
#
	@echo ""
	@echo "Test PCAIR reuse_amount (1=CF splitting only, 2=+SpGEMMs, 3=everything) in Fortran"
	./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type power -ksp_max_it 5
	./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type arnoldi -ksp_max_it 5
	./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type newton -ksp_max_it 5
	@echo "Test PCAIR reuse_amount 3 in Fortran with Newton extra roots added in the first setup"
	./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type newton -pc_air_poly_order 15 -ksp_max_it 5 -test_reuse_amount_start 3
	@echo "Test PCAIR reuse_amount (1=CF splitting only, 2=+SpGEMMs, 3=everything) in Fortran with diagonal Aff"
	./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_strong_threshold 0.0 -ksp_max_it 5	
	@echo "Test PCAIR reuse_amount 2 and 3 in Fortran with symmetric AIR"
	./ex6f_reuse_amount -m 6 -n 6 -pc_type air -pc_air_symmetric -ksp_max_it 5 -test_reuse_amount_start 2
#
	@echo ""
	@echo "Test single level GMRES polynomials with PC reused with no sparsity change"
	$(SKIP_SINGLE) ./ex6f -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 8
	@echo "Test single level GMRES polynomials with PC regenerated with no sparsity change"
	$(SKIP_SINGLE) ./ex6f -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type power -regen -ksp_max_it 8
#
	@echo ""
	@echo "Test AIRG on steady 1D advection"
	./adv_1d -n 1000 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_pc_side right \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys -ksp_max_it 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG with full smoothing up and down converges with an assembled inverse"
	./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -ksp_max_it 25
	@echo "Test AIRG with full smoothing up and down converges with a weighted Jacobi inverse - guaranteed diagonal inverse"
	./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type wjacobi -ksp_max_it 45
	@echo "Test AIRG with full smoothing up and down converges with an l1 Jacobi inverse"
	./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type l1jacobi -ksp_max_it 12
	@echo "Test AIRG with full smoothing up and down converges with an l1 Jacobi inverse on a negated matrix - checks the sign of the l1 Jacobi weight"
	./adv_1d -n 1000 -negate -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type l1jacobi -ksp_max_it 12
	@echo "Test AIRG with full smoothing up and down converges with a Newton polynomial inverse"
	./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type newton \
	 -pc_air_poly_order 3 -ksp_max_it 15
	@echo "Test AIRG with full smoothing up and down converges on 2D advection-diffusion"
	./adv_diff_fd -da_grid_x 40 -da_grid_y 40 -pc_type air -pc_air_full_smoothing_up_and_down \
	 -ksp_rtol $(KSP_RTOL) -ksp_max_it 30
	@echo "Test AIRG with full smoothing up and down uses the requested inverse sparsity order"
	./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_sparsity_order 2 \
	 -ksp_max_it 15
#
	@echo ""
	@echo "Test multiple RHS block solve with PCPFLAREINV via PCMatApply"
	./adv_1d_multi_rhs -n 1000 -nrhs 5
#
	@echo ""
	@echo "Test distance 2 PMIS on 1D central difference advection - skew-symmetric off-diagonals must not cancel in the strength matrix"
	./adv_1d -n 1000 -skew -pc_type air -pc_air_cf_splitting_type pmis_dist2 -min_levels 3 -ksp_max_it 5
	@echo "Test multiple RHS block solve with a Newton polynomial PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_type newton
	@echo "Test multiple RHS block solve with matrix-free PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free
	@echo "Test multiple RHS block solve with a matrix-free Arnoldi PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type arnoldi
	@echo "Test multiple RHS block solve with a matrix-free Newton PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type newton
	@echo "Test multiple RHS block solve with a matrix-free Newton no extra PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type newton_no_extra \
	 -pc_pflareinv_poly_order 10
	@echo "Test multiple RHS block solve with a matrix-free Neumann PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type neumann
	@echo "Test multiple RHS block solve with a small two-level composite Newton PCPFLAREINV"
	./adv_1d_multi_rhs -n 50 -nrhs 2 -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 3 -pc_pflareinv_composite_outer_order 2
	@echo "Test multiple RHS block solve with PCAIR via PCMatApply"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air
	@echo "Test multiple RHS block solve with a matrix-free PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type arnoldi -pc_air_matrix_free_polys
	@echo "Test multiple RHS block solve with PCAIR and F and C point smoothing"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_smooth_type fc
	@echo "Test multiple RHS block solve with PCAIR and F and C point smoothing on host MATDENSE blocks"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_smooth_type fc -host_blocks
	@echo "Test multiple RHS block solve with PCAIR and FFC smoothing with a weighted Jacobi C smoother"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_smooth_type ffc -pc_air_c_inverse_type wjacobi
	@echo "Test multiple RHS block solve with a matrix-free diagonally scaled Newton PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type newton -pc_air_matrix_free_polys \
	 -pc_air_diag_scale_polys
	@echo "Test multiple RHS block solve with a matrix-free Neumann PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type neumann -pc_air_matrix_free_polys
	@echo "Test multiple RHS block solve with a SAI PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type sai
	@echo "Test multiple RHS block solve with a Jacobi PCAIR - the MATDIAGONAL inverse"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type jacobi
	@echo "Test multiple RHS block solve with PCAIR with a lumped drop tolerance on A"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_a_drop 1e-3 -pc_air_a_lump
	@echo "Test multiple RHS block solve with PCAIR with a drop tolerance on R"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_r_drop 1e-3
	@echo "Test multiple RHS block solve with PCAIR with auto truncation"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_auto_truncate_start_level 1 \
	 -pc_air_auto_truncate_tol 1e-2
	@echo "Test multiple RHS block solve with symmetric PCAIR - a transpose restrictor"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_symmetric
	@echo "Test multiple RHS block solve with PCAIR with full smoothing up and down"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_full_smoothing_up_and_down
	@echo "Test multiple RHS block solve with matrix-free PCAIR with full smoothing up and down"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_matrix_free_polys
	@echo "Test multiple RHS block solve with a matrix-free Newton coarse grid solver in PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_coarsest_inverse_type newton \
	 -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys
	@echo "Test multiple RHS block solve with a diagonally scaled coarse grid solver in PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_coarsest_diag_scale_polys
	@echo "Test multiple RHS block solve with PCAIR with a user defined coarse grid solver"
# Skipped under kokkos: the multiple rhs solve with PCLU needs a MatMatSolve of an
# aijkokkos factor with a dense rhs block, which petsc does not have yet - its
# fallback hands host column vecs to the kokkos MatSolve and aborts
	$(SKIP_KOKKOS) ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -mg_coarse_pc_type lu
	@echo "Test multiple RHS block solve with PCAIR called twice - the scratch space is reused"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -second_solve
	@echo "Test multiple RHS block solve with PCAIR in batches - the block size changes"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -ksp_matsolve_batch_size 2
	@echo "Test multiple RHS block solve with single level PCAIR"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_max_levels 1
	@echo "Test multiple RHS block solve with PCAIR with the operator values changed between solves"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -rebuild_solve
	@echo "Test multiple RHS block solve with PCAIR with the operator values changed and a frozen preconditioner"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -rebuild_solve -ksp_reuse_preconditioner
	@echo "Test multiple RHS block solve with PCAIR with the operator values changed and sparsity reuse"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -rebuild_solve -pc_air_reuse_sparsity
	@echo "Test multiple RHS block solve with a matrix-free PCPFLAREINV with the operator values changed"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -rebuild_solve
	@echo "Test multiple RHS block solve with a matrix-free Newton PCPFLAREINV with the operator values changed"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type newton -rebuild_solve
	@echo "Test multiple RHS block solve with assembled PCPFLAREINV applied twice - reuses the cached product"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -second_solve
	@echo "Test multiple RHS block solve with an assembled Newton PCPFLAREINV applied twice"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_type newton -second_solve
	@echo "Test multiple RHS block solve with assembled PCPFLAREINV rebuilt after a change in operator values"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -rebuild_solve
	@echo "Test multiple RHS block solve with assembled PCPFLAREINV and a frozen preconditioner after a change in operator values"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -rebuild_solve -ksp_reuse_preconditioner
#
	@echo "Test multiple RHS block solve with a Richardson KSP and PCPFLAREINV with a fixed iteration count"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -ksp_type richardson -ksp_norm_type none -ksp_max_it 30
	@echo "Test multiple RHS block solve with a Richardson KSP and PCAIR with a fixed iteration count"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -ksp_type richardson -ksp_norm_type none -ksp_max_it 10
	@echo "Test multiple RHS block solve with Richardson KSP and PCAIR"
	$(SKIP_SINGLE) ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -ksp_type richardson -ksp_rtol 1e-10 \
	 -check_tol 1e-8
	@echo "Test the block apply of the matrix-free Arnoldi matshell directly, plain and diagonally scaled"
	./shell_block_apply -n 1000 -nrhs 5 -inverse_type 1
	@echo "Test the block apply of the matrix-free Newton matshell directly, plain and diagonally scaled"
	./shell_block_apply -n 1000 -nrhs 5 -inverse_type 2
	@echo "Test the block apply of the matrix-free adaptive Newton matshell directly, plain and diagonally scaled"
	./shell_block_apply -n 1000 -nrhs 5 -inverse_type 10
	@echo "Test the block apply of the matrix-free Neumann matshell directly"
	./shell_block_apply -n 1000 -nrhs 5 -inverse_type 4
#
	@echo ""
	@echo "Test PCApplyTranspose with an assembled PCPFLAREINV"
	$(SKIP_SINGLE) ./pflareinv_apply_transpose
	@echo "Test PCApplyTranspose with an assembled Arnoldi PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_type arnoldi
	@echo "Test PCApplyTranspose with an assembled Newton PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_type newton
	@echo "Test PCApplyTranspose with an assembled Neumann PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_type neumann
	@echo "Test PCApplyTranspose with the assembled non-polynomial PCPFLAREINVs"
	./pflareinv_apply_transpose -pc_pflareinv_type sai
	./pflareinv_apply_transpose -pc_pflareinv_type isai
	./pflareinv_apply_transpose -pc_pflareinv_type wjacobi
	./pflareinv_apply_transpose -pc_pflareinv_type jacobi
	./pflareinv_apply_transpose -pc_pflareinv_type l1jacobi
	@echo "Test PCApplyTranspose with a matrix-free PCPFLAREINV - builds the transposed matshell twin"
	$(SKIP_SINGLE) ./pflareinv_apply_transpose -pc_pflareinv_matrix_free
	@echo "Test PCApplyTranspose with a matrix-free Arnoldi PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type arnoldi
	@echo "Test PCApplyTranspose with a matrix-free Newton PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton
	@echo "Test PCApplyTranspose with a matrix-free Newton no extra PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton_no_extra \
	 -pc_pflareinv_poly_order 10
	@echo "Test PCApplyTranspose with a matrix-free Neumann PCPFLAREINV - the right diagonally scaled path"
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type neumann
	@echo "Test PCApplyTranspose after the operator values change - the twin has to pick up new coefficients"
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton -rebuild
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type neumann -rebuild
	./pflareinv_apply_transpose -pc_pflareinv_type newton -rebuild
	@echo "Test PCPFLAREINV re-setup after toggling -pc_pflareinv_matrix_free through PCSetFromOptions"
	./pflareinv_apply_transpose -pc_pflareinv_type newton -rebuild -toggle_matrix_free
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton -rebuild -toggle_matrix_free
	@echo "Test KSPSolveTranspose through PCPFLAREINV, assembled and matrix-free"
	./pflareinv_apply_transpose -pc_pflareinv_type newton -transpose_solve -ksp_max_it 100
	./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton \
	 -transpose_solve -ksp_max_it 100
	@echo "Test PCApplyTranspose at a size too big for the explicit check"
	./pflareinv_apply_transpose -n 5000 -pc_pflareinv_matrix_free -pc_pflareinv_type newton
#
	@echo ""
	@echo "Test PCApplyTranspose with the default PCAIR - the F point smoothing Kaskade cycle"
	./pcair_apply_transpose
	@echo "Test PCApplyTranspose with PCAIR with C point smoothing - the smoother blocks run in reverse"
	./pcair_apply_transpose -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose with symmetric PCAIR - the restrictor is the transposed prolongator"
	./pcair_apply_transpose -pc_air_symmetric
	@echo "Test PCApplyTranspose with PCAIR with full smoothing up and down - petsc's transposed V-cycle"
	./pcair_apply_transpose -pc_air_full_smoothing_up_and_down
	./pcair_apply_transpose -pc_air_full_smoothing_up_and_down -pc_air_matrix_free_polys
	@echo "Test PCApplyTranspose with matrix-free PCAIR polynomials - the transposed matshell twins"
	./pcair_apply_transpose -pc_air_matrix_free_polys
	@echo "Test PCApplyTranspose with a single level PCAIR - defers to the inner PCMG"
	./pcair_apply_transpose -pc_air_max_levels 1
	@echo "Test PCApplyTranspose after the PCAIR nonzero pattern changes - the hierarchy is rebuilt"
	./pcair_apply_transpose -rebuild_pattern
	@echo "Test KSPSolveTranspose through PCAIR"
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100
#
	@echo ""
	@echo "Test monomial polynomial coefficients with exact zeros, assembled and matrix-free"
	./poly_zero_coeffs
	./poly_zero_coeffs -pc_pflareinv_matrix_free
	./poly_zero_coeffs -pc_pflareinv_type arnoldi
	./poly_zero_coeffs -pc_pflareinv_type arnoldi -pc_pflareinv_matrix_free
#
	@echo ""
	@echo "Test Newton polynomial adds extra roots to purely imaginary roots"
# Skipped in single as there the order 40 polynomial is unstable and the solve does not converge
	$(SKIP_SINGLE) ./newton_imag_roots
	@echo "Test assembled Newton inverses skip zero roots like the matrix-free apply"
	./newton_zero_roots
	@echo "Test the Newton polynomial does not depend on the scale of the operator"
	./newton_scale
#
	@echo ""
	@echo "Test SAI/ISAI with a full sparsity pattern on a dense matrix that needs pivoting give the exact inverse"
	./pflareinv_exact_inverse -pc_pflareinv_type isai
	./pflareinv_exact_inverse -pc_pflareinv_type sai
	@echo "Test SAI gives the minimum norm solution on rank deficient local least-squares systems"
	./pflareinv_sai_rank_deficient
#
	@echo ""
	@echo "Test 3D upwind finite-difference"
	./adv_diff_fd -dim 3 -da_grid_x 10 -da_grid_y 10 -da_grid_z 10 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 4
#
	@echo ""
	@echo "Test high order GMRES polynomials in small linear system"
	./adv_diff_fd -da_grid_x 5 -da_grid_y 5 -pc_type pflareinv -pc_pflareinv_type newton \
	 -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 16 -ksp_max_it 1
	@echo "Test high order GMRES polynomials in small linear system - slightly bigger"
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type pflareinv -pc_pflareinv_type newton \
	 -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 50 -ksp_max_it 1
# 
	@echo ""
	@echo "Test auto truncation with matrix-free Newton polynomials as coarse grid solver" 
	./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -ksp_type richardson -pc_type air \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys \
	 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-2 -ksp_max_it 3 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test improving Z with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_improve_z_its 3 -ksp_max_it 3 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test improving Z with PC regenerated with no sparsity change with 1 iteration"
	./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_improve_z_its 1 -ksp_max_it 3 -pc_air_a_drop 1e-3 -pc_air_inverse_type power			
#
	@echo ""
	@echo "Test improving Z with PC regenerated with no sparsity change"
	./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 3 -ksp_max_it 3 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test improving Z with PC regenerated with no sparsity change with 1 iteration"
	./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 1 -ksp_max_it 3 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test Newton GMRES polynomial on a diagonal matrix"
	./mat_diag -ksp_max_it 1
	@echo "Test Arnoldi GMRES polynomial on a diagonal matrix"
	./mat_diag -pc_pflareinv_type arnoldi -ksp_max_it 1
	@echo "Test Arnoldi GMRES polynomial doesn't stop Arnoldi early on a well-conditioned diagonal matrix"
	$(SKIP_SINGLE) ./mat_diag -pc_pflareinv_type arnoldi -pc_pflareinv_poly_order 10 -ksp_max_it 1 -check_rel_res 2e-14
	@echo "Test Power GMRES polynomial on a diagonal matrix"
	./mat_diag -pc_pflareinv_type power -ksp_max_it 1
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling GMRES polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -pc_air_diag_scale_polys 1 -ksp_max_it 5
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling GMRES polynomial smoothing and lAIR"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -pc_air_diag_scale_polys 1 -pc_air_z_type lair -ksp_max_it 5	
#
	@echo ""
	@echo "Test the PMISR CF splitting directly on a structurally nonsymmetric strength matrix"
	./pmisr_nonsymmetric -n 700
#
	@echo ""
	@echo "Test the modified Leja ordering of the Newton basis roots is invariant to scaling"
	./leja_ordering
#
	@echo ""
	@echo "Test the clustering of the Newton basis roots keeps complex conjugate pairs together"
	./newton_root_clustering
				
#	 
# ~~~~~~~~~~~~~~~~~~~~~~~	 
# Include kokkos examples	 
# ~~~~~~~~~~~~~~~~~~~~~~~
ifeq ($(PETSC_HAVE_KOKKOS),1)
# 
	@echo ""
	@echo "Test AIRG on steady 1D advection KOKKOS"
	./adv_1dk -n 1000 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_pc_side right \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys -ksp_max_it 1 \
	 -vec_type kokkos -mat_type aijkokkos -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG on steady 1D advection with kokkos vecs but a non-kokkos aij matrix"
	./adv_1dk -n 1000 -ksp_max_it 5 -vec_type kokkos -mat_type aij
	@echo "Test AIRG on steady 1D advection with kokkos vecs but a non-kokkos aij matrix with FC smoothing"
	./adv_1d -n 1000 -pc_type air -ksp_max_it 5 -vec_type kokkos -mat_type aij -pc_air_smooth_type fc

endif

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_no_load_serial:
	@echo "Test AIRG with advection and a red-black CF splitting given on the top two grids"
	./adv_diff_fd -da_grid_x 17 -da_grid_y 17 -pc_type air -ksp_max_it 4 -cf_split_redblack 2
	./adv_diff_fd -da_grid_x 17 -da_grid_y 17 -pc_type air -ksp_max_it 4 -cf_split_redblack 2 -pc_air_cf_splitting_type diag_dom
	@echo "Test AIRG with 3D advection and a red-black CF splitting given on the top grid"
	./adv_diff_fd -dim 3 -da_grid_x 9 -da_grid_y 9 -da_grid_z 9 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	@echo "Test AIRG with DG advection and a red-black CF splitting of the cells given on the top grids"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_redblack 2
	./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 4,4,4 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	@echo "Test AIRG with DG advection and CF splittings built from the cell graph of the matrix given on the top grids"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_dg face
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -adv_dg_petscspace_degree 3 -pc_type air -ksp_max_it 3 -cf_split_dg face
	./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 4,4,4 -pc_type air -ksp_max_it 3 -cf_split_dg face
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -curved_velocity -pc_type air -ksp_max_it 4 -cf_split_dg face
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_dg cells
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -adv_dg_petscspace_degree 3 -pc_type air -ksp_max_it 4 -cf_split_dg cells
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_dg cells_random
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_dg face_traces
	./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 4,4,4 -pc_type air -ksp_max_it 3 -cf_split_dg face_traces
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -curved_velocity -pc_type air -ksp_max_it 3 -cf_split_dg face_traces
	@echo "Test AIRG with DG advection on unstructured meshes and CF splittings built from the cell graph of the matrix"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg cells
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg face_traces
	./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg cells
	@echo "Test AIRG with DG advection and exact CF splittings built from the cell graph on several levels"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 3 -cf_split_dg face_exact -cf_split_dg_levels 10
	./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 4,4,4 -pc_type air -ksp_max_it 3 -cf_split_dg face_exact
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_max_it 3 -cf_split_dg cells_exact -cf_split_dg_levels 10
	./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh -adv_dg_petscspace_degree 2 -pc_type air -ksp_max_it 4 \
	 -cf_split_dg face_exact -cf_split_dg_levels 5
	@echo "Test AIRG with SUPG CG advection and a red-black CF splitting given, where Aff isn't diagonal even with a zero strong threshold"
	./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 4 -cf_split_redblack 1 -pc_air_strong_threshold 0
	./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -adv_diff_petscspace_degree 2 -pc_type air -ksp_max_it 4 -cf_split_redblack 2
	@echo "Test PCPFLAREINV adaptive newton basis built with an s-step Arnoldi that reaches the noise floor"
	./ex6f_getcoeffs -m 8 -n 8 -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 40 \
	 -pc_pflareinv_matrix_free -pc_pflareinv_arnoldi_block_size 4
	@echo "Test turning PCAIR reuse sparsity on and off between setups on a pc that is already set up"
	./pcair_option_changes -toggle_reuse_sparsity
	./pcair_option_changes -toggle_reuse_sparsity -pc_air_reuse_sparsity
	./pcair_option_changes -toggle_reuse_sparsity -pc_air_diag_update
	@echo "Test changing the PCAIR smooth type after the setup without a reset, alternating with diagonal updates"
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL)
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -pc_air_matrix_free_polys -pc_air_inverse_type newton_adaptive \
	 -pc_air_coarsest_inverse_type newton_adaptive -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys
	@echo "Test storing and restoring the PCAIR F, C and coarse coefficients while changing the smooth type and diagonal"
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -store_coeffs
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -store_coeffs -nloops 3 -pc_air_matrix_free_polys \
	 -pc_air_inverse_type newton_adaptive -pc_air_coarsest_inverse_type newton_adaptive -pc_air_coarsest_matrix_free_polys
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -store_coeffs -pc_air_matrix_free_polys -pc_air_inverse_type newton \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_poly_order 30
	@echo "Test changing the PCAIR smooth type with several smooths of each type and transposed solves"
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -smooth_f ff -smooth_fc ffc -smooth_c cc -transpose
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -smooth_f ff -smooth_fc fcf -transpose -store_coeffs -pc_air_matrix_free_polys
	@echo "Test changing the PCAIR smooth type with reuse sparsity, which keeps the C point data through a rebuild"
	./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -pc_air_reuse_sparsity
	@echo "Test PCAIR with more levels than the default maximum number of levels"
	./pcair_option_changes -complete_graph -m 18 -nsteps 2 -min_levels 310 -pc_air_max_levels 400 \
	 -pc_air_a_drop 0 -pc_air_r_drop 0 -pc_air_ddc_its 0
	@echo "Test PCPFLAREINVSetPolyCoeffs leaves the inverse that is already built alone until the next setup"
	./pflareinv_setcoeffs -pc_pflareinv_type arnoldi
	./pflareinv_setcoeffs -pc_pflareinv_type arnoldi -pc_pflareinv_matrix_free
	./pflareinv_setcoeffs -pc_pflareinv_type newton
	./pflareinv_setcoeffs -pc_pflareinv_type newton -pc_pflareinv_matrix_free
	./pflareinv_setcoeffs -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 5
	@echo "Test PCAIR get/set polynomial coefficients with a two-level composite coarse grid solver"
	./ex6_getcoeffs -m 10 -n 10 -pc_type air -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys
	@echo "Test PCPFLAREINV get/set polynomial coefficients - two-level composite"
	./ex6_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 5 -pc_pflareinv_composite_outer_order 3
	./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 5 -pc_pflareinv_composite_outer_order 3
	@echo "Test PCAIR with a two-level composite coarse grid solver, C point smoother, and a transposed apply"
	./adv_diff_fd -da_grid_x 60 -da_grid_y 60 -pc_type air -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys -ksp_max_it 5
	./adv_diff_fd -da_grid_x 60 -da_grid_y 60 -pc_type air -pc_air_smooth_type fc -pc_air_c_inverse_type newton_composite -pc_air_c_poly_order 3 -pc_air_c_composite_outer_order 2 -pc_air_matrix_free_polys -ksp_max_it 5
	./pcair_apply_transpose -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys
	@echo "Test PCAIR with a two-level composite F point smoother with lair and lair_sai"
	./adv_diff_fd -da_grid_x 60 -da_grid_y 60 -pc_type air -pc_air_inverse_type newton_composite -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys -pc_air_z_type lair -ksp_max_it 5
	./adv_diff_fd -da_grid_x 60 -da_grid_y 60 -pc_type air -pc_air_inverse_type newton_composite -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys -pc_air_z_type lair_sai -ksp_max_it 5
	@echo "Test PCAIR reuse with a two-level composite F point smoother"
	./ex6f -m 10 -n 10 -pc_air_inverse_type newton_composite -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys -pc_air_z_type lair -regen -pc_air_reuse_sparsity -ksp_max_it 5
	./ex6f -m 10 -n 10 -pc_air_inverse_type newton_composite -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys -pc_air_z_type lair -regen -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -ksp_max_it 5
	@echo "Test multiple RHS block solve with a two-level composite Newton PCPFLAREINV"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 7 -pc_pflareinv_composite_outer_order 5
	@echo "Test multiple RHS block solve with PCAIR with two-level composite smoothers and coarse grid solver"
	./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys \
	 -pc_air_smooth_type fc -pc_air_inverse_type newton_composite -pc_air_z_type lair -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys
	@echo "Test the block apply of the matrix-free two-level composite matshell directly"
	./shell_block_apply -n 1000 -nrhs 5 -inverse_type 11
	@echo "Test PCApplyTranspose with a two-level composite Newton PCPFLAREINV, with a rebuild"
	./pflareinv_apply_transpose -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 7 -pc_pflareinv_composite_outer_order 5 -rebuild
	@echo "Test a transposed solve with a two-level composite Newton PCPFLAREINV"
	./pflareinv_apply_transpose -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 7 -pc_pflareinv_composite_outer_order 5 -transpose_solve
	./pflareinv_setcoeffs -pc_pflareinv_type neumann
	./pflareinv_setcoeffs -pc_pflareinv_type neumann -pc_pflareinv_matrix_free
	@echo "Test the assembled fixed sparsity polynomial inverses on a matrix with empty rows"
	./pflareinv_empty_rows -pc_pflareinv_type arnoldi
	$(SKIP_SINGLE) ./pflareinv_empty_rows -pc_pflareinv_type power
	./pflareinv_empty_rows -pc_pflareinv_type newton
	@echo "Test the coarse perturbations of a PCAIR diagonal update against an explicit calculation, and the C point rows of P"
	./diag_update_check
	./diag_update_check -pc_air_smooth_type fc -pc_air_one_point_classical_prolong 0
	./diag_update_check -pc_air_smooth_type fc -pc_air_constrain_w -pc_air_constrain_z -pc_air_one_point_classical_prolong 0
	./diag_update_check -laplacian -pc_air_symmetric
	./diag_update_check -laplacian -pc_air_symmetric -pc_air_constrain_z -pc_air_smooth_type fc
	@echo "Test adaptive Newton GMRES polynomials on multiples of the identity, where the Arnoldi breaks down after one step"
	@echo "  (the degree search must not reject degree one: with a residual of exactly zero it used to loop forever)"
	./diag_poly -n 100 -constant 49 -pc_pflareinv_type newton_adaptive -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 10 -ksp_max_it 3 -ksp_norm_type unpreconditioned
	./diag_poly -n 37 -constant 0.3 -pc_pflareinv_type newton_adaptive -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 10 -ksp_max_it 3 -ksp_norm_type unpreconditioned
	./diag_poly -n 131 -constant 49 -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 10 -ksp_max_it 3 -ksp_norm_type unpreconditioned
	@echo "Test adaptive Newton GMRES polynomials order 200 keep the leja root order on a diagonal matrix with many more eigenvalues than roots"
	@echo "  (a reordering of the roots chosen from the Hessenberg matrix alone gives a true residual 230 times the reported one here)"
	$(SKIP_SINGLE) ./diag_poly -pc_pflareinv_type newton_adaptive -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 200 -ksp_type gmres -ksp_gmres_restart 50 -ksp_pc_side right -ksp_norm_type unpreconditioned -ksp_rtol 1e-8 -ksp_max_it 5
	@echo "Test rebuilding Newton polynomial inverses from more roots than the sparsity order keeps the requested sparsity"
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 0 -pc_pflareinv_sparsity_order 0
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 1 -pc_pflareinv_sparsity_order 1
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 2 -pc_pflareinv_sparsity_order 2
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 6 -pc_pflareinv_sparsity_order 6
	./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 4 -pc_pflareinv_sparsity_order 0
	@echo "Test the values of Newton polynomial inverses rebuilt from more roots than the sparsity order on a matrix with a full nonzero pattern"
	./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 1 -pc_pflareinv_sparsity_order 1
	./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 3 -pc_pflareinv_sparsity_order 1
	./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 3 -pc_pflareinv_sparsity_order 2
	./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 3 -pc_pflareinv_sparsity_order 3
	@echo "Test a first setup with zero Newton roots still builds the inverse with the requested sparsity"
	$(SKIP_SINGLE) ./ex6_newton_roots_rebuild -zero_root_first -pc_pflareinv_poly_order 8 -pc_pflareinv_sparsity_order 8
	$(SKIP_SINGLE) ./ex6_newton_roots_rebuild -zero_root_first -pc_pflareinv_poly_order 16 -pc_pflareinv_sparsity_order 15
	$(SKIP_SINGLE) ./ex6_newton_roots_rebuild -zero_root_first -pc_pflareinv_poly_order 16 -pc_pflareinv_sparsity_order 16
	@echo "Test PCAIR replaying a growing number of Newton roots with the sparsity order equal to the polynomial order"
	./ex6_setcoeffs_replay -require_resize -pc_air_reuse_sparsity -pc_air_inverse_sparsity_order 16 -c_values 50,8,2,0.5
#
	@echo ""
	@echo "Test AIRG with a diagonal update with a diagonal Aff"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type ffc -pc_air_strong_threshold 0 \
	 -max_extra_its 7
	@echo "Test AIRG with a diagonal update with F point smoothing and a symmetric hierarchy"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL)
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_symmetric
	@echo "Test AIRG with a diagonal update over decades of the diagonal, with ffc smoothing"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type ffc -max_extra_its 5
	@echo "Test AIRG with a diagonal update with matrix-free smoothing"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -max_extra_its 5
	@echo "Test AIRG with a diagonal update keeping and recomputing the polynomial coefficients"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -c_values 0,1 -check_poly_coeffs \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -pc_air_reuse_poly_coeffs
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -c_values 0,1 -check_poly_coeffs
	@echo "Test AIRG with a diagonal update and reuse sparsity, where reuse takes priority"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type ffc -pc_air_reuse_sparsity \
	 -check_reuse
	@echo "Test AIRG with a strong R threshold and a diagonal update, keeping the polynomial coefficients from the first setup"
	./ex6_setcoeffs_replay -pc_air_diag_update -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys \
	 -pc_air_coarsest_diag_scale_polys -pc_air_strong_r_threshold 0.1
	@echo "Test PCAIR keeping the polynomial coefficients of every inverse from the first setup, at each reuse amount"
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_reuse_amount 1 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_reuse_amount 2 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -pc_air_full_smoothing_up_and_down
	@echo "Test PCAIR keeping the number of levels and the coarse grid polynomial coefficients with auto truncation"
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -pc_air_reuse_amount 2 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-1
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-1
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -c_values 8,0.5 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-2
	@echo "Test PCAIR returns no polynomial coefficients for inverses that are not polynomials"
	./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_inverse_type jacobi
	@echo "Test AIRG with a diagonal update that both increases and decreases the diagonal of the base"
	./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc -c_base 1 \
	 -c_values 0,-0.5,-0.9,0.5,2,10 -max_extra_its 12
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, rebuilding, freezing and updating the PC"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_max_time 3 -verify_solution
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_max_time 3 -verify_solution -snes_lag_preconditioner -2 -snes_lag_preconditioner_persists
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_max_time 3 -verify_solution -pc_air_diag_update -max_total_its 1700
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 0.01 -ts_max_time 0.5 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 0.01 -ts_max_time 0.5 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 0.5 -ts_adapt_type basic \
	 -bottom_only_inflow_one -diag_scale false -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 -max_total_its 4200 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, stored coefficients for bands of the time step and a different number of Newton roots in each band, assembled"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton -pc_air_coarsest_inverse_type newton \
	 -pc_air_poly_order 20 -pc_air_coarsest_poly_order 20
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 1e-3 -ts_max_steps 30 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 1e-3 -ts_max_steps 30 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
#
	@echo ""
	@echo "Test AIRG with SUPG CG FEM in 3D unstructured tets"
	./adv_diff_cg_supg -dm_plex_filename data/cube_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_lump
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with tets"
	./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh \
	 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
#
	@echo ""
	@echo "Test solving isotropic diffusion with fast coarsening and near-nullspace"
	./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_z_type lair \
	 -pc_air_smooth_type ffc -pc_air_symmetric -pc_air_constrain_z \
	 -pc_air_cf_splitting_type agg -pc_air_a_drop 1e-5 -pc_air_a_lump \
	 -pc_air_r_drop 0 -ksp_rtol $(KSP_RTOL) -ksp_pc_side right -ksp_max_it 14 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test constrain z on non-grid-aligned advection with fast coarsening"
	./adv_diff_fd -da_grid_x 100 -da_grid_y 100 \
	 -u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 20 \
	 -pc_air_cf_splitting_type pmis -pc_air_inverse_sparsity_order 2 \
	 -pc_air_constrain_z -ksp_converged_reason
	@echo "Test constrain w on non-grid-aligned advection with fast coarsening"
	./adv_diff_fd -da_grid_x 100 -da_grid_y 100 \
	 -u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 15 \
	 -pc_air_cf_splitting_type pmis -pc_air_inverse_sparsity_order 2 \
	 -pc_air_constrain_w -ksp_converged_reason
	@echo "Test constrain z with a deep hierarchy where a coarse constraint vector collapses"
	./adv_diff_fd -da_grid_x 200 -da_grid_y 200 \
	 -u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 14 \
	 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 \
	 -pc_air_constrain_z -ksp_converged_reason
#
	@echo ""
	@echo "Test curved velocity 2D upwind finite-difference"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 5 -curved_velocity
#
	@echo ""
	@echo "Test lAIR on steady 2D structured advection"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 -pc_air_smooth_type ffc \
	 -pc_air_z_type lair -pc_air_inverse_type wjacobi -ksp_max_it 10
	@echo "Test lAIR with l1 Jacobi smoothing on 2D advection"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 -pc_air_smooth_type ffc \
	 -pc_air_z_type lair -pc_air_inverse_type l1jacobi -ksp_max_it 6
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with 0th order sparsity GMRES poly C smooth and faster coarsening"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 -pc_air_smooth_type ffc \
	 -pc_air_c_inverse_sparsity_order 0 -pc_air_strong_threshold 0.99 -pc_air_ddc_its 0 -ksp_max_it 7 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with 0th order sparsity GMRES poly C smooth and multiple DDC its"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 -pc_air_smooth_type ffc \
	 -pc_air_c_inverse_sparsity_order 0 -pc_air_strong_threshold 0.99 -pc_air_ddc_its 2 -pc_air_ddc_fraction 0.02 -ksp_max_it 7 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with 0th order sparsity GMRES poly C smooth and max DD ratio"
	./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 \
	 -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.50001 -ksp_max_it 7 \
	 -pc_air_inverse_type power
#	
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and a small fixed dd ratio"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 6
#	
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and a large fixed dd ratio"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.9 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 11
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with compatible relaxation CF splitting"
	./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 \
	 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 -ksp_max_it 12 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and compatible relaxation CF splitting"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 18
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and compatible relaxation CF splitting with l1 Jacobi"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -pc_air_inverse_type l1jacobi -ksp_max_it 12
#
	@echo ""
	@echo "Test AIRG with poorly scaled SUPG CG FEM, compatible relaxation CF splitting and diagonal scaling"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	 -unit_velocity 0 -pc_air_diag_scale_polys 1 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_max_it 18
#
	@echo ""
	@echo "Test improving Z"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_improve_z_its 3 -ksp_max_it 3 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test improving Z with 1 iteration"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_improve_z_its 1 -ksp_max_it 3	-pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test improving W"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 3 -ksp_max_it 4 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test improving W with 1 iteration"
	./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 1 -ksp_max_it 4	-pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test Newton AIRG on advection for for different orders"
	@set -e; for order in 0 1 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_inverse_type newton -pc_air_poly_order $$order \
		-pc_air_inverse_sparsity_order $$order -ksp_norm_type unpreconditioned -ksp_max_it 6; \
	done
	@echo "Test Newton AIRG on advection for for different orders and fixed sparsity"
	@set -e; for order in 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		for sparsity in $$(seq 1 $$(($$order - 1))); do \
			echo "  --- Testing sparsity order = $$sparsity ---"; \
				./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_inverse_type newton -pc_air_poly_order $$order \
				-pc_air_inverse_sparsity_order $$sparsity -ksp_norm_type unpreconditioned -ksp_max_it 5; \
		done; \
	done

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_no_load_short_parallel:
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "No-load short parallel tests skipped (PETSc configured without MPI)"
else
#
	@echo ""
	@echo "Test AIRG with a diagonal update keeping the polynomial coefficients in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -c_values 0,1 -check_poly_coeffs \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -pc_air_reuse_poly_coeffs
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, stored coefficients for bands of the time step and a different number of Newton roots in each band in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton -pc_air_coarsest_inverse_type newton \
	 -pc_air_poly_order 20 -pc_air_coarsest_poly_order 20 \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
#
	@echo ""
	@echo "Test PCAIR reuse_amount (1=CF splitting only, 2=+SpGEMMs, 3=everything) in Fortran in parallel"
	$(MPIEXEC) -n 2 ./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type power -ksp_max_it 5
	$(MPIEXEC) -n 2 ./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type arnoldi -ksp_max_it 5
	$(MPIEXEC) -n 2 ./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_inverse_type newton -ksp_max_it 5
	@echo "Test PCAIR reuse_amount (1=CF splitting only, 2=+SpGEMMs, 3=everything) in Fortran with diagonal Aff"
	$(MPIEXEC) -n 2 ./ex6f_reuse_amount -m 10 -n 10 -pc_type air -pc_air_strong_threshold 0.0 -ksp_max_it 5
	@echo "Test PCAIR reuse_amount 2 and 3 in Fortran with symmetric AIR in parallel"
	$(MPIEXEC) -n 2 ./ex6f_reuse_amount -m 6 -n 6 -pc_type air -pc_air_symmetric -ksp_max_it 5 -test_reuse_amount_start 2
#
	@echo ""
	@echo "Test PCPFLAREINV with fewer rows than the polynomial order + 1 clamps the order in parallel"
	$(MPIEXEC) -n 2 ./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type arnoldi
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type power
	$(MPIEXEC) -n 2 ./ex6_getcoeffs -m 2 -n 3 -pc_type pflareinv -pc_pflareinv_type newton
	@echo "Test PCPFLAREINV get/set polynomial coefficients - newton basis built with an s-step Arnoldi in parallel"
	$(MPIEXEC) -n 2 ./ex6f_getcoeffs -m 10 -n 10 -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_poly_order 20 -pc_pflareinv_matrix_free \
	 -pc_pflareinv_arnoldi_block_size 4
	@echo "Test PCAIR set polynomial coefficients with a different number of Newton roots in parallel, diagonal update, matrix-free"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_resize -pc_air_diag_update -pc_air_smooth_type fc -test_acc -pc_air_coarsest_inverse_type newton -test_coarse \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test PCAIR replaying recorded Newton roots whose number changes between Pmats in parallel, with processor agglomeration"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -require_resize -pc_air_reuse_sparsity \
	 -pc_air_processor_agglom -pc_air_process_eq_limit 50 -pc_air_subcomm -pc_air_coarsest_subcomm
	@echo "Test block Jacobi with PCPFLAREINV sub-blocks with fewer rows than the polynomial order + 1 in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 2 -da_grid_y 4 -pc_type bjacobi -sub_pc_type pflareinv -sub_pc_pflareinv_type newton
#
	@echo ""
	@echo "Test PCAIR honours KSPSetReusePreconditioner when the pmat values change in place in parallel"
	$(MPIEXEC) -n 2 ./reuse_preconditioner
#
	@echo ""
	@echo "Test assembled PCPFLAREINV set up on PETSC_COMM_SELF and then on PETSC_COMM_WORLD, with re-setups"
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type pflareinv -pc_pflareinv_type arnoldi -pc_pflareinv_sparsity_order 1
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type pflareinv -pc_pflareinv_type newton -pc_pflareinv_sparsity_order 1
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type pflareinv -pc_pflareinv_type isai
	@echo "Test PCAIR set up on PETSC_COMM_SELF and then on PETSC_COMM_WORLD, with re-setups reusing the sparsity"
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type air -pc_air_inverse_type arnoldi -pc_air_reuse_sparsity
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type air -pc_air_inverse_type newton -pc_air_reuse_sparsity
	$(MPIEXEC) -n 2 ./comm_self_then_world -pc_type air -pc_air_inverse_type isai -pc_air_z_type lair \
	 -pc_air_reuse_sparsity
#
	@echo ""
	@echo "Test PCAIR gives back the operators it was given with their reference counts intact in parallel"
	$(MPIEXEC) -n 2 ./operator_refcount -ksp_max_it 3
	$(MPIEXEC) -n 2 ./operator_refcount -ksp_max_it 3 -pc_air_max_levels 1
	$(MPIEXEC) -n 2 ./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10
	@echo "Test the hierarchy stats with only one level are finite in parallel"
	$(MPIEXEC) -n 2 ./operator_refcount -ksp_max_it 3 -pc_air_max_levels 1 -pc_air_print_stats_timings -fp_trap
	$(MPIEXEC) -n 2 ./operator_refcount -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e10 \
	 -pc_air_print_stats_timings -fp_trap
#
	@echo ""
	@echo "Test PCAIR rejects a reuse amount outside 1, 2 or 3 and a DDC fraction > 1 in parallel"
	$(MPIEXEC) -n 2 ./pcair_reuse_amount_range
#
	@echo ""
	@echo "Test PMIS_AGG keeps boundary C points whose strong neighbours are all off-process in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 4 -da_grid_y 64 -da_processors_x 4 -da_processors_y 1 -u 1 -v 0 \
	 -pc_type air -pc_air_cf_splitting_type pmis_agg -ksp_max_it 1
#
	@echo ""
	@echo "Test AIRG with advection and fc smoothing in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_smooth_type fc
	@echo "Test AIRG with coefficients calculated on subcomms with diagonal Aff in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 4 -da_grid_y 4 -pc_type air -ksp_max_it 2 -pc_air_subcomm -pc_air_strong_threshold 0 -pc_air_inverse_type arnoldi
	@echo "Test AIRG with Newton coarse grid solver with extra roots calculated on subcomms in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 6 -da_grid_y 6 -pc_type air -ksp_max_it 3 -pc_air_coarsest_subcomm \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10
	@echo ""
	@echo "Test AIRG with auto truncation that fails before a coarsest grid smaller than the coarse polynomial order in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 \
	 -pc_air_auto_truncate_tol 1e-14 -pc_air_coarsest_inverse_type power -pc_air_coarsest_poly_order 10
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_auto_truncate_start_level 1 \
	 -pc_air_auto_truncate_tol 1e-14 -pc_air_coarsest_inverse_type newton_no_extra -pc_air_coarsest_poly_order 10
	@echo ""
	@echo "Test AIRG with advection and fc smoothing with diagonal sparsity C smoothing in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 3 -pc_air_smooth_type fc -pc_air_c_inverse_sparsity_order 0		
	@echo ""
	@echo "Test AIRG with advection and fixed dd ratio in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 4 -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.9
	@echo ""
	@echo "Test AIRG with advection and compatible relaxation CF splitting in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 4 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1
	@echo ""
	@echo "Test AIRG with advection and PMIS then aggregation CF splitting in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 5 -pc_air_cf_splitting_type pmis_agg
	@echo ""
	@echo "Test AIRG with advection and distance 2 PMIS CF splitting in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -pc_type air -ksp_max_it 6 -pc_air_cf_splitting_type pmis_dist2
	@echo ""
	@echo "Test AIRG with SUPG CG FEM in 2D in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -pc_air_a_lump
	@echo "Test AIRG with SUPG CG FEM in 2D with curved velocity in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity -pc_air_a_lump
	@echo "Test AIRG with SUPG CG FEM in 3D in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 5,5,5 \
	 -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_drop 1e-3 -pc_air_inverse_type power \
	 -pc_air_a_lump -u 1 -v 1 -w 0 -unit_velocity 1
#	
	@echo ""
	@echo "Test AIR with SAI with SUPG CG FEM in 2D in parallel"	 
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
	 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -ksp_max_it 6 -pc_air_inverse_type sai -dm_refine 1	 
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with quads in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
	@echo "Test AIRG with upwind DG FEM in 2D with quads with curved velocity in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity
	@echo "Test backward-Euler TS with upwind DG FEM in 2D with quads in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_diag_scale_polys \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -time_depend -ts_time_step 0.01 -ts_max_steps 5 -bottom_only_inflow_one
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured triangles"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured triangles with curved velocity"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -curved_velocity		 
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with hexs in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_dim 3 -dm_plex_box_faces 8,8,8 \
	 -dm_plex_simplex 0 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with hexs and cycles in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 4 \
	-dm_plex_filename data/annulus_twisted.msh -u 0 -v 0 -w 1		 
#	 
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with tets in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh \
	 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
#	 
	@echo ""
	@echo "Verify solution of upwind DG FEM in 2D with quads in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution
	@echo ""
	@echo "Verify solution of upwind DG FEM in 2D with unstructured triangles in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution
	@echo ""
	@echo "Verify solution of upwind DG FEM in 3D with hexs in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_dim 3 -dm_plex_box_faces 8,8,8 \
	 -dm_plex_simplex 0 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1 -verify_solution	 	
	@echo ""
	@echo "Verify solution of upwind DG FEM in 3D with hexs and cycles in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 1 \
	-dm_plex_filename data/annulus_twisted.msh -verify_solution	 		
#
	@echo ""
	@echo "Test AIRG with GMRES polynomials for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -ksp_max_it 5 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with GMRES polynomials Arnoldi basis for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type arnoldi -pc_air_coarsest_inverse_type arnoldi -ksp_max_it 5
	@echo ""
	@echo "Test lAIR with GMRES polynomial smoothing for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_z_type lair -ksp_max_it 4 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test single level GMRES polynomial preconditioning for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 8
#
	@echo ""
	@echo "Test AIRG with Neumann polynomials for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type neumann -ksp_max_it 5 -pc_air_a_drop 1e-3
	@echo "Test AIRG with Neumann polynomials for 2D finite difference stencil, matrix-free smoothing in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type neumann \
	 -pc_air_matrix_free_polys -ksp_max_it 5 -pc_air_a_drop 1e-3
#
	@echo ""
	@echo "Test AIRG with SAI for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type sai -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with ISAIs for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type isai -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with Weighted Jacobi for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type wjacobi -ksp_max_it 8 -pc_air_a_drop 1e-3
	@echo "Test AIRG with l1 Jacobi for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air -pc_air_inverse_type l1jacobi -ksp_max_it 6 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG with Unweighted Jacobi for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air  -pc_air_inverse_type jacobi -ksp_max_it 5 -pc_air_a_drop 1e-3
# 
	@echo ""
	@echo "Test AIRG as an exact solver for 2D finite difference stencil in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 8 -da_grid_y 8 -pc_type air \
	 -pc_air_strong_threshold 0.0 -pc_air_a_drop 0.0 -pc_air_r_drop 0.0 -pc_air_inverse_type jacobi \
	 -mg_coarse_ksp_type richardson -mg_coarse_ksp_max_it 10 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 1
#
	@echo ""
	@echo "Test auto truncation with matrix-free Newton polynomials as coarse grid solver in parallel" 
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 10 -da_grid_y 10 -ksp_type richardson -pc_type air \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys \
	 -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-2 -ksp_max_it 3 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power	 
# 
	@echo ""
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and not classical prolong in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_one_point_classical_prolong 0	\
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change with constrain w in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_constrain_w	\
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with constrain z and w with the hierarchy capped by max levels in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -pc_air_constrain_z -pc_air_constrain_w -pc_air_max_levels 2
	@echo "Test AIRG with constrain z and w with one level in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -pc_air_constrain_z -pc_air_constrain_w -pc_air_max_levels 1
	@echo "Test AIRG with symmetric and constrain w, which is ignored, in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -pc_air_symmetric -pc_air_constrain_w
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change and 0 strong threshold in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_strong_threshold 0.0	\
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test AIRG with 0th order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with 0th order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test AIRG with 1st order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 1 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with 1st order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 1 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test AIRG with 2nd order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with 2nd order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
	@echo "Test AIRG with 2nd order fixed sparsity GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test AIRG with GMRES polynomials with PC reused with no sparsity change in parallel with 0th order fixed sparsity"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_inverse_sparsity_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power	
	@echo "Test AIRG with GMRES polynomials with PC regenerated with no sparsity change in parallel with 0th order fixed sparsity"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
# 
	@echo ""
	@echo "Test AIRG Newton with 0th order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
	@echo "Test AIRG Newton with 0th order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
# 
	@echo ""
	@echo "Test AIRG Newton with 1st order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 1 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
	@echo "Test AIRG Newton with 1st order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 1 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton	 
# 
	@echo ""
	@echo "Test AIRG Newton with 2nd order GMRES polynomials with PC reused with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
	@echo "Test AIRG Newton with 2nd order GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_poly_order 2 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
	@echo "Test AIRG Newton with 2nd order fixed sparsity GMRES polynomials with PC regenerated with no sparsity change in parallel"
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 2 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton
# 
	@echo ""
	@echo "Test AIRG Newton with GMRES polynomials with PC reused with no sparsity change in parallel with 0th order fixed sparsity"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -ksp_max_it 10 -pc_air_inverse_sparsity_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton	
	@echo "Test AIRG Newton with GMRES polynomials with PC regenerated with no sparsity change in parallel with 0th order fixed sparsity"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -ksp_max_it 3 -pc_air_inverse_sparsity_order 0 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type newton	  	
#
	@echo ""
	@echo "Test AIRG on steady 1D advection in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_pc_side right \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys -ksp_max_it 10 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG with full smoothing up and down converges with an assembled inverse in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -ksp_max_it 25
	@echo "Test AIRG with full smoothing up and down converges with a weighted Jacobi inverse in parallel - guaranteed diagonal inverse"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type wjacobi \
	 -ksp_max_it 45
	@echo "Test AIRG with full smoothing up and down converges with an l1 Jacobi inverse in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type l1jacobi \
	 -ksp_max_it 12
	@echo "Test AIRG with full smoothing up and down converges with an l1 Jacobi inverse on a negated matrix in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -negate -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type l1jacobi \
	 -ksp_max_it 12
	@echo "Test AIRG with full smoothing up and down converges with a Newton polynomial inverse in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -pc_type air -pc_air_full_smoothing_up_and_down -pc_air_inverse_type newton \
	 -pc_air_poly_order 3 -ksp_max_it 15
	@echo "Test distance 2 PMIS on 1D central difference advection in parallel - skew-symmetric off-diagonals must not cancel in the strength matrix"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -skew -pc_type air -pc_air_cf_splitting_type pmis_dist2 -min_levels 3 -ksp_max_it 5
	@echo "Test AIRG with full smoothing up and down converges on 2D advection-diffusion in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 40 -da_grid_y 40 -pc_type air -pc_air_full_smoothing_up_and_down \
	 -ksp_rtol $(KSP_RTOL) -ksp_max_it 30
#
	@echo ""
	@echo "Test multiple RHS block solve with PCPFLAREINV via PCMatApply in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5
	@echo "Test multiple RHS block solve with matrix-free PCPFLAREINV in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free
	@echo "Test multiple RHS block solve with a matrix-free Newton PCPFLAREINV in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_matrix_free -pc_pflareinv_type newton
	@echo "Test multiple RHS block solve with a small two-level composite PCPFLAREINV in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 50 -nrhs 2 -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 3 -pc_pflareinv_composite_outer_order 2
	@echo "Test multiple RHS block solve with PCAIR via PCMatApply in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air
	@echo "Test multiple RHS block solve with PCAIR on host MATDENSE blocks in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -host_blocks
	@echo "Test multiple RHS block solve with a matrix-free diagonally scaled Newton PCAIR in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_inverse_type newton \
	 -pc_air_matrix_free_polys -pc_air_diag_scale_polys
	@echo "Test multiple RHS block solve with symmetric PCAIR in parallel - a transpose restrictor"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_symmetric
	@echo "Test multiple RHS block solve with PCAIR with full smoothing up and down in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_full_smoothing_up_and_down
	@echo "Test multiple RHS block solve with PCAIR with processor agglomeration in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_processor_agglom \
	 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 400
	@echo "Test multiple RHS block solve with PCAIR called twice in parallel - the scratch space is reused"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -second_solve
	@echo "Test multiple RHS block solve with a Richardson KSP and PCAIR in parallel with a fixed iteration count"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -ksp_type richardson -ksp_norm_type none \
	 -ksp_max_it 10
	@echo "Test multiple RHS block solve with PCAIR with the operator values changed between solves in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -rebuild_solve
	@echo "Test multiple RHS block solve with assembled PCPFLAREINV applied twice in parallel - reuses the cached product"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -second_solve
	@echo "Test multiple RHS block solve with assembled PCPFLAREINV rebuilt after a change in operator values in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -rebuild_solve
	@echo "Test the block apply of the matrix-free Arnoldi matshell directly in parallel, plain and diagonally scaled"
	$(MPIEXEC) -n 2 ./shell_block_apply -n 1000 -nrhs 5 -inverse_type 1
	@echo "Test the block apply of the matrix-free Newton matshell directly in parallel, plain and diagonally scaled"
	$(MPIEXEC) -n 2 ./shell_block_apply -n 1000 -nrhs 5 -inverse_type 2
	@echo "Test the block apply of the matrix-free adaptive Newton matshell directly in parallel, plain and diagonally scaled"
	$(MPIEXEC) -n 2 ./shell_block_apply -n 1000 -nrhs 5 -inverse_type 10
	@echo "Test the block apply of the matrix-free Neumann matshell directly in parallel"
	$(MPIEXEC) -n 2 ./shell_block_apply -n 1000 -nrhs 5 -inverse_type 4
#	
	@echo ""
	@echo "Test PCApplyTranspose with an assembled PCPFLAREINV in parallel"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type arnoldi
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type newton
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type neumann
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type wjacobi
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type l1jacobi
	@echo "Test PCApplyTranspose with a matrix-free PCPFLAREINV in parallel - builds the transposed matshell twin"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type arnoldi
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton
	@echo "Test PCApplyTranspose with a matrix-free Neumann PCPFLAREINV in parallel - the right diagonally scaled path"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type neumann
	@echo "Test PCApplyTranspose after the operator values change in parallel"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton -rebuild
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type neumann -rebuild
	@echo "Test PCPFLAREINV re-setup after toggling -pc_pflareinv_matrix_free in parallel"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type newton -rebuild -toggle_matrix_free
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton -rebuild -toggle_matrix_free
	@echo "Test KSPSolveTranspose through PCPFLAREINV in parallel, assembled and matrix-free"
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_type newton -transpose_solve -ksp_max_it 100
	$(MPIEXEC) -n 2 ./pflareinv_apply_transpose -pc_pflareinv_matrix_free -pc_pflareinv_type newton \
	 -transpose_solve -ksp_max_it 100
#
	@echo ""
	@echo "Test PCApplyTranspose with the default PCAIR in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose
	@echo "Test PCApplyTranspose with PCAIR with C point smoothing in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose with PCAIR with full smoothing up and down in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_full_smoothing_up_and_down
	@echo "Test PCApplyTranspose after the PCAIR operator values change in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -rebuild
	@echo "Test KSPSolveTranspose through PCAIR in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100
#
	@echo ""
	@echo "Test monomial polynomial coefficients with exact zeros in parallel, assembled and matrix-free"
	$(MPIEXEC) -n 2 ./poly_zero_coeffs
	$(MPIEXEC) -n 2 ./poly_zero_coeffs -pc_pflareinv_matrix_free
#
	@echo ""
	@echo "Test Newton polynomial adds extra roots to purely imaginary roots in parallel"
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./newton_imag_roots
	@echo "Test assembled Newton inverses skip zero roots like the matrix-free apply in parallel"
	$(MPIEXEC) -n 2 ./newton_zero_roots
	@echo "Test the Newton polynomial does not depend on the scale of the operator in parallel"
	$(MPIEXEC) -n 2 ./newton_scale
#
	@echo ""
	@echo "Test SAI/ISAI with a full sparsity pattern on a dense matrix that needs pivoting give the exact inverse in parallel"
	$(MPIEXEC) -n 2 ./pflareinv_exact_inverse -pc_pflareinv_type isai
	$(MPIEXEC) -n 2 ./pflareinv_exact_inverse -pc_pflareinv_type sai
#
	@echo ""
	@echo "Test 3D upwind finite-difference in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -dim 3 -da_grid_x 10 -da_grid_y 10 -da_grid_z 10 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 4	 
#
	@echo ""
	@echo "Test improving Z with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_improve_z_its 3 -ksp_max_it 3 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test improving W with PC regenerated with no sparsity change in parallel"
	$(MPIEXEC) -n 2 ./ex6f -m 10 -n 10 -regen -pc_air_reuse_sparsity -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 3 -ksp_max_it 3	-pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling GMRES polynomial in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -pc_air_diag_scale_polys 1 -ksp_max_it 5
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling GMRES polynomial smoothing and lAIR in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -pc_air_diag_scale_polys 1 -pc_air_z_type lair -ksp_max_it 5		
#
	@echo ""
	@echo "Test the PMISR CF splitting directly on a structurally nonsymmetric strength matrix in parallel"
	$(MPIEXEC) -n 2 ./pmisr_nonsymmetric -n 700
	$(MPIEXEC) -n 4 ./pmisr_nonsymmetric -n 700
#
	@echo ""
	@echo "Test processor agglomeration picks the smallest stride that meets the process eq limit in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 20 -da_grid_y 20 -pc_type air -ksp_max_it 2 -pc_air_processor_agglom \
	 -pc_air_process_eq_limit 60 -pc_air_print_stats_timings | grep -E "agglomeration onto no cores: +2$$"

#	 
# ~~~~~~~~~~~~~~~~~~~~~~~	 
# Include kokkos examples	 
# ~~~~~~~~~~~~~~~~~~~~~~~
ifeq ($(PETSC_HAVE_KOKKOS),1)
# 
	@echo ""
	@echo "Test AIRG on steady 1D advection in parallel KOKKOS"
	$(MPIEXEC) -n 2 ./adv_1dk -n 1000 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_pc_side right \
	 -pc_air_coarsest_inverse_type newton -pc_air_coarsest_poly_order 10 -pc_air_coarsest_matrix_free_polys -ksp_max_it 10 \
	 -vec_type kokkos -mat_type aijkokkos -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG on steady 1D advection in parallel with kokkos vecs but a non-kokkos aij matrix"
	$(MPIEXEC) -n 2 ./adv_1dk -n 1000 -ksp_max_it 5 -vec_type kokkos -mat_type aij
	@echo "Test AIRG on steady 1D advection in parallel with kokkos vecs but a non-kokkos aij matrix with FC smoothing"
	$(MPIEXEC) -n 2 ./adv_1d -n 1000 -pc_type air -ksp_max_it 5 -vec_type kokkos -mat_type aij -pc_air_smooth_type fc

endif
endif

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_no_load_parallel:
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "No-load parallel tests skipped (PETSc configured without MPI)"
else
	@echo "Test AIRG with advection and a red-black CF splitting given on the top grids in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 17 -da_grid_y 17 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 17 -da_grid_y 17 -pc_type air -ksp_max_it 4 -cf_split_redblack 2 -pc_air_processor_agglom 0
	$(MPIEXEC) -n 2 ./adv_diff_fd -dim 3 -da_grid_x 9 -da_grid_y 9 -da_grid_z 9 -pc_type air -ksp_max_it 3 -cf_split_redblack 1
	$(MPIEXEC) -n 4 ./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_box_faces 8,8 -dm_refine 1 -pc_type air -ksp_max_it 4 \
	 -cf_split_redblack 2 -pc_air_processor_agglom 0
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -dm_plex_simplex 0 -dm_refine 2 -pc_type air -ksp_max_it 4 -cf_split_redblack 1 -pc_air_strong_threshold 0
	$(MPIEXEC) -n 3 ./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_box_faces 8,8 -dm_refine 1 -pc_type air -ksp_max_it 3 -cf_split_dg face
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg face
	$(MPIEXEC) -n 3 ./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_box_faces 8,8 -dm_refine 1 -pc_type air -ksp_max_it 4 -cf_split_dg cells
	$(MPIEXEC) -n 3 ./adv_dg_upwind -dm_plex_simplex 0 -dm_plex_box_faces 8,8 -dm_refine 1 -pc_type air -ksp_max_it 4 -cf_split_dg face_traces \
	 -pc_air_processor_agglom 0
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg cells
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh -pc_type air -ksp_max_it 4 -cf_split_dg face_traces \
	 -pc_air_processor_agglom 0
	$(MPIEXEC) -n 3 ./adv_diff_cg_supg -dm_plex_simplex 0 -dm_plex_box_faces 8,8 -dm_refine 1 -adv_diff_petscspace_degree 2 -pc_type air \
	 -ksp_max_it 5 -cf_split_redblack 1
	@echo "Test processor agglomeration with the device partitioner in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom \
	 -pc_air_processor_agglom_type device
	@echo "Test processor agglomeration with the device partitioner and coefficients calculated on subcomms in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom \
	 -pc_air_processor_agglom_type device -pc_air_subcomm -pc_air_inverse_type arnoldi \
	 -pc_air_coarsest_subcomm -pc_air_coarsest_inverse_type newton
	@echo "Test processor agglomeration with the device partitioner with upwind DG FEM in 2D with unstructured triangles in parallel"
	$(MPIEXEC) -n 4 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -dm_refine 2 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom -pc_air_processor_agglom_type device
	@echo "Test processor agglomeration with the device partitioner and lAIR in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom \
	 -pc_air_processor_agglom_type device -pc_air_z_type lair
	@echo "Test multiple RHS block solve with a two-level composite PCPFLAREINV in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_pflareinv_type newton_composite -pc_pflareinv_poly_order 7 -pc_pflareinv_composite_outer_order 5
	@echo "Test multiple RHS block solve with PCAIR with two-level composite smoothers and coarse grid solver in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys \
	 -pc_air_smooth_type fc -pc_air_inverse_type newton_composite -pc_air_z_type lair -pc_air_poly_order 3 -pc_air_composite_outer_order 2 -pc_air_matrix_free_polys
	@echo "Test PCAIR with two-level composite coarse grid solver and C point smoother, coefficients calculated on subcomms, with a view"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 40 -da_grid_y 40 -pc_type air -ksp_max_it 10 -pc_air_processor_agglom -pc_air_process_eq_limit 50 -pc_air_subcomm -pc_air_coarsest_subcomm \
	 -pc_air_coarsest_inverse_type newton_composite -pc_air_coarsest_poly_order 5 -pc_air_coarsest_composite_outer_order 3 -pc_air_coarsest_matrix_free_polys \
	 -pc_air_smooth_type fc -pc_air_c_inverse_type newton_composite -pc_air_c_poly_order 3 -pc_air_c_composite_outer_order 2 -pc_air_matrix_free_polys -ksp_view
	@echo "Test adaptive Newton GMRES polynomials order 200 keep the leja root order on a diagonal matrix with many more eigenvalues than roots in parallel"
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./diag_poly -pc_pflareinv_type newton_adaptive -pc_pflareinv_matrix_free -pc_pflareinv_poly_order 200 -ksp_type gmres -ksp_gmres_restart 50 -ksp_pc_side right -ksp_norm_type unpreconditioned -ksp_rtol 1e-8 -ksp_max_it 5
	@echo "Test PCPFLAREINV adaptive newton basis built with an s-step Arnoldi that reaches the noise floor in parallel"
	$(MPIEXEC) -n 2 ./ex6f_getcoeffs -m 8 -n 8 -pc_type pflareinv -pc_pflareinv_type newton_adaptive -pc_pflareinv_poly_order 40 \
	 -pc_pflareinv_matrix_free -pc_pflareinv_arnoldi_block_size 4
	@echo "Test turning PCAIR reuse sparsity on and off between setups on a pc that is already set up"
	$(MPIEXEC) -n 3 ./pcair_option_changes -toggle_reuse_sparsity
	$(MPIEXEC) -n 3 ./pcair_option_changes -toggle_reuse_sparsity -pc_air_diag_update
	@echo "Test changing the PCAIR smooth type after the setup without a reset in parallel"
	$(MPIEXEC) -n 3 ./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -m 30
	$(MPIEXEC) -n 3 ./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -m 30 -pc_air_matrix_free_polys \
	 -pc_air_coarsest_inverse_type newton_adaptive -pc_air_coarsest_matrix_free_polys
	$(MPIEXEC) -n 3 ./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -m 30 -store_coeffs -pc_air_matrix_free_polys \
	 -pc_air_inverse_type newton_adaptive -pc_air_coarsest_inverse_type newton_adaptive -pc_air_coarsest_matrix_free_polys
	$(MPIEXEC) -n 3 ./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -m 30 -smooth_f ff -smooth_fc ffc -smooth_c cc -transpose
	$(MPIEXEC) -n 3 ./pcair_smooth_type_switch -ksp_rtol $(KSP_RTOL) -m 30 -pc_air_reuse_sparsity
	@echo "Test PCPFLAREINVSetPolyCoeffs leaves the inverse that is already built alone until the next setup"
	$(MPIEXEC) -n 2 ./pflareinv_setcoeffs -pc_pflareinv_type arnoldi -pc_pflareinv_matrix_free
	$(MPIEXEC) -n 2 ./pflareinv_setcoeffs -pc_pflareinv_type newton -pc_pflareinv_matrix_free
	@echo "Test the assembled fixed sparsity polynomial inverses on a matrix with empty rows"
	$(MPIEXEC) -n 2 ./pflareinv_empty_rows -pc_pflareinv_type arnoldi
	$(MPIEXEC) -n 2 ./pflareinv_empty_rows -pc_pflareinv_type newton
	@echo "Test the coarse perturbations of a PCAIR diagonal update against an explicit calculation, and the C point rows of P"
	$(MPIEXEC) -n 2 ./diag_update_check -pc_air_smooth_type fc -pc_air_one_point_classical_prolong 0
	$(MPIEXEC) -n 2 ./diag_update_check -laplacian -pc_air_symmetric
	$(MPIEXEC) -n 4 ./diag_update_check -n 200 -ksp_max_it 5 -pc_air_processor_agglom 1 -pc_air_processor_agglom_ratio 1.01 \
	 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 500
	$(MPIEXEC) -n 4 ./diag_update_check -n 200 -ksp_max_it 5 -laplacian -pc_air_symmetric -pc_air_processor_agglom 1 \
	 -pc_air_processor_agglom_ratio 1.01 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 500
	@echo "Test rebuilding Newton polynomial inverses from more roots than the sparsity order keeps the requested sparsity in parallel"
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 1 -pc_pflareinv_sparsity_order 1
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 6 -pc_pflareinv_sparsity_order 2
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 6 -pc_pflareinv_sparsity_order 6
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -pc_pflareinv_poly_order 4 -pc_pflareinv_sparsity_order 0
	@echo "Test a first setup with zero Newton roots still builds the inverse with the requested sparsity in parallel"
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -zero_root_first -pc_pflareinv_poly_order 8 -pc_pflareinv_sparsity_order 8
	@echo "Test the values of Newton polynomial inverses rebuilt from more roots than the sparsity order on a matrix with a full nonzero pattern in parallel"
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 1 -pc_pflareinv_sparsity_order 1
	$(MPIEXEC) -n 2 ./ex6_newton_roots_rebuild -dense -n 4 -pc_pflareinv_poly_order 3 -pc_pflareinv_sparsity_order 2
#
	@echo ""
	@echo "Test AIRG with a diagonal update in parallel with F point smoothing, with processor agglomeration"
	$(MPIEXEC) -n 2 ./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_process_eq_limit 400
	@echo "Test AIRG with a diagonal update in parallel, with processor agglomeration"
	$(MPIEXEC) -n 2 ./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc \
	 -pc_air_process_eq_limit 400 -max_extra_its 5
	$(MPIEXEC) -n 2 ./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc -c_base 1 \
	 -c_values 0,-0.5,-0.9,0.5,2,10 -pc_air_process_eq_limit 400 -max_extra_its 12
	@echo "Test AIRG with a diagonal update recomputing the polynomial coefficients in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_diag_update -n 30 -pc_type air -ksp_rtol $(KSP_RTOL) -c_values 0,1 -check_poly_coeffs
	@echo "Test AIRG with a strong R threshold and a diagonal update, keeping the polynomial coefficients from the first setup in parallel"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_diag_update -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys \
	 -pc_air_coarsest_diag_scale_polys -pc_air_strong_r_threshold 0.1
	@echo "Test PCAIR keeping the polynomial coefficients of every inverse from the first setup, at each reuse amount in parallel"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_reuse_amount 1 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_reuse_amount 2 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys \
	 -pc_air_strong_r_threshold 0.1 -pc_air_smooth_type fc -pc_air_c_inverse_type newton -pc_air_coarsest_inverse_type newton
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -pc_air_full_smoothing_up_and_down
	@echo "Test PCAIR keeping the number of levels and the coarse grid polynomial coefficients with auto truncation in parallel"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -pc_air_reuse_amount 2 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-1
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-1
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -n 20 \
	 -c_values 8,0.5 -pc_air_coarsest_inverse_type newton -pc_air_auto_truncate_start_level 1 -pc_air_auto_truncate_tol 1e-2
	@echo "Test PCAIR returns no polynomial coefficients for inverses that are not polynomials in parallel"
	$(MPIEXEC) -n 2 ./ex6_setcoeffs_replay -pc_air_reuse_sparsity -pc_air_inverse_type jacobi
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection and a diagonal update in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_max_time 3 -verify_solution -pc_air_diag_update -max_total_its 1700
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 0.01 -ts_max_time 0.5 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 0.5 -ts_adapt_type basic \
	 -bottom_only_inflow_one -diag_scale false -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 -max_total_its 4200 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, stored coefficients for bands of the time step and a different number of Newton roots in each band, assembled in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton -pc_air_coarsest_inverse_type newton \
	 -pc_air_poly_order 20 -pc_air_coarsest_poly_order 20
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 30 -da_grid_y 30 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_steps 20 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test adaptive backward-Euler TS with upwind DG FEM in 2D with quads, keeping the mass matrix, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 1e-3 -ts_max_steps 30 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 2 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -time_depend -ts_time_step 1e-3 -ts_max_steps 30 -ts_adapt_type basic -bottom_only_inflow_one -diag_scale false \
	 -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
#
	@echo ""
	@echo "Test AIRG with SUPG CG FEM in 3D unstructured tets in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -dm_plex_filename data/cube_unstruc.msh -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4 -pc_air_a_lump
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 3D with tets in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/cube_unstruc.msh \
	 -pc_type air -pc_air_a_lump \
	 -ksp_type richardson -ksp_norm_type unpreconditioned -ksp_max_it 4
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with 0th order sparsity GMRES poly C smooth and max DD ratio in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 \
	 -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.50001 -ksp_max_it 7 \
	 -pc_air_inverse_type power
#	
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and a small fixed dd ratio in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 6
#	
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and a large fixed dd ratio in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type diag_dom -pc_air_strong_threshold 0.9 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 11
#
	@echo ""
	@echo "Test AIRG on steady 2D structured advection with compatible relaxation CF splitting in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-4 \
	 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 -ksp_max_it 12 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and compatible relaxation CF splitting in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -ksp_max_it 18
	@echo "Test AIRG with upwind DG FEM in 2D with unstructured quads and compatible relaxation CF splitting with l1 Jacobi in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -ksp_type richardson \
	 -ksp_norm_type unpreconditioned -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_rtol $(KSP_RTOL) -dm_refine 2 -pc_air_a_drop 1e-6 -pc_air_r_drop 1e-6 -pc_air_inverse_type l1jacobi -ksp_max_it 12
#
	@echo ""
	@echo "Test AIRG with poorly scaled SUPG CG FEM, compatible relaxation CF splitting and diagonal scaling in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	 -unit_velocity 0 -pc_air_diag_scale_polys 1 -pc_air_cf_splitting_type cr -pc_air_strong_threshold 0.1 \
	 -ksp_max_it 18
#
	@echo ""
	@echo "Test solving isotropic diffusion with fast coarsening and near-nullspace in parallel"
	$(MPIEXEC) -n 4 ./adv_diff_fd -u 0 -v 0 -alpha 1.0 -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_z_type lair \
	 -pc_air_smooth_type ffc -pc_air_symmetric -pc_air_constrain_z \
	 -pc_air_cf_splitting_type agg -pc_air_a_drop 1e-5 -pc_air_a_lump \
	 -pc_air_r_drop 0 -ksp_rtol $(KSP_RTOL) -ksp_pc_side right -ksp_max_it 14 \
	 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test constrain z on non-grid-aligned advection with fast coarsening in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 \
	 -u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 20 \
	 -pc_air_cf_splitting_type pmis -pc_air_inverse_sparsity_order 2 \
	 -pc_air_constrain_z -ksp_converged_reason
	@echo "Test constrain z with a deep hierarchy where a coarse constraint vector collapses in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 200 -da_grid_y 200 \
	 -u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 14 \
	 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 \
	 -pc_air_constrain_z -ksp_converged_reason
#
	@echo ""
	@echo "Test curved velocity 2D upwind finite-difference in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -ksp_pc_side right \
	 -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -ksp_max_it 5 -curved_velocity
#
	@echo ""
	@echo "Test matrix-free polynomials down to a level with two coupled F points in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 16 -da_grid_y 16 -pc_type air -ksp_pc_side right -ksp_max_it 5 \
	 -pc_air_strong_threshold 0.5 -pc_air_matrix_free_polys -pc_air_coarse_eq_limit 1
#
	@echo ""
	@echo "Test improving Z in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_improve_z_its 3 -ksp_max_it 3 \
	 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test improving W in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_one_point_classical_prolong 0 \
	 -pc_air_improve_w_its 3 -ksp_max_it 4 -pc_air_a_drop 1e-3 -pc_air_inverse_type power
#
	@echo ""
	@echo "Test Newton AIRG on advection for for different orders in parallel"
	@set -e; for order in 0 1 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_inverse_type newton -pc_air_poly_order $$order \
		-pc_air_inverse_sparsity_order $$order -ksp_norm_type unpreconditioned -ksp_max_it 6; \
	done
	@echo "Test Newton AIRG on advection for for different orders and fixed sparsity in parallel"
	@set -e; for order in 2 3 4 5 6; do \
		echo "--- Testing order = $$order ---"; \
		for sparsity in $$(seq 1 $$(($$order - 1))); do \
			echo "  --- Testing sparsity order = $$sparsity ---"; \
				$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 50 -da_grid_y 50 -pc_type air -pc_air_inverse_type newton -pc_air_poly_order $$order \
				-pc_air_inverse_sparsity_order $$sparsity -ksp_norm_type unpreconditioned -ksp_max_it 5; \
		done; \
	done
ifeq ($(PETSC_HAVE_KOKKOS),1)
	@echo "Test processor agglomeration moves both agglomerated coarse matrices on the device in parallel KOKKOS"
	$(MPIEXEC) -n 4 ./adv_diff_fd -da_grid_x 100 -da_grid_y 100 -pc_type air -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom \
	 -pc_air_processor_agglom_type device -dm_mat_type aijkokkos -dm_vec_type kokkos -info :sys \
	 > agglom_device.log && test $$(grep -c "^\[0\] .*Device migration of" agglom_device.log) -ge 2
endif
endif

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_medium_serial:

#
	@echo ""
	@set -e; for size in $$(seq 100 20 200); do \
		echo "--- Testing size = $$size x $$size ---"; \
		./adv_diff_fd -da_grid_x $$size -da_grid_y $$size -pc_type air -ksp_pc_side right \
	    -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 -ksp_max_it 6; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_fd ---"
	@set -e; for size in 100 200 400 800; do \
		echo "--- Testing size = $$size x $$size ---"; \
		./adv_diff_fd -da_grid_x $$size -da_grid_y $$size -pc_type air -ksp_pc_side right \
	    -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 -ksp_max_it 6; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_fd with constrained grid transfers ---"
	@set -e; for size in 100 200 400; do \
		echo "--- Testing size = $$size x $$size ---"; \
		./adv_diff_fd -da_grid_x $$size -da_grid_y $$size \
		-u 0.816496580927726 -v 0.5773502691896258 -pc_type air \
		-ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -ksp_max_it 18 \
		-pc_air_smooth_type ffc \
		-pc_air_cf_splitting_type pmis -pc_air_inverse_sparsity_order 2 \
		-pc_air_constrain_z -ksp_converged_reason; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_cg_supg with unstructured mesh ---"
	@set -e; for refine in 2 3 4; do \
		echo "--- Testing refinement = $$refine ---"; \
		./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 8; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_cg_supg with unstructured mesh and curved velocity ---"
	@set -e; for refine in 2 3 4; do \
		echo "--- Testing refinement = $$refine ---"; \
		./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-curved_velocity -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 8; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_dg_upwind with unstructured mesh ---"
	@set -e; for refine in 0 1 2; do \
		echo "--- Testing refinement = $$refine ---"; \
		./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 6; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_dg_upwind with unstructured mesh and quadratic basis functions ---"
	@set -e; for refine in 0 1 2; do \
		echo "--- Testing refinement = $$refine ---"; \
		./adv_dg_upwind -adv_dg_petscspace_degree 2 -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 7; \
	done
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling power basis GMRES polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type power -ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling Arnoldi basis GMRES polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type arnoldi -ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling Newton basis GMRES polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type newton -ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling power basis GMRES polynomial matrix-free smoothing"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type power -pc_air_matrix_free_polys \
	-ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling Arnoldi basis GMRES polynomial matrix-free smoothing"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type arnoldi -pc_air_matrix_free_polys \
	-ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling Newton basis GMRES polynomial matrix-free smoothing"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -pc_air_inverse_type newton -pc_air_matrix_free_polys \
	-ksp_max_it 8	
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling coarsest grid Newton GMRES polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -ksp_max_it 8 \
	-pc_air_max_levels 3 \
	-pc_air_coarsest_matrix_free_polys 1 -pc_air_coarsest_inverse_type newton \
	-pc_air_coarsest_poly_order 100 -pc_air_coarsest_diag_scale_polys 1
#
	@echo ""
	@echo "Test poorly scaled matrix fixed with diagonal scaling coarsest grid Newton GMRES polynomial auto truncate"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_diag_scale_polys 1 -ksp_max_it 8 \
	-pc_air_auto_truncate_tol 1e-1 -pc_air_auto_truncate_start_level 1 -pc_air_coarsest_matrix_free_polys 1 \
	-pc_air_coarsest_inverse_type newton \
	-pc_air_coarsest_poly_order 100 -pc_air_coarsest_diag_scale_polys 1	
#
	@echo ""
	@echo "Test poorly scaled matrix with Neumann polynomial"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_inverse_type neumann -ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix with Neumann polynomial matrix-free smoothing"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_inverse_type neumann -pc_air_matrix_free_polys \
	-ksp_max_it 8
#
	@echo ""
	@echo "Test poorly scaled matrix with ISAI"
	./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned -curved_velocity \
	-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -dm_plex_filename data/square_unstruc.msh \
	-unit_velocity 0 -dm_refine 3 -pc_air_inverse_type isai -ksp_max_it 8	
#	
	@echo "Verify long time solution with backward-Euler TS with upwind DG FEM in 2D"
	./adv_dg_upwind -dm_plex_filename data/square_unstruc.msh -pc_type air -pc_air_diag_scale_polys \
	 -ksp_type richardson -ksp_norm_type unpreconditioned \
	 -time_depend -ts_time_step 0.01 -ts_max_time 2.5 -bottom_only_inflow_one	-verify_solution								

#
	@echo ""
	@echo "PCAIR PCApplyTranspose - the bulk of the configurations; the essential ones are in the short tests"
	@echo "Test PCApplyTranspose with PCAIR with C point smoothing - the smoother blocks run in reverse"
	./pcair_apply_transpose -pc_air_smooth_type fc
	./pcair_apply_transpose -pc_air_smooth_type ffc
	./pcair_apply_transpose -pc_air_smooth_type cf
	@echo "Test PCApplyTranspose with PCAIR with a C point inverse different to the F point one"
	./pcair_apply_transpose -pc_air_smooth_type fc -pc_air_c_inverse_type wjacobi
	./pcair_apply_transpose -pc_air_smooth_type fcf -pc_air_c_inverse_type newton
	@echo "Test PCApplyTranspose with symmetric PCAIR - the restrictor is the transposed prolongator"
	./pcair_apply_transpose -pc_air_symmetric -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose with PCAIR with full smoothing up and down - petsc's transposed V-cycle"
	./pcair_apply_transpose -pc_air_full_smoothing_up_and_down -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose with matrix-free PCAIR polynomials - the transposed matshell twins"
	./pcair_apply_transpose -pc_air_matrix_free_polys -pc_air_smooth_type fcf
	./pcair_apply_transpose -pc_air_matrix_free_polys -pc_air_inverse_type newton
	@echo "Test PCApplyTranspose with a matrix-free PCAIR coarse grid solver"
	./pcair_apply_transpose -pc_air_coarsest_matrix_free_polys
	./pcair_apply_transpose -pc_air_coarsest_matrix_free_polys -pc_air_coarsest_inverse_type newton
	@echo "Test PCApplyTranspose with diagonally scaled PCAIR polynomials - the scaling transposes too"
	./pcair_apply_transpose -pc_air_diag_scale_polys
	./pcair_apply_transpose -pc_air_diag_scale_polys -pc_air_matrix_free_polys
	./pcair_apply_transpose -pc_air_coarsest_diag_scale_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test PCApplyTranspose with every PCAIR inverse type"
	$(SKIP_SINGLE) ./pcair_apply_transpose -pc_air_inverse_type power
	./pcair_apply_transpose -pc_air_inverse_type arnoldi
	./pcair_apply_transpose -pc_air_inverse_type newton
	./pcair_apply_transpose -pc_air_inverse_type newton_no_extra -pc_air_poly_order 10
	./pcair_apply_transpose -pc_air_inverse_type neumann
	./pcair_apply_transpose -pc_air_inverse_type sai
	./pcair_apply_transpose -pc_air_inverse_type isai
	./pcair_apply_transpose -pc_air_inverse_type wjacobi
	./pcair_apply_transpose -pc_air_inverse_type jacobi
	./pcair_apply_transpose -pc_air_inverse_type l1jacobi
	@echo "Test PCApplyTranspose with a PCAIR coarse grid inverse type of its own"
	./pcair_apply_transpose -pc_air_coarsest_inverse_type newton
	./pcair_apply_transpose -pc_air_coarsest_inverse_type jacobi
	@echo "Test PCApplyTranspose with the PCAIR Z types and lAIR distances"
	./pcair_apply_transpose -pc_air_z_type product
	./pcair_apply_transpose -pc_air_z_type lair
	./pcair_apply_transpose -pc_air_z_type lair -pc_air_lair_distance 1
	./pcair_apply_transpose -pc_air_z_type lair -pc_air_lair_distance 3
	./pcair_apply_transpose -pc_air_z_type lair_sai
	@echo "Test PCApplyTranspose with a classical PCAIR prolongator rather than the one point one"
	./pcair_apply_transpose -pc_air_one_point_classical_prolong 0
	./pcair_apply_transpose -pc_air_one_point_classical_prolong 0 -pc_air_improve_w_its 2
	@echo "Test PCApplyTranspose with constrained PCAIR grid-transfer operators"
	./pcair_apply_transpose -pc_air_constrain_z
	./pcair_apply_transpose -pc_air_constrain_w -pc_air_one_point_classical_prolong 0
	./pcair_apply_transpose -pc_air_constrain_z -pc_air_constrain_w -pc_air_one_point_classical_prolong 0
	@echo "Test PCApplyTranspose with a lumped and a dropped PCAIR A"
	./pcair_apply_transpose -pc_air_a_lump
	./pcair_apply_transpose -pc_air_a_lump -pc_air_a_drop 1e-3
	@echo "Test PCApplyTranspose with a direct and an iterative PCAIR coarse grid solve"
	./pcair_apply_transpose -mg_coarse_pc_type lu
	./pcair_apply_transpose -mg_coarse_ksp_type richardson -mg_coarse_ksp_max_it 3 \
	 -mg_coarse_ksp_norm_type none
	@echo "Test PCApplyTranspose with a single level PCAIR - defers to the inner PCMG"
	./pcair_apply_transpose -pc_air_max_levels 1 -pc_air_coarsest_matrix_free_polys
	./pcair_apply_transpose -pc_air_max_levels 1 -pc_air_coarsest_inverse_type jacobi
	@echo "Test PCApplyTranspose with a two level PCAIR"
	./pcair_apply_transpose -pc_air_max_levels 2
	./pcair_apply_transpose -pc_air_max_levels 2 -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose after the PCAIR operator values change - the same nonzero pattern"
	./pcair_apply_transpose -rebuild
	./pcair_apply_transpose -rebuild -pc_air_smooth_type fcf
	./pcair_apply_transpose -rebuild -pc_air_matrix_free_polys
	$(SKIP_SINGLE) ./pcair_apply_transpose -rebuild -pc_air_reuse_sparsity
	$(SKIP_SINGLE) ./pcair_apply_transpose -rebuild -pc_air_reuse_sparsity -pc_air_reuse_poly_coeffs
	@echo "Test PCApplyTranspose after the PCAIR nonzero pattern changes - the hierarchy is rebuilt"
	./pcair_apply_transpose -rebuild_pattern -pc_air_smooth_type fcf
	./pcair_apply_transpose -rebuild_pattern -pc_air_full_smoothing_up_and_down
	@echo "Test PCApplyTranspose with PCAIR on a 2D upwind advection-diffusion operator"
	./pcair_apply_transpose -dim 2 -n 20
	./pcair_apply_transpose -dim 2 -n 20 -pc_air_smooth_type fcf
	./pcair_apply_transpose -dim 2 -n 20 -pc_air_z_type lair
	./pcair_apply_transpose -dim 2 -n 20 -pc_air_full_smoothing_up_and_down
	./pcair_apply_transpose -dim 2 -n 20 -pc_air_matrix_free_polys -rebuild
	./pcair_apply_transpose -dim 2 -n 20 -rebuild_pattern
	@echo "Test KSPSolveTranspose through PCAIR"
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_smooth_type fcf
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_symmetric
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -mg_coarse_pc_type lu
	./pcair_apply_transpose -dim 2 -n 20 -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_matrix_free_polys
	@echo "Test KSPSolveTranspose through PCAIR with full smoothing up and down - petsc's transposed v-cycle"
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_full_smoothing_up_and_down -pc_air_matrix_free_polys
	./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 -its_slack 4 \
	 -pc_air_full_smoothing_up_and_down -pc_air_inverse_type wjacobi
	./pcair_apply_transpose -dim 2 -n 20 -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 -its_slack 4 \
	 -pc_air_full_smoothing_up_and_down
	@echo "Test PCApplyTranspose with PCAIR at a size too big for the explicit check"
	./pcair_apply_transpose -n 5000
	./pcair_apply_transpose -n 5000 -pc_air_matrix_free_polys -pc_air_smooth_type fcf
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection and a diagonal update, where the time step grows"
	./adv_diff_fd_ts -da_grid_x 100 -da_grid_y 100 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_time 2 -verify_solution \
	 -pc_air_diag_update -max_total_its 3300
	./adv_diff_fd_ts -da_grid_x 100 -da_grid_y 100 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_time 2 -verify_solution \
	 -pc_air_diag_update -pc_air_matrix_free_polys -max_total_its 3300
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads and a diagonal update, where the time step grows"
	$(SKIP_SINGLE) ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 -ts_adapt_type basic \
	 -bottom_only_inflow_one -pc_air_diag_update -max_total_its 3200
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 -ts_adapt_type basic \
	 -bottom_only_inflow_one -pc_air_diag_update -pc_air_matrix_free_polys -max_total_its 3200
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads and a diagonal update with scaled polynomials, where the time step grows"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) -ksp_pc_side right \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 -ts_adapt_type basic \
	 -bottom_only_inflow_one -pc_air_diag_update -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -max_total_its 3500
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_diff_fd_ts -da_grid_x 100 -da_grid_y 100 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_time 2 -verify_solution \
	 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 -max_total_its 2300 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads, built at the largest time step, and stored coefficients for bands of the time step"
	./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 -ts_adapt_type basic \
	 -bottom_only_inflow_one -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 -max_total_its 3000 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_medium_parallel:
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "Medium parallel tests skipped (PETSc configured without MPI)"
else

#
	@echo ""
	@set -e; for size in $$(seq 100 20 200); do \
		echo "--- Testing size = $$size x $$size ---"; \
		$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x $$size -da_grid_y $$size -pc_type air -ksp_pc_side right \
	    -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 -ksp_max_it 6 \
		 -unit_velocity 0; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_fd in parallel ---"
	@set -e; for size in 100 200 400 800; do \
		echo "--- Testing size = $$size x $$size ---"; \
		$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x $$size -da_grid_y $$size -pc_type air -ksp_pc_side right \
	    -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 -pc_air_a_lump -pc_air_a_drop 1e-5 -pc_air_strong_threshold 0.99 -ksp_max_it 6 \
		 -unit_velocity 0; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_cg_supg with unstructured mesh in parallel ---"
	@set -e; for refine in 2 3 4; do \
		echo "--- Testing refinement = $$refine ---"; \
		$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 8; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_diff_cg_supg with unstructured mesh and curved velocity in parallel ---"
	@set -e; for refine in 2 3 4; do \
		echo "--- Testing refinement = $$refine ---"; \
		$(MPIEXEC) -n 2 ./adv_diff_cg_supg -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-curved_velocity -ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-pc_air_a_lump -dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 8; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_dg_upwind with unstructured mesh in parallel ---"
	@set -e; for refine in 0 1 2; do \
		echo "--- Testing refinement = $$refine ---"; \
		$(MPIEXEC) -n 2 ./adv_dg_upwind -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 6; \
	done
#
	@echo ""
	@echo "--- Running scaling study on adv_dg_upwind with unstructured mesh and quadratic basis functions in parallel ---"
	@set -e; for refine in 0 1 2; do \
		echo "--- Testing refinement = $$refine ---"; \
		$(MPIEXEC) -n 2 ./adv_dg_upwind -adv_dg_petscspace_degree 2 -pc_type air -ksp_type richardson -ksp_norm_type unpreconditioned \
		-ksp_rtol $(KSP_RTOL) -ksp_atol 1e-50 \
		-dm_plex_filename data/square_unstruc.msh -dm_refine $$refine -ksp_max_it 7; \
	done
#
	@echo ""
	@echo "PCAIR PCApplyTranspose in parallel - the bulk of the configurations; the essential ones are in the short tests"
	@echo "Test PCApplyTranspose with the default PCAIR in parallel"
	$(MPIEXEC) -n 3 ./pcair_apply_transpose
	@echo "Test PCApplyTranspose with PCAIR with C point smoothing in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_smooth_type fc
	$(MPIEXEC) -n 3 ./pcair_apply_transpose -pc_air_smooth_type cf
	@echo "Test PCApplyTranspose with symmetric PCAIR in parallel - a transposed prolongator restrictor"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_symmetric
	@echo "Test PCApplyTranspose with PCAIR with full smoothing up and down in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_full_smoothing_up_and_down -pc_air_matrix_free_polys
	@echo "Test PCApplyTranspose with matrix-free PCAIR polynomials in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_matrix_free_polys
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_matrix_free_polys -pc_air_inverse_type newton
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_diag_scale_polys -pc_air_matrix_free_polys
	@echo "Test PCApplyTranspose with different PCAIR inverse types in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_inverse_type newton
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_inverse_type neumann
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_inverse_type wjacobi
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_inverse_type l1jacobi
	@echo "Test PCApplyTranspose with the PCAIR Z types in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_z_type lair
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_z_type lair -pc_air_lair_distance 3
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_z_type lair_sai
	@echo "Test PCApplyTranspose with constrained PCAIR grid-transfer operators in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_constrain_z -pc_air_constrain_w \
	 -pc_air_one_point_classical_prolong 0
	@echo "Test PCApplyTranspose with PCAIR with processor agglomeration in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_processor_agglom \
	 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 400
	$(MPIEXEC) -n 3 ./pcair_apply_transpose -pc_air_processor_agglom -pc_air_smooth_type fcf \
	 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 400
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_processor_agglom -pc_air_matrix_free_polys \
	 -pc_air_processor_agglom_factor 2 -pc_air_process_eq_limit 400
	@echo "Test PCApplyTranspose with a single and a two level PCAIR in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_max_levels 1
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -pc_air_max_levels 2
	@echo "Test PCApplyTranspose with a redundant direct PCAIR coarse grid solve in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -mg_coarse_pc_type redundant -mg_coarse_redundant_pc_type lu
	@echo "Test PCApplyTranspose after the PCAIR operator values change in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -rebuild -pc_air_matrix_free_polys
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./pcair_apply_transpose -rebuild -pc_air_reuse_sparsity
	@echo "Test PCApplyTranspose after the PCAIR nonzero pattern changes in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -rebuild_pattern
	$(MPIEXEC) -n 3 ./pcair_apply_transpose -rebuild_pattern -pc_air_smooth_type fcf
	@echo "Test PCApplyTranspose with PCAIR on a 2D upwind advection-diffusion operator in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -dim 2 -n 20
	$(MPIEXEC) -n 3 ./pcair_apply_transpose -dim 2 -n 20 -pc_air_smooth_type fcf
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -dim 2 -n 20 -pc_air_z_type lair
	@echo "Test KSPSolveTranspose through PCAIR in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_smooth_type fcf
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -transpose_solve -ksp_rtol $(KSP_RTOL) -ksp_max_it 100 \
	 -pc_air_full_smoothing_up_and_down -pc_air_matrix_free_polys
	@echo "Test PCApplyTranspose with PCAIR at a size too big for the explicit check in parallel"
	$(MPIEXEC) -n 2 ./pcair_apply_transpose -n 5000 -pc_air_matrix_free_polys
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection and a diagonal update, where the time step grows, in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 100 -da_grid_y 100 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_time 2 -verify_solution \
	 -pc_air_diag_update -max_total_its 3300
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads and a diagonal update, where the time step grows, in parallel"
	$(SKIP_SINGLE) $(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc \
	 -ksp_rtol $(KSP_RTOL) -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 \
	 -ts_adapt_type basic -bottom_only_inflow_one -pc_air_diag_update -max_total_its 3200
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads and a diagonal update with scaled polynomials, where the time step grows, in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc \
	 -ksp_rtol $(KSP_RTOL) -ksp_pc_side right -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 \
	 -ts_adapt_type basic -bottom_only_inflow_one -pc_air_diag_update -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -max_total_its 3500
	@echo "Test AIRG with adaptive backward-Euler TS with upwind FD advection, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_diff_fd_ts -da_grid_x 100 -da_grid_y 100 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -ts_adapt_type basic -ts_time_step 1e-3 -ts_max_time 2 -verify_solution \
	 -pc_air_diag_update -pc_setup_dt 0.25 -ts_adapt_dt_max 0.25 -max_total_its 2300 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
	@echo "Test AIRG with adaptive backward-Euler TS with upwind DG FEM in 2D with quads, built at the largest time step, and stored coefficients for bands of the time step in parallel"
	$(MPIEXEC) -n 2 ./adv_dg_upwind -dm_plex_simplex 0 -dm_refine 4 -pc_type air -pc_air_smooth_type fc -ksp_rtol $(KSP_RTOL) \
	 -ksp_max_it 500 -ts_max_snes_failures -1 -time_depend -ts_time_step 1e-3 -ts_max_time 2 -ts_adapt_type basic \
	 -bottom_only_inflow_one -pc_air_diag_update -pc_setup_dt 0.7 -ts_adapt_dt_max 0.7 -max_total_its 3000 \
	 -pc_air_diag_scale_polys -pc_air_coarsest_diag_scale_polys -dt_bands 2 -dt_bands_check \
	 -pc_air_inverse_type newton_no_extra -pc_air_coarsest_inverse_type newton_no_extra \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys
endif

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_copies:
	@echo ""
	@echo "--- Running host/device copy checks ---"
	@echo "Test AIRG with default options makes no host/device copies in a second Richardson solve with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -check_copies
	@echo "Test AIRG with matrix-free polynomials makes no host/device copies in a second Richardson solve with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -check_copies
	@echo "Test AIRG with default options makes no host/device copies in a second transposed Richardson solve with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -transpose_solve -check_copies
	@echo "Test AIRG with matrix-free polynomials makes no host/device copies in a second transposed Richardson solve with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -transpose_solve -check_copies
	@echo "Test AIRG with C point smoothing makes no host/device copies in a second transposed Richardson solve with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fcf -transpose_solve -check_copies
	@echo "Test multiple RHS block solve with a Richardson KSP and PCAIR makes no host/device copies with device types"
	./adv_1d_multi_rhs -n 500 -nrhs 5 -pc_type air -ksp_type richardson -ksp_rtol $(KSP_RTOL) -check_copies
	@echo "Test multiple RHS block solve with a Richardson KSP and matrix-free PCAIR makes no host/device copies with device types"
	./adv_1d_multi_rhs -n 500 -nrhs 5 -pc_type air -ksp_type richardson -ksp_rtol $(KSP_RTOL) \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys -check_copies
	@echo "Test AIRG diagonal updates with kept coefficients, diagonal scaling and matrix-free polynomials make no host/device copies in the updates or solves with device types"
	./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc -pc_air_diag_update \
	 -pc_air_reuse_poly_coeffs -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys -pc_air_diag_scale_polys \
	 -pc_air_coarsest_diag_scale_polys -diag_update_scale 1 -min_levels 2 -check_copies
#
	@echo ""
	@echo "Test AIRG with default options makes no host/device copies in a second Richardson solve with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -check_copies
	@echo "Test AIRG with matrix-free polynomials makes no host/device copies in a second Richardson solve with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -check_copies
	@echo "Test AIRG with default options makes no host/device copies in a second transposed Richardson solve with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -transpose_solve -check_copies
	@echo "Test AIRG with matrix-free polynomials makes no host/device copies in a second transposed Richardson solve with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -transpose_solve -check_copies
	@echo "Test multiple RHS block solve with a Richardson KSP and PCAIR makes no host/device copies with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d_multi_rhs -n 500 -nrhs 5 -pc_type air -ksp_type richardson -ksp_rtol $(KSP_RTOL) -check_copies
	@echo "Test AIRG diagonal updates with kept coefficients, diagonal scaling and matrix-free polynomials make no host/device copies in the updates or solves with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_smooth_type fc -pc_air_diag_update \
	 -pc_air_reuse_poly_coeffs -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys -pc_air_diag_scale_polys \
	 -pc_air_coarsest_diag_scale_polys -diag_update_scale 1 -min_levels 2 -pc_air_processor_agglom 0 -check_copies
	@echo "Test AIRG with processor agglomeration moved on the device makes no host/device copies in a second Richardson solve with device types in parallel"
	$(MPIEXEC) -n 2 ./adv_1d -n 500 -ksp_type richardson -ksp_rtol $(KSP_RTOL) -pc_air_processor_agglom_type device \
	 -pc_air_process_eq_limit 100 -check_copies

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_gpu:
	@echo ""
	@echo "--- Running long row tests ---"
	@echo "Test AIRG on a matrix with long rows, with a second setup on new values"
	./long_rows -second_solve -ksp_max_it 5
	@echo "Test lAIR on a matrix with long rows"
	./long_rows -pc_air_z_type lair -ksp_max_it 5
	@echo "Test PCPFLAREINV ISAI on a matrix with long rows"
	./long_rows -pc_type pflareinv -pc_pflareinv_type isai -ksp_max_it 125
	@echo "Test PCPFLAREINV power basis on a matrix with long rows"
	./long_rows -pc_type pflareinv -pc_pflareinv_type power -ksp_max_it 125
	@echo "Test AIRG in parallel on a matrix with long rows, with a second setup on new values"
	$(MPIEXEC) -n 2 ./long_rows -second_solve -ksp_max_it 5
	@echo "Test lAIR in parallel on a matrix with long rows"
	$(MPIEXEC) -n 2 ./long_rows -pc_air_z_type lair -ksp_max_it 5
	@echo "Test PCPFLAREINV ISAI in parallel on a matrix with long rows"
	$(MPIEXEC) -n 2 ./long_rows -pc_type pflareinv -pc_pflareinv_type isai -ksp_max_it 125

# ~~~~~~~~~~~
# ~~~~~~~~~~~
# The MPI collective counting library the -check_collectives tests preload,
# see count_collectives.c. It is preloaded rather than linked into the tests
libcount_collectives.so: count_collectives.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -ldl

# Runs a test with the counting library preloaded on every rank
COLLECTIVES_PRELOAD = env LD_PRELOAD=$(CURDIR)/libcount_collectives.so

# Checks that PCAIR v-cycles (forward, transposed and block) and diagonal
# updates call no MPI collectives (e.g., no global reductions), in parallel only
# as the counting ignores communicators with a single rank
# Not part of make tests, it needs LD_PRELOAD (so linux) and is its own CI job
run_tests_collectives: libcount_collectives.so
	@echo ""
	@echo "--- Running MPI collective checks ---"
	@echo "Test a PCAIR v-cycle does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -check_collectives
	@echo "Test a PCAIR v-cycle does no MPI collectives on 4 ranks"
	$(MPIEXEC) -n 4 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -check_collectives
	@echo "Test a transposed PCAIR v-cycle does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -transpose_solve -check_collectives
	@echo "Test a PCAIR v-cycle with matrix-free polynomials does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -check_collectives
	@echo "Test a transposed PCAIR v-cycle with matrix-free polynomials does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_matrix_free_polys \
	 -pc_air_coarsest_matrix_free_polys -transpose_solve -check_collectives
	@echo "Test a PCAIR v-cycle with C point smoothing does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_smooth_type fcf -check_collectives
	@echo "Test a PCAIR v-cycle with Newton polynomials and a Jacobi coarse grid solver does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_inverse_type newton \
	 -pc_air_coarsest_inverse_type jacobi -check_collectives
	@echo "Test a PCAIR v-cycle with lAIR does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_z_type lair -check_collectives
	@echo "Test a PCAIR v-cycle with full smoothing up and down does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_full_smoothing_up_and_down -check_collectives
	@echo "Test a transposed PCAIR v-cycle with full smoothing up and down does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_full_smoothing_up_and_down \
	 -transpose_solve -check_collectives
	@echo "Test a PCAIR v-cycle with processor agglomeration does no MPI collectives on 4 ranks"
	$(MPIEXEC) -n 4 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_process_eq_limit 200 -check_collectives
	@echo "Test a PCAIR v-cycle with processor agglomeration onto a subcomm does no MPI collectives on 4 ranks"
	$(MPIEXEC) -n 4 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_process_eq_limit 200 -pc_air_subcomm -check_collectives
	@echo "Test PCAIR diagonal updates with kept coefficients and matrix-free polynomials and the v-cycles after them do no MPI collectives"
	@echo "(an update without kept coefficients recomputes them, which needs reductions, and one with assembled"
	@echo " polynomials rebuilds them with MatCreateSubMatrices, which also does)"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d -n 1000 -pc_air_smooth_type fc -pc_air_diag_update \
	 -pc_air_reuse_poly_coeffs -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys \
	 -diag_update_scale 1 -min_levels 2 -check_collectives
	@echo "Test a block PCAIR v-cycle does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air -check_collectives
	@echo "Test a block PCAIR v-cycle with matrix-free polynomials does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air \
	 -pc_air_matrix_free_polys -pc_air_coarsest_matrix_free_polys -check_collectives
	@echo "Test a block PCAIR v-cycle with C point smoothing does no MPI collectives"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./adv_1d_multi_rhs -n 1000 -nrhs 5 -pc_type air \
	 -pc_air_smooth_type fcf -check_collectives
	@echo "Test a PCAIR v-cycle called from Fortran does no MPI collectives, and that Fortran collectives are counted"
	$(MPIEXEC) -n 2 $(COLLECTIVES_PRELOAD) ./ex6f -m 20 -n 20 -check_collectives

run_check:

#
	@echo ""
	@echo "Serial Fortran check"
	@./matrandom -ksp_max_it 5 -on_error_abort  && echo "OK" || (echo "FAIL" && exit 1)	
	@echo "Serial check"
	@./adv_diff_fd -da_grid_x 25 -da_grid_y 25 -pc_type air -ksp_max_it 5 -on_error_abort  && echo "OK" || (echo "FAIL" && exit 1)
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "Parallel check skipped (PETSc configured without MPI)"
else
	@echo "Parallel check"
	@$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 25 -da_grid_y 25 -pc_type air -ksp_max_it 5 -on_error_abort  && echo "OK" || (echo "FAIL" && exit 1)
endif
ifeq ($(PETSC_HAVE_KOKKOS),1)
# 
	@echo "Serial KOKKOS check"
	@./adv_diff_fd -da_grid_x 25 -da_grid_y 25 -pc_type air -ksp_max_it 5 -dm_vec_type kokkos -dm_mat_type aijkokkos -on_error_abort  && echo "OK" || (echo "FAIL" && exit 1)
ifeq ($(PETSC_HAVE_MPIUNI),1)
	@echo "Parallel KOKKOS check skipped (PETSc configured without MPI)"
else
	@echo "Parallel KOKKOS check"
	@$(MPIEXEC) -n 2 ./adv_diff_fd -da_grid_x 25 -da_grid_y 25 -pc_type air -ksp_max_it 5 -dm_vec_type kokkos -dm_mat_type aijkokkos -on_error_abort  && echo "OK" || (echo "FAIL" && exit 1)
endif
else
	@echo "KOKKOS check skipped (PETSc has not been configured with KOKKOS)"	

endif	

# ~~~~~~~~~~~
# ~~~~~~~~~~~

# Run only test commands containing TEST_MATCH.
.PHONY: run_tests_search
run_tests_search:
	@if [ -z "$(strip $(TEST_MATCH))" ]; then \
		echo "ERROR: TEST_MATCH is empty. Example: TEST_MATCH='-curved_velocity'"; \
		exit 2; \
	fi
	@if [ -z "$(strip $(FILTER_RUN_TARGETS))" ]; then \
		echo "ERROR: FILTER_RUN_TARGETS is empty. Use top-level: make tests_with_arg TEST_MATCH='-curved_velocity'"; \
		exit 2; \
	fi
	@echo "Filtering tests for substring: $(TEST_MATCH)"
	@echo "Scanning targets: $(FILTER_RUN_TARGETS)"
	@set -e; \
	commands="$$( $(MAKE) --no-print-directory -n $(FILTER_RUN_TARGETS) | \
		sed -e ':join' -e '/\\$$/N' -e 's/\\\n[[:space:]]*/ /' -e 't join' -e 's/^[[:space:]]*[@+-][[:space:]]*//' )"; \
	matches="$$( printf '%s\n' "$$commands" | grep -F -- "$(TEST_MATCH)" | grep -E '(^\./)|([[:space:]]\./)' || true )"; \
	count="$$(printf '%s\n' "$$matches" | sed '/^[[:space:]]*$$/d' | wc -l | tr -d '[:space:]')"; \
	if [ "$$count" = "0" ]; then \
		echo "No matching test commands found."; \
		exit 0; \
	fi; \
	echo "Found $$count matching test command(s):"; \
	echo "Running matching tests..."; \
	printf '%s\n' "$$matches" | sed '/^[[:space:]]*$$/d' | while IFS= read -r cmd; do \
		echo "$$cmd"; \
		eval "$$cmd" < /dev/null; \
	done