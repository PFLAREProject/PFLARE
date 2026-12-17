module air_data_type

   use gmres_poly_data_type, only: gmres_poly_data
   use pflare_parameters, only: PFLARE_TOL_AUTO_TRUNCATE

   ! PETSc
   use petscmat

#include "petsc/finclude/petscmat.h"

   implicit none

   public

   type petsc_mat_pointer_array
      type(tMat), dimension(:), pointer :: array => null()
   end type petsc_mat_pointer_array
   type petsc_vec_array
      type(tVec), allocatable, dimension(:) :: array
   end type petsc_vec_array
   ! The dense (block) equivalent of petsc_vec_array, one dense scratch block
   ! per level
   type petsc_dense_mat_array
      type(tMat), allocatable, dimension(:) :: array
   end type petsc_dense_mat_array

   type int_vec_array
      integer, allocatable, dimension(:) :: array
   end type int_vec_array   

   ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~        
   
   ! Stores the options needed for air multigrid
   ! These defaults are reasonable settings for time independent 
   ! advection equations (ie purely hyperbolic) on a 2D unstructured
   ! triangular mesh
   ! Can be changed via command line arguments
   ! These defaults need to match those in destroy_air_data
   type air_options

      ! Print out stats and timings
      ! These require some parallel reductions to compute
      ! so they are off by default
      ! -pc_air_print_stats_timings
      logical :: print_stats_timings = .FALSE.

      ! Maximum number of levels in the multigrid hierarchy
      ! -pc_air_max_levels
      integer :: max_levels = 300
      ! Minimum number of global unknowns on the coarse grid
      ! -pc_air_coarse_eq_limit
      PetscInt :: coarse_eq_limit = 6
      ! From this level onwards, build and then evaluate if the coarse grid solver
      ! is good enough and use that to determine if we should truncate on that level
      ! -pc_air_auto_truncate_start_level
      integer :: auto_truncate_start_level = -1
      ! What relative tolerance to use to determine if a coarse grid solver is good enough
      ! -pc_air_auto_truncate_tol
      PetscReal :: auto_truncate_tol = PFLARE_TOL_AUTO_TRUNCATE

      ! Perform processor agglomeration throughout the hierarchy
      ! This reduces the number of active MPI ranks as we coarsen
      ! by a factor of processor_agglom_factor, whenever either there 
      ! are fewer unkowns per core (on average) than process_eq_limit or
      ! the local to non-local ratio of nnzs is < processor_agglom_ratio
      ! The entire hierarchy stays on comm_world however
      ! Only happens where necessary, not on every level
      ! -pc_air_processor_agglom
      logical :: processor_agglom = .TRUE.
      ! The local to nonlocal ratio of nnzs that is used to 
      ! trigger processor agglomeration on all level
      ! -pc_air_processor_agglom_ratio
      PetscReal :: processor_agglom_ratio = 2
      ! What factor to reduce the number of active MPI ranks by
      ! each time when doing processor agglomeration
      ! -pc_air_processor_agglom_ratio
      integer :: processor_agglom_factor = 2   
      ! The partitioner used by the processor agglomeration
      ! 0 - ParMETIS through PETSc, on the host
      ! 1 - Our device partitioner, which reads Kokkos matrices where they are
      !     (ParMETIS is still used for matrices that are not Kokkos matrices)
      ! -pc_air_processor_agglom_type
      integer :: processor_agglom_type = 0
      ! If on average there are fewer than this number of equations per rank
      ! processor agglomeration will be triggered
      ! -pc_air_process_eq_limit
      PetscInt :: process_eq_limit = 50  
      ! If we are doing processor agglomeration, then we have 
      ! some ranks with no rows
      ! If computing a gmres polynomial inverse 
      ! with inverse_type arnoldi or newton, then we can have 
      ! the reductions occur on a subcomm if we want to reduce the cost
      ! -pc_air_subcomm
      logical :: subcomm = .FALSE.

      ! This is used in the CF splitting to define strong dependencies/influences
      ! -pc_air_strong_threshold
      PetscReal :: strong_threshold = 0.5
      ! How many passes of DDC to do
      ! -pc_air_ddc_its
      integer :: ddc_its = 1
      ! Second pass in the PMISR DDC CF splitting converts 
      ! this fraction of local F points to C based on diagonal dominance
      ! -pc_air_ddc_fraction
      PetscReal :: ddc_fraction = 0.1
      ! What CF splitting algorithm to use
      ! 0 - PMISR DDC
      ! 1 - PMIS distance 1
      ! 2 - PMIS distance 2 - uses S'S + S 
      ! 3 - Root node aggregation
      ! -pc_air_cf_splitting_type
      integer :: cf_splitting_type = 0
      ! Maximum number of Luby steps to do in CF splitting
      ! Negative means do as many as needed (at the cost of a parallel
      ! reduction everytime we finish a Luby step)
      ! -pc_air_max_luby_steps
      integer :: max_luby_steps = -1

      ! Stores what smoothing happens
      ! Positive means F smooth, negative means C smooth
      ! The size of the integer is how many consecutive smooths
      ! e.g., (/ 2 -2 2 /) means 2 F, then 2 C, then 2 F
      ! 2 F smooths by default
      integer, dimension(10) :: smooth_order = (/ 2, 0, 0, 0, 0, 0, 0, 0, 0, 0 /)
      ! Do we do any C point smooths?
      logical :: any_c_smooths = .FALSE.
      ! If using a polynomial inverse type, do we diagonally scale before computing?
      ! -pc_air_diag_scale_polys
      logical :: diag_scale_polys = .FALSE.      
      ! Do we apply our polynomials matrix free when smoothing?
      ! -pc_air_matrix_free_polys
      logical :: matrix_free_polys = .FALSE.
      ! Do we use a one point injection classical prolongator or an AIR-style prolongator
      ! -pc_air_one_point_classical_prolong
      logical :: one_point_classical_prolong = .TRUE.
      ! Do we do full smoothing up and down rather than FF or FFC
      ! -pc_air_full_smoothing_up_and_down
      logical :: full_smoothing_up_and_down = .FALSE.
      ! Do we define our prolongator as R^T?
      ! -pc_air_symmetric
      logical :: symmetric = .FALSE.
      ! Do we compute a near-nullspace vector and apply it as a constaint 
      ! to the prolongator?
      ! -pc_air_constrain_w
      logical :: constrain_w = .FALSE.
      ! Do we compute a near-nullspace vector and apply it as a constaint 
      ! to the restrictor?
      ! -pc_air_constrain_z
      logical :: constrain_z = .FALSE.    
      ! How many iterations of improvement do we want to do to Z
      ! -pc_air_improve_z_its
      integer :: improve_z_its = 0
      ! How many iterations of improvement do we want to do to W  
      ! -pc_air_improve_w_its
      integer :: improve_w_its = 0   

      ! Strong R threshold to apply dropping prior to computing Z
      ! This only applies when computing Z, ie if you build a GMRES polynomial approximation
      ! to Aff^-1, it applies this dropping, then computes Z, then rebuilds 
      ! an Aff^-1 approximation without the dropping for smoothing
      ! -pc_air_strong_r_threshold
      PetscReal :: strong_r_threshold = 0d0

      ! What type of approximation do we use for Z?
      ! 0 - Aff^-1 approximation determined by inverse type (below) and then Z computed with matmatmult
      ! 1 - lAIR computes Z directly
      ! 2 - SAI version of lAIR computes Z directly
      ! -pc_air_z_type
      integer :: z_type = 0

      ! If z_type == 1 or 2, this is the distance the grid-transfer operators go out to
      ! This is so we can have lair out to some distance, and then a different sparsity 
      ! for our smoothers
      ! If z_type == 0 this is ignored, and the distance is determined by inverse_sparsity_order + 1
      ! -pc_air_lair_distance 
      integer :: lair_distance = 2      

      ! What type of approximation do we use for Aff^-1 
      ! This is used both for Z (if z_type == 0, see below) and for F smoothing
      ! These are defined by PCPFLAREINVType 
      ! 0 - GMRES polynomial with the power basis 
      ! 1 - GMRES polynomial with the arnoldi basis 
      ! 2 - GMRES polynomial with the newton basis with extra roots for stability
      ! 3 - GMRES polynomial with the newton basis without extra roots
      ! 4 - Neumann polynomial
      ! 5 - SAI
      ! 6 - Incomplete SAI (ie a restricted additive schwartz)
      ! 7 - Weighted Jacobi with weight 4 / ( 3 * || Dff^(-1/2) * Aff * Dff^(-1/2) ||_inf )
      ! 8 - Unweighted Jacobi
      ! 9 - l1 Jacobi with inverse sign(a_ii) / sum_j |a_ij|
      ! -pc_air_inverse_type
      integer :: inverse_type = 1      

      ! This is the order of polynomial we use in air if inverse_type is 
      ! power, arnoldi, newton or neumann
      ! -pc_air_poly_order
      integer :: poly_order = 6

      ! The block size of the s-step Arnoldi of the F point smoother inverse, for the Newton
      ! basis inverse types. Zero is the ordinary Arnoldi
      ! -pc_air_arnoldi_block_size
      integer :: arnoldi_block_size = 0
      ! The order of the outer polynomial of the F point smoother inverse, for the
      ! newton_composite inverse type
      ! -pc_air_composite_outer_order
      integer :: composite_outer_order = 4
      ! This is the order of sparsity we use if we assemble our approximate inverses
      ! If z_type == 0 this also determines what distance our grid-transfer operators are
      ! distance = inverse_sparsity_order + 1
      ! -pc_air_inverse_sparsity_order
      integer :: inverse_sparsity_order = 1

      ! Inverse type for c smoothing
      ! If unset (-1) this defaults to whatever the F point smoother is
      ! Use the PCAIRGetC* routines to get the resolved value
      ! -pc_air_c_inverse_type
      integer :: c_inverse_type = -1
      ! Poly order for c smoothing
      ! If unset (-1) this defaults to whatever the F point smoother is
      ! -pc_air_c_poly_order
      integer :: c_poly_order = -1

      ! The block size of the s-step Arnoldi of the C point smoother inverse
      ! If unset (-1) this follows the F point smoother value
      ! -pc_air_c_arnoldi_block_size
      integer :: c_arnoldi_block_size = -1
      ! The order of the outer polynomial of the C point smoother inverse, for the
      ! newton_composite inverse type. If unset (-1) this follows the F point smoother value
      ! -pc_air_c_composite_outer_order
      integer :: c_composite_outer_order = -1
      ! Inverse sparsity order for c smoothing
      ! If unset (-1) this defaults to whatever the F point smoother is
      ! -pc_air_c_inverse_sparsity_order
      integer :: c_inverse_sparsity_order = -1
      
      ! These are for the coarse grid solver
      ! -pc_air_coarsest_inverse_type
      integer :: coarsest_inverse_type = 1
      ! -pc_air_coarsest_poly_order
      integer :: coarsest_poly_order = 6

      ! The block size of the s-step Arnoldi of the coarse grid solver, for the Newton
      ! basis inverse types. Zero is the ordinary Arnoldi
      ! -pc_air_coarsest_arnoldi_block_size
      integer :: coarsest_arnoldi_block_size = 0
      ! The order of the outer polynomial of the coarse grid solver, for the
      ! newton_composite inverse type
      ! -pc_air_coarsest_composite_outer_order
      integer :: coarsest_composite_outer_order = 4
      ! -pc_air_coarsest_inverse_sparsity_order
      integer :: coarsest_inverse_sparsity_order = 1
      ! -pc_air_coarsest_matrix_free_polys
      logical :: coarsest_matrix_free_polys = .FALSE.
      ! -pc_air_coarsest_diag_scale_polys
      logical :: coarsest_diag_scale_polys = .FALSE.      
      ! -pc_air_coarsest_subcomm
      logical :: coarsest_subcomm = .FALSE.

      ! These are the relative drop tolerances (inf norm) on R and A after they are built
      ! -pc_air_r_drop
      PetscReal :: r_drop = 0.01
      ! -pc_air_a_drop
      PetscReal :: a_drop = 1e-4
      ! Whether to lump in A or drop
      ! -pc_air_a_lump
      logical :: a_lump = .FALSE.

      ! Whether or not to re-use the existing sparsity when PCSetup is called
      ! with SAME_NONZERO_PATTERN
      ! This involves re-using the CF splitting, the symbolic mat-mat mults,
      ! the repartitioning, the structure of the matrices with drop tolerances applied, etc
      ! This will take more memory but
      ! will make the setup much cheaper on subsequent calls. If the matrix has
      ! changed entries convergence may suffer if the matrix is sufficiently different
      ! -pc_air_reuse_sparsity
      logical :: reuse_sparsity = .FALSE.

      ! Controls how much data is stored for reuse when reuse_sparsity is enabled.
      ! Higher values store more data (less recomputation) at the cost of more memory.
      ! The CF splitting (IS_fine_index/IS_coarse_index) is always kept regardless of
      ! reuse_amount as it is the foundation on which all other reuse depends.
      ! 1 - store nothing beyond the CF splitting; all matrices and derived IS are
      !     rebuilt from scratch each setup; saves only PMISR/DDC CF-splitting cost
      ! 2 - additionally store IS_REPARTITION + IS_R_Z_FINE_COLS + all matrices needed
      !     to guarantee stable SpGEMM sparsity (MAT_RAP_DROP, MAT_Z, MAT_W,
      !     MAT_Z_DROP, MAT_W_DROP, MAT_AP, MAT_RAP, and when strong_r_threshold!=0
      !     also MAT_A_DROP, MAT_AFF_DROP, MAT_ACF_DROP, MAT_AFC_DROP);
      !     A_ff/A_fc/A_cf/prolongators/restrictors are rebuilt fresh each setup.
      !     reuse_grid_transfer and reuse_one_point_classical_prolong are FALSE.
      !     Saves CF splitting + SpGEMM symbolic cost
      ! 3 - store everything (default, preserves previous behaviour)
      ! -pc_air_reuse_amount
      integer :: reuse_amount = 3

      ! Whether or not to also re-use the gmres polynomial coefficients when
      ! reuse_sparsity is set to true
      ! If the matrix has been changed the reused coefficients won't be correct, 
      ! and the coefficients are very sensitive to changes in the matrix
      ! This is really only a useful option if you are regenerating 
      ! the hierarchy for the exact same matrix where you have stored 
      ! the gmres polynomial coefficients externally and restore them
      ! -pc_air_reuse_poly_coeffs
      logical :: reuse_poly_coeffs = .FALSE.

      ! Rather than rebuilding the hierarchy on a new setup with the same nonzero pattern,
      ! update the existing hierarchy with the change in the diagonal of the pmat,
      ! see AIR_Diagonal_Update.F90
      ! Any change to the off-diagonal entries is ignored, so this can also be used
      ! when other entries change but the diagonal is the biggest change
      ! -pc_air_diag_update
      logical :: diag_update = .FALSE.

   end type air_options 
   
   ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    
   
   ! Index parameters moved to pflare_parameters
   
   ! Stores temporary data we use for re-use
   ! The things stored in these structures 
   ! would normally be destroyed during the setup
   type air_reuse_data

      type(tMat), dimension(22) :: reuse_mat
      type(petsc_mat_pointer_array), dimension(22) :: reuse_submatrices
      type(tIS), dimension(2) :: reuse_is

   end type air_reuse_data
   
   ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~        
   
   ! Stores the data needed for air multigrid
   type air_multigrid_data

      ! Options for AIR multigrid - these are applied to all levels
      type(air_options) :: options

      ! Actual number of levels in the hierarchy after coarsening
      integer :: no_levels = -1   
      ! The level we auto truncated on, or -1 if we didn't. Kept when we reuse, so a later
      ! setup truncates on the same level and keeps the same hierarchy
      integer :: auto_truncated_level = -1
      ! Do we have a gpu matrix or one on the cpu 
      logical :: fast_veciscopy_exists = .FALSE.
      ! Can we reuse a one point classical prolongator
      ! We only need this explicitly due to kokkos which is fussy
      ! about the exact same pointers being passed into spgemm_numeric
      ! (rather than just having the same sparsity) once we've 
      ! repartitioned
      logical :: reuse_one_point_classical_prolong = .FALSE.

      ! Indices of F and C points on each level
      type(tIS), allocatable, dimension(:)               :: IS_fine_index, IS_coarse_index

      ! Storage for ideal restrictors/prolongators that includes I block
      type(tMat), allocatable, dimension(:)              :: restrictors
      type(tMat), allocatable, dimension(:)              :: prolongators

      ! Restrictor style injectors we use as gpus don't currently support veciscopy
      type(tMat), allocatable, dimension(:)              :: i_fine_full, i_coarse_full
      type(tMat), allocatable, dimension(:)              :: i_fine_full_full, i_coarse_full_full

      ! Extracted matrices on each level
      type(tMat), allocatable, dimension(:)              :: A_ff, A_fc, A_cf, A_cc
      ! Approximate inverse of Aff
      type(tMat), allocatable, dimension(:)              :: inv_A_ff
      ! GMRES polynomial data for inv_A_ff
      type(gmres_poly_data), allocatable, dimension(:)   :: inv_A_ff_poly_data
      ! GMRES polynomial data for inv_A_ff that has had entries dropped
      type(gmres_poly_data), allocatable, dimension(:)   :: inv_A_ff_poly_data_dropped      
      ! Approximate inverse of Acc
      type(tMat), allocatable, dimension(:)              :: inv_A_cc
      ! GMRES polynomial data for inv_A_cc
      type(gmres_poly_data), allocatable, dimension(:)   :: inv_A_cc_poly_data      
      ! Boolean to tell whether we have allocated petsc matrices
      ! Has the coarse matrix below this level been repartitioned
      logical, allocatable, dimension(:)                 :: repartitioned
      logical, allocatable, dimension(:)                 :: allocated_matrices_A_ff, allocated_matrices_A_cc 
      logical, allocatable, dimension(:)                 :: allocated_is
      ! F points given by the user for a level (PCAIRSetCFSplittingIS), indexed by our_level
      ! A null IS means that level uses the normal CF splitting. This is set like an option,
      ! so a reset keeps it and only destroy_air_data destroys it. It grows as needed, so
      ! is independent of max_levels
      type(tIS), allocatable, dimension(:)               :: user_is_fine

      ! Coarse matrices on each level
      type(tMat), allocatable, dimension(:)              :: coarse_matrix
      ! Boolean to tell whether we have allocated petsc matrices
      logical, allocatable, dimension(:)                 :: allocated_coarse_matrix

      ! The number of smooths we do on each level
      type(int_vec_array), allocatable, dimension(:)     :: smooth_order_levels
      ! Were the F smooths on this level cut to one iteration because Aff is diagonal
      ! Kept so the smooth type can be changed after the setup without a reset
      logical, allocatable, dimension(:)                 :: one_f_smooth_levels
      ! Does the hierarchy hold the C point smoothing data (A_cc, A_cf and the inverse of A_cc)
      ! This stays set if the smooth type is changed to one without C smooths after the setup,
      ! so the C data is still built and updated and C smooths can be switched back on
      ! without a reset. Only a full reset clears it
      logical :: c_smooth_data = .FALSE.

      ! The coarsest grid is stored in coarse_matrix(no_levels) and this is the 
      ! GMRES polynomial data for the coarsest grid solver
      ! The approx inverse for the coarse grid solve is stored in inv_A_ff(no_levels)
      type(gmres_poly_data) :: inv_coarsest_poly_data       

      ! Temporary storage
      type(petsc_vec_array), dimension(4) :: temp_vecs_fine, temp_vecs_coarse
      type(petsc_vec_array), dimension(1) :: temp_vecs
      ! The temporary vectors above are only ever scratch space within a single smooth 
      ! (or residual) on one level, so on every level each slot is a subvector of one pool,
      ! sized for the biggest level - the IS's are the (contiguous) subsets of the pools 
      ! each level uses
      type(tVec), dimension(4) :: temp_vecs_fine_pool, temp_vecs_coarse_pool
      type(tVec), dimension(1) :: temp_vecs_pool
      type(tIS), allocatable, dimension(:) :: temp_vecs_fine_is, temp_vecs_coarse_is, temp_vecs_is

      ! Temporary dense storage used during a multiple rhs (block) smooth
      ! These are the block twins of temp_vecs_fine/temp_vecs_coarse/temp_vecs,
      ! with a fifth slot as the dedicated target of the cached off-diagonal
      ! product (see setup_air_block_products)
      ! They are lazily created from the block of rhs we're given, as the number
      ! of columns isn't known until the block apply happens
      type(petsc_dense_mat_array), dimension(5) :: block_temp_fine, block_temp_coarse
      type(petsc_dense_mat_array), dimension(1) :: block_temp_full
      ! The number of global (and local) columns the cached block temporaries
      ! were built with - the local column layout has to match the block of rhs
      ! we're given or the products would have incompatible layouts
      PetscInt :: block_ncols = -1
      PetscInt :: block_local_ncols = -1
      ! The empty dense block the input of the cached coarse grid inverse block
      ! product is bound to between applies, and the nonzero state of the inverse
      ! when the product was attached, see apply_coarse_inverse_block_cached
      type(tMat) :: coarse_block_placeholder
      PetscObjectState :: coarse_block_inv_nz_state = 0

      ! Per-PCAIR opaque handle to the kokkos-side IS view storage. Set up by
      ! create_VecISCopyLocal_kokkos, torn down by destroy_VecISCopyLocal_kokkos.
      ! Stored here (instead of as a file-scope global in
      ! src/VecISCopyLocalk.kokkos.cxx) so concurrent PCAIR instances do not
      ! overwrite each other's per-level IS views.
      type(c_ptr) :: kokkos_is_views_handle = c_null_ptr

      ! ~~~~~~~~~~~~~~~~~~~~~~
      ! Data for applying a diagonal update to an existing hierarchy, see AIR_Diagonal_Update.F90
      ! ~~~~~~~~~~~~~~~~~~~~~~
      ! The diagonal of the pmat the hierarchy was built from
      type(tVec) :: diag_update_base_pmat
      ! Have we captured the baseline diagonals from the hierarchy
      logical :: diag_update_initialised = .FALSE.
      ! The diagonals of A_ff and A_cc (if C smoothing) on each level and of the 
      ! coarsest matrix (stored in diag_update_base_aff(no_levels)) before any update
      ! Everything else an update needs is temporary
      type(tVec), allocatable, dimension(:) :: diag_update_base_aff, diag_update_base_acc
      ! The x and r on each level, which we create and give to PCMG rather than it creating 
      ! them, as it has no public way to get them back. They're only used during a PCApply, 
      ! so an update can use them as scratch. There is no x on the top grid or r on the coarsest
      type(tVec), allocatable, dimension(:) :: diag_update_x, diag_update_r

      ! Temporary reuse
      type(air_reuse_data), allocatable, dimension(:) :: reuse

      ! ~~~~~~~~~~~~~~~~~~~~~~

      ! Storage for nnzs of each matrix on each level
      integer(kind=8), allocatable, dimension(:) :: coarse_matrix_nnzs, A_ff_nnzs, inv_A_ff_nnzs, inv_A_cc_nnzs
      integer(kind=8), allocatable, dimension(:) :: restrictor_nnzs, prolongator_nnzs, A_fc_nnzs, A_cf_nnzs, A_cc_nnzs

   end type air_multigrid_data  
   
   ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   ! 2D logical arrays controlling which reuse_mat and reuse_is entries are kept
   ! for each reuse_amount level (1, 2, or 3).  Dimension 1 is the mat/IS index,
   ! dimension 2 is the reuse_amount value.  Each row below corresponds to one
   ! MAT_*/IS_* index; the three columns give the active flag for amount=1/2/3.
   ! reshape order=[2,1] is used so the source data is listed row-by-row.
   !
   ! Note: the CF splitting (IS_fine_index / IS_coarse_index, stored directly in
   ! air_multigrid_data and controlled by allocated_is) is ALWAYS kept whenever
   ! reuse_sparsity is enabled regardless of reuse_amount.  This is handled in
   ! reset_air_data: the IS block is gated only on (.NOT. reuse), not on reuse_amount.
   ! Without the CF splitting there is no basis for any other reuse.
   !
   ! Amount 1: CF splitting + IS_REPARTITION
   !           No reuse_mats are stored.  All matrices are rebuilt
   !           from scratch each setup.  Saves only the PMISR/DDC CF-splitting cost.
   !           and the ParMETIS calls for repartitioning in parallel
   ! Amount 2: CF splitting + IS_REPARTITION + SpGEMM matrices
   !           (MAT_AP, MAT_RAP) + all matrices needed to guarantee stable SpGEMM
   !           sparsity (MAT_RAP_DROP, MAT_Z_DROP, MAT_W_DROP).  MAT_RAP_DROP preserves coarse matrix
   !           structure → A_ff/A_fc/A_cf/A_cc have stable sparsity → Z/W/R/P stable
   !           → MAT_AP and MAT_RAP sparsity is guaranteed unchanged on reuse.
   ! Amount 3: everything (preserves previous behaviour)
   !
   ! Index order matches the MAT_* parameters in pflare_parameters:
   logical, parameter :: REUSE_MAT_ACTIVE(22, 3) = reshape( [ &
      !amt=1    amt=2    amt=3
      .FALSE., .TRUE.,  .TRUE.,  &  !  1=AP
      .FALSE., .TRUE.,  .TRUE.,  &  !  2=RAP
      .FALSE., .TRUE.,  .TRUE.,  &  !  3=RAP_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  !  4=Z_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  !  5=W_DROP
      .FALSE., .FALSE., .TRUE.,  &  !  6=COARSE_REPARTITIONED
      .FALSE., .FALSE., .TRUE.,  &  !  7=P_REPARTITIONED
      .FALSE., .FALSE., .TRUE.,  &  !  8=R_REPARTITIONED
      .FALSE., .TRUE.,  .TRUE.,  &  !  9=AFF_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  ! 10=ACF_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  ! 11=AFC_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  ! 12=A_DROP
      .FALSE., .TRUE.,  .TRUE.,  &  ! 13=W
      .FALSE., .TRUE.,  .TRUE.,  &  ! 14=Z
      .FALSE., .FALSE., .TRUE.,  &  ! 15=INV_AFF
      .FALSE., .FALSE., .TRUE.,  &  ! 16=INV_AFF_DROPPED
      .FALSE., .FALSE., .TRUE.,  &  ! 17=INV_ACC
      .FALSE., .FALSE., .TRUE.,  &  ! 18=SAI_SUB
      .FALSE., .FALSE., .TRUE.,  &  ! 19=Z_AFF
      .FALSE., .FALSE., .TRUE.,  &  ! 20=Z_NO_SPARSITY
      .FALSE., .FALSE., .TRUE.,  &  ! 21=W_AFF
      .FALSE., .FALSE., .TRUE.   &  ! 22=W_NO_SPARSITY
   ], [22, 3], order=[2, 1] )

   ! Index order matches the IS_* parameters in pflare_parameters:
   ! IS_R_Z_FINE_COLS depends on Z's sparsity (see note above), so it is only safe
   ! to store when Z is also stored and its sparsity is guaranteed unchanged (amount>=2).
   ! IS_REPARTITION (graph partitioner output) is stored at all amounts.
   logical, parameter :: REUSE_IS_ACTIVE(2, 3) = reshape( [ &
      !amt=1    amt=2   amt=3
      .TRUE.,  .TRUE.,  .TRUE.,  &  ! 1=IS_REPARTITION
      .FALSE., .TRUE.,  .TRUE.   &  ! 2=IS_R_Z_FINE_COLS
   ], [2, 3], order=[2, 1] )

   ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   contains

! -------------------------------------------------------------------------------------------------------------------------------

   logical function c_smooth_data_needed(air_data)

      ! Do we build (and keep up to date) the C point smoothing data in a setup or update
      ! Either the smooth type has C smooths, or the hierarchy already holds the C data
      ! from an earlier setup and the smooth type was changed without a reset

      ! ~~~~~~
      type(air_multigrid_data), intent(in) :: air_data
      ! ~~~~~~

      c_smooth_data_needed = air_data%options%any_c_smooths .OR. air_data%c_smooth_data

   end function c_smooth_data_needed

! -------------------------------------------------------------------------------------------------------------------------------

end module air_data_type
