## New methods in PFLARE

PFLARE adds new methods to PETSc, described below. Note: for methods with GPU setup labelled "No" in the tables below, this indicates that some/all of the setup occurs on the CPU before being transferred to the GPU. The setup for these methods may therefore be slow. The solves however all occur on the GPU.    

### PCPFLAREINV - A new PETSc PC type

PCPFLAREINV contains methods for computing approximate inverses, most of which can be applied as assembled matrices or matrix-free. PCPFLAREINV can be used with the command line argument ``-pc_type pflareinv``, with several different PFLAREINV types available with ``-pc_pflareinv_type``:

   | Command line type  | Flag | Description | GPU setup |
   | ------------- | -- | ------------- | -- |
   | power  |  PFLAREINV_POWER  | GMRES polynomial, applied as a mononomial, with coefficients computed with a power basis  | Yes |
   | arnoldi  |  PFLAREINV_ARNOLDI  | GMRES polynomial, applied as a mononomial, with coefficients computed with an Arnoldi method  | Yes |
   | newton  |  PFLAREINV_NEWTON  | GMRES polynomial, applied as a Newton polynomial, with roots computed with an Arnoldi method and with extra roots added for stability  | Yes |
   | newton_no_extra  |  PFLAREINV_NEWTON_NO_EXTRA  | GMRES polynomial, applied as a Newton polynomial, with roots computed with an Arnoldi method and with no extra roots added   | Yes |
   | newton_adaptive  |  PFLAREINV_NEWTON_ADAPTIVE  | GMRES polynomial, applied as a Newton polynomial, with roots computed with an Arnoldi method and with the degree and the extra roots chosen adaptively   | Yes |
   | newton_composite  |  PFLAREINV_NEWTON_COMPOSITE  | Two-level composite of GMRES polynomials, an adaptive Newton polynomial for the matrix and a second for the matrix preconditioned by the first, always applied matrix-free   | Yes |
   | neumann  |  PFLAREINV_NEUMANN  | Neumann polynomial  | Yes |
   | sai  |  PFLAREINV_SAI  | Sparse approximate inverse  | No |
   | isai  |  PFLAREINV_ISAI  | Incomplete sparse approximate inverse (equivalent to a one-level RAS)  | Yes |
   | wjacobi  |  PFLAREINV_WJACOBI  | Weighted Jacobi, with weight 4 / (3 ‖D^(-1/2) A D^(-1/2)‖_inf), as computed by hypre  | Yes |
   | jacobi  |  PFLAREINV_JACOBI  | Jacobi  | Yes |
   | l1jacobi  |  PFLAREINV_L1JACOBI  | l1 Jacobi, with inverse sign(a_ii) / sum_j abs(a_ij), as in hypre  | Yes |

### PCAIR - A new PETSc PC type

PCAIR contains different types of reduction multigrids. PCAIR can be used with the command line argument ``-pc_type air``. The combination of ``-pc_air_z_type`` and ``-pc_air_inverse_type`` (given by the PCPFLAREINV types above) defines several different reduction multigrids:

   | ``-pc_air_z_type``  | ``-pc_air_inverse_type`` | Description | GPU setup |
   | ------------- | -- | ------------- | --- |
   | product  |  power, arnoldi or newton  | AIRG  | Yes |
   | product  |  neumann  | nAIR with Neumann smoothing  | Yes |
   | product  |  sai  | SAI reduction multigrid  | No |
   | product  |  isai  | ISAI reduction multigrid  | Yes |
   | product  |  wjacobi, jacobi or l1jacobi  | Distance 0 reduction multigrid  | Yes |
   | lair  |  wjacobi, jacobi or l1jacobi  | lAIR  | Yes |
   | lair_sai  |  wjacobi, jacobi or l1jacobi  | SAI version of lAIR  | No |

Different combinations of these types can also be used, e.g., ``-pc_air_z_type lair -pc_air_inverse_type power`` uses a lAIR grid transfer operator and GMRES polynomial smoothing with the power basis.

There are several features used to improve the parallel performance of PCAIR [2-3]:

   - The number of active MPI ranks on lower levels can be reduced where necessary. If this is used then:
     - Repartitioning with graph partitioners can be applied.
     - Calculation of polynomial coefficients can be done on subcommunicators.
   - The PCPFLAREINV methods above can be used as parallel coarse grid solvers, allowing heavy truncation of the multigrid hierarchy.
   - The multigrid hierarchy can be automatically truncated depending on the quality of the coarse grid solver
   - The sparsity of the multigrid hierarchy (and hence the CF splitting, repartitioning and symbolic matrix-matrix products) can be reused during setup.    

### CF splittings

The CF splittings in PFLARE are used within PCAIR to form the multigrid hierarchy. The CF splitting type within PCAIR can be specified with ``-pc_air_cf_splitting_type``: 

   | Command line type  | Flag | Description | GPU setup |
   | ------------- | -- | ------------- | -- |
   | pmisr_ddc  |  CF_PMISR_DDC  | Two-pass splitting giving diagonally dominant $\mathbf{A}_\textrm{ff}$ | Yes |
   | diag_dom  |  CF_DIAG_DOM  | Two-pass splitting enforcing fixed diagonal dominance ratio (set by strong_threshold) in $\mathbf{A}_\textrm{ff}$ | Yes |   
   | pmis  |  CF_PMIS  | PMIS method with symmetrised strength matrix | Yes |
   | pmis_dist2  |  CF_PMIS_DIST2  | Distance 2 PMIS method with strength matrix formed by S'S + S and then symmetrised | Partial |
   | agg  |  CF_AGG  | Aggregation method with root-nodes as C points. In parallel this is processor local aggregation  | No |
   | pmis_agg  |  CF_PMIS_AGG  | PMIS method with symmetrised strength matrix on boundary nodes, then processor local aggregation.  | Partial |
   | cr  |  CF_CR  | Compatible relaxation. Starts with all points as F and promotes the F rows where the relaxed error remains largest to C, until one application of AIR's F-point smoother contracts a random error by the target set by strong_threshold. | Yes |

The CF splittings can be called separately to PCAIR and are returned in two PETSc IS's representing the coarse and fine points. For example, to compute a PMISR DDC CF splitting of a PETSc matrix $\mathbf{A}$:

in Fortran:

     IS :: is_fine, is_coarse
     ! Threshold for a strong connection
     PetscReal :: strong_threshold = 0.5
     ! Second pass cleanup - one iteration
     int :: ddc_its = 1
     ! Fraction of F points to convert to C per ddc it
     PetscReal :: ddc_fraction = 0.1
     ! As many steps as needed
     int :: max_luby_steps = -1
     ! PMISR DDC
     integer :: algorithm = CF_PMISR_DDC
     ! Symmetrize the strength matrix
     logical :: skip_symmetrize = .FALSE.
     
     call compute_cf_splitting(A, &
           skip_symmetrize, &
           strong_threshold, max_luby_steps, &
           algorithm, &
           ddc_its, &
           ddc_fraction, &
           is_fine, is_coarse) 

or in C:

     IS is_fine, is_coarse;
     // Threshold for a strong connection
     PetscReal strong_threshold = 0.5;
     // Second pass cleanup - one iteration
     int ddc_its = 1;
     // Fraction of F points to convert to C per ddc it
     PetscReal ddc_fraction = 0.1;
     // As many steps as needed
     int max_luby_steps = -1;
     // PMISR DDC
     int algorithm = CF_PMISR_DDC;
     // Symmetrize the strength matrix
     int skip_symmetrize = 0;

     compute_cf_splitting(A, \
         skip_symmetrize, \
         strong_threshold, max_luby_steps, \
         algorithm, \
         ddc_its, \
         ddc_fraction, \
         &is_fine, &is_coarse);

or in Python with petsc4py:

     # Threshold for a strong connection
     strong_threshold = 0.5
     # Second pass cleanup - one iteration
     ddc_its = 1
     # Fraction of F points to convert to C per ddc it
     ddc_fraction = 0.1
     # As many steps as needed
     max_luby_steps = -1
     # PMISR DDC
     algorithm = pflare.CF_PMISR_DDC
     # Symmetrize the strength matrix
     skip_symmetrize = False

     [is_fine, is_coarse] = pflare.compute_cf_splitting(A, \
           skip_symmetrize, \
           strong_threshold, max_luby_steps, \
           algorithm, \
           ddc_its, \
           ddc_fraction)

To enforce a fixed diagonal dominance ratio, set `-pc_air_cf_splitting_type diag_dom` (or `algorithm = CF_DIAG_DOM`) and use `-pc_air_strong_threshold` as the target row-wise ratio in $\mathbf{A}_\textrm{ff}$; the section below details a convenience wrapper provided for this purpose.

The compatible relaxation splitting (`-pc_air_cf_splitting_type cr`, or `algorithm = CF_CR`) similarly reuses `-pc_air_strong_threshold` as the target CR rate. The `max_luby_steps`, `ddc_its` and `ddc_fraction` arguments are ignored for `cr`.

#### User-defined CF splittings

Where the structure of a problem is known, the F points on any level of the PCAIR hierarchy can be given directly with `PCAIRSetCFSplittingIS`. Every other local row of that level is a C point, and the levels without F points given use the CF splitting set by `-pc_air_cf_splitting_type`. For example, on a structured grid a red-black splitting on the top grid gives exactly half the points as F points, with a (block) diagonal $\mathbf{A}_\textrm{ff}$ whenever the F points only couple to their face neighbours (e.g., a 5 or 7 point finite difference stencil, or upwind DG with face coupling). The random measure used by the PMISR based splittings never produces this pattern; on a structured grid they give an independent set with around 36% (2D) or 32% (3D) of the points as F points.

The level counts down from the top grid, which is level 0, and the F points are given as the global indices of locally owned rows of that level's matrix, in any order. The rows of the matrix on level $l > 0$ are the C points of level $l - 1$ in the same order on each rank, unless processor agglomeration has repartitioned it. `PCAIR` keeps a reference to the IS, which is kept through `PCReset`, and giving a `NULL` IS removes the F points for that level. With Kokkos the C points are found on the device.

in Fortran:

     call PCAIRSetCFSplittingIS(pc, level, is_fine, ierr)

or in C:

     ierr = PCAIRSetCFSplittingIS(pc, level, is_fine);

or in Python with petsc4py:

     pflare.pcair_set_cf_splitting_is(pc, level, is_fine)

The structured grid tests `tests/adv_diff_fd.c`, `tests/adv_dg_upwind.c` and `tests/adv_diff_cg_supg.c` give a red-black splitting on the top one or two levels with `-cf_split_redblack n` (see `tests/redblack_cf.h`).

For upwind DG the F points can instead be chosen face by face: once each cell's diagonal block is scaled to the identity, a cell only couples to the DOFs of its upwind neighbours that lie on their outflow faces, so taking every DOF that no other cell couples to as an F point gives a diagonal $\mathbf{A}_\textrm{ff}$ on any mesh and velocity field. On a structured mesh with a constant velocity that is $p^d/(p+1)^d$ of the DOFs plus those on the outflow boundary. `tests/adv_dg_upwind.c` reads these DOFs from the matrix with `-cf_split_dg face`, and `tests/dg_cf_graph.h` describes the other splittings it builds from the cell graph of the matrix (`-cf_split_dg cells|cells_random|face_traces`), which combine cells whose DOFs are all F points with the face pattern, or red-black split the outflow face DOFs on the second level.

### Diagonally dominant submatrix extraction

PFLARE also provides a standalone convenience routine to extract a diagonally dominant submatrix from a PETSc matrix, enforced to have a row-wise diagonal dominance ratio of less than `max_dd_ratio`. This works in serial, parallel and with Kokkos (and hence GPUs).

For a row `i` of the extracted submatrix, define the row-wise ratio as

$$
r_i = \frac{\sum_{j \neq i} |a_{ij}|}{|a_{ii}|}.
$$

Then the extracted submatrix is required to satisfy $r_i$ < `max_dd_ratio` for all rows $i$.

If a row has zero/missing diagonal, the ratio is treated as `0.0`. The parameter `max_dd_ratio` must satisfy `0.0 < max_dd_ratio < 1.0`. For example, to extract a diagonally dominant submatrix from a PETSc matrix `A`:

in Fortran:

      type(tMat) :: A_dd
      PetscReal :: max_dd_ratio = 0.5

      call compute_diag_dom_submatrix(A, max_dd_ratio, A_dd)

or in C:

      Mat A_dd;
      PetscReal max_dd_ratio = 0.5;

      compute_diag_dom_submatrix(A, max_dd_ratio, &A_dd);

or in Python with petsc4py:

      max_dd_ratio = 0.5

      A_dd = pflare.compute_diag_dom_submatrix(A, max_dd_ratio)
