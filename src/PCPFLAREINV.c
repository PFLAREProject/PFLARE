/*
  Definition and registration of the PC PFLARE INV type
  Largely just a wrapper around all the fortran 
  using a Mat
*/

// Include the petsc header files
#include <petsc/private/pcimpl.h>
#include "pflare.h"

/* SUBMANSEC = PC */

// Defined in C_Fortran_Bindings.F90
PETSC_EXTERN void reset_inverse_mat_c(Mat *mat);
PETSC_INTERN PetscErrorCode PFLARENoInodesBegin_c(Mat mat, PetscBool *pushed);
PETSC_INTERN PetscErrorCode PFLARENoInodesEnd_c(PetscBool pushed);
// Whether an inverse type is a polynomial, ie has coefficients and builds a matshell when
// applied matrix-free - the non-polynomial types (SAI, ISAI, WJacobi, Jacobi, L1Jacobi) have no
// coefficients and are always assembled. *is_polynomial comes back as 1 or 0
PETSC_EXTERN void inverse_type_is_polynomial_c(int inverse_type, int *is_polynomial);
// coeffs_ptr/row_size/col_size are in/out:
//   *coeffs_ptr == NULL on entry  -> fresh: Fortran allocates, writes c_loc to *coeffs_ptr on return
//   *coeffs_ptr != NULL on entry  -> reuse: existing coefficients used, polynomial step skipped
// The by-value arguments are integer(c_int) on the Fortran side, so must be int here
// (not PetscInt, which is 64-bit with --with-64-bit-indices)
PETSC_EXTERN void calculate_and_build_approximate_inverse_c(Mat *input_mat, int inverse_type, int order, \
                     int sparsity_order, int matrix_free_int, int diag_scale_polys_int, \
                     int subcomm_int, int arnoldi_block_size, \
                     PetscReal **coeffs_ptr, PetscInt *row_size, PetscInt *col_size, \
                     Mat *inv_matrix);
// Block (multiple rhs) apply of a matrix-free polynomial matshell, Y = q(A) X.
// *applied comes back 0 if no block apply was possible and the caller has to apply
// column by column instead - that includes being handed a matshell whose context
// isn't one of the polynomials shell_poly_block_apply (Gmres_Poly_Newton.F90) knows.
PETSC_EXTERN void pflareinv_shell_block_matapply_c(Mat *mat, Mat *X, Mat *Y, int *applied);

// The types available as approximate inverses are (see include/pflare.h):
//
// PFLAREINV_POWER      - GMRES polynomial with the power basis 
// PFLAREINV_ARNOLDI    - GMRES polynomial with the arnoldi basis 
// PFLAREINV_NEWTON     - GMRES polynomial with the newton basis with extra roots for stability 
// PFLAREINV_NEWTON_NO_EXTRA     - GMRES polynomial with the newton basis without extra roots    
// PFLAREINV_NEWTON_ADAPTIVE     - GMRES polynomial with the newton basis with the degree and extra roots chosen adaptively
// PFLAREINV_NEWTON_COMPOSITE    - two-level composite of adaptive newton basis GMRES polynomials - always matrix-free
// PFLAREINV_NEUMANN    - Neumann polynomial
// PFLAREINV_SAI        - SAI - cannot be used matrix-free atm
// PFLAREINV_ISAI       - Incomplete SAI - cannot be used matrix-free atm
//                           ie a one-level restricted additive schwartz where each unknown is its own 
//                           subdomain with overlap given by the connectivity of that unknown in matrix powers
// PFLAREINV_WJACOBI    - Weighted Jacobi - The Jacobi types really only exist for use in PCAIR, if you want to use 
//                           a Jacobi PC just use the existing one in petsc
// PFLAREINV_JACOBI     - Unweighted Jacobi - 
// PFLAREINV_L1JACOBI   - l1 Jacobi - 

 /*
    Private context (data structure) for the PFLAREINV preconditioner.
 */
typedef struct {
   // Stores the mat which is our inverse
   Mat mat_inverse;

   // What type of inverse to apply
   int inverse_type;
   // The polynomial order
   int poly_order;
   // The power of the sparsity we use (if assembled)
   int inverse_sparsity_order;
   // The block size of the s-step Arnoldi of the Newton basis types (zero is the ordinary Arnoldi)
   int arnoldi_block_size;
   // Whether or not the mat_inverse is just a matshell and applied
   // matrix free
   PetscBool matrix_free;
   int subcomm_int;

   // Stored polynomial coefficients (column-major).
   // Populated after every PCSetUp call. Memory is either Fortran-allocated (from
   // calculate_and_build_approximate_inverse_c) or C-malloc'd (from SetPolyCoeffs);
   // in both cases a plain C free() is correct because Fortran allocate uses the C heap.
   // Populated/updated after every PCSetUp call
   PetscReal *poly_coeffs;
   PetscInt   poly_coeffs_rows;
   PetscInt   poly_coeffs_cols;
   // If PETSC_TRUE and SAME_NONZERO_PATTERN, skip coefficient recomputation
   PetscBool  reuse_poly_coeffs;

   // Dense work matrix for the assembled PCMatApply, with the product
   // block_work = mat_inverse * X attached so repeat applies only run the numeric
   // phase - the symbolic phase of the mpi product builds the dense scatter every
   // time it runs. Lazily built on the first PCMatApply and torn down by PCReset.
   // The product keeps the last X it was bound to (and the mat_inverse it was set
   // up with) alive until the next apply or reset.
   Mat        block_work;
   // The mat_inverse (and its nonzero state - the mpi scatter is built from its
   // sparsity) and the lda of X the product on block_work was set up with. The
   // product holds a reference to that mat_inverse so the handle comparison is safe
   Mat              block_work_inverse;
   PetscObjectState block_work_inverse_nz_state;
   PetscInt         block_work_lda;

   // ~~~~~~~~~~
   // The two-level composite polynomial (PFLAREINV_NEWTON_COMPOSITE)
   // The inverse is M = q1(A) q2(B) with B = A q1(A): q1 is a polynomial of order poly_order built
   // for A and q2 one of order composite_outer_order built for the preconditioned operator B
   // Its residual polynomial is p2(1 - p1(z)), of degree poly_order * composite_outer_order in A
   // ~~~~~~~~~~
   // The order of the outer polynomial q2
   int composite_outer_order;
   // q1(A), the matshell of the inner polynomial, built by the same routine as newton_adaptive
   Mat composite_inner;
   // B = A q1(A), a matshell
   Mat composite_op;
   // q2(B), the matshell of the outer polynomial
   Mat composite_outer;
   // The roots of the two polynomials (real parts in the first column, imaginary in the second)
   PetscReal *composite_inner_coeffs;
   PetscInt   composite_inner_rows, composite_inner_cols;
   PetscReal *composite_outer_coeffs;
   PetscInt   composite_outer_rows, composite_outer_cols;
   // ||c - A M c|| / ||c|| on a random vector c that was not used to build either polynomial
   // Negative until a composite has been set up
   PetscReal composite_heldout;

} PC_PFLAREINV;

// ~~~~~~~~~~
// The matshells of the two-level composite polynomial
// ~~~~~~~~~~

// The context of the preconditioned operator B = A q1(A)
typedef struct {
   Mat A, inner;
   Vec work;
} PFLARECompositeOp;

// The context of the composite inverse M = q1(A) q2(B)
typedef struct {
   Mat inner, outer;
   Vec work;
} PFLARECompositeInv;

// y = A q1(A) x
static PetscErrorCode MatMult_PFLARECompositeOp(Mat mat, Vec x, Vec y)
{
   PFLARECompositeOp *op;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(mat, &op));
   PetscCall(MatMult(op->inner, x, op->work));
   PetscCall(MatMult(op->A, op->work, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// y = (A q1(A))^T x = q1(A)^T A^T x
static PetscErrorCode MatMultTranspose_PFLARECompositeOp(Mat mat, Vec x, Vec y)
{
   PFLARECompositeOp *op;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(mat, &op));
   PetscCall(MatMultTranspose(op->A, x, op->work));
   PetscCall(MatMultTranspose(op->inner, op->work, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// y = q1(A) q2(B) x
static PetscErrorCode MatMult_PFLARECompositeInv(Mat mat, Vec x, Vec y)
{
   PFLARECompositeInv *inv;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(mat, &inv));
   PetscCall(MatMult(inv->outer, x, inv->work));
   PetscCall(MatMult(inv->inner, inv->work, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// y = (q1(A) q2(B))^T x = q2(B)^T q1(A)^T x
static PetscErrorCode MatMultTranspose_PFLARECompositeInv(Mat mat, Vec x, Vec y)
{
   PFLARECompositeInv *inv;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(mat, &inv));
   PetscCall(MatMultTranspose(inv->inner, x, inv->work));
   PetscCall(MatMultTranspose(inv->outer, inv->work, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Destroys everything a composite setup built and leaves mat_inverse NULL
// This is keyed on the pieces existing and not on the current inverse type, as the
// type is changed after the reset in PCPFLAREINVSetType
static PetscErrorCode PCPFLAREINVResetComposite_Private(PC_PFLAREINV *inv_data)
{
   PetscFunctionBegin;
   if (inv_data->composite_inner || inv_data->composite_op || inv_data->composite_outer)
   {
      // mat_inverse is our own matshell, with a context reset_inverse_mat_c knows nothing about
      if (inv_data->mat_inverse)
      {
         PFLARECompositeInv *inv;
         PetscCall(MatShellGetContext(inv_data->mat_inverse, &inv));
         PetscCall(VecDestroy(&inv->work));
         PetscCall(PetscFree(inv));
         PetscCall(MatDestroy(&inv_data->mat_inverse));
      }
      // The outer polynomial applies B, so it goes before B, and B applies the inner polynomial
      if (inv_data->composite_outer) reset_inverse_mat_c(&(inv_data->composite_outer));
      inv_data->composite_outer = NULL;
      if (inv_data->composite_op)
      {
         PFLARECompositeOp *op;
         PetscCall(MatShellGetContext(inv_data->composite_op, &op));
         PetscCall(VecDestroy(&op->work));
         PetscCall(PetscFree(op));
         PetscCall(MatDestroy(&inv_data->composite_op));
      }
      if (inv_data->composite_inner) reset_inverse_mat_c(&(inv_data->composite_inner));
      inv_data->composite_inner = NULL;
   }
   // Fortran-allocated, freed with free() like poly_coeffs
   free(inv_data->composite_inner_coeffs);
   free(inv_data->composite_outer_coeffs);
   inv_data->composite_inner_coeffs = NULL;
   inv_data->composite_outer_coeffs = NULL;
   inv_data->composite_inner_rows = 0; inv_data->composite_inner_cols = 0;
   inv_data->composite_outer_rows = 0; inv_data->composite_outer_cols = 0;
   inv_data->composite_heldout = -1.0;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Drops the cached block work matrix (and the product attached to it, which is
// cleared by MatDestroy) so the next PCMatApply sets the product up again
static PetscErrorCode PCPFLAREINVResetBlockWork_Private(PC_PFLAREINV *inv_data)
{
   PetscFunctionBegin;
   PetscCall(MatDestroy(&inv_data->block_work));
   inv_data->block_work_inverse          = NULL;
   inv_data->block_work_inverse_nz_state = 0;
   inv_data->block_work_lda              = -1;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

static PetscErrorCode PCReset_PFLAREINV_c(PC pc)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;    
   // The block work matrix's product references mat_inverse, so drop it first
   PetscCall(PCPFLAREINVResetBlockWork_Private(inv_data));
   // A composite owns several matshells, and leaves mat_inverse NULL for the reset below
   PetscCall(PCPFLAREINVResetComposite_Private(inv_data));
   reset_inverse_mat_c(&(inv_data->mat_inverse));
   // Free stored polynomial coefficients (Fortran-allocated or C-malloc'd, both freed with free())
   free(inv_data->poly_coeffs);
   inv_data->poly_coeffs      = NULL;
   inv_data->poly_coeffs_rows = 0;
   inv_data->poly_coeffs_cols = 0;
   // Note: reuse_poly_coeffs is intentionally NOT reset here (persists across resets)
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~
// Now all the get/set routines for options
// For explanation see the comments above the set routines
// ~~~~~~~~~~~~~~~~~~~~~

// Get routines

/*@
  PCPFLAREINVGetPolyOrder - Returns the polynomial order used by `PCPFLAREINV`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. poly_order - the polynomial order

  Level: intermediate

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetPolyOrder()`, `PCPFLAREINVSetType()`
@*/
PetscErrorCode PCPFLAREINVGetPolyOrder(PC pc, PetscInt *poly_order)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetPolyOrder_C", (PC, PetscInt *), (pc, poly_order));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetPolyOrder_PFLAREINV(PC pc, PetscInt *poly_order)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;    
   *poly_order = inv_data->poly_order;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetArnoldiBlockSize - Returns the block size of the s-step Arnoldi used by the Newton basis types of `PCPFLAREINV`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. block_size - the number of Krylov vectors built at a time, with zero the ordinary Arnoldi

  Level: intermediate

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetArnoldiBlockSize()`, `PCPFLAREINVSetType()`
@*/
PetscErrorCode PCPFLAREINVGetArnoldiBlockSize(PC pc, PetscInt *block_size)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetArnoldiBlockSize_C", (PC, PetscInt *), (pc, block_size));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetArnoldiBlockSize_PFLAREINV(PC pc, PetscInt *block_size)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *block_size = inv_data->arnoldi_block_size;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetSparsityOrder - Returns the sparsity order used when `PCPFLAREINV` assembles its approximate inverse

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. inverse_sparsity_order - the power of the input matrix used as the sparsity pattern of the assembled inverse

  Level: advanced

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetSparsityOrder()`, `PCPFLAREINVSetMatrixFree()`
@*/
PetscErrorCode PCPFLAREINVGetSparsityOrder(PC pc, PetscInt *inverse_sparsity_order)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetSparsityOrder_C", (PC, PetscInt *), (pc, inverse_sparsity_order));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetSparsityOrder_PFLAREINV(PC pc, PetscInt *inverse_sparsity_order)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;    
   *inverse_sparsity_order = inv_data->inverse_sparsity_order;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetType - Returns the type of approximate inverse applied by `PCPFLAREINV`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. inverse_type - the approximate inverse type, one of the `PCPFLAREINVType` values

  Level: intermediate

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetType()`, `PCPFLAREINVType`
@*/
PetscErrorCode PCPFLAREINVGetType(PC pc, PCPFLAREINVType *inverse_type)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetType_C", (PC, PCPFLAREINVType *), (pc, inverse_type));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetType_PFLAREINV(PC pc, PCPFLAREINVType *inverse_type)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *inverse_type = (PCPFLAREINVType)inv_data->inverse_type;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetMatrixFree - Returns whether `PCPFLAREINV` applies its approximate inverse matrix-free

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. flg - `PETSC_TRUE` if the approximate inverse is applied matrix-free instead of being assembled

  Level: advanced

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetMatrixFree()`, `PCPFLAREINVGetInverseMat()`
@*/
PetscErrorCode PCPFLAREINVGetMatrixFree(PC pc, PetscBool *flg)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetMatrixFree_C", (PC, PetscBool *), (pc, flg));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetMatrixFree_PFLAREINV(PC pc, PetscBool *flg)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;   
   *flg = inv_data->matrix_free;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetInverseMat - Returns the underlying matrix that represents the `PCPFLAREINV` approximate inverse

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. mat - the approximate inverse matrix, either an assembled matrix (for example `MATAIJ` or `MATDIAGONAL`) or a
        matrix-free `MATSHELL`, depending on the inverse type and the matrix-free setting

  Level: advanced

  Note:
  This is a borrowed reference into the `PCPFLAREINV` object - do not destroy it. It is only valid until the
  next `PCSetUp()`, `PCReset()`, or `PCDestroy()` (a re-setup with a different nonzero pattern rebuilds it), and
  is `NULL` before `PCSetUp()` (or `KSPSetUp()`) has been called.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetMatrixFree()`, `PCPFLAREINVGetType()`, `PCSetUp()`
@*/
PetscErrorCode PCPFLAREINVGetInverseMat(PC pc, Mat *mat)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetInverseMat_C", (PC, Mat *), (pc, mat));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetInverseMat_PFLAREINV(PC pc, Mat *mat)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *mat = inv_data->mat_inverse;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Set routines

/*@
  PCPFLAREINVSetPolyOrder - Sets the polynomial order used by `PCPFLAREINV`

  Logically Collective

  Input Parameters:
+ pc         - the `PCPFLAREINV` preconditioner context
- poly_order - the polynomial order

  Options Database Key:
. -pc_pflareinv_poly_order poly_order - the polynomial order if using a polynomial inverse type; defaults to 6

  Level: intermediate

  Note:
  This only affects the polynomial inverse types selected with `PCPFLAREINVSetType()` (for example `power`,
  `arnoldi`, `newton` or `neumann`); a higher order gives a more accurate inverse, and hence a better
  preconditioner, at the cost of more matrix-vector products in each apply. It is ignored by the non-polynomial
  types such as `sai`, `isai` and `jacobi`.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetPolyOrder()`, `PCPFLAREINVSetType()`
@*/
PetscErrorCode PCPFLAREINVSetPolyOrder(PC pc, PetscInt poly_order)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetPolyOrder_C", (PC, PetscInt), (pc, poly_order));
   PetscFunctionReturn(PETSC_SUCCESS);
} 

 static PetscErrorCode PCPFLAREINVSetPolyOrder_PFLAREINV(PC pc, PetscInt poly_order)
{
   PC_PFLAREINV *inv_data;
   PetscInt old_order;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCheck(poly_order >= 0, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_OUTOFRANGE, "Polynomial order %" PetscInt_FMT " must not be negative", poly_order);
   PetscCall(PCPFLAREINVGetPolyOrder(pc, &old_order));
   if (old_order == poly_order) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));
   inv_data->poly_order = (int)poly_order;
   pc->setupcalled = PETSC_FALSE;  
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetArnoldiBlockSize - Sets the block size of the s-step Arnoldi used by the Newton basis types of `PCPFLAREINV`

  Logically Collective

  Input Parameters:
+ pc         - the `PCPFLAREINV` preconditioner context
- block_size - the number of Krylov vectors built at a time, with zero the ordinary Arnoldi

  Options Database Key:
. -pc_pflareinv_arnoldi_block_size block_size - block size of the s-step Arnoldi for the Newton basis types; defaults to 0

  Level: intermediate

  Note:
  This only affects the `newton`, `newton_no_extra` and `newton_adaptive` types selected with `PCPFLAREINVSetType()`.
  With a block size bigger than zero the Krylov basis is built that many vectors at a time with matrix-vector
  products alone and orthogonalised twice, a block at a time, which needs two global reductions for each block
  where the ordinary (single-pass) Arnoldi needs two for each vector. This also gives a more accurate basis at
  high order, particularly with `newton_adaptive`. The block size is reduced automatically if a block is too
  ill-conditioned, and the ordinary Arnoldi is used for the steps where blocks cannot be kept accurate. The first
  ten steps are always ordinary, so this only changes anything when the polynomial order (see
  `PCPFLAREINVSetPolyOrder()`) is well above ten; 20 is a reasonable value.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetArnoldiBlockSize()`, `PCPFLAREINVSetPolyOrder()`, `PCPFLAREINVSetType()`
@*/
PetscErrorCode PCPFLAREINVSetArnoldiBlockSize(PC pc, PetscInt block_size)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetArnoldiBlockSize_C", (PC, PetscInt), (pc, block_size));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVSetArnoldiBlockSize_PFLAREINV(PC pc, PetscInt block_size)
{
   PC_PFLAREINV *inv_data;
   PetscInt old_size;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCheck(block_size >= 0, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_OUTOFRANGE, "Arnoldi block size %" PetscInt_FMT " must not be negative", block_size);
   PetscCall(PCPFLAREINVGetArnoldiBlockSize(pc, &old_size));
   if (old_size == block_size) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));
   inv_data->arnoldi_block_size = (int)block_size;
   pc->setupcalled = PETSC_FALSE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetCompositeOuterOrder - Sets the order of the outer polynomial of the `PFLAREINV_NEWTON_COMPOSITE` type of `PCPFLAREINV`

  Logically Collective

  Input Parameters:
+ pc          - the `PCPFLAREINV` preconditioner context
- outer_order - the order of the outer polynomial

  Options Database Key:
. -pc_pflareinv_composite_outer_order outer_order - the order of the outer polynomial of the composite type; defaults to 4

  Level: intermediate

  Note:
  The composite type builds a polynomial of the order set by `PCPFLAREINVSetPolyOrder()` for the operator, and then
  a second polynomial of this order for the operator preconditioned by the first. The result is a polynomial in the
  operator whose degree is the product of the two, built with only the sum of the two orders in Arnoldi steps. Both
  orders are upper limits, as each polynomial chooses its degree adaptively.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetCompositeOuterOrder()`, `PCPFLAREINVSetPolyOrder()`, `PCPFLAREINVSetType()`, `PCPFLAREINVGetCompositeHeldOut()`
@*/
PetscErrorCode PCPFLAREINVSetCompositeOuterOrder(PC pc, PetscInt outer_order)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetCompositeOuterOrder_C", (PC, PetscInt), (pc, outer_order));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVSetCompositeOuterOrder_PFLAREINV(PC pc, PetscInt outer_order)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCheck(outer_order >= 1, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_OUTOFRANGE, "Composite outer order %" PetscInt_FMT " must be at least one", outer_order);
   if (inv_data->composite_outer_order == (int)outer_order) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));
   inv_data->composite_outer_order = (int)outer_order;
   pc->setupcalled = PETSC_FALSE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetCompositeOuterOrder - Returns the order of the outer polynomial of the `PFLAREINV_NEWTON_COMPOSITE` type of `PCPFLAREINV`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. outer_order - the order of the outer polynomial

  Level: intermediate

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetCompositeOuterOrder()`
@*/
PetscErrorCode PCPFLAREINVGetCompositeOuterOrder(PC pc, PetscInt *outer_order)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetCompositeOuterOrder_C", (PC, PetscInt *), (pc, outer_order));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetCompositeOuterOrder_PFLAREINV(PC pc, PetscInt *outer_order)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *outer_order = inv_data->composite_outer_order;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetCompositeHeldOut - Returns the held-out residual of the `PFLAREINV_NEWTON_COMPOSITE` type of `PCPFLAREINV`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. heldout - the norm of c - A M c over the norm of c, for a random vector c that was not used to build the inverse M

  Level: intermediate

  Notes:
  This is computed once in every setup of the composite type, at the cost of one apply of the inverse. It
  estimates the root mean square of the residual polynomial of the composite over the spectrum. A value that is
  not well below one says the composite has failed on part of the spectrum, which can happen as the outer
  polynomial cannot repair an eigenvalue the inner polynomial maps to zero. It is also a way to choose between
  different pairs of orders, the smallest value being the best.

  It is negative before the setup, and for any other inverse type.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetCompositeOuterOrder()`, `PCPFLAREINVSetType()`
@*/
PetscErrorCode PCPFLAREINVGetCompositeHeldOut(PC pc, PetscReal *heldout)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetCompositeHeldOut_C", (PC, PetscReal *), (pc, heldout));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetCompositeHeldOut_PFLAREINV(PC pc, PetscReal *heldout)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *heldout = inv_data->composite_heldout;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetSparsityOrder - Sets the sparsity order used when `PCPFLAREINV` assembles its approximate inverse

  Logically Collective

  Input Parameters:
+ pc                     - the `PCPFLAREINV` preconditioner context
- inverse_sparsity_order - the power of the input matrix used as the sparsity pattern of the assembled inverse

  Options Database Key:
. -pc_pflareinv_sparsity_order inverse_sparsity_order - power of the input matrix used as the sparsity pattern in assembled inverses; defaults to 1

  Level: advanced

  Note:
  The assembled approximate inverse uses this power of the input matrix as its nonzero pattern, so a larger value
  gives a denser and typically more accurate inverse at higher setup and apply cost. It has no effect when the
  inverse is applied matrix-free (see `PCPFLAREINVSetMatrixFree()`).

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetSparsityOrder()`, `PCPFLAREINVSetMatrixFree()`
@*/
PetscErrorCode PCPFLAREINVSetSparsityOrder(PC pc, PetscInt inverse_sparsity_order)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetSparsityOrder_C", (PC, PetscInt), (pc, inverse_sparsity_order));
   PetscFunctionReturn(PETSC_SUCCESS);
} 

 static PetscErrorCode PCPFLAREINVSetSparsityOrder_PFLAREINV(PC pc, PetscInt inverse_sparsity_order)
{
   PC_PFLAREINV *inv_data;
   PetscInt old_order;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCheck(inverse_sparsity_order >= 0, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_OUTOFRANGE, "Sparsity order %" PetscInt_FMT " must not be negative", inverse_sparsity_order);
   PetscCall(PCPFLAREINVGetSparsityOrder(pc, &old_order));
   if (old_order == inverse_sparsity_order) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));
   inv_data->inverse_sparsity_order = (int)inverse_sparsity_order;
   pc->setupcalled = PETSC_FALSE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetType - Sets the type of approximate inverse applied by `PCPFLAREINV`

  Logically Collective

  Input Parameters:
+ pc           - the `PCPFLAREINV` preconditioner context
- inverse_type - the approximate inverse type, one of the `PCPFLAREINVType` values

  Options Database Key:
. -pc_pflareinv_type (power|arnoldi|newton|newton_no_extra|newton_adaptive|newton_composite|neumann|sai|isai|wjacobi|jacobi|l1jacobi) - the approximate inverse type; defaults to arnoldi

  Level: intermediate

  Note:
  The polynomial types (`power`, `arnoldi`, `newton`, `newton_no_extra`, `newton_adaptive`, `neumann`) approximate the inverse with a
  polynomial in the matrix whose degree is set by `PCPFLAREINVSetPolyOrder()`. The `sai` and `isai` types instead
  assemble a sparse approximate inverse whose pattern is controlled by `PCPFLAREINVSetSparsityOrder()`, while
  `wjacobi`, `jacobi` and `l1jacobi` are cheap diagonal inverses.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetType()`, `PCPFLAREINVType`, `PCPFLAREINVSetPolyOrder()`
@*/
PetscErrorCode PCPFLAREINVSetType(PC pc, PCPFLAREINVType inverse_type)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetType_C", (PC, PCPFLAREINVType), (pc, inverse_type));
   PetscFunctionReturn(PETSC_SUCCESS);
}

 static PetscErrorCode PCPFLAREINVSetType_PFLAREINV(PC pc, PCPFLAREINVType inverse_type)
{
   PC_PFLAREINV *inv_data;
   PCPFLAREINVType old_type;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCall(PCPFLAREINVGetType(pc, &old_type));
   if (old_type == inverse_type) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));
   inv_data->inverse_type = inverse_type;
   pc->setupcalled = PETSC_FALSE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetMatrixFree - Controls whether `PCPFLAREINV` applies its approximate inverse matrix-free

  Logically Collective

  Input Parameters:
+ pc  - the `PCPFLAREINV` preconditioner context
- flg - `PETSC_TRUE` to apply the approximate inverse matrix-free instead of assembling it

  Options Database Key:
. -pc_pflareinv_matrix_free (true|false) - apply the approximate inverse matrix-free instead of assembling it; defaults to false

  Level: advanced

  Note:
  When matrix-free the approximate inverse is applied as a sequence of matrix-vector products with the input matrix
  rather than as a single assembled matrix, avoiding the memory and setup cost of assembling it but making each
  apply more expensive. Typically the assembled matrix has a fixed sparsity pattern (which is an approximation)
  so applying matrix-free gives a more accurate inverse. The `sai` and `isai` types cannot be applied matrix-free.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetMatrixFree()`, `PCPFLAREINVGetInverseMat()`
@*/
PetscErrorCode PCPFLAREINVSetMatrixFree(PC pc, PetscBool flg)
{
   PetscFunctionBegin;
   PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
   PetscTryMethod(pc, "PCPFLAREINVSetMatrixFree_C", (PC, PetscBool), (pc, flg));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVSetMatrixFree_PFLAREINV(PC pc, PetscBool flg)
{
   PC_PFLAREINV *inv_data;
   PetscBool old_flag;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   PetscCall(PCPFLAREINVGetMatrixFree(pc, &old_flag));
   if (old_flag == flg) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PCReset_PFLAREINV_c(pc));   
   inv_data->matrix_free = flg;
   pc->setupcalled = PETSC_FALSE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@C
  PCPFLAREINVGetPolyCoeffs - Returns the polynomial coefficients stored by `PCPFLAREINV` after the last `PCSetUp()`

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameters:
+ coeffs - pointer to the column-major array of polynomial coefficients
. rows   - the number of rows, equal to the polynomial order plus one (for the GMRES polynomial types the order is
           clamped to one less than the global number of rows on small matrices)
- cols   - the number of columns, 1 for the power, Arnoldi, and Neumann inverse types, or 2 for the Newton types

  Level: advanced

  Notes:
  This routine returns a pointer into the `PCPFLAREINV` object itself, valid only until the next `PCSetUp()`,
  `PCReset()` or `PCPFLAREINVSetPolyCoeffs()` call; copy the coefficients yourself if you need to save or restore
  them later. This differs from the Fortran interface to this routine, which returns a copy in an allocatable array that knows its own size.

  The non-polynomial inverse types (`PFLAREINV_SAI`, `PFLAREINV_ISAI`, `PFLAREINV_WJACOBI`, `PFLAREINV_JACOBI`, and `PFLAREINV_L1JACOBI`)
  have no coefficients, so after `PCSetUp()` with one of them `coeffs` is `NULL` and `rows` and `cols` are 0, as they
  are before the first `PCSetUp()`.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetPolyCoeffs()`, `PCPFLAREINVGetReusePolyCoeffs()`, `PCSetUp()`
@*/
PetscErrorCode PCPFLAREINVGetPolyCoeffs(PC pc, PetscReal **coeffs, PetscInt *rows, PetscInt *cols)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetPolyCoeffs_C", (PC, PetscReal **, PetscInt *, PetscInt *), (pc, coeffs, rows, cols));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetPolyCoeffs_PFLAREINV(PC pc, PetscReal **coeffs, PetscInt *rows, PetscInt *cols)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *coeffs = inv_data->poly_coeffs;
   *rows   = inv_data->poly_coeffs_rows;
   *cols   = inv_data->poly_coeffs_cols;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@C
  PCPFLAREINVSetPolyCoeffs - Sets (copies in) the polynomial coefficients used by `PCPFLAREINV`

  Logically Collective

  Input Parameters:
+ pc     - the `PCPFLAREINV` preconditioner context
. coeffs - the column-major array of polynomial coefficients
. rows   - the number of rows, equal to the polynomial order plus one
- cols   - the number of columns, 1 for the power, Arnoldi, and Neumann inverse types, or 2 for the Newton types

  Level: advanced

  Notes:
  This routine copies the data from coeffs into the `PCPFLAREINV` object; the caller's array is not referenced
  after this call and may be freed or modified. It does not itself trigger a rebuild of the approximate inverse -
  combine with `PCPFLAREINVSetReusePolyCoeffs()` to have the next `PCSetUp()` reuse these coefficients.

  For the Newton types the coefficients are the real and imaginary parts of the roots. Only roots that are exactly
  zero are skipped when the polynomial is applied or built; any non-zero root, however small, is used.

  The number of columns must match the current inverse type, so set the type with `PCPFLAREINVSetType()` first
  (changing the type or the polynomial order discards the stored coefficients).

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetPolyCoeffs()`, `PCPFLAREINVSetReusePolyCoeffs()`
@*/
PetscErrorCode PCPFLAREINVSetPolyCoeffs(PC pc, PetscReal *coeffs, PetscInt rows, PetscInt cols)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetPolyCoeffs_C", (PC, PetscReal *, PetscInt, PetscInt), (pc, coeffs, rows, cols));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVSetPolyCoeffs_PFLAREINV(PC pc, PetscReal *coeffs, PetscInt rows, PetscInt cols)
{
   PC_PFLAREINV *inv_data;
   PetscReal    *new_coeffs;
   int           is_polynomial;
   PetscInt      cols_needed;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   // The composite has two sets of roots and always computes its own
   PetscCheck(inv_data->inverse_type != PFLAREINV_NEWTON_COMPOSITE, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "PCPFLAREINVSetPolyCoeffs is not supported by the newton_composite type");
   PetscCheck(rows > 0 && cols > 0, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_SIZ, "Coefficient array is %" PetscInt_FMT " x %" PetscInt_FMT ", sizes must be positive", rows, cols);
   // The Newton types read the real and imaginary parts of the roots from two columns, the
   // other polynomials their coefficients from one, so the wrong number of columns would
   // have the next setup read outside the array. Changing the type resets the stored
   // coefficients, so the type we have now is the one they will be used with
   // The non-polynomial types never read the coefficients
   inverse_type_is_polynomial_c(inv_data->inverse_type, &is_polynomial);
   if (is_polynomial) {
      cols_needed = (inv_data->inverse_type == PFLAREINV_NEWTON || inv_data->inverse_type == PFLAREINV_NEWTON_NO_EXTRA || inv_data->inverse_type == PFLAREINV_NEWTON_ADAPTIVE) ? 2 : 1;
      PetscCheck(cols == cols_needed, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_SIZ, "Coefficient array has %" PetscInt_FMT " columns but this inverse type needs %" PetscInt_FMT, cols, cols_needed);
   }
   // Copy into a new buffer before freeing the old one, as coeffs may be the
   // pointer returned by PCPFLAREINVGetPolyCoeffs (ie it may alias poly_coeffs)
   new_coeffs = (PetscReal *)malloc((size_t)rows * (size_t)cols * sizeof(PetscReal));
   PetscCheck(new_coeffs, PETSC_COMM_SELF, PETSC_ERR_MEM, "malloc failed in PCPFLAREINVSetPolyCoeffs");
   memcpy(new_coeffs, coeffs, (size_t)rows * (size_t)cols * sizeof(PetscReal));
   free(inv_data->poly_coeffs);
   inv_data->poly_coeffs      = new_coeffs;
   inv_data->poly_coeffs_rows = rows;
   inv_data->poly_coeffs_cols = cols;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVGetReusePolyCoeffs - Returns whether `PCPFLAREINV` reuses its stored polynomial coefficients on the next setup

  Not Collective

  Input Parameter:
. pc - the `PCPFLAREINV` preconditioner context

  Output Parameter:
. flg - `PETSC_TRUE` if the stored polynomial coefficients are reused instead of being recomputed

  Level: advanced

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVSetReusePolyCoeffs()`, `PCPFLAREINVGetPolyCoeffs()`
@*/
PetscErrorCode PCPFLAREINVGetReusePolyCoeffs(PC pc, PetscBool *flg)
{
   PetscFunctionBegin;
   PetscUseMethod(pc, "PCPFLAREINVGetReusePolyCoeffs_C", (PC, PetscBool *), (pc, flg));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVGetReusePolyCoeffs_PFLAREINV(PC pc, PetscBool *flg)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   *flg = inv_data->reuse_poly_coeffs;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*@
  PCPFLAREINVSetReusePolyCoeffs - Controls whether `PCPFLAREINV` reuses its stored polynomial coefficients on the next setup

  Logically Collective

  Input Parameters:
+ pc  - the `PCPFLAREINV` preconditioner context
- flg - `PETSC_TRUE` to skip recomputing the polynomial coefficients on setup when the nonzero pattern is unchanged

  Options Database Key:
. -pc_pflareinv_reuse_poly_coeffs (true|false) - skip recomputing the polynomial coefficients during setup when the matrix has the same nonzero pattern; defaults to false

  Level: advanced

  Note:
  This is useful when repeatedly setting up the preconditioner for matrices that share a nonzero pattern but have
  changed values, since computing the polynomial coefficients (for example the Arnoldi or Newton coefficients)
  requires parallel reductions that reuse then avoids. Only enable it when the stored coefficients remain a good
  approximation for the new matrix, as reusing stale coefficients can degrade convergence. It has no effect with the
  non-polynomial inverse types (`PFLAREINV_SAI`, `PFLAREINV_ISAI`, `PFLAREINV_WJACOBI`, `PFLAREINV_JACOBI`, and `PFLAREINV_L1JACOBI`),
  which discard any stored coefficients during setup.

.seealso: [](ch_ksp), `PCPFLAREINV`, `PCPFLAREINVGetReusePolyCoeffs()`, `PCPFLAREINVSetPolyCoeffs()`, `PCPFLAREINVGetPolyCoeffs()`
@*/
PetscErrorCode PCPFLAREINVSetReusePolyCoeffs(PC pc, PetscBool flg)
{
   PetscFunctionBegin;
   PetscTryMethod(pc, "PCPFLAREINVSetReusePolyCoeffs_C", (PC, PetscBool), (pc, flg));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCPFLAREINVSetReusePolyCoeffs_PFLAREINV(PC pc, PetscBool flg)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   inv_data->reuse_poly_coeffs = flg;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode PCApply_PFLAREINV_c(PC pc, Vec x, Vec y)
{
   PC_PFLAREINV *inv_data;
   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   // Just call a matmult
   PetscCall(MatMult(inv_data->mat_inverse, x, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Transposed apply, y = mat_inverse^T x - this is the exact transpose of PCApply,
// not a separately computed approximate inverse of A^T (which would be a different
// polynomial and hence not an adjoint of what PCApply does).
// The assembled inverses transpose natively (aij, and matdiagonal for the jacobi
// types and for poly_order 0). The matrix-free polynomials register a
// MATOP_MULT_TRANSPOSE that applies the same polynomial to a virtual transpose of
// the operator, which works because our coefficients are real, so q(A)^T = q(A^T).
static PetscErrorCode PCApplyTranspose_PFLAREINV_c(PC pc, Vec x, Vec y)
{
   PC_PFLAREINV *inv_data;
   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;

   // A matrix-free inverse applies the operator itself, so the operator has to
   // know how to do a transposed matvec. That is always true of the assembled
   // types PFLARE builds, but the user is free to hand us their own MatShell as
   // the operator (which is why we never turn on the diagonal scaling below), and
   // theirs may only have MATOP_MULT. Catch that here rather than letting it fail
   // several layers down with an error that mentions neither PFLARE nor which of
   // the shells in play is the problem.
   // The composite type is always matrix-free
   if (inv_data->matrix_free || inv_data->inverse_type == PFLAREINV_NEWTON_COMPOSITE) {
      PetscBool has_transpose;
      PetscCall(MatHasOperation(pc->pmat, MATOP_MULT_TRANSPOSE, &has_transpose));
      PetscCheck(has_transpose, PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, \
            "PCPFLAREINV cannot apply its transpose matrix-free as the operator has no MatMultTranspose - " \
            "register MATOP_MULT_TRANSPOSE on your MatShell, or don't use -pc_pflareinv_matrix_free");
   }

   // Just call a transposed matmult
   PetscCall(MatMultTranspose(inv_data->mat_inverse, x, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Multi-RHS apply: Y = mat_inverse * X for dense X, Y.
// Lets KSPMatSolve / PCMatApply hit a real SpMM (cuSPARSE/hipSPARSE/Kokkos/CPU
// AIJxDense) instead of PETSc's default column-by-column PCApply fallback.
static PetscErrorCode PCMatApply_PFLAREINV_c(PC pc, Mat X, Mat Y)
{
   PC_PFLAREINV *inv_data;
   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;

   // The composite type is always matrix-free, and has no block kernel so is applied column by column
   if (inv_data->matrix_free || inv_data->inverse_type == PFLAREINV_NEWTON_COMPOSITE) {
      // mat_inverse is a MatShell with only MATOP_MULT and MATOP_MULT_TRANSPOSE
      // registered, so MatMatMult on it
      // would fail. The polynomial matshells can however be applied blockwise by
      // doing the products with the underlying matrix - the Fortran routine below does
      // that and reports whether it managed it.
      // The gate here is just the list of families that have a block kernel - it isn't
      // load bearing for correctness, shell_poly_block_apply works out which arithmetic
      // to use from the matshell's context and reports back if it can't do the apply
      // (the Jacobi types are never matrix-free anyway).
      int applied = 0;
      if (inv_data->inverse_type == PFLAREINV_POWER || inv_data->inverse_type == PFLAREINV_ARNOLDI || \
          inv_data->inverse_type == PFLAREINV_NEWTON || inv_data->inverse_type == PFLAREINV_NEWTON_NO_EXTRA || inv_data->inverse_type == PFLAREINV_NEWTON_ADAPTIVE || \
          inv_data->inverse_type == PFLAREINV_NEUMANN)
      {
         pflareinv_shell_block_matapply_c(&(inv_data->mat_inverse), &X, &Y, &applied);
      }

      if (applied) {
         PetscCall(PetscInfo(pc, "matrix-free PCMatApply used the block polynomial kernel\n"));
      } else {
         // Anything we can't do blockwise is applied column-by-column.
         PetscInt n_cols, j;
         Vec cx, cy;
         PetscCall(PetscInfo(pc, "matrix-free PCMatApply solving column by column\n"));
         PetscCall(MatGetSize(X, NULL, &n_cols));
         for (j = 0; j < n_cols; j++) {
            PetscCall(MatDenseGetColumnVecRead(X, j, &cx));
            PetscCall(MatDenseGetColumnVecWrite(Y, j, &cy));
            PetscCall(MatMult(inv_data->mat_inverse, cx, cy));
            PetscCall(MatDenseRestoreColumnVecWrite(Y, j, &cy));
            PetscCall(MatDenseRestoreColumnVecRead(X, j, &cx));
         }
      }
   } else {
      // Assembled inverse: real SpMM via MatProduct.
      // The product is attached to a dense work matrix the pc owns and stays attached
      // between applies, so only its numeric phase runs on repeat calls - the same
      // as the matrix-free block kernels and KSPRICHARDSON's block solve do. The
      // symbolic phase of the mpi product builds the dense scatter, so we only want
      // it to run when something about the operands changes.
      // The product is bound to the caller's X so the input isn't copied, but the
      // bookkeeping can't live on the caller's Y (petsc errors if a mat that already
      // has a product is used as the output of another one), so the result goes
      // through the work matrix and is copied into Y.
      PetscBool        reuse = PETSC_FALSE;
      PetscInt         lda;
      PetscObjectState nz_state;

      PetscCall(MatDenseGetLDA(X, &lda));
      PetscCall(MatGetNonzeroState(inv_data->mat_inverse, &nz_state));
      if (inv_data->block_work) {
         // We can reuse the product if the inverse is the one it was set up with and
         // its sparsity hasn't changed (a setup with the same nonzero pattern only
         // changes its values), Y has the same type and layout as the work matrix
         // (which fixes the number of right-hand sides) and X has the lda the mpi
         // scatter was built with
         // Any change in X's type is handled by MatProductReplaceMats below
         PetscBool same_type;
         PetscInt  work_m, work_n, work_M, work_N, y_m, y_n, y_M, y_N;
         PetscCall(PetscObjectTypeCompare((PetscObject)inv_data->block_work, ((PetscObject)Y)->type_name, &same_type));
         PetscCall(MatGetLocalSize(inv_data->block_work, &work_m, &work_n));
         PetscCall(MatGetLocalSize(Y, &y_m, &y_n));
         PetscCall(MatGetSize(inv_data->block_work, &work_M, &work_N));
         PetscCall(MatGetSize(Y, &y_M, &y_N));
         reuse = (PetscBool)(same_type && inv_data->block_work_inverse == inv_data->mat_inverse && \
                             inv_data->block_work_inverse_nz_state == nz_state && \
                             inv_data->block_work_lda == lda && \
                             work_m == y_m && work_n == y_n && work_M == y_M && work_N == y_N);
         if (!reuse) PetscCall(PCPFLAREINVResetBlockWork_Private(inv_data));
      }

      if (reuse) {
         PetscCall(PetscInfo(pc, "assembled PCMatApply reusing the cached symbolic phase of the product\n"));
         // Bind the product to this call's X - the symbolic phase only reruns if X's type changed
         PetscCall(MatProductReplaceMats(NULL, X, NULL, inv_data->block_work));
      } else {
         PetscCall(PetscInfo(pc, "assembled PCMatApply setting up the product\n"));
         PetscCall(MatDuplicate(Y, MAT_DO_NOT_COPY_VALUES, &inv_data->block_work));
         PetscCall(MatProductCreateWithMat(inv_data->mat_inverse, X, NULL, inv_data->block_work));
         PetscCall(MatProductSetType(inv_data->block_work, MATPRODUCT_AB));
         PetscCall(MatProductSetFromOptions(inv_data->block_work));
         PetscCall(MatProductSymbolic(inv_data->block_work));
         inv_data->block_work_inverse          = inv_data->mat_inverse;
         inv_data->block_work_inverse_nz_state = nz_state;
         inv_data->block_work_lda              = lda;
      }
      PetscCall(MatProductNumeric(inv_data->block_work));
      PetscCall(MatCopy(inv_data->block_work, Y, SAME_NONZERO_PATTERN));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

static PetscErrorCode PCDestroy_PFLAREINV_c(PC pc)
{
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;

   inv_data = (PC_PFLAREINV *)pc->data;

   // Reset the mat
   PetscCall(PCReset_PFLAREINV_c(pc));

   // Then destroy the heap pointer
   PetscCall(PetscFree(inv_data));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetType_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetType_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetMatrixFree_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetMatrixFree_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetPolyOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetPolyOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetArnoldiBlockSize_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetArnoldiBlockSize_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetSparsityOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetSparsityOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetPolyCoeffs_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetPolyCoeffs_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetReusePolyCoeffs_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetReusePolyCoeffs_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetInverseMat_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetCompositeOuterOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetCompositeOuterOrder_C", NULL));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetCompositeHeldOut_C", NULL));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

static PetscErrorCode PCSetFromOptions_PFLAREINV_c(PC pc, PetscOptionItems PetscOptionsObject)
{
   PetscBool    flg, matrix_free;
   PCPFLAREINVType deflt, type;
   PetscInt poly_order, inverse_sparsity_order, arnoldi_block_size, composite_outer_order;
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;

   inv_data = (PC_PFLAREINV *)pc->data;

   PetscCall(PCPFLAREINVGetType(pc, &deflt));
   PetscOptionsHeadBegin(PetscOptionsObject, "PCPFLAREINV options");
   const char *const PCPFLAREINVTypes[] = {"POWER", "ARNOLDI", "NEWTON", "NEWTON_NO_EXTRA", "NEUMANN", "SAI", "ISAI", "WJACOBI", "JACOBI", "L1JACOBI", "NEWTON_ADAPTIVE", "NEWTON_COMPOSITE", "PCPFLAREINVType", "PFLAREINV_", NULL};
   PetscCall(PetscOptionsEnum("-pc_pflareinv_type", "Inverse type", "PCPFLAREINVSetType", PCPFLAREINVTypes, (PetscEnum)deflt, (PetscEnum *)&type, &flg));
   if (flg) PetscCall(PCPFLAREINVSetType(pc, type));
   // Go through the setter so a changed value resets the PC
   PetscCall(PetscOptionsBool("-pc_pflareinv_matrix_free", "Apply matrix free", "PCPFLAREINVSetMatrixFree", inv_data->matrix_free, &matrix_free, &flg));
   if (flg) PetscCall(PCPFLAREINVSetMatrixFree(pc, matrix_free));
   PetscCall(PetscOptionsBool("-pc_pflareinv_reuse_poly_coeffs", "Reuses gmres polynomial coefficients during setup", "PCPFLAREINVSetReusePolyCoeffs", inv_data->reuse_poly_coeffs, &inv_data->reuse_poly_coeffs, NULL));
   PetscCall(PetscOptionsInt("-pc_pflareinv_poly_order", "Order of polynomial", "PCPFLAREINVSetPolyOrder", inv_data->poly_order, &poly_order, &flg));
   if (flg) PetscCall(PCPFLAREINVSetPolyOrder(pc, poly_order));
   PetscCall(PetscOptionsInt("-pc_pflareinv_sparsity_order", "Sparsity order of assembled inverse", "PCPFLAREINVSetSparsityOrder", inv_data->inverse_sparsity_order, &inverse_sparsity_order, &flg));
   if (flg) PetscCall(PCPFLAREINVSetSparsityOrder(pc, inverse_sparsity_order));
   PetscCall(PetscOptionsInt("-pc_pflareinv_arnoldi_block_size", "Block size of the s-step Arnoldi for the Newton basis types", "PCPFLAREINVSetArnoldiBlockSize", inv_data->arnoldi_block_size, &arnoldi_block_size, &flg));
   if (flg) PetscCall(PCPFLAREINVSetArnoldiBlockSize(pc, arnoldi_block_size));
   PetscCall(PetscOptionsInt("-pc_pflareinv_composite_outer_order", "Order of the outer polynomial of the composite type", "PCPFLAREINVSetCompositeOuterOrder", inv_data->composite_outer_order, &composite_outer_order, &flg));
   if (flg) PetscCall(PCPFLAREINVSetCompositeOuterOrder(pc, composite_outer_order));
   PetscOptionsHeadEnd();
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Sets up the two-level composite polynomial M = q1(A) q2(B), B = A q1(A)
// Both polynomials are built by the routine that builds the newton_adaptive type, the second
// one on a matshell for B, so each is an ordinary adaptive Newton polynomial of its own operator
// Every setup starts again: nothing is reused, as the outer polynomial depends on the inner one
static PetscErrorCode PCSetUp_PFLAREINV_Composite_Private(PC pc)
{
   PC_PFLAREINV       *inv_data;
   MPI_Comm            comm;
   Mat                 A = pc->pmat;
   PFLARECompositeOp  *op;
   PFLARECompositeInv *inv;
   PetscInt            local_rows, local_cols, global_rows, global_cols;
   VecType             vtype;
   Vec                 c, t, u;
   PetscRandom         rnd;
   PetscReal           norm_c, norm_r;

   PetscFunctionBegin;
   inv_data = (PC_PFLAREINV *)pc->data;
   comm     = PetscObjectComm((PetscObject)pc);
   PetscCheck(inv_data->poly_order >= 1, comm, PETSC_ERR_ARG_OUTOFRANGE, "The newton_composite type needs a polynomial order of at least one");

   PetscCall(PCPFLAREINVResetBlockWork_Private(inv_data));
   PetscCall(PCPFLAREINVResetComposite_Private(inv_data));

   PetscCall(MatGetLocalSize(A, &local_rows, &local_cols));
   PetscCall(MatGetSize(A, &global_rows, &global_cols));
   PetscCall(MatGetVecType(A, &vtype));

   // ~~~~~~~
   // The inner polynomial q1, for A
   // ~~~~~~~
   calculate_and_build_approximate_inverse_c(&A, \
         PFLAREINV_NEWTON_ADAPTIVE, \
         inv_data->poly_order, inv_data->inverse_sparsity_order, \
         1, 0, 0, inv_data->arnoldi_block_size, \
         &inv_data->composite_inner_coeffs, &inv_data->composite_inner_rows, &inv_data->composite_inner_cols, \
         &(inv_data->composite_inner));

   // ~~~~~~~
   // The preconditioned operator B = A q1(A)
   // ~~~~~~~
   PetscCall(PetscNew(&op));
   op->A     = A;
   op->inner = inv_data->composite_inner;
   PetscCall(MatCreateVecs(A, &op->work, NULL));
   PetscCall(MatCreateShell(comm, local_rows, local_cols, global_rows, global_cols, op, &inv_data->composite_op));
   PetscCall(MatShellSetOperation(inv_data->composite_op, MATOP_MULT, (PetscErrorCodeFn *)MatMult_PFLARECompositeOp));
   PetscCall(MatShellSetOperation(inv_data->composite_op, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)MatMultTranspose_PFLARECompositeOp));
   // The shell doesn't know about gpus, so tell it the type of vector to create
   PetscCall(MatShellSetVecType(inv_data->composite_op, vtype));
   PetscCall(MatAssemblyBegin(inv_data->composite_op, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(inv_data->composite_op, MAT_FINAL_ASSEMBLY));

   // ~~~~~~~
   // The outer polynomial q2, for B
   // ~~~~~~~
   calculate_and_build_approximate_inverse_c(&(inv_data->composite_op), \
         PFLAREINV_NEWTON_ADAPTIVE, \
         inv_data->composite_outer_order, inv_data->inverse_sparsity_order, \
         1, 0, 0, inv_data->arnoldi_block_size, \
         &inv_data->composite_outer_coeffs, &inv_data->composite_outer_rows, &inv_data->composite_outer_cols, \
         &(inv_data->composite_outer));

   // ~~~~~~~
   // The inverse M = q1(A) q2(B)
   // ~~~~~~~
   PetscCall(PetscNew(&inv));
   inv->inner = inv_data->composite_inner;
   inv->outer = inv_data->composite_outer;
   PetscCall(MatCreateVecs(A, &inv->work, NULL));
   PetscCall(MatCreateShell(comm, local_rows, local_cols, global_rows, global_cols, inv, &inv_data->mat_inverse));
   PetscCall(MatShellSetOperation(inv_data->mat_inverse, MATOP_MULT, (PetscErrorCodeFn *)MatMult_PFLARECompositeInv));
   PetscCall(MatShellSetOperation(inv_data->mat_inverse, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)MatMultTranspose_PFLARECompositeInv));
   PetscCall(MatShellSetVecType(inv_data->mat_inverse, vtype));
   PetscCall(MatAssemblyBegin(inv_data->mat_inverse, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(inv_data->mat_inverse, MAT_FINAL_ASSEMBLY));

   // ~~~~~~~
   // The held-out residual ||c - A M c|| / ||c||
   // c comes from a PetscRandom, so it is independent of the vectors the two polynomials
   // were built from (which come from our own generator)
   // ~~~~~~~
   PetscCall(MatCreateVecs(A, &c, &u));
   PetscCall(VecDuplicate(c, &t));
   PetscCall(PetscRandomCreate(comm, &rnd));
   PetscCall(PetscRandomSetSeed(rnd, 20261128));
   PetscCall(PetscRandomSeed(rnd));
   PetscCall(PetscRandomSetInterval(rnd, -1.0, 1.0));
   PetscCall(VecSetRandom(c, rnd));
   PetscCall(PetscRandomDestroy(&rnd));
   PetscCall(MatMult(inv_data->mat_inverse, c, t));
   PetscCall(MatMult(A, t, u));
   PetscCall(VecAYPX(u, -1.0, c));
   PetscCall(VecNorm(c, NORM_2, &norm_c));
   PetscCall(VecNorm(u, NORM_2, &norm_r));
   inv_data->composite_heldout = norm_c > 0.0 ? norm_r / norm_c : 0.0;
   PetscCall(VecDestroy(&c));
   PetscCall(VecDestroy(&t));
   PetscCall(VecDestroy(&u));
   PetscCall(PetscInfo(pc, "composite held-out residual %g\n", (double)inv_data->composite_heldout));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

static PetscErrorCode PCSetUp_PFLAREINV_c(PC pc)
{
   PCPFLAREINVType type;
   MPI_Comm   comm; 
   PC_PFLAREINV *inv_data;
   PetscReal *new_coeffs;
   PetscInt   new_rows, new_cols;

   PetscFunctionBegin;

   inv_data = (PC_PFLAREINV *)pc->data;
   comm = PetscObjectComm((PetscObject)pc);

   // ~~~~~~~
   // Check options
   // ~~~~~~~
   PetscCall(PCPFLAREINVGetType(pc, &type));

   // SAI/ISAI can't be matrix free
   if (type == PFLAREINV_SAI || type == PFLAREINV_ISAI)
   {
      PetscCheck(!inv_data->matrix_free, comm, PETSC_ERR_ARG_WRONGSTATE, "PFLARE SAI/ISAI inverses cannot be applied matrix-free - Use PCASM");
   }     

   // We have to pass in an int
   int matrix_free_int = inv_data->matrix_free == PETSC_TRUE;   
   // We don't allow polynomail diagonal scaling through PCPFLAREINV
   // as the user could pass in a matshell as the matrix
   // It is the user's responsibility to have done the scaling beforehand
   // if they want
   int diag_scale_polys_int = 0;
   // Similarly for the subcomm
   int subcomm_int = 0;

   // With Kokkos matrices we skip PETSc's host inode check on every matrix built below,
   // and undo that before returning
   PetscBool no_inodes_pushed;
   PetscCall(PFLARENoInodesBegin_c(pc->pmat, &no_inodes_pushed));

   // The two-level composite has its own setup, which always starts again
   if (type == PFLAREINV_NEWTON_COMPOSITE)
   {
      PetscErrorCode composite_err = PCSetUp_PFLAREINV_Composite_Private(pc);
      PetscCall(PFLARENoInodesEnd_c(no_inodes_pushed));
      PetscCall(composite_err);
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   // If we haven't setup yet
   if (pc->setupcalled == 0)
   {
      // Fresh setup: pass NULL to let Fortran allocate and return the coefficient pointer
      new_coeffs = NULL; new_rows = 0; new_cols = 0;
      calculate_and_build_approximate_inverse_c(&(pc->pmat), \
            type, \
            inv_data->poly_order, inv_data->inverse_sparsity_order, \
            matrix_free_int, diag_scale_polys_int, subcomm_int, inv_data->arnoldi_block_size, \
            &new_coeffs, &new_rows, &new_cols, \
            &(inv_data->mat_inverse));
      free(inv_data->poly_coeffs);
      inv_data->poly_coeffs      = new_coeffs;
      inv_data->poly_coeffs_rows = new_rows;
      inv_data->poly_coeffs_cols = new_cols;
   }
   else
   {
      // If we've got a different non-zero pattern we've got to 
      // start again       
      if (pc->flag == DIFFERENT_NONZERO_PATTERN)
      {
         // PCReset also frees poly_coeffs
         PetscErrorCode reset_err = PCReset_PFLAREINV_c(pc);
         if (reset_err) PetscCall(PFLARENoInodesEnd_c(no_inodes_pushed));
         PetscCall(reset_err);
         // Fresh: pass NULL to let Fortran allocate and return the coefficient pointer
         new_coeffs = NULL; new_rows = 0; new_cols = 0;
         calculate_and_build_approximate_inverse_c(&(pc->pmat), \
               type, \
               inv_data->poly_order, inv_data->inverse_sparsity_order, \
               matrix_free_int, diag_scale_polys_int, subcomm_int, inv_data->arnoldi_block_size, \
               &new_coeffs, &new_rows, &new_cols, \
               &(inv_data->mat_inverse));
         inv_data->poly_coeffs      = new_coeffs;
         inv_data->poly_coeffs_rows = new_rows;
         inv_data->poly_coeffs_cols = new_cols;
      }
      else if (pc->flag == SAME_NONZERO_PATTERN)
      {
         // We don't call reset on the pc here so it reuses the sparsity of mat_inverse
         // Optionally reuse stored polynomial coefficients:
         //   poly_coeffs != NULL and reuse flag set  ->  pass the existing pointer (reuse path)
         //   otherwise                               ->  pass NULL so Fortran computes fresh ones
         // Non-polynomial types (SAI, ISAI, WJacobi, Jacobi, L1Jacobi) have no coefficients, so any
         // stored ones are dropped and Fortran returns NULL
         int is_polynomial;
         inverse_type_is_polynomial_c((int)type, &is_polynomial);
         if (!(is_polynomial && inv_data->reuse_poly_coeffs == PETSC_TRUE && inv_data->poly_coeffs != NULL)) {
            // Fresh: free old coefficients so poly_coeffs is NULL going into the call
            free(inv_data->poly_coeffs);
            inv_data->poly_coeffs      = NULL;
            inv_data->poly_coeffs_rows = 0;
            inv_data->poly_coeffs_cols = 0;
         }
         // Pass poly_coeffs by address: NULL -> fresh allocation on return; non-NULL -> reuse
         calculate_and_build_approximate_inverse_c(&(pc->pmat), \
               type, \
               inv_data->poly_order, inv_data->inverse_sparsity_order, \
               matrix_free_int, diag_scale_polys_int, subcomm_int, inv_data->arnoldi_block_size, \
               &inv_data->poly_coeffs, &inv_data->poly_coeffs_rows, &inv_data->poly_coeffs_cols, \
               &(inv_data->mat_inverse));
      }
   }

   PetscCall(PFLARENoInodesEnd_c(no_inodes_pushed));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Prints how many roots a Newton polynomial applies, from the stored roots (real parts in the first
// column, imaginary in the second). Only exactly zero roots are skipped when applying
// The roots of the polynomial are distinct, so any repeated root is an extra copy
static PetscErrorCode PFLAREViewNewtonRoots_Private(PetscViewer viewer, const char *indent, const PetscReal *coeffs, PetscInt rows, PetscInt cols)
{
   PetscInt nonzero = 0, extra = 0;

   PetscFunctionBegin;
   // Nothing is stored before the setup
   if (!coeffs || cols != 2) PetscFunctionReturn(PETSC_SUCCESS);
   for (PetscInt i = 0; i < rows; i++)
   {
      if (coeffs[i] == 0.0 && coeffs[rows + i] == 0.0) continue;
      nonzero++;
      // An extra copy has the same value as a root earlier in the storage
      for (PetscInt j = 0; j < i; j++)
      {
         if (coeffs[j] == coeffs[i] && coeffs[rows + j] == coeffs[rows + i])
         {
            extra++;
            break;
         }
      }
   }
   PetscCall(PetscViewerASCIIPrintf(viewer, "%s%" PetscInt_FMT " roots applied: %" PetscInt_FMT " from the polynomial and %" PetscInt_FMT " extra copies \n", indent, nonzero, nonzero - extra, extra));
   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCView_PFLAREINV_c(PC pc, PetscViewer viewer)
{

   PC_PFLAREINV *inv_data;
   PetscBool  iascii;
   PCPFLAREINVType type;

   PetscFunctionBegin;

   inv_data = (PC_PFLAREINV *)pc->data;

   // Print out details about our PFLAREINV
   PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &iascii));

   if (iascii) {
      PetscCall(PCPFLAREINVGetType(pc, &type));

      // What type of inverse
      if (type == PFLAREINV_POWER)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  GMRES polynomial, power basis, order %i \n", inv_data->poly_order));
      }
      else if (type == PFLAREINV_ARNOLDI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  GMRES polynomial, arnoldi basis, order %i \n", inv_data->poly_order));
      }
      else if (type == PFLAREINV_NEWTON)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  GMRES polynomial, newton basis with extra roots, order %i \n", inv_data->poly_order));
         if (inv_data->arnoldi_block_size > 0) PetscCall(PetscViewerASCIIPrintf(viewer, "  s-step Arnoldi, block size %i \n", inv_data->arnoldi_block_size));
      }
      else if (type == PFLAREINV_NEWTON_NO_EXTRA)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  GMRES polynomial, newton basis without extra roots, order %i \n", inv_data->poly_order));
         if (inv_data->arnoldi_block_size > 0) PetscCall(PetscViewerASCIIPrintf(viewer, "  s-step Arnoldi, block size %i \n", inv_data->arnoldi_block_size));
      }
      else if (type == PFLAREINV_NEWTON_ADAPTIVE)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  GMRES polynomial, newton basis with adaptive degree and extra roots, order %i \n", inv_data->poly_order));
         if (inv_data->arnoldi_block_size > 0) PetscCall(PetscViewerASCIIPrintf(viewer, "  s-step Arnoldi, block size %i \n", inv_data->arnoldi_block_size));
      }
      else if (type == PFLAREINV_NEWTON_COMPOSITE)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  Two-level composite GMRES polynomial, newton basis with adaptive degree and extra roots \n"));
         PetscCall(PetscViewerASCIIPrintf(viewer, "  inner order %i, outer order %i \n", inv_data->poly_order, inv_data->composite_outer_order));
         if (inv_data->arnoldi_block_size > 0) PetscCall(PetscViewerASCIIPrintf(viewer, "  s-step Arnoldi, block size %i \n", inv_data->arnoldi_block_size));
         if (inv_data->composite_inner_coeffs)
         {
            PetscCall(PetscViewerASCIIPrintf(viewer, "    inner polynomial: \n"));
            PetscCall(PFLAREViewNewtonRoots_Private(viewer, "      ", inv_data->composite_inner_coeffs, inv_data->composite_inner_rows, inv_data->composite_inner_cols));
            PetscCall(PetscViewerASCIIPrintf(viewer, "    outer polynomial: \n"));
            PetscCall(PFLAREViewNewtonRoots_Private(viewer, "      ", inv_data->composite_outer_coeffs, inv_data->composite_outer_rows, inv_data->composite_outer_cols));
            PetscCall(PetscViewerASCIIPrintf(viewer, "    held-out residual %g \n", (double)inv_data->composite_heldout));
         }
         PetscCall(PetscViewerASCIIPrintf(viewer, "  matrix-free inverse \n"));
      }
      else if (type == PFLAREINV_SAI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  SAI \n"));
      }
      else if (type == PFLAREINV_ISAI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  ISAI \n"));
      }
      else if (type == PFLAREINV_NEUMANN)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  Neumann polynomial, order %i \n", inv_data->poly_order));
      }
      else if (type == PFLAREINV_WJACOBI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  Weighted Jacobi \n"));
      }
      else if (type == PFLAREINV_JACOBI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  Unweighted Jacobi \n"));
      }
      else if (type == PFLAREINV_L1JACOBI)
      {
         PetscCall(PetscViewerASCIIPrintf(viewer, "  l1 Jacobi \n"));
      }
      if (type == PFLAREINV_NEWTON || type == PFLAREINV_NEWTON_NO_EXTRA || type == PFLAREINV_NEWTON_ADAPTIVE)
      {
         PetscCall(PFLAREViewNewtonRoots_Private(viewer, "    ", inv_data->poly_coeffs, inv_data->poly_coeffs_rows, inv_data->poly_coeffs_cols));
      }
      if (type != PFLAREINV_WJACOBI && type != PFLAREINV_JACOBI && type != PFLAREINV_L1JACOBI && type != PFLAREINV_NEWTON_COMPOSITE)
      {
         // If matrix-free or not
         if (inv_data->matrix_free)
         {
            PetscCall(PetscViewerASCIIPrintf(viewer, "  matrix-free inverse \n"));
         }
         else
         {
            PetscCall(PetscViewerASCIIPrintf(viewer, "  assembled inverse, sparsity order %i\n", inv_data->inverse_sparsity_order));
         }
         if (inv_data->reuse_poly_coeffs) PetscCall(PetscViewerASCIIPrintf(viewer, "  Reusing gmres polynomial coefficients during setup \n"));
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

/*MC
  PCPFLAREINV - Approximate-inverse preconditioner (GMRES/Neumann polynomials, sparse
  approximate inverses, weighted Jacobi), applied assembled or matrix-free

  Options Database Keys:
+ -pc_pflareinv_type        (power|arnoldi|newton|newton_no_extra|newton_adaptive|newton_composite|neumann|sai|isai|wjacobi|jacobi|l1jacobi) - approximate inverse type; defaults to arnoldi
. -pc_pflareinv_poly_order  poly_order - polynomial order if using a polynomial inverse type; defaults to 6
. -pc_pflareinv_arnoldi_block_size block_size - block size of the s-step Arnoldi for the Newton basis types; defaults to 0
- -pc_pflareinv_matrix_free (true|false) - apply matrix-free instead of assembling the inverse; defaults to false

  Level: intermediate

  Notes:
  `PCPFLAREINV` requires configuring PETSc with `--download-pflare`.

  Only the most common options are listed here. See <https://github.com/PFLAREProject/PFLARE>
  and its `docs/options.md` for the complete set, and the `PCPFLAREINVSetXXX()` routines.

  `PCPFLAREINV` can use GPUs in both its setup and solve: configure PETSc with Kokkos and
  the relevant GPU backend (CUDA, HIP or SYCL), then specify the matrix/vector types as the
  PETSc Kokkos types (for example `-mat_type aijkokkos -vec_type kokkos`, or
  `-dm_mat_type aijkokkos -dm_vec_type kokkos` if using a `DM`).

  `PCPFLAREINV` implements `PCMatApply()`, so a `KSPMatSolve()` with `KSPPREONLY` or
  `KSPRICHARDSON` applies the approximate inverse (assembled or matrix-free) to a whole
  dense block of right-hand sides at once; on the GPU backends this keeps a multiple
  right-hand side solve on the device.

  `PCPFLAREINV` implements `PCApplyTranspose()`, so it can be used with `KSPSolveTranspose()`
  (for example in an adjoint solve), for every inverse type. It applies the exact transpose
  of the forward approximate inverse, not a separate inverse built for the transposed operator.
  A matrix-free transposed apply requires the operator to support `MatMultTranspose()`.
  `PCMatApplyTranspose()` is not implemented directly, so a transposed block solve applies
  `PCApplyTranspose()` column by column.

.seealso: [](ch_ksp), `PCCreate()`, `PCSetType()`, `PCType`, `PC`, `PCAIR`, `PCGAMG`, `PCMatApply()`, `KSPMatSolve()`, `PCApplyTranspose()`, `KSPSolveTranspose()`
M*/

// Creates the structure we need for this PC
PETSC_EXTERN PetscErrorCode PCCreate_PFLAREINV(PC pc)
{
   // Create our data structure on the heap
   PC_PFLAREINV *inv_data;

   PetscFunctionBegin;

   // Now we call petsc fortran routines from this PC
   // so we have to have made sure this is called
   PetscCall(PetscInitializeFortran());

   PetscCall(PetscNew(&inv_data));
   pc->data = (void *)inv_data;   

   // ~~~~~~~~~~~~
   // Default options for the PCPFLAREINV
   // ~~~~~~~~~~~~

   // Have to be very careful in the Fortran routines 
   // with any matrix that has been set to null in C
   // in petsc > 3.22
   // See calculate_and_build_approximate_inverse in 
   // Approx_Inverse_Setup.F90
   inv_data->mat_inverse = NULL;   
   // What type of inverse to apply
   // Default to gmres polynomial with the Arnoldi basis
   inv_data->inverse_type = PFLAREINV_ARNOLDI;
   // The polynomial order
   inv_data->poly_order = 6;
   // The power of the sparsity we use (if assembled)
   inv_data->inverse_sparsity_order = 1;
   // The ordinary Arnoldi for the Newton basis types
   inv_data->arnoldi_block_size = 0;
   // Whether or not the mat_inverse is just a matshell and applied
   // matrix free
   inv_data->matrix_free = PETSC_FALSE;
   // Polynomial coefficient storage (initially empty)
   inv_data->poly_coeffs       = NULL;
   inv_data->poly_coeffs_rows  = 0;
   inv_data->poly_coeffs_cols  = 0;
   inv_data->reuse_poly_coeffs = PETSC_FALSE;
   inv_data->block_work                  = NULL;
   inv_data->block_work_inverse          = NULL;
   inv_data->block_work_inverse_nz_state = 0;
   inv_data->block_work_lda              = -1;
   // The two-level composite
   inv_data->composite_outer_order  = 4;
   inv_data->composite_inner        = NULL;
   inv_data->composite_op           = NULL;
   inv_data->composite_outer        = NULL;
   inv_data->composite_inner_coeffs = NULL;
   inv_data->composite_outer_coeffs = NULL;
   inv_data->composite_inner_rows   = 0;
   inv_data->composite_inner_cols   = 0;
   inv_data->composite_outer_rows   = 0;
   inv_data->composite_outer_cols   = 0;
   inv_data->composite_heldout      = -1.0;

   // Set the method functions
   pc->ops->apply               = PCApply_PFLAREINV_c;
   pc->ops->matapply            = PCMatApply_PFLAREINV_c;
   // We deliberately don't set matapplytranspose - PCMatApplyTranspose falls back to
   // applying PCApplyTranspose column by column when it is NULL, which is correct
   pc->ops->applytranspose      = PCApplyTranspose_PFLAREINV_c;
   pc->ops->setup               = PCSetUp_PFLAREINV_c;
   pc->ops->destroy             = PCDestroy_PFLAREINV_c;
   pc->ops->view                = PCView_PFLAREINV_c;  
   pc->ops->reset               = PCReset_PFLAREINV_c;
   pc->ops->setfromoptions      = PCSetFromOptions_PFLAREINV_c;

   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetType_C", PCPFLAREINVSetType_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetType_C", PCPFLAREINVGetType_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetMatrixFree_C", PCPFLAREINVSetMatrixFree_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetMatrixFree_C", PCPFLAREINVGetMatrixFree_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetPolyOrder_C", PCPFLAREINVSetPolyOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetPolyOrder_C", PCPFLAREINVGetPolyOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetArnoldiBlockSize_C", PCPFLAREINVSetArnoldiBlockSize_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetArnoldiBlockSize_C", PCPFLAREINVGetArnoldiBlockSize_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetSparsityOrder_C", PCPFLAREINVSetSparsityOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetSparsityOrder_C", PCPFLAREINVGetSparsityOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetPolyCoeffs_C", PCPFLAREINVGetPolyCoeffs_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetPolyCoeffs_C", PCPFLAREINVSetPolyCoeffs_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetReusePolyCoeffs_C", PCPFLAREINVGetReusePolyCoeffs_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetReusePolyCoeffs_C", PCPFLAREINVSetReusePolyCoeffs_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetInverseMat_C", PCPFLAREINVGetInverseMat_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVSetCompositeOuterOrder_C", PCPFLAREINVSetCompositeOuterOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetCompositeOuterOrder_C", PCPFLAREINVGetCompositeOuterOrder_PFLAREINV));
   PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCPFLAREINVGetCompositeHeldOut_C", PCPFLAREINVGetCompositeHeldOut_PFLAREINV));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~

// Registers the PC type
PETSC_EXTERN void PCRegister_PFLAREINV()
{
   PetscCallVoid(PCRegister("pflareinv", PCCreate_PFLAREINV));
}