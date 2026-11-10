/*
  C routines that are used to get around a lack of some PETSc fortran interfaces
*/

// Include the petsc header files
#include <petsc.h>
#include <petsc/private/pcimpl.h>

// MatPartitioningSetNParts doesn't have a fortran interface (and can't pass around
// a matpartioning object as it doesnt have a %v), so have to do 
// all the partitioning in C
// We have modified this from PCGAMGCreateLevel_GAMG, and we enforce that 
// new_size <= comm_world/proc_stride
// This always does an interleaved partitioning
// PCGAMGCreateLevel_GAMG can modify new_size, but we don't allow that, we always partition
// onto new_size active ranks and we enforce the interleaving happens nested to reduce comms
PETSC_INTERN void MatPartitioning_c(Mat *adj, PetscInt new_size, PetscInt *proc_stride, IS *index)
{
   // This is all taken from PCGAMGCreateLevel_GAMG in gamg.c
   MPI_Comm comm;
   MatPartitioning mpart;
   IS proc_is, proc_is_eq_num;
   PetscInt comm_size_petsc;
   int size, rank, errorcode;
   // If you want to use the improve, then new_size needs to equal the current size
   // ie you can't reduce the number of active ranks
   int improve = 0;
   double ratio;

   // Get the comm
   PetscCallVoid(PetscObjectGetComm((PetscObject)*adj, &comm));
   PetscCallMPIAbort(comm, MPI_Comm_size(comm, &size));
   comm_size_petsc = (PetscInt)size;
   PetscInt* counts;
   PetscCallVoid(PetscMalloc1(comm_size_petsc, &counts));
   PetscCallMPIAbort(comm, MPI_Comm_rank(comm, &rank));

   // Check that new_size <= comm_world/proc_stride
   ratio = ((double)size)/((PetscReal)*proc_stride);
   if (new_size > ratio) 
   {
      errorcode = 1;
      PetscCallMPIAbort(comm, MPI_Abort(comm, errorcode));
   }

   PetscInt ncrs_eq_local, ncrs_eq_global;
   PetscCallVoid(MatGetLocalSize(*adj, &ncrs_eq_local, NULL));
   PetscCallVoid(MatGetSize(*adj, &ncrs_eq_global, NULL));
   const PetscInt *is_idx;
   PetscInt* newproc_idx;
   PetscCallVoid(PetscMalloc1(ncrs_eq_local, &newproc_idx));

   // Construct an IS with the current partition in it
   if (improve)
   {
      for (PetscInt i = 0; i < ncrs_eq_local; i++)
      {
         newproc_idx[i] = rank;
      }
      PetscCallVoid(ISCreateGeneral(comm, ncrs_eq_local, newproc_idx, PETSC_COPY_VALUES, &proc_is));
   }

   // Now we want to interleave the processors as it reduces the amount of out of node comms
   PetscInt expand_factor=1, kk;   

   // If you're doing the improve you can't reduce the number of active ranks
   if (!improve)
   {
      // GAMG
      // PetscInt rfactor=1, jj, fact;
      // /* find factor */
      // // This is the closest match 
      // // I've modified this to have rfactor 1
      // if (new_size == 1) rfactor = 1;
      // else {
      //    PetscReal best_fact = 0.;
      //    jj                  = -1;
      //    for (kk = 1; kk <= size; kk++) {
      //       if (!(size % kk)) { /* a candidate */
      //          PetscReal nactpe = (PetscReal)size / (PetscReal)kk, fact = nactpe / (PetscReal)new_size;
      //          if (fact > 1.0) fact = 1. / fact; /* keep fact < 1 */
      //          if (fact > best_fact) {
      //          best_fact = fact;
      //          jj        = kk;
      //          }
      //       }
      //    }
      //    if (jj != -1) rfactor = jj;
      //    else rfactor = 1; /* a prime */

      //    fprintf(stderr,"rfactor %d", rfactor);

      //    rfactor = floor((PetscReal)size/(PetscReal)new_size);
         
      //    // If you want continuous instead of interleaved, just make expand_factor 1
      //    //expand_factor = 1;
      //    expand_factor = rfactor;
      // }

      /* Now we have modified this from GAMG
         proc_stride is passed in from outside and keeps track of the stride changes
         it is just *= processor_agglom_factor after each repartitioning
         as we coarsen on lower levels, e.g., with size = 11, new_size = 5, proc_stride = 2
         active ranks: 0 1 2 3 4 5 6 7 8 9 10
         active ranks: 0   2   4   6   8             
         then new_size = 2, proc_stride becomes 4
         active ranks: 0       4
      */

      // If you want continuous instead of interleaved, just make expand_factor 1
      //expand_factor = 1;     
      expand_factor = *proc_stride;

   }   

   // Create the partitioning - this should use parmetis by default
   // but you can change via the command line options
   PetscCallVoid(MatPartitioningCreate(comm, &mpart));
   PetscCallVoid(MatPartitioningSetAdjacency(mpart, *adj));
   // Uses parmetis by default but you can change via the command line options
#if defined(PETSC_HAVE_PARMETIS)
   PetscCallVoid(MatPartitioningSetType(mpart, MATPARTITIONINGPARMETIS));
#else
   // ParMETIS is not available (e.g. PETSc built without MPI); fall back to a
   // built-in partitioner that needs no external package. This path is only
   // reached in parallel, so it never runs in a serial (MPIUNI) build anyway
   PetscCallVoid(MatPartitioningSetType(mpart, MATPARTITIONINGAVERAGE));
#endif
   PetscCallVoid(MatPartitioningSetFromOptions(mpart));
   PetscCallVoid(MatPartitioningSetNParts(mpart, new_size));

   // This returns an IS with the new rank of each equation 
   if (improve)
   {  // Either improve the existing partition
      PetscCallVoid(MatPartitioningImprove(mpart, &proc_is));
   }
   else
   {
      // Or compute a brand new one
      PetscCallVoid(MatPartitioningApply(mpart, &proc_is));
   }
   PetscCallVoid(MatPartitioningDestroy(&mpart));

   // If you're doing the improve you can't reduce the number of active ranks
   if (!improve)
   {
      PetscCallVoid(ISGetIndices(proc_is, &is_idx));
      // Modified as we never have block equations
      for (kk = 0; kk < ncrs_eq_local; kk++) {
         newproc_idx[kk] = is_idx[kk] * expand_factor; /* distribution */
      }
      PetscCallVoid(ISRestoreIndices(proc_is, &is_idx));
      PetscCallVoid(ISDestroy(&proc_is));
      PetscCallVoid(ISCreateGeneral(comm, ncrs_eq_local, newproc_idx, PETSC_COPY_VALUES, &proc_is));
   }

   // Get how many eqs have been partitioned onto each rank
   PetscCallVoid(ISPartitioningCount(proc_is, comm_size_petsc, counts));

   // This turns the rank into a new global numbering
   // ie the number for each local variable in this is the new global numbering
   PetscCallVoid(ISPartitioningToNumbering(proc_is, &proc_is_eq_num));
   PetscCallVoid(ISDestroy(&proc_is));

   // This comms the new global numbering to the rank it belongs onto
   // so we can us new_eq_indices (an IS) in a call to matgetsubmatrix
   // The petsc doc says this is expensive for greater than 10M indices....
   PetscCallVoid(ISInvertPermutation(proc_is_eq_num, counts[rank], index));
   PetscCallVoid(ISDestroy(&proc_is_eq_num));

   PetscCallVoid(PetscFree(counts));
   PetscCallVoid(PetscFree(newproc_idx));
   return;
}

// Create data for the process agglomeration
PETSC_INTERN void GenerateIS_ProcAgglomeration_c(PetscInt proc_stride, PetscInt global_size, PetscInt *local_size_reduced, PetscInt *start)
{

   PetscSubcomm psubcomm = NULL;
   MPI_Comm subcomm = MPI_COMM_NULL;

   // Taken from telescope.c Line 515, we're creating a subcomm
   // letting petsc decide on which ranks are interlaced
   PetscCallVoid(PetscSubcommCreate(MPI_COMM_WORLD,&psubcomm));
   PetscCallVoid(PetscSubcommSetNumber(psubcomm,proc_stride));
   // The petsc subcomm splits into proc_stride groups
   PetscCallVoid(PetscSubcommSetType(psubcomm,PETSC_SUBCOMM_INTERLACED));
   // e.g., if noprocs = 5, proc_stride = 2
   // then we have two subcomms, one with 3 procs and one with 2
   // the one with 3 corresponds to the first color, etc
   subcomm = PetscSubcommChild(psubcomm);

   Vec xred;
   PetscInt ed;

   // Taken from PCTelescopeSetUp_default
   // Even split across the cores in the first grouping 
   // of the subcomm
   if (psubcomm->color == 0)
   {
      // This does the split for us on the reduced number of cores
      PetscCallVoid(VecCreateMPI(subcomm, PETSC_DECIDE, global_size, &xred));
      PetscCallVoid(VecGetOwnershipRange(xred, start, &ed));
      *local_size_reduced = ed - *start;
   }
   // zero entries
   else
   {
      *local_size_reduced = 0;
      *start = 0;
   }

   if (psubcomm->color == 0)
   {
      PetscCallVoid(VecDestroy(&xred));
   }
   PetscCallVoid(PetscSubcommDestroy(&psubcomm));
   return;
}

// Takes a Mat and returns a Mat on a subcomm without ranks with no rows
// If there are no empty ranks, or the matrix is not MPIAIJ, then it returns the same matrix
// If not there is a new copy that must be destroyed
// Basically taken from MatMPIAdjCreateNonemptySubcommMat_MPIAdj
PETSC_INTERN PetscErrorCode MatMPICreateNonemptySubcomm_c(Mat *A, int *on_subcomm, Mat *B)
{
  const PetscInt *ranges;
  MPI_Comm        acomm, bcomm, pcomm;
  MPI_Group       agroup, bgroup;
  PetscMPIInt     i, size, nranks, *ranks;
  Mat mat_local, mat_nonlocal;
  const PetscInt *colmap_input;
  PetscBool       is_mpiaij;

  PetscFunctionBegin;

  *on_subcomm = 1;

  // Ensure we return petsc_null so we can test if we are on this subcomm
  // outside the function
  *B = PETSC_NULLPTR;
  PetscCall(PetscObjectGetComm((PetscObject)(*A), &acomm));
  (void)MPI_Comm_size(acomm, &size);
  PetscCall(MatGetOwnershipRanges((*A), &ranges));
  for (i = 0, nranks = 0; i < size; i++) {
    if (ranges[i + 1] - ranges[i] > 0) nranks++;
  }
  // We can only build the subcomm copy from MPIAIJ matrices (this includes mpiaijkokkos)
  // For any other type (e.g., a MATDIAGONAL Aff) just do the reductions on the original comm
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)(*A), MATMPIAIJ, &is_mpiaij));
  if (nranks == size || !is_mpiaij) { /* All ranks have a positive number of rows, so we do not need to create a subcomm; */
    PetscCall(PetscObjectReference((PetscObject)(*A)));
    *B = (*A);
    // We haven't actually ended up on a subcomm
    *on_subcomm = 0;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(MatMPIAIJGetSeqAIJ(*A, &mat_local, &mat_nonlocal, &colmap_input));
  PetscCall(PetscMalloc1(nranks, &ranks));
  for (i = 0, nranks = 0; i < size; i++) {
    if (ranges[i + 1] - ranges[i] > 0) ranks[nranks++] = i;
  }
  (void)MPI_Comm_group(acomm, &agroup);
  (void)MPI_Group_incl(agroup, nranks, ranks, &bgroup);
  PetscCall(PetscFree(ranks));
  (void)MPI_Comm_create(acomm, bgroup, &bcomm);
  (void)MPI_Group_free(&agroup);
  (void)MPI_Group_free(&bgroup);
  if (bcomm != MPI_COMM_NULL) {
    PetscInt    m, n, M, N;
    Mat Ad_copy, Ao_copy; 
    PetscCall(MatGetLocalSize((*A), &m, &n));
    PetscCall(MatGetSize((*A), &M, &N));

    // If we've gone down to a serial matrix
    if (nranks == 1) 
    {
      // Just send out a copy of the local part of the input matrix
      PetscCall(MatDuplicate(mat_local, MAT_COPY_VALUES, B));
      (void)MPI_Comm_free(&bcomm);
    }
    else{
      // Copy the local and off-diagonal sequential matrices
      PetscCall(MatDuplicate(mat_local, MAT_COPY_VALUES, &Ad_copy));
      PetscCall(MatDuplicate(mat_nonlocal, MAT_COPY_VALUES, &Ao_copy));

      PetscInt *garray_host = NULL; 
      PetscInt rows_ao, cols_ao;
      PetscCall(MatGetSize(mat_nonlocal, &rows_ao, &cols_ao));
      PetscCall(PetscMalloc1(cols_ao, &garray_host));
      for (PetscInt i = 0; i < cols_ao; i++)
      {
         garray_host[i] = colmap_input[i];
      }      

      // MAT_NO_OFF_PROC_ENTRIES is set to true in this routine so 
      // don't need to set it externally
      // Have to be careful here as need to feed in copies of A and B
      // We can't just create B on bcomm and then free bcomm, as the layouts
      // of B store the comm they are given without duplicating it
      // Instead create B on the PETSc inner comm of bcomm, which B then holds
      // a reference to (and hence is freed when B is destroyed)
      PetscCall(PetscCommDuplicate(bcomm, &pcomm, NULL));
      PetscCall(MatCreateMPIAIJWithSeqAIJ(pcomm, M, N, Ad_copy, Ao_copy, garray_host, B));
      // Drop our reference to the inner comm and free bcomm, otherwise bcomm leaks
      PetscCall(PetscCommDestroy(&pcomm));
      (void)MPI_Comm_free(&bcomm);
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Returns pc->flag so we can have access to the structure flag
// for re-use
PETSC_INTERN void c_PCGetStructureFlag(PC *pc, int *flag)
{
   *flag = (*pc)->flag;
}

// Returns pc->setupcalled
PETSC_INTERN void PCGetSetupCalled_c(PC *pc, PetscInt *setupcalled)
{
   *setupcalled = (*pc)->setupcalled;
}

// Mark that we need to do setup again (e.g. after a reset)
PETSC_INTERN void PCMarkNotSetUp_c(PC *pc)
{
   (*pc)->setupcalled = PETSC_FALSE;
}

PETSC_EXTERN PetscErrorCode MatGetDiagonalMarkers_SeqAIJ(Mat, const PetscInt **, PetscBool *);
// Returns true if a matrix is only the diagonal
PETSC_INTERN PetscErrorCode MatGetDiagonalOnly_c(Mat *A, int *diag_only)
{
  MPI_Comm        acomm;
  PetscMPIInt     size;
  PetscInt local_rows, local_cols;
  PetscInt rank_diag = 0, rank_diag_serial = 0;

  PetscFunctionBegin;

  PetscCall(PetscObjectGetComm((PetscObject)(*A), &acomm));
  PetscCallMPI(MPI_Comm_size(acomm, &size));

  Mat mat_local = NULL, mat_nonlocal = NULL; 

  // Get the existing output mats
  if (size != 1)
  {
     PetscCall(MatMPIAIJGetSeqAIJ(*A, &mat_local, &mat_nonlocal, NULL));
  }
  else
  {
     mat_local = *A;
  } 

  PetscCall(MatGetLocalSize(*A, &local_rows, &local_cols));
  *diag_only = 0;

  // Use MatGetRowIJ to read the SeqAIJ nnz count without touching the private struct.
  PetscInt local_nnz = 0, nonlocal_nnz = 0;
  {
     PetscInt n;
     PetscBool symmetric = PETSC_FALSE, inodecompressed = PETSC_FALSE, done;
     const PetscInt *ad_ia;
     PetscCall(MatGetRowIJ(mat_local, 0, symmetric, inodecompressed, &n, &ad_ia, NULL, &done));
     local_nnz = ad_ia[n];
     PetscCall(MatRestoreRowIJ(mat_local, 0, symmetric, inodecompressed, &n, &ad_ia, NULL, &done));
  }

  if (size != 1)
  {
      PetscBool diagDense;

      {
         PetscInt n;
         PetscBool symmetric = PETSC_FALSE, inodecompressed = PETSC_FALSE, done;
         const PetscInt *ao_ia;
         PetscCall(MatGetRowIJ(mat_nonlocal, 0, symmetric, inodecompressed, &n, &ao_ia, NULL, &done));
         nonlocal_nnz = ao_ia[n];
         PetscCall(MatRestoreRowIJ(mat_nonlocal, 0, symmetric, inodecompressed, &n, &ao_ia, NULL, &done));
      }

      // In parallel also have to check the nonlocal has nothing in it
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(mat_local, NULL, &diagDense));
      if (diagDense && local_rows == local_nnz && nonlocal_nnz == 0)
      {
         rank_diag_serial++;
      }

      // Reduction to check every rank
      PetscCallMPI(MPI_Allreduce(&rank_diag_serial, &rank_diag, 1, MPIU_INT, MPI_SUM, acomm));
  }
  else
  {
      PetscBool diagDense;
      PetscCall(MatGetDiagonalMarkers_SeqAIJ(*A, NULL, &diagDense));
      // In serial easy
      if (diagDense && local_rows == local_nnz)
      {
         rank_diag++;
      }
  }

  // If every rank is diagonal only, the entire matrix is diagonal
  if (rank_diag == size)
  {
     *diag_only = 1;
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Multi-shift restrictor (prototype, see AIR_MultiShift.F90)
// A matshell that wraps the restrictor R of a level so that PCMG can do the multi-shift
// restriction itself. MatMult (and friends) are just R, which is what the single rhs
// cycle uses. A product with a dense block B (which is what MatMatRestrict, and hence
// the PCMG block cycle, calls) instead gives R (C .* B), where C is the per column
// scaling of the F point columns of R (one on the C points), so column j is restricted
// with R^(j). C is computed from the shifts as it is applied rather than stored:
// at the F point i, column j, C = min(1, base_i / (diag_i + S_ij)) / min(1, base_i / diag_i)
// where base is the diagonal of A_ff the hierarchy was built with, diag the current one
// and S the n_f x k block of shifts relative to the current A_ff
// No change to PETSc is needed, MatShellSetMatProductOperation does the plumbing
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

typedef struct {
   Mat R, S;
   Vec base, diag;
   // The F points of the level, in global numbering, all of them local
   IS  is_fine;
   // Work blocks, W = C .* B and RW = R W, built on the first product
   Mat W, RW;
} MultiShiftRestrictCtx;

static PetscErrorCode MSR_Mult(Mat S, Vec x, Vec y)
{
   MultiShiftRestrictCtx *ctx;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   PetscCall(MatMult(ctx->R, x, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}
static PetscErrorCode MSR_MultAdd(Mat S, Vec x, Vec y, Vec z)
{
   MultiShiftRestrictCtx *ctx;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   PetscCall(MatMultAdd(ctx->R, x, y, z));
   PetscFunctionReturn(PETSC_SUCCESS);
}
static PetscErrorCode MSR_MultTranspose(Mat S, Vec x, Vec y)
{
   MultiShiftRestrictCtx *ctx;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   PetscCall(MatMultTranspose(ctx->R, x, y));
   PetscFunctionReturn(PETSC_SUCCESS);
}
static PetscErrorCode MSR_MultTransposeAdd(Mat S, Vec x, Vec y, Vec z)
{
   MultiShiftRestrictCtx *ctx;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   PetscCall(MatMultTransposeAdd(ctx->R, x, y, z));
   PetscFunctionReturn(PETSC_SUCCESS);
}
static PetscErrorCode MSR_Destroy(Mat S)
{
   MultiShiftRestrictCtx *ctx;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   PetscCall(MatDestroy(&ctx->R));
   PetscCall(MatDestroy(&ctx->S));
   PetscCall(VecDestroy(&ctx->base));
   PetscCall(VecDestroy(&ctx->diag));
   PetscCall(ISDestroy(&ctx->is_fine));
   if (ctx->W) PetscCall(MatProductClear(ctx->RW));
   PetscCall(MatDestroy(&ctx->RW));
   PetscCall(MatDestroy(&ctx->W));
   PetscCall(PetscFree(ctx));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// C = R (scaling .* B)
static PetscErrorCode MSR_ProductNumeric(Mat S, Mat B, Mat C, void *data)
{
   MultiShiftRestrictCtx *ctx;
   PetscScalar *w;
   const PetscScalar *s, *base, *diag;
   const PetscInt *f_idx;
   PetscInt n_f, k, ldw, lds, rstart, i, j, row;
   PetscReal c_cur, c_j;
   PetscBool same = PETSC_FALSE;

   PetscFunctionBegin;
   PetscCall(MatShellGetContext(S, &ctx));
   // (Re)build the work blocks if the block of rhs has changed shape or type
   if (ctx->W) {
      PetscInt kw, kb;
      PetscCall(MatGetSize(ctx->W, NULL, &kw));
      PetscCall(MatGetSize(B, NULL, &kb));
      PetscCall(PetscObjectTypeCompare((PetscObject)ctx->W, ((PetscObject)B)->type_name, &same));
      same = (PetscBool)(same && kw == kb);
      if (!same) {
         PetscCall(MatProductClear(ctx->RW));
         PetscCall(MatDestroy(&ctx->RW));
         PetscCall(MatDestroy(&ctx->W));
      }
   }
   if (!ctx->W) {
      PetscCall(MatDuplicate(B, MAT_DO_NOT_COPY_VALUES, &ctx->W));
      PetscCall(MatProductCreate(ctx->R, ctx->W, NULL, &ctx->RW));
      PetscCall(MatProductSetType(ctx->RW, MATPRODUCT_AB));
      PetscCall(MatProductSetFromOptions(ctx->RW));
      PetscCall(MatProductSymbolic(ctx->RW));
   }
   // W = B, then scale the F rows, on the host for this prototype
   PetscCall(MatCopy(B, ctx->W, SAME_NONZERO_PATTERN));
   PetscCall(ISGetLocalSize(ctx->is_fine, &n_f));
   if (n_f > 0) {
      PetscCall(MatGetSize(ctx->W, NULL, &k));
      PetscCall(MatGetOwnershipRange(ctx->W, &rstart, NULL));
      PetscCall(MatDenseGetLDA(ctx->W, &ldw));
      PetscCall(MatDenseGetLDA(ctx->S, &lds));
      PetscCall(ISGetIndices(ctx->is_fine, &f_idx));
      PetscCall(VecGetArrayRead(ctx->base, &base));
      PetscCall(VecGetArrayRead(ctx->diag, &diag));
      PetscCall(MatDenseGetArray(ctx->W, &w));
      PetscCall(MatDenseGetArrayRead(ctx->S, &s));
      for (i = 0; i < n_f; i++) {
         row = f_idx[i] - rstart;
         c_cur = PetscMin(1.0, PetscRealPart(base[i] / diag[i]));
         for (j = 0; j < k; j++) {
            c_j = PetscMin(1.0, PetscRealPart(base[i] / (diag[i] + s[i + j * lds])));
            w[row + j * ldw] *= c_j / c_cur;
         }
      }
      PetscCall(MatDenseRestoreArrayRead(ctx->S, &s));
      PetscCall(MatDenseRestoreArray(ctx->W, &w));
      PetscCall(VecRestoreArrayRead(ctx->diag, &diag));
      PetscCall(VecRestoreArrayRead(ctx->base, &base));
      PetscCall(ISRestoreIndices(ctx->is_fine, &f_idx));
   }
   PetscCall(MatProductNumeric(ctx->RW));
   PetscCall(MatCopy(ctx->RW, C, SAME_NONZERO_PATTERN));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// R is the restrictor of the level, S the n_f x k block of shifts relative to the current A_ff,
// base and diag the base and current diagonals of A_ff and is_fine the F points of the level
// The shell takes its own references to all of them
PETSC_INTERN void create_multishift_restrictor_c(Mat *R, Mat *S, Vec *base, Vec *diag, IS *is_fine, Mat *shell, int *error_code)
{
   PetscErrorCode ierr;
   MultiShiftRestrictCtx *ctx;
   PetscInt m, n, M, N;
   VecType vtype;

   *error_code = 0;
   ierr = PetscNew(&ctx); if (ierr) { *error_code = (int)ierr; return; }
   ctx->R = *R;
   ctx->S = *S;
   ctx->base = *base;
   ctx->diag = *diag;
   ctx->is_fine = *is_fine;
   ierr = PetscObjectReference((PetscObject)ctx->R); if (ierr) { *error_code = (int)ierr; return; }
   ierr = PetscObjectReference((PetscObject)ctx->S); if (ierr) { *error_code = (int)ierr; return; }
   ierr = PetscObjectReference((PetscObject)ctx->base); if (ierr) { *error_code = (int)ierr; return; }
   ierr = PetscObjectReference((PetscObject)ctx->diag); if (ierr) { *error_code = (int)ierr; return; }
   ierr = PetscObjectReference((PetscObject)ctx->is_fine); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatGetLocalSize(*R, &m, &n); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatGetSize(*R, &M, &N); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatCreateShell(PetscObjectComm((PetscObject)*R), m, n, M, N, ctx, shell); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatGetVecType(*R, &vtype); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetVecType(*shell, vtype); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetOperation(*shell, MATOP_MULT, (PetscErrorCodeFn *)MSR_Mult); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetOperation(*shell, MATOP_MULT_ADD, (PetscErrorCodeFn *)MSR_MultAdd); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetOperation(*shell, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)MSR_MultTranspose); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetOperation(*shell, MATOP_MULT_TRANSPOSE_ADD, (PetscErrorCodeFn *)MSR_MultTransposeAdd); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetOperation(*shell, MATOP_DESTROY, (PetscErrorCodeFn *)MSR_Destroy); if (ierr) { *error_code = (int)ierr; return; }
   ierr = MatShellSetMatProductOperation(*shell, MATPRODUCT_AB, NULL, MSR_ProductNumeric, NULL, MATDENSE, MATDENSE); if (ierr) { *error_code = (int)ierr; return; }
}
