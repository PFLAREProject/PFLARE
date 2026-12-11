/*
  C routines that are used to get around a lack of some PETSc fortran interfaces
*/

// Include the petsc header files
#include <petsc.h>
#include <petsc/private/pcimpl.h>

// Turns the target rank of every row (proc_is, which is destroyed) into the index set that
// MatCreateSubMatrix takes to migrate the matrix. Shared by the ParMETIS path below and the
// device partitioner (Repartitionk.kokkos.cxx)
PETSC_INTERN void RepartitionIndexFromRanks_c(MPI_Comm comm, IS *proc_is_in, IS *index)
{
   IS proc_is = *proc_is_in, proc_is_eq_num;
   PetscInt comm_size_petsc;
   PetscInt *counts;
   int size, rank;

   PetscCallMPIAbort(comm, MPI_Comm_size(comm, &size));
   PetscCallMPIAbort(comm, MPI_Comm_rank(comm, &rank));
   comm_size_petsc = (PetscInt)size;
   PetscCallVoid(PetscMalloc1(comm_size_petsc, &counts));

   // Get how many eqs have been partitioned onto each rank
   PetscCallVoid(ISPartitioningCount(proc_is, comm_size_petsc, counts));

   // This turns the rank into a new global numbering
   // ie the number for each local variable in this is the new global numbering
   PetscCallVoid(ISPartitioningToNumbering(proc_is, &proc_is_eq_num));
   PetscCallVoid(ISDestroy(&proc_is));
   *proc_is_in = NULL;

   // This comms the new global numbering to the rank it belongs onto
   // so we can us new_eq_indices (an IS) in a call to matgetsubmatrix
   // The petsc doc says this is expensive for greater than 10M indices....
   PetscCallVoid(ISInvertPermutation(proc_is_eq_num, counts[rank], index));
   PetscCallVoid(ISDestroy(&proc_is_eq_num));

   PetscCallVoid(PetscFree(counts));
   return;
}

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
   IS proc_is;
   int size, rank, errorcode;
   // If you want to use the improve, then new_size needs to equal the current size
   // ie you can't reduce the number of active ranks
   int improve = 0;
   double ratio;

   // Get the comm
   PetscCallVoid(PetscObjectGetComm((PetscObject)*adj, &comm));
   PetscCallMPIAbort(comm, MPI_Comm_size(comm, &size));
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

   // Turn the target ranks into the index set used to migrate the matrix
   RepartitionIndexFromRanks_c(comm, &proc_is, index);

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
PETSC_INTERN PetscErrorCode MatMPICreateNonemptySubcomm_c(Mat *A, int *on_subcomm, int *root, Mat *B)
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
  *root = 0;

  // Ensure we return petsc_null so we can test if we are on this subcomm
  // outside the function
  *B = PETSC_NULLPTR;
  PetscCall(PetscObjectGetComm((PetscObject)(*A), &acomm));
  (void)MPI_Comm_size(acomm, &size);
  PetscCall(MatGetOwnershipRanges((*A), &ranges));
  // Count the ranks with rows, and find the lowest of them (it may not be rank 0
  // after processor agglomeration), which sends out anything computed on the subcomm
  for (i = 0, nranks = 0; i < size; i++) {
    if (ranges[i + 1] - ranges[i] > 0) {
      if (nranks == 0) *root = i;
      nranks++;
    }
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

//------------------------------------------------------------------------------------------------------------------------

// PETSc checks every new SeqAIJ matrix for inodes on the host when it is assembled, which for
// Kokkos matrices built on the device is host work that buys nothing, as the device kernels never
// use inodes. The check happens inside PETSc as each matrix is created (including PETSc's own
// product matrices), so it can't be switched off per matrix with MAT_USE_INODES. Instead, while a
// PFLARE setup runs on a Kokkos matrix, we set -mat_no_inode in the global options database (as
// if it were given on the command line) and remove it afterwards. If the user has set
// -mat_no_inode themselves, either way, we leave it alone
// This could be removed if PETSc skipped the inode check for Kokkos matrices
PETSC_INTERN PetscErrorCode PFLARENoInodesBegin_c(Mat mat, PetscBool *pushed)
{
   PetscBool is_kokkos, user_set;

   PetscFunctionBegin;
   *pushed = PETSC_FALSE;
   PetscCall(PetscObjectTypeCompareAny((PetscObject)mat, &is_kokkos, MATSEQAIJKOKKOS, MATMPIAIJKOKKOS, ""));
   if (!is_kokkos) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PetscOptionsHasName(NULL, NULL, "-mat_no_inode", &user_set));
   if (user_set) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PetscOptionsSetValue(NULL, "-mat_no_inode", NULL));
   *pushed = PETSC_TRUE;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Undoes PFLARENoInodesBegin_c
PETSC_INTERN PetscErrorCode PFLARENoInodesEnd_c(PetscBool pushed)
{
   PetscFunctionBegin;
   if (pushed) PetscCall(PetscOptionsClearValue(NULL, "-mat_no_inode"));
   PetscFunctionReturn(PETSC_SUCCESS);
}

#if defined(PETSC_HAVE_KOKKOS)
PETSC_INTERN PetscErrorCode vec_duplicate_vecs_device_kokkos(Vec template_vec, PetscInt m, Vec *vecs);
PETSC_INTERN PetscErrorCode vec_create_device_kokkos(MPI_Comm comm, PetscInt n, PetscInt N, PetscInt bs, Vec *v);

// Is the vec type one of the kokkos ones
static PetscErrorCode vec_type_is_kokkos(VecType vtype, PetscBool *is_kokkos)
{
   PetscFunctionBegin;
   *is_kokkos = PETSC_FALSE;
   if (!vtype) PetscFunctionReturn(PETSC_SUCCESS);
   PetscCall(PetscStrcmpAny(vtype, is_kokkos, VECKOKKOS, VECSEQKOKKOS, VECMPIKOKKOS, ""));
   PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

// Duplicates m vectors from template_vec into vecs (an array of m handles the caller owns), like
// VecDuplicateVecs. Kokkos vectors are built on one device buffer without a host copy
// Destroy each vector with VecDestroy (the array itself belongs to the caller)
PETSC_INTERN PetscErrorCode vec_duplicate_vecs_c(Vec *template_vec, PetscInt m, Vec *vecs)
{
   PetscFunctionBegin;
#if defined(PETSC_HAVE_KOKKOS)
   PetscBool is_kokkos;
   PetscCall(PetscObjectTypeCompareAny((PetscObject)(*template_vec), &is_kokkos, VECSEQKOKKOS, VECMPIKOKKOS, ""));
   if (is_kokkos)
   {
      PetscCall(vec_duplicate_vecs_device_kokkos(*template_vec, m, vecs));
      PetscFunctionReturn(PETSC_SUCCESS);
   }
#endif
   Vec *dup;
   PetscCall(VecDuplicateVecs(*template_vec, m, &dup));
   for (PetscInt i = 0; i < m; i++) vecs[i] = dup[i];
   PetscCall(PetscFree(dup));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Like MatCreateVecs(A, v, NULL) (left == 0) or MatCreateVecs(A, NULL, v) (left != 0), but if the matrix's
// vec type is a kokkos one the vector is made on the device without a zero-filled host copy
// (see vec_create_device_vecs_kokkos)
PETSC_INTERN PetscErrorCode mat_create_vec_device_c(Mat *A, int left, Vec *v)
{
   PetscFunctionBegin;
#if defined(PETSC_HAVE_KOKKOS)
   VecType vtype;
   PetscBool is_kokkos;
   PetscCall(MatGetVecType(*A, &vtype));
   PetscCall(vec_type_is_kokkos(vtype, &is_kokkos));
   if (is_kokkos)
   {
      MPI_Comm comm;
      PetscInt m, n, M, N, rbs, cbs;
      PetscCall(PetscObjectGetComm((PetscObject)(*A), &comm));
      PetscCall(MatGetLocalSize(*A, &m, &n));
      PetscCall(MatGetSize(*A, &M, &N));
      PetscCall(MatGetBlockSizes(*A, &rbs, &cbs));
      if (left) PetscCall(vec_create_device_kokkos(comm, m, M, rbs, v));
      else PetscCall(vec_create_device_kokkos(comm, n, N, cbs, v));
      PetscFunctionReturn(PETSC_SUCCESS);
   }
#endif
   if (left) PetscCall(MatCreateVecs(*A, NULL, v));
   else PetscCall(MatCreateVecs(*A, v, NULL));
   PetscFunctionReturn(PETSC_SUCCESS);
}

#if defined(PETSC_HAVE_KOKKOS)
// VecDuplicate for a kokkos vector made on the device without a host copy: the duplicate is made the
// same way (see vec_create_device_vecs_kokkos), and duplicates the same way in turn
// VecDuplicateVecs on a parallel kokkos vector whose duplicate isn't PETSc's own falls back to calling
// VecDuplicate on each, so it ends up here too
static PetscErrorCode vec_duplicate_device_op(Vec win, Vec *v)
{
   PetscFunctionBegin;
   PetscCall(vec_duplicate_vecs_device_kokkos(win, 1, v));
   PetscCall(VecSetOperation(*v, VECOP_DUPLICATE, (PetscErrorCodeFn *)vec_duplicate_device_op));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// MatCreateVecs for a shell with a kokkos vec type, see mat_shell_set_device_vecs_c
static PetscErrorCode mat_create_vecs_device_op(Mat A, Vec *right, Vec *left)
{
   PetscFunctionBegin;
   if (right)
   {
      PetscCall(mat_create_vec_device_c(&A, 0, right));
      PetscCall(VecSetOperation(*right, VECOP_DUPLICATE, (PetscErrorCodeFn *)vec_duplicate_device_op));
   }
   if (left)
   {
      PetscCall(mat_create_vec_device_c(&A, 1, left));
      PetscCall(VecSetOperation(*left, VECOP_DUPLICATE, (PetscErrorCodeFn *)vec_duplicate_device_op));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}
#endif

// Makes MatCreateVecs on the shell A (and VecDuplicate / VecDuplicateVecs on what it gives) build its
// kokkos vectors on the device without the zero-filled host copy PETSc makes. The smoothers' KSPs use
// this for their work vectors. Only with more than one rank: on one rank PETSc's VecDuplicateVecs
// for these vectors doesn't go through VecDuplicate. Does nothing for other vec types
PETSC_INTERN PetscErrorCode mat_shell_set_device_vecs_c(Mat *A)
{
   PetscFunctionBegin;
#if defined(PETSC_HAVE_KOKKOS)
   VecType vtype;
   PetscBool is_kokkos;
   PetscMPIInt comm_size;
   PetscCall(MatGetVecType(*A, &vtype));
   PetscCall(vec_type_is_kokkos(vtype, &is_kokkos));
   PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)(*A)), &comm_size));
   if (is_kokkos && comm_size > 1)
      PetscCall(MatShellSetOperation(*A, MATOP_CREATE_VECS, (PetscErrorCodeFn *)mat_create_vecs_device_op));
#endif
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Like VecCreate, VecSetSizes(v, n, N) and VecSetType with A's comm and vec type, but kokkos
// vectors are made on the device without a zero-filled host copy (see vec_create_device_vecs_kokkos)
PETSC_INTERN PetscErrorCode vec_create_sized_device_c(Mat *A, PetscInt n, PetscInt N, Vec *v)
{
   MPI_Comm comm;
   VecType vtype;

   PetscFunctionBegin;
   PetscCall(PetscObjectGetComm((PetscObject)(*A), &comm));
   PetscCall(MatGetVecType(*A, &vtype));
#if defined(PETSC_HAVE_KOKKOS)
   PetscBool is_kokkos;
   PetscCall(vec_type_is_kokkos(vtype, &is_kokkos));
   if (is_kokkos)
   {
      PetscCall(vec_create_device_kokkos(comm, n, N, 1, v));
      PetscFunctionReturn(PETSC_SUCCESS);
   }
#endif
   PetscCall(VecCreate(comm, v));
   PetscCall(VecSetSizes(*v, n, N));
   PetscCall(VecSetType(*v, vtype));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// The preconditioned operator B = A q1(A) of the two-level composite polynomial
// (PFLAREINV_NEWTON_COMPOSITE), where inner is the matshell that applies q1(A)
// This is a matshell built in C and not Fortran as it needs a product with a dense matrix,
// B X, for the block (multiple rhs) apply of the outer polynomial q2(B), and
// MatShellSetMatProductOperation has no Fortran interface
// The mats are borrowed, the shell owns nothing but its scratch
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Defined in C_Fortran_Bindings.F90
PETSC_EXTERN void pflareinv_shell_block_matapply_c(Mat *mat, Mat *X, Mat *Y, int *applied);

typedef struct {
   Mat A, inner;
   Vec work;
   // Dense scratch for the block product: W = q1(A) X and AW = A W, with the product
   // AW = A * W left attached so repeat products only run its numeric phase
   Mat W, AW;
   // Whether there is a product of A with a dense matrix, and the A it was set up with
   PetscBool AW_product;
   Mat       AW_A;
} PFLARECompositeOp;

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

static PetscErrorCode PFLARECompositeOpResetBlock_Private(PFLARECompositeOp *op)
{
   PetscFunctionBegin;
   // AW's product holds references to A and W, and nothing refers back to AW
   PetscCall(MatDestroy(&op->AW));
   PetscCall(MatDestroy(&op->W));
   op->AW_product = PETSC_FALSE;
   op->AW_A       = NULL;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Y = mat X column by column, for when there is no block product
static PetscErrorCode PFLAREMatMultColumns_Private(Mat mat, Mat X, Mat Y)
{
   PetscInt n_cols, j;
   Vec cx, cy;
   PetscFunctionBegin;
   PetscCall(MatGetSize(X, NULL, &n_cols));
   for (j = 0; j < n_cols; j++) {
      PetscCall(MatDenseGetColumnVecRead(X, j, &cx));
      PetscCall(MatDenseGetColumnVecWrite(Y, j, &cy));
      PetscCall(MatMult(mat, cx, cy));
      PetscCall(MatDenseRestoreColumnVecWrite(Y, j, &cy));
      PetscCall(MatDenseRestoreColumnVecRead(X, j, &cx));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

// C = B X = A q1(A) X for dense X, C - the numeric phase of the shell's product
// q1(A) X is a block apply of the inner polynomial and A W a real sparse-dense product
static PetscErrorCode MatProductNumeric_PFLARECompositeOp_Dense(Mat mat, Mat X, Mat C, void *ctx)
{
   PFLARECompositeOp *op;
   int applied = 0;

   PetscFunctionBegin;
   (void)ctx;
   PetscCall(MatShellGetContext(mat, &op));

   // The scratch has to match the block we've been given, and the product the A we have now
   if (op->W) {
      PetscBool same_type;
      PetscInt  w_m, w_n, w_M, w_N, x_m, x_n, x_M, x_N;
      PetscCall(PetscObjectTypeCompare((PetscObject)op->W, ((PetscObject)X)->type_name, &same_type));
      PetscCall(MatGetLocalSize(op->W, &w_m, &w_n));
      PetscCall(MatGetLocalSize(X, &x_m, &x_n));
      PetscCall(MatGetSize(op->W, &w_M, &w_N));
      PetscCall(MatGetSize(X, &x_M, &x_N));
      if (!same_type || w_m != x_m || w_n != x_n || w_M != x_M || w_N != x_N || op->AW_A != op->A) PetscCall(PFLARECompositeOpResetBlock_Private(op));
   }
   if (!op->W) {
      PetscCall(MatDuplicate(X, MAT_DO_NOT_COPY_VALUES, &op->W));
      PetscCall(MatDuplicate(X, MAT_DO_NOT_COPY_VALUES, &op->AW));
      PetscCall(MatProductCreateWithMat(op->A, op->W, NULL, op->AW));
      PetscCall(MatProductSetType(op->AW, MATPRODUCT_AB));
      PetscCall(MatProductSetFromOptions(op->AW));
      // A could be the user's own matshell, with no product
      PetscCall(MatHasOperation(op->AW, MATOP_PRODUCTSYMBOLIC, &op->AW_product));
      if (op->AW_product) PetscCall(MatProductSymbolic(op->AW));
      else PetscCall(MatProductClear(op->AW));
      op->AW_A = op->A;
   }

   // W = q1(A) X
   pflareinv_shell_block_matapply_c(&(op->inner), &X, &(op->W), &applied);
   if (!applied) PetscCall(PFLAREMatMultColumns_Private(op->inner, X, op->W));

   // C = A W
   if (op->AW_product) {
      PetscBool host_dense;
      PetscInt  lda_aw, lda_c;
      // The product writes into AW. With host dense blocks we point AW at the storage
      // of C for the product, which saves a copy of the block for every product with B
      PetscCall(PetscObjectTypeCompareAny((PetscObject)C, &host_dense, MATSEQDENSE, MATMPIDENSE, ""));
      if (host_dense) PetscCall(PetscObjectTypeCompareAny((PetscObject)op->AW, &host_dense, MATSEQDENSE, MATMPIDENSE, ""));
      if (host_dense) {
         PetscCall(MatDenseGetLDA(op->AW, &lda_aw));
         PetscCall(MatDenseGetLDA(C, &lda_c));
         host_dense = (PetscBool)(lda_aw == lda_c);
      }
      if (host_dense) {
         PetscScalar   *c_array;
         PetscErrorCode numeric_ierr;
         PetscCall(MatDenseGetArrayWrite(C, &c_array));
         PetscCall(MatDensePlaceArray(op->AW, c_array));
         // AW must get its own storage back even if the product fails
         numeric_ierr = MatProductNumeric(op->AW);
         PetscCall(MatDenseResetArray(op->AW));
         PetscCall(MatDenseRestoreArrayWrite(C, &c_array));
         PetscCall(numeric_ierr);
      } else {
         PetscCall(MatProductNumeric(op->AW));
         PetscCall(MatCopy(op->AW, C, SAME_NONZERO_PATTERN));
      }
   } else {
      PetscCall(PFLAREMatMultColumns_Private(op->A, op->W, C));
   }
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Frees the context of the matshell B = A q1(A), called when the matshell is destroyed
static PetscErrorCode PFLARECompositeOpDestroy_Private(PetscCtxRt ctx)
{
   PFLARECompositeOp *op = *(PFLARECompositeOp **)ctx;
   PetscFunctionBegin;
   PetscCall(PFLARECompositeOpResetBlock_Private(op));
   PetscCall(VecDestroy(&op->work));
   PetscCall(PetscFree(op));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Creates the matshell B = A q1(A), with inner the matshell that applies q1(A)
PETSC_INTERN PetscErrorCode pflare_composite_op_create_c(Mat *A, Mat *inner, Mat *B)
{
   PFLARECompositeOp *op;
   MPI_Comm           comm;
   PetscInt           m, n, M, N, i;
   VecType            vtype;
   const char *const  dense_types[] = {MATSEQDENSE, MATMPIDENSE, MATSEQDENSECUDA, MATMPIDENSECUDA, MATSEQDENSEHIP, MATMPIDENSEHIP};

   PetscFunctionBegin;
   PetscCall(PetscObjectGetComm((PetscObject)(*A), &comm));
   PetscCall(MatGetLocalSize(*A, &m, &n));
   PetscCall(MatGetSize(*A, &M, &N));
   PetscCall(PetscNew(&op));
   op->A     = *A;
   op->inner = *inner;
   PetscCall(mat_create_vec_device_c(A, 0, &op->work));
   PetscCall(MatCreateShell(comm, m, n, M, N, op, B));
   PetscCall(MatShellSetContextDestroy(*B, PFLARECompositeOpDestroy_Private));
   PetscCall(MatShellSetOperation(*B, MATOP_MULT, (PetscErrorCodeFn *)MatMult_PFLARECompositeOp));
   PetscCall(MatShellSetOperation(*B, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)MatMultTranspose_PFLARECompositeOp));
   for (i = 0; i < (PetscInt)(sizeof(dense_types) / sizeof(dense_types[0])); i++) {
      PetscCall(MatShellSetMatProductOperation(*B, MATPRODUCT_AB, NULL, MatProductNumeric_PFLARECompositeOp_Dense, NULL, dense_types[i], NULL));
   }
   // The shell doesn't know about gpus, so tell it the type of vector to create
   PetscCall(MatGetVecType(*A, &vtype));
   PetscCall(MatShellSetVecType(*B, vtype));
   PetscCall(MatAssemblyBegin(*B, MAT_FINAL_ASSEMBLY));
   PetscCall(MatAssemblyEnd(*B, MAT_FINAL_ASSEMBLY));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Points the matshell B = A q1(A) at a different A and/or inner polynomial
PETSC_INTERN PetscErrorCode pflare_composite_op_set_mats_c(Mat *B, Mat *A, Mat *inner)
{
   PFLARECompositeOp *op;
   PetscFunctionBegin;
   PetscCall(MatShellGetContext(*B, &op));
   op->A     = *A;
   op->inner = *inner;
   PetscFunctionReturn(PETSC_SUCCESS);
}

// Destroys the matshell B = A q1(A) and its scratch
PETSC_INTERN PetscErrorCode pflare_composite_op_destroy_c(Mat *B)
{
   PetscFunctionBegin;
   // The context is freed by the matshell itself when its last reference goes
   PetscCall(MatDestroy(B));
   PetscFunctionReturn(PETSC_SUCCESS);
}
