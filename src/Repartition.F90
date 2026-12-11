module repartition

   use petscmat
   use c_petsc_interfaces, only: GenerateIS_ProcAgglomeration_c, &
         MatPartitioning_c, MatMPICreateNonemptySubcomm_c, &
         repartition_device_kokkos, repartition_targets_index_kokkos, &
         repartition_targets_free_kokkos, repartition_migrate_kokkos, &
         one_point_shell_repartition_kokkos, raw_shell_copy_kokkos
   use petsc_helper, only: MatAXPYWrapper, MatGetNNZs_both, MatGetTypeEffective, kokkos_debug, &
         raw_shell_assemble, assemble_one_point_shell
   use pflare_parameters, only: PFLARE_ONE, PFLARE_MINUS_ONE, AIR_PROC_AGGLOM_DEVICE

#include "petsc/finclude/petscmat.h"
#include "petscconf.h"
                
   implicit none
   public

   ! -------------------------------------------------------------------------------------------------------------------------------
   ! -------------------------------------------------------------------------------------------------------------------------------
   ! Some helper functions that handle repartitioning of petsc matrices
   ! -------------------------------------------------------------------------------------------------------------------------------
   ! -------------------------------------------------------------------------------------------------------------------------------      

   ! For the Kokkos debug: the coarse matrix and the restrictor moved on the device, held between
   ! repartition_debug_start and repartition_debug_finish while the host moves them too
   type repartition_debug_type
      logical    :: active = .FALSE., compare_r = .FALSE.
      ! The Kokkos matrices moved as they are, and raw shell copies of them moved as in a solve
      type(tMat) :: coarse, restrictor, coarse_raw, restrictor_raw
   end type repartition_debug_type

   contains 

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine compute_mat_ratio_local_nonlocal_nnzs(input_mat, no_active_cores, ratio)
      
      ! Computes the local to non local ratios of nnzs in input_mat

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      PetscInt, intent(in)                :: no_active_cores
      PetscReal, intent(out)                   :: ratio

      ! Local
      PetscInt :: local_nnzs, off_proc_nnzs
      integer :: errorcode
      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX      
      PetscReal :: ratio_parallel

      ! ~~~~~~  

      call PetscObjectGetComm(input_mat, MPI_COMM_MATRIX, ierr)      
      call MatGetNNZs_both(input_mat, local_nnzs, off_proc_nnzs)
      
      ! ~~~~~~~~~~~
      ! Get the ratio of local to non-local nnzs
      ! ~~~~~~~~~~~
      ! If a processor is entirely local, don't include it in the ratio
      ! It's a bit hard to decide here what to do, as we don't want to comm how many 
      ! processors actually have non local work
      ! So the proxy for that is no_active_cores but
      ! there is no guarantee that that many procs all have nonlocal entries
      if (off_proc_nnzs == 0) then
         ratio = 0
      else
         ratio = real(local_nnzs, kind=kind(ratio))/real(off_proc_nnzs, kind=kind(ratio))
      end if

      call MPI_Allreduce(ratio, ratio_parallel, 1, MPIU_REAL, MPI_SUM, MPI_COMM_MATRIX, errorcode)

      ratio = ratio_parallel  
      ! Only divide by the number of processors that are active
      ratio = ratio / real(no_active_cores, kind=kind(ratio))

   end subroutine      
   
! -------------------------------------------------------------------------------------------------------------------------------

   logical function repartition_on_device(input_mat, agglom_type)

      ! Does the device partitioner compute the repartitioning of this matrix
      ! That needs the device type to be chosen and a Kokkos matrix (or a raw shell);
      ! anything else goes through ParMETIS

      ! ~~~~~~
      type(tMat), intent(in)   :: input_mat
      integer, intent(in)      :: agglom_type
#if defined(PETSC_HAVE_KOKKOS)
      MatType :: mat_type
      PetscErrorCode :: ierr
#endif
      ! ~~~~~~

      repartition_on_device = .FALSE.
#if defined(PETSC_HAVE_KOKKOS)
      if (agglom_type /= AIR_PROC_AGGLOM_DEVICE) return
      call MatGetTypeEffective(input_mat, mat_type, ierr)
      repartition_on_device = mat_type == MATMPIAIJKOKKOS
#endif

   end function repartition_on_device

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine calculate_repartition(input_mat, proc_stride, no_active_cores, simple, agglom_type, index, targets)
      
      ! Return an IS that represents a repartitioning of the matrix
      ! Simple being true is just processor aggregation to load balance
      ! partitions
      ! agglom_type picks the partitioner: ParMETIS through PETSc, or our device partitioner
      ! which reads a Kokkos matrix (or a raw shell) where it is
      ! If targets is present and the device partitioner is used, the IS is not made (index is
      ! null): the target rank of every row stays on the device behind the handle targets, for
      ! repartition_migrate and one_point_shell_repartition (repartition_targets_index makes
      ! the IS from it if something needs it; free it with repartition_targets_free)
      ! targets is zero if the device partitioner was not used

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      PetscInt, intent(in)                :: proc_stride
      PetscInt, intent(inout)             :: no_active_cores
      logical, intent(in)                 :: simple
      integer, intent(in)                 :: agglom_type
      type(tIS), intent(out)              :: index
      integer(c_long_long), intent(out), optional :: targets

      ! Local
      PetscInt :: global_rows, global_cols
      integer :: errorcode, comm_size
      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX      
      type(tMat) :: adj, input_transpose
      PetscInt :: local_size_is, start_is
      integer(c_long_long) :: A_array, index_array
#if defined(PETSC_HAVE_KOKKOS)
      integer(c_int) :: debug_int, keep_targets_int
      integer(c_long_long) :: targets_handle
#endif
      PetscInt, parameter :: one=1, zero=0

      ! ~~~~~~  

      if (present(targets)) targets = 0

      call PetscObjectGetComm(input_mat, MPI_COMM_MATRIX, ierr)  
      ! Get the comm size 
      call MPI_Comm_size(MPI_COMM_MATRIX, comm_size, errorcode)      

      ! If doing simple processor aggregation
      if (simple) then

         call MatGetSize(input_mat, global_rows, global_cols, ierr)
         call GenerateIS_ProcAgglomeration_c(proc_stride, global_rows, local_size_is, start_is)

         ! Specifically on comm_world as we aren't going onto a subcomm
         ! If we're on a processor we wish to accumulate onto the local_size_is will have
         ! other enties, it will be zero on processors that will have all entries removed from
         call ISCreateStride(MPI_COMM_WORLD, local_size_is, start_is, one, index, ierr)      

      ! Else call one of the partitioners through petsc
      else

         ! Number of cores we want dofs on
         no_active_cores = floor(dble(comm_size)/dble(proc_stride))
         ! Be careful of rounding!
         if (no_active_cores == 0) no_active_cores = 1

#if defined(PETSC_HAVE_KOKKOS)
         ! The device partitioner works straight from the matrix on the device
         if (repartition_on_device(input_mat, agglom_type)) then

            A_array = input_mat%v
            debug_int = 0
            if (kokkos_debug()) debug_int = 1
            keep_targets_int = 0
            if (present(targets)) keep_targets_int = 1
            targets_handle = 0
            call repartition_device_kokkos(A_array, no_active_cores, proc_stride, debug_int, &
                     keep_targets_int, index_array, targets_handle)
            index%v = index_array
            if (present(targets)) targets = targets_handle
            return
         end if
#endif

         ! Have to symmetrize the input matrix or it won't work in parmetis
         ! as it expects a symmetric graph
         call MatTranspose(input_mat, MAT_INITIAL_MATRIX, input_transpose, ierr)
         call MatAXPYWrapper(input_transpose, PFLARE_ONE, input_mat)

         ! Compute the adjancency graph of the symmetrized input matrix
         call MatConvert(input_transpose, MATMPIADJ, MAT_INITIAL_MATRIX, adj, ierr)

         A_array = adj%v
         call MatPartitioning_c(A_array, no_active_cores, proc_stride, index_array)

         ! Assign the index to the IS pointer we get back from c
         index%v = index_array

         ! Destroy the adjacency matrices
         call MatDestroy(adj, ierr)
         call MatDestroy(input_transpose, ierr)

      end if

   end subroutine

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_targets_index(targets, index)

      ! Makes the IS that MatCreateSubMatrix needs to repartition from the device partitioner's
      ! targets handle (see calculate_repartition), for the paths that move matrices on the host

      ! ~~~~~~
      integer(c_long_long), intent(inout) :: targets
      type(tIS), intent(out)              :: index

#if defined(PETSC_HAVE_KOKKOS)
      integer(c_long_long) :: index_array
#endif
      ! ~~~~~~

#if defined(PETSC_HAVE_KOKKOS)
      call repartition_targets_index_kokkos(targets, index_array)
      index%v = index_array
#endif

   end subroutine repartition_targets_index

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_targets_free(targets)

      ! Frees the device partitioner's targets handle (does nothing if there isn't one)

      ! ~~~~~~
      integer(c_long_long), intent(inout) :: targets
      ! ~~~~~~

#if defined(PETSC_HAVE_KOKKOS)
      if (targets /= 0) call repartition_targets_free_kokkos(targets)
#endif
      targets = 0

   end subroutine repartition_targets_free

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_migrate(targets, coarse_mat, move_coarse, restrictor, move_restrictor, replace)

      ! Moves the coarse matrix (if move_coarse; its rows and columns are both renumbered) and
      ! the restrictor (if move_restrictor; only its rows move) to the ranks in the device
      ! partitioner's targets handle, on the device (see repartition_migrate_kokkos)
      ! The matrices can be raw shells or Kokkos matrices and come back as raw shells on the
      ! new layout. If replace is true the input matrices are destroyed (as early as possible,
      ! to keep the device memory down); if not they are left alone and the caller must hold
      ! its own handles to them, as coarse_mat and restrictor are overwritten

      ! ~~~~~~
      integer(c_long_long), intent(inout) :: targets
      type(tMat), intent(inout)           :: coarse_mat, restrictor
      logical, intent(in)                 :: move_coarse, move_restrictor, replace

#if defined(PETSC_HAVE_KOKKOS)
      integer(c_long_long) :: A_array, R_array
      integer(c_int) :: move_a_int, move_r_int, replace_int
#endif
      ! ~~~~~~

#if defined(PETSC_HAVE_KOKKOS)
      A_array = coarse_mat%v
      R_array = restrictor%v
      move_a_int = 0
      if (move_coarse) move_a_int = 1
      move_r_int = 0
      if (move_restrictor) move_r_int = 1
      replace_int = 0
      if (replace) replace_int = 1
      call repartition_migrate_kokkos(targets, A_array, move_a_int, R_array, move_r_int, replace_int)
      if (move_coarse) coarse_mat%v = A_array
      if (move_restrictor) restrictor%v = R_array
#endif

   end subroutine repartition_migrate

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_debug_start(targets, coarse_mat, restrictor, symmetric, on_device, debug)

      ! For the Kokkos debug, called before the host moves the coarse matrix and the restrictor
      ! (which destroys them): if they are real matrices (on_device false), they are also moved
      ! on the device, both as they are and as raw shell copies, as in a solve without the debug
      ! repartition_debug_finish compares them with the host moves
      ! The input matrices are left untouched

      ! ~~~~~~
      integer(c_long_long), intent(inout)        :: targets
      type(tMat), intent(in)                     :: coarse_mat, restrictor
      logical, intent(in)                        :: symmetric, on_device
      type(repartition_debug_type), intent(inout) :: debug

      MatType :: mat_type_r
      PetscErrorCode :: ierr
      ! ~~~~~~

      debug%active = targets /= 0 .AND. kokkos_debug() .AND. .NOT. on_device
      debug%compare_r = .FALSE.
      if (.NOT. debug%active) return

      if (.NOT. symmetric) then
         call MatGetTypeEffective(restrictor, mat_type_r, ierr)
         debug%compare_r = mat_type_r == MATMPIAIJKOKKOS
      end if

      debug%coarse = coarse_mat
      debug%restrictor = restrictor
      call repartition_migrate(targets, debug%coarse, .TRUE., &
               debug%restrictor, debug%compare_r, .FALSE.)
      call repartition_raw_copy(coarse_mat, debug%coarse_raw)
      if (debug%compare_r) call repartition_raw_copy(restrictor, debug%restrictor_raw)
      call repartition_migrate(targets, debug%coarse_raw, .TRUE., &
               debug%restrictor_raw, debug%compare_r, .TRUE.)

   end subroutine repartition_debug_start

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_debug_finish(debug, coarse_mat, restrictor)

      ! For the Kokkos debug, called after the host moves: aborts unless the device moves from
      ! repartition_debug_start match the host-moved coarse_mat and restrictor, then frees them

      ! ~~~~~~
      type(repartition_debug_type), intent(inout) :: debug
      type(tMat), intent(in)                      :: coarse_mat, restrictor

      PetscErrorCode :: ierr
      ! ~~~~~~

      if (.NOT. debug%active) return

      call raw_shell_assemble(debug%coarse)
      call repartition_compare_debug(coarse_mat, debug%coarse, "coarse matrix")
      call MatDestroy(debug%coarse, ierr)
      call raw_shell_assemble(debug%coarse_raw)
      call repartition_compare_debug(coarse_mat, debug%coarse_raw, "coarse matrix (raw shell)")
      call MatDestroy(debug%coarse_raw, ierr)
      if (debug%compare_r) then
         call raw_shell_assemble(debug%restrictor)
         call repartition_compare_debug(restrictor, debug%restrictor, "restrictor")
         call MatDestroy(debug%restrictor, ierr)
         call raw_shell_assemble(debug%restrictor_raw)
         call repartition_compare_debug(restrictor, debug%restrictor_raw, "restrictor (raw shell)")
         call MatDestroy(debug%restrictor_raw, ierr)
      end if
      debug%active = .FALSE.
      debug%compare_r = .FALSE.

   end subroutine repartition_debug_finish

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_raw_copy(input_mat, output_mat)

      ! For the Kokkos debug comparison: output_mat is a raw shell holding a copy of input_mat
      ! (a parallel Kokkos matrix), so the device migration can be checked on the kind of matrix
      ! it moves in a solve

      ! ~~~~~~
      type(tMat), intent(in)     :: input_mat
      type(tMat), intent(inout)  :: output_mat

#if defined(PETSC_HAVE_KOKKOS)
      integer(c_long_long) :: A_array, B_array
      ! ~~~~~~

      A_array = input_mat%v
      call raw_shell_copy_kokkos(A_array, B_array)
      output_mat%v = B_array
#endif

   end subroutine repartition_raw_copy

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine one_point_shell_repartition(targets, prolongator, index)

      ! Renumbers the columns of a matrix-free one point prolongator after the coarse rows
      ! have been given new ranks (the device partitioner's targets handle), on the device
      ! The prolongator is replaced by a new matrix-free one
      ! With the Kokkos debug it is also assembled and moved on the host with MatCreateSubMatrix
      ! (index is the repartitioning IS, only used then) and the two are compared

      ! ~~~~~~
      integer(c_long_long), intent(inout) :: targets
      type(tMat), intent(inout)           :: prolongator
      type(tIS), intent(in)               :: index

#if defined(PETSC_HAVE_KOKKOS)
      integer(c_long_long) :: P_array
      type(tMat) :: temp_mat, p_host_mat
      type(tIS) :: is_rows
      PetscInt :: row_start, row_end_plus_one
      PetscInt, parameter :: one=1
      MPIU_Comm :: MPI_COMM_MATRIX
      PetscErrorCode :: ierr
      ! ~~~~~~

      if (kokkos_debug()) then
         call PetscObjectGetComm(prolongator, MPI_COMM_MATRIX, ierr)
         call MatGetOwnershipRange(prolongator, row_start, row_end_plus_one, ierr)
         call ISCreateStride(MPI_COMM_MATRIX, row_end_plus_one - row_start, &
                  row_start, one, is_rows, ierr)
         call assemble_one_point_shell(prolongator, temp_mat)
         call MatCreateSubMatrix(temp_mat, is_rows, index, MAT_INITIAL_MATRIX, p_host_mat, ierr)
         call MatDestroy(temp_mat, ierr)
         call ISDestroy(is_rows, ierr)
      end if

      P_array = prolongator%v
      call one_point_shell_repartition_kokkos(P_array, targets)
      prolongator%v = P_array

      if (kokkos_debug()) then
         call assemble_one_point_shell(prolongator, temp_mat)
         call repartition_compare_debug(p_host_mat, temp_mat, "prolongator")
         call MatDestroy(temp_mat, ierr)
         call MatDestroy(p_host_mat, ierr)
      end if
#endif

   end subroutine one_point_shell_repartition

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repartition_compare_debug(mat_host, mat_device, name)

      ! For the Kokkos debug: aborts unless mat_device (a matrix moved to its new ranks on the
      ! device, assembled) is the matrix MatCreateSubMatrix gave on the host, mat_host: the
      ! same layouts, the same nonzeros and the same values
      ! mat_device is overwritten with the difference

      ! ~~~~~~
      type(tMat), intent(in)        :: mat_host
      type(tMat), intent(inout)     :: mat_device
      character(len=*), intent(in)  :: name

      PetscInt :: rows_h, cols_h, rows_d, cols_d, start_h, end_h, start_d, end_d
      PetscInt :: cstart_h, cend_h, cstart_d, cend_d
      PetscInt :: nnzs_l_h, nnzs_nl_h, nnzs_l_d, nnzs_nl_d
      PetscReal :: norm_diff
      integer :: errorcode
      PetscErrorCode :: ierr
      ! ~~~~~~

      call MatGetLocalSize(mat_host, rows_h, cols_h, ierr)
      call MatGetLocalSize(mat_device, rows_d, cols_d, ierr)
      call MatGetOwnershipRange(mat_host, start_h, end_h, ierr)
      call MatGetOwnershipRange(mat_device, start_d, end_d, ierr)
      call MatGetOwnershipRangeColumn(mat_host, cstart_h, cend_h, ierr)
      call MatGetOwnershipRangeColumn(mat_device, cstart_d, cend_d, ierr)
      if (rows_h /= rows_d .OR. cols_h /= cols_d .OR. start_h /= start_d .OR. end_h /= end_d .OR. &
               cstart_h /= cstart_d .OR. cend_h /= cend_d) then
         print *, "Diff Kokkos and CPU repartitioned layout of the ", name
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      call MatGetNNZs_both(mat_host, nnzs_l_h, nnzs_nl_h)
      call MatGetNNZs_both(mat_device, nnzs_l_d, nnzs_nl_d)
      if (nnzs_l_h /= nnzs_l_d .OR. nnzs_nl_h /= nnzs_nl_d) then
         print *, "Diff Kokkos and CPU repartitioned nonzeros of the ", name
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! The difference has the union of the two sparsities, so the same number of nonzeros
      ! means the same sparsity
      call MatAXPY(mat_device, PFLARE_MINUS_ONE, mat_host, DIFFERENT_NONZERO_PATTERN, ierr)
      call MatGetNNZs_both(mat_device, nnzs_l_d, nnzs_nl_d)
      if (nnzs_l_h /= nnzs_l_d .OR. nnzs_nl_h /= nnzs_nl_d) then
         print *, "Diff Kokkos and CPU repartitioned sparsity of the ", name
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      ! The values are copied, never computed, so they must match exactly
      call MatNorm(mat_device, NORM_INFINITY, norm_diff, ierr)
      if (norm_diff /= 0 .OR. norm_diff /= norm_diff) then
         print *, "Diff Kokkos and CPU repartitioned ", name, norm_diff
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

   end subroutine repartition_compare_debug

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine MatMPICreateNonemptySubcomm(input_mat, on_subcomm, root, output_mat)
      
      ! Just calls MatMPICreateNonemptySubcomm_c
      ! root is the lowest rank of input_mat's comm that has rows

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      logical, intent(out)                :: on_subcomm
      integer, intent(out)                :: root
      type(tMat), target, intent(inout)   :: output_mat

      integer(c_long_long) :: A_array, B_array
      integer(c_int)       :: on_subcomm_int, root_int
      integer              :: errorcode
      PetscErrorCode       :: ierr

      ! ~~~~~~  

      A_array = input_mat%v
      ierr = MatMPICreateNonemptySubcomm_c(A_array, on_subcomm_int, root_int, B_array)
      ! Don't carry on with a garbage B_array if petsc failed in the c routine
      if (ierr /= 0) then
         print *, "MatMPICreateNonemptySubcomm_c failed"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      root = int(root_int)
      if (on_subcomm_int == 1) then
         on_subcomm = .TRUE.
      else
         on_subcomm = .FALSE.
      end if
      ! Assign the index to the mat we get back from c
      output_mat%v = B_array

   end subroutine     

   !-------------------------------------------------------------------------------------------------------------------------------

end module repartition

