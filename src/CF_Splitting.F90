module cf_splitting

   use petscmat
   use pflare_parameters, only: C_POINT, F_POINT, PFLARE_CR_MAX_ITS, &
            PFLARE_CR_POLY_ORDER, PFLAREINV_ARNOLDI
   use pmisr_module, only: pmisr, pmisr_cpu, pmisr_from_matrix
   use ddc_module, only: ddc
   use cr_splitting, only: cr_pass
   use sabs, only: generate_sabs
   use iso_c_binding
   use c_petsc_interfaces, only: create_cf_is_kokkos, delete_device_cf_markers, delete_device_diag_dom_ratio, &
            copy_cf_markers_d2h, cf_markers_from_fine_is_kokkos
   use aggregation, only: generate_serial_aggregation
   use petsc_helper, only: MatAXPYWrapper, MatSetAllValues, kokkos_debug, remove_small_from_sparse, MatGetTypeEffective

#include "petsc/finclude/petscmat.h"

   implicit none
   public   

   PetscEnum, parameter :: CF_PMISR_DDC=0
   PetscEnum, parameter :: CF_DIAG_DOM=1
   PetscEnum, parameter :: CF_PMIS=2
   PetscEnum, parameter :: CF_PMIS_DIST2=3
   PetscEnum, parameter :: CF_AGG=4
   PetscEnum, parameter :: CF_PMIS_AGG=5
   PetscEnum, parameter :: CF_CR=6
   
   contains

! -------------------------------------------------------------------------------------------------------------------------------
   
   subroutine create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse)

      ! Creates IS's for C and F points given a cf_markers_local array
   
      ! ~~~~~~~~~~
      ! Input 
      type(tMat), intent(in) :: input_mat
      integer, allocatable, dimension(:), intent(in) :: cf_markers_local
      type(tIS), intent(inout) :: is_fine, is_coarse

      PetscInt, dimension(:), allocatable :: fine_indices, coarse_indices
      PetscInt :: global_row_start, global_row_end_plus_one
      PetscInt :: fine_counter, coarse_counter, i_loc
      PetscInt :: n, n_fine, n_coarse
      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX      
      
      ! ~~~~~~~~~~

      call PetscObjectGetComm(input_mat, MPI_COMM_MATRIX, ierr)    
      call MatGetOwnershipRange(input_mat, global_row_start, global_row_end_plus_one, ierr)   

      ! This is the local_rows
      n = size(cf_markers_local)
      n_fine = count(cf_markers_local == F_POINT)
      n_coarse = count(cf_markers_local == C_POINT) 

      allocate(fine_indices(n_fine))
      allocate(coarse_indices(n_coarse))

      fine_counter = 0
      coarse_counter = 0
      do i_loc = 1, n
         if (cf_markers_local(i_loc) == F_POINT) then
            fine_counter = fine_counter + 1
            ! Remember petsc indices start at zero
            fine_indices(fine_counter) = global_row_start + i_loc-1
         else
            coarse_counter = coarse_counter + 1
            ! Remember petsc indices start at zero
            coarse_indices(coarse_counter) = global_row_start + i_loc-1
         end if
      end do   
      
      call ISCreateGeneral(MPI_COMM_MATRIX, fine_counter, &
            fine_indices(1:fine_counter), &
            PETSC_COPY_VALUES, is_fine, ierr)  
      call ISCreateGeneral(MPI_COMM_MATRIX, coarse_counter, &
            coarse_indices(1:coarse_counter), &
            PETSC_COPY_VALUES, is_coarse, ierr)   

      deallocate(fine_indices, coarse_indices)
         
   end subroutine create_cf_is
   
! -------------------------------------------------------------------------------------------------------------------------------

   subroutine first_pass_splitting(input_mat, skip_symmetrize, strong_threshold, &
                  max_luby_steps, cf_splitting_type, cf_markers_local)

      ! Compute a strength matrix and then call the first pass of CF splitting
      ! skip_symmetrize skips symmetrizing the strength matrix for the PMISR DDC,
      ! diag dom and aggregation splittings - the PMIS-based splittings always
      ! symmetrize as they are defined on the symmetrized graph

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      logical, intent(in)                 :: skip_symmetrize
      PetscReal, intent(in)                    :: strong_threshold
      integer, intent(in)                 :: max_luby_steps, cf_splitting_type
      integer, dimension(:), allocatable, target, intent(inout) :: cf_markers_local

      ! Local
      PetscInt :: global_row_start, global_row_end_plus_one, i_loc
      ! PetscInt :: counter, local_c_size
      ! PetscInt :: global_row_start_dist2, global_row_end_plus_one_dist2
      PetscInt :: local_rows, local_cols, ncols
      integer :: errorcode, comm_size
      MPIU_Comm :: MPI_COMM_MATRIX
      PetscErrorCode :: ierr
      type(tMat) :: strength_mat
      logical :: from_matrix, symmetrize
#if defined(PETSC_HAVE_KOKKOS)
      integer, dimension(:), allocatable :: cf_markers_local_two
#endif
      ! type(tMat) :: prolongators, strength_mat_c, strength_mat_fc, temp_mat
      ! type(tIS) :: is_fine, is_coarse, zero_diags
      ! integer, dimension(:), allocatable :: cf_markers_local_c
      PetscInt, dimension(:), allocatable :: aggregates
      ! PetscInt, dimension(:), pointer :: is_pointer_coarse, is_pointer_fine, zero_diags_pointer
      PetscInt, parameter :: nz_ignore = -1
      type(tMat) :: Ad, Ao
      PetscInt, dimension(:), pointer :: colmap
#if defined(PETSC_HAVE_KOKKOS)
      MatType :: mat_type
#endif

      ! ~~~~~~  

      call PetscObjectGetComm(input_mat, MPI_COMM_MATRIX, ierr)    
      ! Get the comm size 
      call MPI_Comm_size(MPI_COMM_MATRIX, comm_size, errorcode)  
      call MatGetLocalSize(input_mat, local_rows, local_cols, ierr)
      call MatGetOwnershipRange(input_mat, global_row_start, global_row_end_plus_one, ierr)   

      ! Is the strength matrix symmetrized
      symmetrize = .NOT. skip_symmetrize
      if (cf_splitting_type == CF_PMIS) symmetrize = .TRUE.

      ! The first pass PMISR (and PMIS) can run straight from the level matrix on the device, where
      ! building the strength matrix and its transpose as PETSc matrices is expensive
      ! Distance 2 PMIS needs the square of the strength matrix, and the aggregations need the
      ! strength matrix itself
      from_matrix = .FALSE.
#if defined(PETSC_HAVE_KOKKOS)
      call MatGetTypeEffective(input_mat, mat_type, ierr)
      if ((mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) .AND. &
            (cf_splitting_type == CF_PMISR_DDC .OR. cf_splitting_type == CF_DIAG_DOM .OR. &
             cf_splitting_type == CF_PMIS)) then
         from_matrix = .TRUE.
      end if
#endif

      ! ~~~~~~~~~~~~
      ! Generate the strength matrix
      ! ~~~~~~~~~~~~

      ! Use classical strength of connection
      if (cf_splitting_type == CF_PMIS_DIST2) then

         ! Square the strength of connection graph - S'S + S
         ! Note we are symmetrizing the strength matrix here
         call generate_sabs(input_mat, strong_threshold, .TRUE., .TRUE., strength_mat)

      else if (cf_splitting_type == CF_PMIS) then

         ! Note we are symmetrizing the strength matrix here
         if (.NOT. from_matrix) then
            call generate_sabs(input_mat, strong_threshold, .TRUE., .FALSE., strength_mat)
         end if

      else if (cf_splitting_type == CF_DIAG_DOM) then
         ! Symmetrize the strength matrix unless asked to skip it

         ! Tried to generate a strength matrix based on the relative size compared to the
         ! diagonal, but it produces a worse initial coarsening when fed to PMISR, making
         ! the DDC cleanup take a lot more work
         !call generate_sabs(input_mat, strong_threshold, .NOT. skip_symmetrize, .FALSE., strength_mat, &
         !         allow_diag_strength = .TRUE.)
         if (.NOT. from_matrix) then
            call generate_sabs(input_mat, strong_threshold, symmetrize, .FALSE., strength_mat)
         end if

      ! PMISR DDC and Aggregation
      else
         ! Symmetrize the strength matrix unless asked to skip it
         if (.NOT. from_matrix) then
            call generate_sabs(input_mat, strong_threshold, symmetrize, .FALSE., strength_mat)
         end if
      end if

      ! ~~~~~~~~~~~~
      ! Do the first pass splitting
      ! ~~~~~~~~~~~~

      ! PMISR and distance 1 PMIS straight from the matrix
      if (from_matrix) then
#if defined(PETSC_HAVE_KOKKOS)
         call pmisr_from_matrix(input_mat, strong_threshold, symmetrize, &
                  cf_splitting_type == CF_PMIS, max_luby_steps, cf_markers_local)

         ! If debugging compare against the CPU version on an explicit strength matrix
         if (kokkos_debug()) then
            call copy_cf_markers_d2h(c_loc(cf_markers_local))
            call generate_sabs(input_mat, strong_threshold, symmetrize, .FALSE., strength_mat)
            call pmisr_cpu(strength_mat, max_luby_steps, cf_splitting_type == CF_PMIS, cf_markers_local_two)
            call MatDestroy(strength_mat, ierr)

            if (any(cf_markers_local /= cf_markers_local_two)) then
               print *, "Kokkos pmisr from the matrix and CPU pmisr do not match"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            deallocate(cf_markers_local_two)
         end if
#endif

      ! PMISR
      else if (cf_splitting_type == CF_PMISR_DDC .OR. cf_splitting_type == CF_DIAG_DOM) then

         call pmisr(strength_mat, max_luby_steps, .FALSE., cf_markers_local)

      ! Distance 1 PMIS
      else if (cf_splitting_type == CF_PMIS) then

         call pmisr(strength_mat, max_luby_steps, .TRUE., cf_markers_local)

      ! Distance 2 PMIS
      else if (cf_splitting_type == CF_PMIS_DIST2) then

         ! As we have generated S'S + S for the strength matrix, this will do distance 2 PMIS
         call pmisr(strength_mat, max_luby_steps, .TRUE., cf_markers_local)

      ! PMIS on boundary nodes then processor local aggregation
      else if (cf_splitting_type == CF_PMIS_AGG) then
        
         ! In parallel we do distance 1 pmis on boundary nodes, then do serial aggregation 
         if (comm_size /= 1) then

            ! Do distance 1 PMIS
            call pmisr(strength_mat, max_luby_steps, .TRUE., cf_markers_local)

#if defined(PETSC_HAVE_KOKKOS)
            ! The Kokkos pmisr leaves the cf_markers on the device (it only copies
            ! them back to the host when debugging), but the boundary reset and 
            ! aggregation below read the host cf_markers_local
            call MatGetType(strength_mat, mat_type, ierr)
            if ((mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
                  mat_type == MATAIJKOKKOS) .AND. .NOT. kokkos_debug()) then
               call copy_cf_markers_d2h(c_loc(cf_markers_local))
            end if
#endif

            ! Get the sequential part of the matrix
            call MatMPIAIJGetSeqAIJ(strength_mat, Ad, Ao, colmap, ierr) 
            
            ! For any local node that doesn't touch a boundary node, we set the 
            ! cf_markers back to unassigned and leave them to be done by the aggregation
            do i_loc = 1, local_rows

               ! Get how many non-zeros are in the off-diagonal 
               call MatGetRow(Ao, i_loc-1, ncols, PETSC_NULL_INTEGER_POINTER, PETSC_NULL_SCALAR_POINTER, ierr)
               ! If we don't touch anything off-processor, its local and set it to unassigned
               if (ncols == 0) cf_markers_local(i_loc) = 0
               call MatRestoreRow(Ao, i_loc-1, ncols, PETSC_NULL_INTEGER_POINTER, PETSC_NULL_SCALAR_POINTER, ierr)
            end do
            
         else
            Ad = strength_mat
         end if

         ! Call an aggregation algorithm but only on the local Ad
         call generate_serial_aggregation(Ad, cf_markers_local, aggregates)
         deallocate(aggregates)

      ! Processor local aggregation
      else if (cf_splitting_type == CF_AGG) then
        
         if (comm_size /= 1) then
            call MatMPIAIJGetSeqAIJ(strength_mat, Ad, Ao, colmap, ierr) 
         else
            Ad = strength_mat
         end if

         ! Call an aggregation algorithm but only on the local Ad
         call generate_serial_aggregation(Ad, cf_markers_local, aggregates)
         deallocate(aggregates)         

      else
         ! Just do the same thing as distance 2 multiple times if you want higher distance
         print *, "Unknown CF splitting algorithm"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! Destroy the strength matrix
      if (.NOT. from_matrix) call MatDestroy(strength_mat, ierr)

   end subroutine first_pass_splitting


! -------------------------------------------------------------------------------------------------------------------------------

   subroutine compute_cf_splitting(input_mat, skip_symmetrize, &
                     strong_threshold, max_luby_steps, &
                     cf_splitting_type, ddc_its, fraction_swap, &
                     is_fine, is_coarse, &
                     cr_inverse_type, cr_poly_order, cr_inverse_sparsity_order, &
                     cr_diag_scale_polys)

      ! Computes a CF splitting and returns the F and C point ISs
      ! skip_symmetrize skips symmetrizing the strength matrix (it does not
      ! apply to the PMIS-based splittings, which are defined on the
      ! symmetrized graph and always symmetrize)
      ! The optional cr_* arguments only apply to CF_CR and set the
      ! approximate inverse used as the CR relaxation - PCAIR passes its
      ! Aff inverse settings so the CR rate certifies the F-solve actually
      ! applied in the hierarchy; when absent an assembled arnoldi-basis
      ! GMRES polynomial of order PFLARE_CR_POLY_ORDER with sparsity order 1
      ! and no diagonal scaling is used, matching the PCAIR defaults

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      logical, intent(in)                 :: skip_symmetrize
      PetscReal, intent(in)               :: strong_threshold
      integer, intent(in)                 :: max_luby_steps, cf_splitting_type, ddc_its
      PetscReal, intent(in)               :: fraction_swap
      type(tIS), intent(inout)            :: is_fine, is_coarse
      integer, intent(in), optional       :: cr_inverse_type, cr_poly_order
      integer, intent(in), optional       :: cr_inverse_sparsity_order
      logical, intent(in), optional       :: cr_diag_scale_polys

      PetscErrorCode :: ierr
      integer, dimension(:), allocatable, target :: cf_markers_local
      integer :: its, ddc_its_max
      logical :: need_intermediate_is
      PetscReal :: max_dd_ratio_achieved, cr_rate_achieved
      PetscInt :: local_rows, local_cols, n_swapped
      integer :: cr_inverse_type_use, cr_poly_order_use, cr_sparsity_order_use
      logical :: cr_diag_scale_use
#if defined(PETSC_HAVE_KOKKOS)                     
      MatType :: mat_type
      integer(c_long_long) :: A_array, is_fine_array, is_coarse_array
      type(tIS) :: is_fine_kokkos, is_coarse_kokkos
      PetscBool :: fine_equal, coarse_equal
#endif       

      ! ~~~~~~  

      ! In Kokkos the DDC and PMISR do everything on the device
      ! that means we don't need to create intermediate is_fine and is_coarse ISs
      need_intermediate_is = .TRUE.

#if defined(PETSC_HAVE_KOKKOS)    

      call MatGetTypeEffective(input_mat, mat_type, ierr)
      if (mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) then 

            ! If kokkos debugging is on, the pmisr and ddc do
            ! copy to the host after they finish in order to do the comparisons
            ! and hence we do need the intermediate ISs
            ! If doing pmis agg, the initial pmis will be on the device so
            ! first_pass_splitting always triggers the d2h copy and we build the intermediate is
            ! CR never runs the pmisr/ddc on the device (its heavy numerics are all
            ! default petsc ops that run on the device anyway) so its host
            ! cf_markers_local and ISs are always the authoritative ones
            if (.NOT. kokkos_debug() .AND. &
                  (cf_splitting_type /= CF_AGG .AND. cf_splitting_type /= CF_PMIS_AGG .AND. &
                   cf_splitting_type /= CF_CR)) then
               need_intermediate_is = .FALSE.
            end if
      end if                     
#endif

      ! CR builds its splitting from scratch - all points start as F and each
      ! cr_pass promotes an independent set of the slowest converging
      ! F rows to C until the target CR rate is reached
      ! There is no strength matrix or first pass, so for CR the strong_threshold
      ! carries the target CR rate (just like it carries the target diagonal
      ! dominance ratio for CF_DIAG_DOM)
      if (cf_splitting_type == CF_CR) then

         ! The CR relaxation defaults, overridden by PCAIR with its Aff
         ! inverse settings
         ! Matches the default -pc_air_inverse_type
         cr_inverse_type_use = PFLAREINV_ARNOLDI
         cr_poly_order_use = PFLARE_CR_POLY_ORDER
         cr_sparsity_order_use = 1
         cr_diag_scale_use = .FALSE.
         if (present(cr_inverse_type)) cr_inverse_type_use = cr_inverse_type
         if (present(cr_poly_order)) cr_poly_order_use = cr_poly_order
         if (present(cr_inverse_sparsity_order)) cr_sparsity_order_use = cr_inverse_sparsity_order
         if (present(cr_diag_scale_polys)) cr_diag_scale_use = cr_diag_scale_polys

         call MatGetLocalSize(input_mat, local_rows, local_cols, ierr)
         allocate(cf_markers_local(local_rows))
         cf_markers_local = F_POINT
         call create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse)

         cr_its_loop: do its = 1, PFLARE_CR_MAX_ITS

            ! Directly modifies the values in cf_markers_local
            call cr_pass(input_mat, is_fine, strong_threshold, &
                     cr_inverse_type_use, cr_poly_order_use, &
                     cr_sparsity_order_use, cr_diag_scale_use, &
                     cr_rate_achieved, n_swapped, cf_markers_local)

            ! If we swapped anything the ISs are now outdated
            if (n_swapped > 0) then
               call ISDestroy(is_fine, ierr)
               call ISDestroy(is_coarse, ierr)
               call create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse)
            end if

            ! Terminate if we've hit the target rate or we can't make progress
            if (cr_rate_achieved <= strong_threshold .OR. n_swapped == 0) exit cr_its_loop
         end do cr_its_loop

      else

         ! Generate the strength matrix and do the first pass CF splitting
         call first_pass_splitting(input_mat, skip_symmetrize, strong_threshold, &
                  max_luby_steps, cf_splitting_type, cf_markers_local)

         ! Create the IS for the CF splittings
         if (need_intermediate_is) call create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse)
      end if

      ! Only do the DDC pass if we're doing PMISR_DDC
      ! and if we haven't requested an exact independent set, ie strong threshold is not zero
      ! as this gives diagonal Aff)
      ! For CF_DIAG_DOM the strong threshold is the target ratio, and a ratio is never
      ! negative, so a target that isn't positive could never be met and the loop below
      ! would never exit - the independent set from the first pass (everything is
      ! strong with a threshold that isn't positive) is already the best we can do
      if ((cf_splitting_type == CF_PMISR_DDC .AND. strong_threshold /= 0d0) .OR. &
            (cf_splitting_type == CF_DIAG_DOM .AND. strong_threshold > 0d0)) then

         ! Do a set number of DDC iterations for PMISR_DDC.
         ! For CF_DIAG_DOM, iterate until the requested strong_threshold ratio is reached.
         ddc_its_max = ddc_its
         if (cf_splitting_type == CF_DIAG_DOM) ddc_its_max = huge(ddc_its_max)

         ddc_its_loop: do its = 1, ddc_its_max

            ! Do the second pass cleanup - this will directly modify the values in cf_markers_local
            ! (or the equivalent device cf_markers, is_fine is ignored if on the device)
            max_dd_ratio_achieved = 0d0
            if (cf_splitting_type == CF_DIAG_DOM) max_dd_ratio_achieved = strong_threshold
            call ddc(input_mat, is_fine, fraction_swap, max_dd_ratio_achieved, cf_markers_local)

            ! If we did anything in our ddc second pass and hence need to rebuild
            ! the is_fine and is_coarse
            if ((fraction_swap /= 0d0 .OR. max_dd_ratio_achieved /= 0d0) &
                  .AND. need_intermediate_is) then
            
               ! These are now outdated
               call ISDestroy(is_fine, ierr)
               call ISDestroy(is_coarse, ierr)

               ! Create the new CF ISs
               call create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse) 
            end if

            ! Terminate if we've reached the ratio
            if (cf_splitting_type == CF_DIAG_DOM .AND. max_dd_ratio_achieved < strong_threshold) exit ddc_its_loop
         end do ddc_its_loop
      end if

      ! The Kokkos PMISR and DDC no longer copy back to the host to save copies
      ! during an arbritrary number of iterations above     
      ! We need to explicitly copy the cf_markers_local back to the host once 
      ! we've finished both the PMISR and all the DDC iterations  
      ! And we also need to build the host IS's    
#if defined(PETSC_HAVE_KOKKOS)    

      if (mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) then

         ! The initial pmis will be on the device, so need to destroy
         ! Intermediate ISs are created in that case
         if (cf_splitting_type == CF_PMIS_AGG) then
            ! Destroys the device cf_markers_local
            call delete_device_cf_markers()
            call delete_device_diag_dom_ratio()
         end if
      
         ! Aggregation is not on the device at all, and CR never creates
         ! device cf_markers (its host ISs are already the final answer)
         if (cf_splitting_type /= CF_AGG .AND. cf_splitting_type /= CF_PMIS_AGG .AND. &
               cf_splitting_type /= CF_CR) then

            A_array = input_mat%v
            is_fine_array = is_fine_kokkos%v
            is_coarse_array = is_coarse_kokkos%v

            ! Create the host is_fine and is_coarse based on device cf_markers
            call create_cf_is_kokkos(A_array, is_fine_array, is_coarse_array)  
            is_fine_kokkos%v = is_fine_array
            is_coarse_kokkos%v = is_coarse_array         
            
            ! If we are doing debugging the IS's are already created above
            ! so let's compare them to our kokkos ones
            if (kokkos_debug()) then 

               call ISEqual(is_fine, is_fine_kokkos, fine_equal, ierr)
               if (.NOT. fine_equal) then
                  print *, "Kokkos and CPU versions of create_cf_is_kokkos for fine do not match"
                  call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, ierr)
               end if
               call ISEqual(is_coarse, is_coarse_kokkos, coarse_equal, ierr)
               if (.NOT. coarse_equal) then
                  print *, "Kokkos and CPU versions of create_cf_is_kokkos for coarse do not match"
                  call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, ierr)
               end if
               ! Destroy the extra IS's
               call ISDestroy(is_fine_kokkos, ierr)
               call ISDestroy(is_coarse_kokkos, ierr)

            ! If we're not debugging just copy over the ones we built on the device            
            else
               is_fine = is_fine_kokkos
               is_coarse = is_coarse_kokkos
            end if

            ! Destroys the device cf_markers_local
            call delete_device_cf_markers()
            call delete_device_diag_dom_ratio()
         end if

      end if    
#endif       

      deallocate(cf_markers_local)

   end subroutine compute_cf_splitting 

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine cf_splitting_from_fine_is(input_mat, is_fine_user, is_fine, is_coarse)

      ! Creates the F and C point ISs from F points given by the user, the C points
      ! are all the other local rows
      ! is_fine_user holds the global indices of locally owned rows, in any order and
      ! duplicates are allowed. is_fine and is_coarse are always built in the same
      ! (sorted, unique) form as from compute_cf_splitting
      ! With Kokkos matrices the complement is computed on the device

      ! ~~~~~~
      type(tMat), target, intent(in)      :: input_mat
      type(tIS), intent(in)               :: is_fine_user
      type(tIS), intent(inout)            :: is_fine, is_coarse

      PetscErrorCode :: ierr
      integer :: errorcode
      PetscInt :: local_rows, local_cols, global_row_start, global_row_end_plus_one
      PetscInt :: n_fine_user, min_index, max_index, i_loc
      PetscInt, dimension(:), pointer :: is_pointer
      integer, dimension(:), allocatable :: cf_markers_local
      logical :: on_device
#if defined(PETSC_HAVE_KOKKOS)
      MatType :: mat_type
      integer(c_long_long) :: A_array, is_user_array, is_fine_array, is_coarse_array
      type(tIS) :: is_fine_kokkos, is_coarse_kokkos
      PetscBool :: fine_equal, coarse_equal
#endif
      ! ~~~~~~

      call MatGetLocalSize(input_mat, local_rows, local_cols, ierr)
      call MatGetOwnershipRange(input_mat, global_row_start, global_row_end_plus_one, ierr)

      ! Every index has to be one of our local rows
      ! The min and max are stored by the IS so this is cheap
      call ISGetLocalSize(is_fine_user, n_fine_user, ierr)
      if (n_fine_user > 0) then
         call ISGetMinMax(is_fine_user, min_index, max_index, ierr)
         if (min_index < global_row_start .OR. max_index >= global_row_end_plus_one) then
            print *, "The F points given by PCAIRSetCFSplittingIS must be locally owned rows of that level, ", &
                  "indices are in [", min_index, ",", max_index, "] but the local rows are [", &
                  global_row_start, ",", global_row_end_plus_one - 1, "]"
            call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
         end if
      end if

      on_device = .FALSE.
#if defined(PETSC_HAVE_KOKKOS)
      call MatGetTypeEffective(input_mat, mat_type, ierr)
      if (mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) on_device = .TRUE.
#endif

      ! On the host (or to compare against when debugging Kokkos)
      if (.NOT. on_device .OR. kokkos_debug()) then
         allocate(cf_markers_local(local_rows))
         cf_markers_local = C_POINT
         if (n_fine_user > 0) then
            call ISGetIndices(is_fine_user, is_pointer, ierr)
            do i_loc = 1, n_fine_user
               cf_markers_local(is_pointer(i_loc) - global_row_start + 1) = F_POINT
            end do
            call ISRestoreIndices(is_fine_user, is_pointer, ierr)
         end if
         call create_cf_is(input_mat, cf_markers_local, is_fine, is_coarse)
         deallocate(cf_markers_local)
      end if

#if defined(PETSC_HAVE_KOKKOS)
      if (on_device) then

         A_array = input_mat%v
         is_user_array = is_fine_user%v
         ! Build the device cf_markers from the F points
         call cf_markers_from_fine_is_kokkos(A_array, is_user_array)

         ! Create the host is_fine and is_coarse based on device cf_markers
         is_fine_array = is_fine_kokkos%v
         is_coarse_array = is_coarse_kokkos%v
         call create_cf_is_kokkos(A_array, is_fine_array, is_coarse_array)
         is_fine_kokkos%v = is_fine_array
         is_coarse_kokkos%v = is_coarse_array

         if (kokkos_debug()) then
            call ISEqual(is_fine, is_fine_kokkos, fine_equal, ierr)
            if (.NOT. fine_equal) then
               print *, "Kokkos and CPU versions of cf_splitting_from_fine_is for fine do not match"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            call ISEqual(is_coarse, is_coarse_kokkos, coarse_equal, ierr)
            if (.NOT. coarse_equal) then
               print *, "Kokkos and CPU versions of cf_splitting_from_fine_is for coarse do not match"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            call ISDestroy(is_fine_kokkos, ierr)
            call ISDestroy(is_coarse_kokkos, ierr)
         else
            is_fine = is_fine_kokkos
            is_coarse = is_coarse_kokkos
         end if

         ! Destroys the device cf_markers_local
         call delete_device_cf_markers()
      end if
#endif

   end subroutine cf_splitting_from_fine_is
   
! -------------------------------------------------------------------------------------------------------------------------------

end module cf_splitting

