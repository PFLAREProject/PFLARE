module air_multishift

   use petscksp
   use air_data_type, only: air_multigrid_data
   use air_data_type_routines, only: destroy_multishift_data
   use air_diagonal_update, only: setup_diag_update_data
   use fc_smooth_block, only: create_air_block_temp, ensure_air_block_temps, MatISCopyLocalWrapper, &
         mat_product_block
   use c_petsc_interfaces, only: create_multishift_restrictor_c, mat_dense_ms_rscale_kokkos
   use petsc_helper, only: kokkos_debug
   use iso_c_binding, only: c_int, c_long_long, c_ptr, c_loc, c_f_pointer
   use pflare_parameters, only: PFLARE_ONE, PFLARE_MINUS_ONE, PFLARE_TOL_MATFREE_13, &
         AIR_MAT_RHS, AIR_MAT_TEMP

#include "petsc/finclude/petscksp.h"

   implicit none
   public

   ! -------------------------------------------------------------------------------------------------------------------------------
   ! The setup of a multi-shift block V-cycle (prototype)
   ! Given a hierarchy built from A and a dense n x k block Dshift, a block apply on k
   ! columns preconditions column j for A + diag(Dshift(:,j)), sharing every sparse
   ! matrix by dense matrix product between the columns
   ! Column j gets exactly the hierarchy that a diagonal update (update_air_diag) to
   ! A + diag(Dshift(:,j)) would build with -pc_air_reuse_poly_coeffs, ie:
   !  - A_ff (and A_cc) of column j are the current matrices plus a per column diagonal
   !    shift, applied as A_ff x + S .* x
   !  - the F point columns of R are scaled per column by the clipped a_ff / (a_ff + d_f),
   !    applied as R (C .* x), with the scaling relative to the current R. The restrictor
   !    shells compute C from the shifts as they apply it, so it is never stored
   !  - the coarse grid shifts are the row sum lumping R^(j) (d .* P 1), one SpMM per level,
   !    but never less than the injected shifts (d on the C points), as in update_air_diag
   !  - the smoothers are the matrix-free polynomials of the shifted matrices with the
   !    coefficients of the current hierarchy (shared between the columns). A diagonally
   !    scaled polynomial uses 1 / (diagonal + shift), computed from the shifts as it goes
   ! The only per column data we keep is the shift of each diagonal block (n_f x k per level)
   ! The shifts are stored relative to the current state of the hierarchy, so if the
   ! hierarchy is updated afterwards setup_air_multishift has to be called again
   ! (PCAIR_Shell does this after every diagonal update)
   ! The cycle itself is the PCMG kaskade cycle PCAIR always uses: the smoothers and coarse
   ! grid solver are our own pcshells, which pick up the shifts from the air data, and the
   ! per column R scaling is done by matshell restrictors (built here, and used here for
   ! the coarse grid shifts) swapped into the PCMG (see install_multishift_pcmg in
   ! PCAIR_Shell.F90), so no change to PETSc is needed
   ! -------------------------------------------------------------------------------------------------------------------------------

   contains

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine setup_air_multishift(air_data, dshift)

      ! Computes the per level multi-shift data from the dense n x k block of shifts dshift,
      ! where column j is diag(D_j) - diag(Pmat the hierarchy was built from)
      ! This is the batched analogue of update_air_diag, with SpMMs in place of SpMVs
      ! and nothing in the hierarchy itself is changed
      ! dshift is referenced rather than copied, so its values mustn't change while the
      ! multi-shift is set (call this again after changing them)

      ! ~~~~~~
      ! The restrictor shells keep a pointer to air_data
      type(air_multigrid_data), intent(inout), target :: air_data
      type(tMat), intent(in)                          :: dshift

      integer :: our_level, no_levels, errorcode
      integer(c_int) :: error_int
      PetscErrorCode :: ierr
      PetscInt :: local_rows, local_cols, global_rows, global_cols, j_loc
      type(tMat) :: d_ref, d_cur, d_next, w_mat, s_mat, temp_mat, null_mat, inj_mat, c_mat, shell
      type(tVec) :: delta_vec, diag_vec, ones_coarse, p_one, temp_vec, col_y, col_x
      PetscBool :: is_shell
      logical :: nonsym, c_update
      ! ~~~~~~

      no_levels = air_data%no_levels

      if (no_levels < 2) then
         print *, "A multi-shift requires a hierarchy with at least two levels"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      if (air_data%options%full_smoothing_up_and_down) then
         print *, "A multi-shift is not supported with full smoothing up and down"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      ! The polynomials of the shifted matrices can only be applied matrix-free
      do our_level = 1, no_levels
         call PetscObjectTypeCompare(air_data%inv_A_ff(our_level), MATSHELL, is_shell, ierr)
         if (.NOT. is_shell) then
            print *, "A multi-shift needs matrix-free polynomial smoothers and coarse grid solver, ", &
                     "set -pc_air_matrix_free_polys and -pc_air_coarsest_matrix_free_polys"
            call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
         end if
      end do

      ! Take our reference before destroying the old data, as the dshift we're given
      ! may be our own ms_dshift (and the dummy argument goes null with it)
      d_ref = dshift
      call PetscObjectReference(d_ref, ierr)
      call destroy_multishift_data(air_data)
      air_data%ms_dshift = d_ref

      ! The baselines of the hierarchy, if a diagonal update hasn't captured them yet
      ! then the hierarchy is still the one built from the base pmat
      if (.NOT. air_data%diag_update_initialised) call setup_diag_update_data(air_data)

      call MatGetSize(d_ref, global_rows, global_cols, ierr)
      call MatGetLocalSize(d_ref, local_rows, local_cols, ierr)

      ! The smoothing scratch, which the IS copies may need
      call ensure_air_block_temps(air_data, d_ref, ierr)

      allocate(air_data%ms_shift_f(no_levels), air_data%ms_shift_c(no_levels), &
               air_data%ms_diag_f(no_levels - 1))
      nonsym = .NOT. air_data%options%symmetric
      if (nonsym) allocate(air_data%ms_restrict_shell(no_levels))
      ! The handles are default initialised to null by the allocate - we can't assign
      ! PETSC_NULL_MAT, the fortran stubs pass that through as a null pointer

      ! The shifts on the top grid are just the user's, which we only read
      d_cur = d_ref

      do our_level = 1, no_levels - 1

         ! ~~~~~~~~~~~~
         ! The shift relative to the current A_ff, d_f + base - current
         ! ~~~~~~~~~~~~
         call MatCreateVecs(air_data%A_ff(our_level), PETSC_NULL_VEC, diag_vec, ierr)
         call MatGetDiagonal(air_data%A_ff(our_level), diag_vec, ierr)
         delta_vec = air_data%temp_vecs_fine(1)%array(our_level)
         call VecWAXPY(delta_vec, PFLARE_MINUS_ONE, diag_vec, air_data%diag_update_base_aff(our_level), ierr)
         s_mat = null_mat
         call create_air_block_temp(air_data%A_ff(our_level), .FALSE., d_ref, &
                  local_cols, global_cols, s_mat, ierr)
         call MatISCopyLocalWrapper(air_data, our_level, .TRUE., d_cur, SCATTER_REVERSE, s_mat)
         call add_vec_to_cols(s_mat, delta_vec)
         air_data%ms_shift_f(our_level) = s_mat

         air_data%ms_diag_f(our_level) = diag_vec

         ! ~~~~~~~~~~~~
         ! The restrictor that scales the F point columns of R per column, R (C .* x)
         ! It computes C from the shifts and the base and current diagonals of A_ff,
         ! see multishift_restrict_scale_c
         ! ~~~~~~~~~~~~
         if (nonsym) then
            call create_multishift_restrictor_c(air_data%restrictors(our_level)%v, c_loc(air_data), &
                     int(our_level, c_int), shell%v, error_int)
            if (error_int /= 0) then
               print *, "Failed to create the multi-shift restrictor"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            air_data%ms_restrict_shell(our_level) = shell
         end if

         ! ~~~~~~~~~~~~
         ! The same for A_cc if we're C smoothing
         ! ~~~~~~~~~~~~
         c_update = .FALSE.
         if (allocated(air_data%diag_update_base_acc)) then
            temp_vec = air_data%diag_update_base_acc(our_level)
            c_update = .NOT. PetscObjectIsNull(temp_vec)
         end if
         if (c_update) then
            call PetscObjectTypeCompare(air_data%inv_A_cc(our_level), MATSHELL, is_shell, ierr)
            if (.NOT. is_shell) then
               print *, "A multi-shift needs matrix-free polynomial C point smoothers"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            delta_vec = air_data%temp_vecs_coarse(1)%array(our_level)
            call MatGetDiagonal(air_data%A_cc(our_level), delta_vec, ierr)
            call VecAYPX(delta_vec, PFLARE_MINUS_ONE, air_data%diag_update_base_acc(our_level), ierr)
            s_mat = null_mat
            call create_air_block_temp(air_data%A_fc(our_level), .TRUE., d_ref, &
                     local_cols, global_cols, s_mat, ierr)
            call MatISCopyLocalWrapper(air_data, our_level, .FALSE., d_cur, SCATTER_REVERSE, s_mat)
            call add_vec_to_cols(s_mat, delta_vec)
            air_data%ms_shift_c(our_level) = s_mat
         end if

         ! ~~~~~~~~~~~~
         ! The shifts on the coarse grid, R^(j) (d_j .* P 1)
         ! ~~~~~~~~~~~~
         call MatCreateVecs(air_data%prolongators(our_level), ones_coarse, p_one, ierr)
         call VecSet(ones_coarse, PFLARE_ONE, ierr)
         call MatMult(air_data%prolongators(our_level), ones_coarse, p_one, ierr)
         call MatDuplicate(d_cur, MAT_COPY_VALUES, w_mat, ierr)
         call MatDiagonalScale(w_mat, p_one, PETSC_NULL_VEC, ierr)
         call VecDestroy(ones_coarse, ierr)
         call VecDestroy(p_one, ierr)

         ! The injected shifts, d on the C points, in the layout of the next level
         ! P has the identity on the C points, so these are the C rows of w = d .* P 1
         inj_mat = null_mat
         call create_air_block_temp(air_data%prolongators(our_level), .TRUE., d_ref, &
                  local_cols, global_cols, inj_mat, ierr)
         if (air_data%repartitioned(our_level)) then
            ! The C points aren't in the layout of the next level, but R (and P^T) has the 
            ! identity on the C points so we can apply it to the C rows to get them there
            c_mat = null_mat
            call create_air_block_temp(air_data%A_fc(our_level), .TRUE., d_ref, &
                     local_cols, global_cols, c_mat, ierr)
            call MatISCopyLocalWrapper(air_data, our_level, .FALSE., w_mat, SCATTER_REVERSE, c_mat)
            call MatDuplicate(w_mat, MAT_DO_NOT_COPY_VALUES, temp_mat, ierr)
            call MatZeroEntries(temp_mat, ierr)
            call MatISCopyLocalWrapper(air_data, our_level, .FALSE., temp_mat, SCATTER_FORWARD, c_mat, &
                     air_data%block_temp_full(1)%array(our_level))
            if (nonsym) then
               call mat_product_block(air_data%restrictors(our_level), temp_mat, inj_mat, .FALSE., ierr)
            else
               call mat_product_block(air_data%prolongators(our_level), temp_mat, inj_mat, .TRUE., ierr)
            end if
            call MatDestroy(temp_mat, ierr)
            call MatDestroy(c_mat, ierr)
         else
            call MatISCopyLocalWrapper(air_data, our_level, .FALSE., w_mat, SCATTER_REVERSE, inj_mat)
         end if

         d_next = null_mat
         call create_air_block_temp(air_data%prolongators(our_level), .TRUE., d_ref, &
                  local_cols, global_cols, d_next, ierr)
         if (nonsym) then
            ! The shell gives R^(j) w column by column
            call mat_product_block(air_data%ms_restrict_shell(our_level), w_mat, d_next, .FALSE., ierr)
         else
            call mat_product_block(air_data%prolongators(our_level), w_mat, d_next, .TRUE., ierr)
         end if
         ! As in update_air_diag, the coarse shifts are never less than the injected ones,
         ! as with the off-diagonals frozen the lumping can take the coarse diagonal through
         ! zero on a decrease
         do j_loc = 0, global_cols - 1
            call MatDenseGetColumnVecWrite(d_next, j_loc, col_y, ierr)
            call MatDenseGetColumnVecRead(inj_mat, j_loc, col_x, ierr)
            call VecPointwiseMax(col_y, col_y, col_x, ierr)
            call MatDenseRestoreColumnVecRead(inj_mat, j_loc, col_x, ierr)
            call MatDenseRestoreColumnVecWrite(d_next, j_loc, col_y, ierr)
         end do
         call MatDestroy(inj_mat, ierr)
         call MatDestroy(w_mat, ierr)
         ! The top grid shifts are the user's
         if (our_level > 1) call MatDestroy(d_cur, ierr)
         d_cur = d_next
      end do

      ! ~~~~~~~~~~~~
      ! The coarsest grid, the shift relative to the current coarse matrix
      ! ~~~~~~~~~~~~
      call MatCreateVecs(air_data%coarse_matrix(no_levels), PETSC_NULL_VEC, delta_vec, ierr)
      call MatGetDiagonal(air_data%coarse_matrix(no_levels), delta_vec, ierr)
      call VecAYPX(delta_vec, PFLARE_MINUS_ONE, air_data%diag_update_base_aff(no_levels), ierr)
      call add_vec_to_cols(d_cur, delta_vec)
      call VecDestroy(delta_vec, ierr)
      air_data%ms_shift_f(no_levels) = d_cur

      air_data%multishift_active = .TRUE.

   contains

      subroutine add_vec_to_cols(y_mat, vec)

         ! y_mat(:,j) = y_mat(:,j) + vec for every column j

         type(tMat) :: y_mat
         type(tVec) :: vec

         do j_loc = 0, global_cols - 1
            call MatDenseGetColumnVecWrite(y_mat, j_loc, col_y, ierr)
            call VecAXPY(col_y, PFLARE_ONE, vec, ierr)
            call MatDenseRestoreColumnVecWrite(y_mat, j_loc, col_y, ierr)
         end do

      end subroutine add_vec_to_cols

   end subroutine setup_air_multishift

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine multishift_restrict_scale_c(air_ptr, our_level_c, b_ptr, mode) &
         bind(c, name="multishift_restrict_scale_c")

      ! Called by the multi-shift restrictor shell (C_PETSc_Routines.c) around its product R B
      ! mode 0: stashes the F rows of B in the smoothing scratch of the level and replaces
      !         them with C .* B_F, the per column scaling of the F point columns of R
      ! mode 1: puts the stashed F rows back, so B comes back exactly as it was
      ! The smoothing scratch is free here, as PCMG restricts down all the levels before
      ! it smooths any of them

      ! ~~~~~~
      type(c_ptr), value            :: air_ptr
      integer(c_int), value         :: our_level_c, mode
      integer(c_long_long)          :: b_ptr

      type(air_multigrid_data), pointer :: air_data
      type(tMat) :: b_mat, stash, scaled
      integer :: our_level, errorcode
      PetscInt :: b_cols, s_cols
      PetscErrorCode :: ierr
      ! ~~~~~~

      call c_f_pointer(air_ptr, air_data)
      our_level = our_level_c
      b_mat%v = b_ptr
      stash = air_data%block_temp_fine(AIR_MAT_RHS)%array(our_level)

      if (mode == 0) then
         call MatGetSize(b_mat, PETSC_NULL_INTEGER, b_cols, ierr)
         call MatGetSize(air_data%ms_shift_f(our_level), PETSC_NULL_INTEGER, s_cols, ierr)
         if (b_cols /= s_cols) then
            print *, "A multi-shift block apply needs as many columns as there are shifts"
            call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
         end if
         call MatISCopyLocalWrapper(air_data, our_level, .TRUE., b_mat, SCATTER_REVERSE, stash)
         scaled = air_data%block_temp_fine(AIR_MAT_TEMP)%array(our_level)
         call mat_dense_ms_rscale(air_data%A_ff(our_level), scaled, stash, air_data%ms_shift_f(our_level), &
                  air_data%diag_update_base_aff(our_level), air_data%ms_diag_f(our_level))
         call MatISCopyLocalWrapper(air_data, our_level, .TRUE., b_mat, SCATTER_FORWARD, scaled, &
                  air_data%block_temp_full(1)%array(our_level))
      else
         call MatISCopyLocalWrapper(air_data, our_level, .TRUE., b_mat, SCATTER_FORWARD, stash, &
                  air_data%block_temp_full(1)%array(our_level))
      end if

   end subroutine multishift_restrict_scale_c

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine mat_dense_ms_rscale(op_mat, y_mat, x_mat, s_mat, base_vec, diag_vec)

      ! y(i,j) = x(i,j) * min(1, base(i) / (diag(i) + s(i,j))) / min(1, base(i) / diag(i))
      ! for dense blocks of F point values, the per column scaling of the F point columns of R
      ! relative to the scaling already in R (see mat_dense_ms_rscale_kokkos)
      ! op_mat is the operator the blocks belong to, it decides if we run with kokkos

      ! ~~~~~~
      type(tMat), intent(in) :: op_mat
      type(tMat)             :: y_mat, x_mat, s_mat
      type(tVec)             :: base_vec, diag_vec

#if defined(PETSC_HAVE_KOKKOS)
      PetscErrorCode :: ierr
      MatType :: mat_type
      integer(c_long_long) :: y_arr, x_arr, s_arr, base_arr, diag_arr
      integer(c_int) :: done_int
      integer :: errorcode
      type(tMat) :: y_cpu
      PetscReal :: normy, norm_ref
#endif
      ! ~~~~~~

#if defined(PETSC_HAVE_KOKKOS)
      call MatGetType(op_mat, mat_type, ierr)
      if (mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) then

         y_arr = y_mat%v
         x_arr = x_mat%v
         s_arr = s_mat%v
         base_arr = base_vec%v
         diag_arr = diag_vec%v
         call mat_dense_ms_rscale_kokkos(y_arr, x_arr, s_arr, base_arr, diag_arr, done_int)
         ! A block in host memory the device can't access
         if (done_int == 0) call mat_dense_ms_rscale_cpu(y_mat, x_mat, s_mat, base_vec, diag_vec)

         if (kokkos_debug()) then
            call MatDuplicate(y_mat, MAT_DO_NOT_COPY_VALUES, y_cpu, ierr)
            call mat_dense_ms_rscale_cpu(y_cpu, x_mat, s_mat, base_vec, diag_vec)
            call MatNorm(y_cpu, NORM_FROBENIUS, norm_ref, ierr)
            call MatAXPY(y_cpu, PFLARE_MINUS_ONE, y_mat, SAME_NONZERO_PATTERN, ierr)
            call MatNorm(y_cpu, NORM_FROBENIUS, normy, ierr)
            if (normy > PFLARE_TOL_MATFREE_13 * max(norm_ref, PFLARE_ONE)) then
               print *, "Kokkos and CPU versions of mat_dense_ms_rscale do not match"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            call MatDestroy(y_cpu, ierr)
         end if
         return
      end if
#endif

      call mat_dense_ms_rscale_cpu(y_mat, x_mat, s_mat, base_vec, diag_vec)

   end subroutine mat_dense_ms_rscale

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine mat_dense_ms_rscale_cpu(y_mat, x_mat, s_mat, base_vec, diag_vec)

      ! The cpu version of mat_dense_ms_rscale

      ! ~~~~~~
      type(tMat) :: y_mat, x_mat, s_mat
      type(tVec) :: base_vec, diag_vec

      PetscErrorCode :: ierr
      PetscInt :: local_rows, local_cols, j_loc
      PetscScalar, pointer :: y_array(:,:), x_array(:,:), s_array(:,:)
      PetscScalar, pointer :: base_array(:), diag_array(:)
      ! ~~~~~~

      ! With no local rows petsc hands back an unassociated pointer
      call MatGetLocalSize(y_mat, local_rows, local_cols, ierr)
      if (local_rows == 0) return

      call MatDenseGetArrayWrite(y_mat, y_array, ierr)
      call MatDenseGetArrayRead(x_mat, x_array, ierr)
      call MatDenseGetArrayRead(s_mat, s_array, ierr)
      call VecGetArrayRead(base_vec, base_array, ierr)
      call VecGetArrayRead(diag_vec, diag_array, ierr)
      do j_loc = 1, size(y_array, 2)
         y_array(:, j_loc) = x_array(:, j_loc) * min(PFLARE_ONE, base_array / (diag_array + s_array(:, j_loc))) &
                  / min(PFLARE_ONE, base_array / diag_array)
      end do
      call VecRestoreArrayRead(diag_vec, diag_array, ierr)
      call VecRestoreArrayRead(base_vec, base_array, ierr)
      call MatDenseRestoreArrayRead(s_mat, s_array, ierr)
      call MatDenseRestoreArrayRead(x_mat, x_array, ierr)
      call MatDenseRestoreArrayWrite(y_mat, y_array, ierr)

   end subroutine mat_dense_ms_rscale_cpu

end module air_multishift
