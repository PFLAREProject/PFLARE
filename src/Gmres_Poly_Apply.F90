module gmres_poly_apply

   use petscmat
   use matshell_data_type, only: mat_ctxtype, ensure_block_temp_mats, ensure_block_kernel_products
   use petsc_helper, only: kokkos_debug
   use c_petsc_interfaces, only: mat_dense_shift_scale_kokkos, c_long_long, c_int
   use pflare_parameters, only: PFLARE_ZERO, PFLARE_ONE, PFLARE_MINUS_ONE, PFLARE_TWO, &
         MF_VEC_TEMP, MF_VEC_TEMP_TWO, MF_VEC_TEMP_THREE, MF_VEC_DIAG, MF_VEC_RHS, &
         MF_MAT_TEMP, MF_MAT_TEMP_TWO, MF_MAT_TEMP_THREE, MF_MAT_RHS, PFLARE_TOL_MATFREE_13

#include "petsc/finclude/petscmat.h"

   implicit none

   public

   ! The apply side of the matrix-free gmres polynomial inverses - everything
   ! that runs when a polynomial matshell built by gmres_poly/gmres_poly_newton
   ! is applied: the scalar matvec callbacks the matshells register with
   ! MatShellSetOperation, the horner/newton kernels they call, their multiple
   ! rhs (block) twins, and the block dispatch shell_poly_block_apply
   ! The construction of the polynomials stays in gmres_poly/gmres_poly_newton

   contains

   pure function highest_nonzero_coeff(coefficients) result(top_order)

      ! Returns the index of the highest order nonzero monomial coefficient, ie
      ! the leading (highest order) zero coefficients are the only ones that
      ! can be skipped when applying the polynomial
      ! Returns zero if every coefficient is zero
      ! The zero check is exactly 0d0, normally can only happen in an Arnoldi that
      ! terminates early (or if the user has set the coefficients)

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      PetscReal, dimension(:), intent(in) :: coefficients
      integer                             :: top_order

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      do top_order = size(coefficients, 1), 1, -1
         if (coefficients(top_order) /= 0d0) return
      end do
      top_order = 0

   end function highest_nonzero_coeff

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_da_poly_mf(mat, x, y)

      ! Applies D^-1 A as a shell
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)

      ! ~~~~~~~~~~~~
      ! We want to apply (D^-1 A) x
      ! ~~~~~~~~~~~~

      ! Multiply by A
      call MatMult(mat_ctx%mat, x, y, ierr)

      ! Doing D^-1 on the result
      call VecPointwiseDivide(y, y, mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)    

   end subroutine petsc_matvec_da_poly_mf   

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_ida_neumann_poly_mf(mat, x, y)

      ! Applies I-D^-1 A matrix-free
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      type(mat_ctxtype), pointer :: mat_ctx_scaled => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx_scaled, ierr)

      ! ~~~~~~~~~~~~
      ! We want to apply (I-D^-1 A) x
      ! ~~~~~~~~~~~~

      ! Multiply by A
      call MatMult(mat_ctx_scaled%mat, x, y, ierr)

      ! Doing D^-1 on the result
      call VecPointwiseDivide(y, y, mat_ctx_scaled%mf_temp_vec(MF_VEC_DIAG), ierr)

      ! Now do x - D^-1 A x
      call VecAXPBY(y, &
               PFLARE_ONE, &
               PFLARE_MINUS_ONE, &
               x, ierr)

   end subroutine petsc_matvec_ida_neumann_poly_mf

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_poly_mf(mat, x, y)

      ! Applies a matrix polynomial matrix-free as an inverse
      ! Just uses a Horner iteration to apply the mat_ctx%coefficients
      ! to mat_ctx%mat in the input matshell
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      integer :: errorcode
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%coefficients)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! Call the Horner iteration
      call petsc_horner(mat_ctx%mat, mat_ctx%coefficients, mat_ctx%mf_temp_vec(MF_VEC_TEMP), x, y)

   end subroutine petsc_matvec_poly_mf      

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_right_scale_poly_mf(mat, x, y)

      ! Applies a polynomial matrix-free with a right diagonal scaling added
      ! q(mat_ctx%mat_scaled) D^-1, as an inverse
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      integer :: errorcode
      PetscErrorCode :: ierr      
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%coefficients)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! ~~~~~~~~~~~~
      ! We want to apply q(mat_ctx%mat_scaled) D^-1
      ! ~~~~~~~~~~~~

      ! Doing rhs_copy = D^-1 x 
      call VecPointwiseDivide(mat_ctx%mf_temp_vec(MF_VEC_RHS), x, &
               mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)            

      ! and now we call the horner method to apply our polynomial
      ! q(mat_ctx%mat_scaled) to rhs_copy (D^-1 x)
      call petsc_horner(mat_ctx%mat_scaled, mat_ctx%coefficients, mat_ctx%mf_temp_vec(MF_VEC_TEMP), &
                  mat_ctx%mf_temp_vec(MF_VEC_RHS), y)      

   end subroutine petsc_matvec_right_scale_poly_mf      

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_horner(mat, coefficients, temp_vec, x, y)

      ! Uses a horner iteration to apply
      ! y = (coeff(1) + coeff(2) * A + coeff(3) * A^2 + ...) x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      PetscReal, dimension(:)   :: coefficients
      type(tVec)                :: x, temp_vec
      type(tVec)                :: y

      ! Local
      integer :: order, n_products, top_order
      type(tVec) :: cur_vec, other_vec, swap_vec
      PetscErrorCode :: ierr      

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! ~~~~~~~
      ! This applies the polynomial of order n as:
      ! xn - x0 = q_n-1(A) r_0 
      ! where 
      ! q_n-1(z) = alpha_0 + alpha_1 * z + alpha_2 * z^2 + ...
      ! So the q_n-1(A) r_0 term is just the repeated application of 
      ! y = alpha_n-1 r_0
      ! do i = 1, n-1
      !   y = A * y + alpha_n-i-1 r_0
      ! where the output y is xn - x0.
      ! Practically, if we choose ksprichardson and then use this as a preconditioner B, 
      ! we are doing (where these n are the iteration count, not the order of the polynomial we're 
      ! applying above)
      ! x^n+1 = x^n + B * r^n
      ! so the x passed in should be the residual r^n, and we don't need to add x^n to
      ! the solution, as the richardson is doing that for us. We have to ensure the richardson scale is one though.
      !
      ! The iteration ping-pongs between temp_vec and y (like petsc_horner_block does
      ! with its two dense temporaries), so each order is just a matvec and an axpy
      ! with no copy. Each matvec writes into the other vector, so we count the
      ! matvecs up front and choose which vector to start in so the final result
      ! lands in y without a copy at the end either
      ! ~~~~~~~

      ! Only the leading (highest order) zero coefficients can be skipped, e.g., from an
      ! Arnoldi that terminates early - once we've hit a nonzero coefficient every
      ! lower order still needs its multiply by A, even if its own coefficient is zero
      ! This has to match compute_mf_gmres_poly_num_matvecs
      top_order = highest_nonzero_coeff(coefficients)

      ! Count the matvecs we'll do - one per order below the highest nonzero order
      n_products = max(top_order - 1, 0)

      ! An odd number of matvecs starting in temp_vec ends in y, an even number starting in y ends in y
      if (mod(n_products, 2) == 1) then
         cur_vec = temp_vec
         other_vec = y
      else
         cur_vec = y
         other_vec = temp_vec
      end if

      ! Let's do the first cur = alpha_n-1 r_0 (ie the highest nonzero order term first)
      ! If every coefficient is zero this just zeros y
      call VecAXPBY(cur_vec, &
               coefficients(max(top_order, 1)), &
               PFLARE_ZERO, &
               x, ierr)

      ! Loop down from the second highest nonzero order term down to the constant, one matvec
      ! per order - a zeroth order polynomial has only the constant so never enters the loop
      do order = top_order-1, 1, -1

         ! other = A * cur
         call MatMult(mat, cur_vec, other_vec, ierr)

         ! Compute other = A * cur + alpha_n-i-1 r_0
         ! Only the axpy can be skipped for a zero coefficient
         if (coefficients(order) /= 0d0) then
            call VecAXPY(other_vec, &
                     coefficients(order), &
                     x, ierr)
         end if

         ! The result of this order is the input of the next
         swap_vec = cur_vec
         cur_vec = other_vec
         other_vec = swap_vec
      end do

   end subroutine petsc_horner

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine ensure_transpose_mat(mat_ctx, ierr)

      ! Makes sure mat_ctx has a transposed twin, ie a matshell that applies the
      ! transpose of whatever polynomial mat_ctx applies, and that the twin is
      ! pointing at the current coefficients and diagonal
      !
      ! All our polynomials have real coefficients, so
      !    q(A)^T = q(A^T)
      ! and for the right diagonally scaled variants, using
      !    D^-1 (A^T D^-1)^k = (D^-1 A^T)^k D^-1
      ! we get
      !    (q(D^-1 A) D^-1)^T = D^-1 q(A^T D^-1) = q(D^-1 A^T) D^-1
      ! (and the same for the Neumann form with A replaced by I - D^-1 A, as
      ! diag(A^T) = diag(A) so D is unchanged)
      ! In other words the transpose has the identical shell structure with the
      ! matrix replaced by its transpose, so the twin just runs the very same
      ! forward callbacks against a MATTRANSPOSEVIRTUAL of mat_ctx%mat - none of
      ! the horner/newton kernels need to know anything about transposes
      !
      ! Note the inner operator the scaled twin needs is D^-1 A^T, which is NOT
      ! mat_scaled^T = A^T D^-1, so we cannot get there by putting a
      ! MATOP_MULT_TRANSPOSE on the existing inner matshell - the twin builds its
      ! own inner matshell around the transposed matrix instead
      !
      ! This is built lazily, so the very common case of never doing a transposed
      ! apply costs nothing. Every rank reaches here through MatMultTranspose, so
      ! the collective creation below is safe, in the same way the lazy
      ! VecDuplicate in shell_poly_block_apply is

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(mat_ctxtype), intent(inout) :: mat_ctx
      PetscErrorCode, intent(inout)    :: ierr

      ! Local
      logical :: scaled
      PetscInt :: local_rows, local_cols, global_rows, global_cols
      MPIU_Comm :: MPI_COMM_MATRIX
      VecType :: vtype
      type(tMat) :: temp_mat
      type(mat_ctxtype), pointer :: twin => null(), twin_inner => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Are we applying q(D^-1 A) D^-1 (or the Neumann equivalent) rather than q(A)?
      temp_mat = mat_ctx%mat_scaled
      scaled = .NOT. PetscObjectIsNull(temp_mat)

      ! If the matrix has been swapped out from under us the twin is stale - the
      ! MATTRANSPOSEVIRTUAL holds a reference to the old matrix, so it would
      ! silently keep applying it
      temp_mat = mat_ctx%transpose_mat
      if (.NOT. PetscObjectIsNull(temp_mat)) then
         if (mat_ctx%mf_transpose_source%v /= mat_ctx%mat%v) then
            call destroy_transpose_mat(mat_ctx, ierr)
         end if
      end if

      ! ~~~~~~~~~~~~
      ! Build the twin if we don't have one
      ! ~~~~~~~~~~~~
      temp_mat = mat_ctx%transpose_mat
      if (PetscObjectIsNull(temp_mat)) then

         call PetscObjectGetComm(mat_ctx%mat, MPI_COMM_MATRIX, ierr)
         call MatGetLocalSize(mat_ctx%mat, local_rows, local_cols, ierr)
         call MatGetSize(mat_ctx%mat, global_rows, global_cols, ierr)
         call MatGetVecType(mat_ctx%mat, vtype, ierr)

         ! Have to dynamically allocate this
         allocate(twin)

         ! The transposed matrix - this is virtual, MatMult on it just calls
         ! MatMultTranspose on mat_ctx%mat, so it costs no memory and no assembly
         ! It takes a reference on mat_ctx%mat, dropped in destroy_transpose_mat
         call MatCreateTranspose(mat_ctx%mat, twin%mat, ierr)

         ! The twin shell itself - the row/col sizes are written swapped to say
         ! what we mean, they are equal as our inverses are always square
         call MatCreateShell(MPI_COMM_MATRIX, local_cols, local_rows, global_cols, global_rows, &
                     twin, mat_ctx%transpose_mat, ierr)

         ! Give the twin the same forward callback the original shell has - that is
         ! what makes it apply the same polynomial, just to the transposed matrix
         if (associated(mat_ctx%real_roots)) then
            if (scaled) then
               call MatShellSetOperation(mat_ctx%transpose_mat, &
                           MATOP_MULT, petsc_matvec_right_scale_poly_newton_mf, ierr)
            else
               call MatShellSetOperation(mat_ctx%transpose_mat, &
                           MATOP_MULT, petsc_matvec_poly_newton_mf, ierr)
            end if
         else
            if (scaled) then
               call MatShellSetOperation(mat_ctx%transpose_mat, &
                           MATOP_MULT, petsc_matvec_right_scale_poly_mf, ierr)
            else
               call MatShellSetOperation(mat_ctx%transpose_mat, &
                           MATOP_MULT, petsc_matvec_poly_mf, ierr)
            end if
         end if

         call MatAssemblyBegin(mat_ctx%transpose_mat, MAT_FINAL_ASSEMBLY, ierr)
         call MatAssemblyEnd(mat_ctx%transpose_mat, MAT_FINAL_ASSEMBLY, ierr)
         ! Have to make sure to set the type of vectors the shell creates
         call MatShellSetVecType(mat_ctx%transpose_mat, vtype, ierr)

         ! The inner matshell, applying D^-1 A^T (or I - D^-1 A^T for the Neumann
         ! polynomial) - the same callbacks the forward inner matshell uses, just
         ! with the transposed matrix in the context
         if (scaled) then

            ! Have to dynamically allocate this
            allocate(twin_inner)

            call MatCreateShell(MPI_COMM_MATRIX, local_cols, local_rows, global_cols, global_rows, &
                        twin_inner, twin%mat_scaled, ierr)
            if (mat_ctx%neumann_inner) then
               call MatShellSetOperation(twin%mat_scaled, &
                           MATOP_MULT, petsc_matvec_ida_neumann_poly_mf, ierr)
            else
               call MatShellSetOperation(twin%mat_scaled, &
                           MATOP_MULT, petsc_matvec_da_poly_mf, ierr)
            end if

            call MatAssemblyBegin(twin%mat_scaled, MAT_FINAL_ASSEMBLY, ierr)
            call MatAssemblyEnd(twin%mat_scaled, MAT_FINAL_ASSEMBLY, ierr)
            call MatShellSetVecType(twin%mat_scaled, vtype, ierr)

            ! The inner shell borrows the transposed matrix, the twin owns it
            twin_inner%mat = twin%mat
         end if

         ! Remember what we built the twin from, so we can spot it going stale
         mat_ctx%mf_transpose_source = mat_ctx%mat
      end if

      ! ~~~~~~~~~~~~
      ! Refresh everything the twin borrows, every single apply
      ! This is not cosmetic - the builders deallocate and reallocate the
      ! coefficients whenever the matshell is reused with the same nonzero pattern
      ! but fresh coefficients are computed, and the diagonal in MF_VEC_DIAG is
      ! updated in place, with no hook that would let us know either has happened
      ! Everything here is borrowed from mat_ctx and must never be freed by the twin
      ! ~~~~~~~~~~~~
      call MatShellGetContext(mat_ctx%transpose_mat, twin, ierr)

      twin%coefficients => mat_ctx%coefficients
      twin%real_roots => mat_ctx%real_roots
      twin%imag_roots => mat_ctx%imag_roots
      ! The twin never owns the coefficients, mat_ctx does
      twin%own_coefficients = .FALSE.
      twin%neumann_inner = mat_ctx%neumann_inner
      ! A forward and a transposed apply never overlap, so the twin can share the
      ! scratch vectors rather than duplicating them. They are the right layout as
      ! our inverses are always square
      twin%mf_temp_vec = mat_ctx%mf_temp_vec

      if (scaled) then
         call MatShellGetContext(twin%mat_scaled, twin_inner, ierr)
         twin_inner%coefficients => mat_ctx%coefficients
         twin_inner%own_coefficients = .FALSE.
         twin_inner%neumann_inner = mat_ctx%neumann_inner
         ! diag(A^T) = diag(A), so the forward diagonal is exactly what the
         ! transposed inner operator needs
         twin_inner%mf_temp_vec(MF_VEC_DIAG) = mat_ctx%mf_temp_vec(MF_VEC_DIAG)
      end if

   end subroutine ensure_transpose_mat

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine destroy_transpose_mat(mat_ctx, ierr)

      ! Destroys the transposed twin built by ensure_transpose_mat, if there is one
      ! The twin borrows the coefficients, the roots, the diagonal and all the
      ! scratch vectors from mat_ctx, so all we own here are the matrices

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(mat_ctxtype), intent(inout) :: mat_ctx
      PetscErrorCode, intent(inout)    :: ierr

      ! Local
      type(tMat) :: temp_mat
      type(mat_ctxtype), pointer :: twin => null(), twin_inner => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      temp_mat = mat_ctx%transpose_mat
      if (PetscObjectIsNull(temp_mat)) return

      call MatShellGetContext(mat_ctx%transpose_mat, twin, ierr)

      ! The inner matshell, if the twin has one - it borrows everything in its
      ! context, so there is nothing but the shell to get rid of
      temp_mat = twin%mat_scaled
      if (.NOT. PetscObjectIsNull(temp_mat)) then
         call MatShellGetContext(temp_mat, twin_inner, ierr)
         deallocate(twin_inner)
         call MatDestroy(temp_mat, ierr)
         twin%mat_scaled = temp_mat
      end if

      ! The MATTRANSPOSEVIRTUAL, which drops the reference it holds on mat_ctx%mat
      call MatDestroy(twin%mat, ierr)

      deallocate(twin)

      ! MatDestroy nulls the local copy of the handle, not the field in the
      ! context, so copy the nulled handle back
      temp_mat = mat_ctx%transpose_mat
      call MatDestroy(temp_mat, ierr)
      mat_ctx%transpose_mat = temp_mat
      mat_ctx%mf_transpose_source = temp_mat

   end subroutine destroy_transpose_mat

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_poly_transpose_mf(mat, x, y)

      ! Applies the transpose of a matrix-free polynomial inverse
      ! This is the MATOP_MULT_TRANSPOSE of every polynomial matshell we build -
      ! one routine covers all of them, because the twin built by
      ! ensure_transpose_mat already carries the right forward arithmetic
      ! y = A^T x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)

      ! Build the transposed twin the first time round
      call ensure_transpose_mat(mat_ctx, ierr)

      ! The twin applies the same polynomial to the transposed matrix, which is
      ! exactly the transpose of what mat applies
      call MatMult(mat_ctx%transpose_mat, x, y, ierr)

   end subroutine petsc_matvec_poly_transpose_mf

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_horner_block(mat_ctx, x_mat, y_mat, recip_diag, &
                  neumann_inner, block_applied, shift_mat)

      ! Uses a horner iteration to apply
      ! y_mat = (coeff(1) + coeff(2) * B + coeff(3) * B^2 + ...) x_mat
      ! for a block of right hand sides, x_mat, ie the multiple rhs version of petsc_horner
      ! The matvecs of petsc_horner become sparse matrix-dense matrix products (SpMM)

      ! The iteration ping-pongs between the two dense temporaries in the context,
      ! so the products always target our own scratch (never the caller's y_mat)
      ! and can stay attached between applies - only the numeric phase runs each
      ! order, and the result is copied into y_mat once at the end

      ! There are three different inner operators, B, we can apply, all of them built
      ! out of real products with the *unscaled* mat in the context. We do this rather
      ! than running the products on the matshells the scalar versions use, as every
      ! product on a shell degrades to a column by column matvec
      ! 1) recip_diag null                : B = A, the plain polynomial q(A)
      ! 2) recip_diag non-null            : B = D^-1 A, the diagonally scaled polynomial
      !                                     q(D^-1 A), with recip_diag = D^-1
      ! 3) neumann_inner (implies scaled) : B = I - D^-1 A, the Neumann polynomial
      ! In the scaled cases the caller must have already scaled the block of rhs,
      ! ie x_mat = D^-1 X

      ! Multi-shift (see AIR_MultiShift.F90): if shift_mat is present, column j of the
      ! block is instead acted on by the shifted matrix A + diag(shift_mat(:,j)), ie
      ! every product A cur becomes A cur + shift_mat .* cur. If the polynomial is
      ! diagonally scaled the scaling is per column too, 1 / (diag(A) + shift_mat(:,j)),
      ! computed from the diagonal in the matshell context (recip_diag is only used to
      ! say we are scaled)

      ! block_applied comes back false (with y_mat untouched) if the block of rhs we've
      ! been given has no product with mat, so the caller can fall back to a column by
      ! column apply

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(mat_ctxtype), intent(inout) :: mat_ctx
      type(tMat)                       :: x_mat
      type(tMat)                       :: y_mat
      type(tVec)                       :: recip_diag
      logical, intent(in)              :: neumann_inner
      logical, intent(out)             :: block_applied
      type(tMat), optional             :: shift_mat

      ! Local
      integer :: order, top_order
      logical :: scaled
      type(tMat) :: cur_mat, other_mat, swap_mat
      PetscErrorCode :: ierr

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      block_applied = .FALSE.
      scaled = .NOT. PetscObjectIsNull(recip_diag)

      ! Only the leading (highest order) zero coefficients can be skipped - once we've
      ! hit a nonzero coefficient every lower order still needs its product
      top_order = highest_nonzero_coeff(mat_ctx%coefficients)

      ! A zeroth order polynomial has no products, just the scaled copy
      ! (if every coefficient is zero this just zeros y_mat)
      if (top_order <= 1) then
         call MatCopy(x_mat, y_mat, SAME_NONZERO_PATTERN, ierr)
         call MatScale(y_mat, mat_ctx%coefficients(1), ierr)
         block_applied = .TRUE.
         return
      end if

      ! For a first order polynomial or above we do an extra product per order,
      ! alternating between the two temporaries - make sure both products are
      ! attached (they stay attached between applies)
      call ensure_block_kernel_products(mat_ctx, MF_MAT_TEMP, block_applied)
      if (.NOT. block_applied) return
      block_applied = .FALSE.

      ! Let's do the first cur = alpha_n-1 r_0 (ie the highest nonzero order term first)
      cur_mat = mat_ctx%mf_temp_mat(MF_MAT_TEMP)
      other_mat = mat_ctx%mf_temp_mat(MF_MAT_TEMP_TWO)
      call MatCopy(x_mat, cur_mat, SAME_NONZERO_PATTERN, ierr)
      call MatScale(cur_mat, mat_ctx%coefficients(top_order), ierr)

      ! Loop down from the second highest nonzero order term down to the constant
      do order = top_order-1, 1, -1

         ! other = A * cur - each temporary's attached product reads the other
         ! temporary, so which product runs is decided by which one is cur
         call MatProductNumeric(other_mat, ierr)

         ! This is the arithmetic of the D^-1 A matshell, done blockwise
         ! A multi-shift does other = (A + diag(S_j)) cur column by column, and the
         ! scaling by the reciprocal of the shifted diagonal, in one pass
         if (present(shift_mat)) then
            if (scaled) then
               call mat_dense_shift_scale(mat_ctx%mat, other_mat, shift_mat, cur_mat, &
                        mat_ctx%mf_temp_vec(MF_VEC_DIAG))
            else
               call mat_dense_shift_scale(mat_ctx%mat, other_mat, shift_mat, cur_mat)
            end if
         else if (scaled) then
            call MatDiagonalScale(other_mat, recip_diag, PETSC_NULL_VEC, ierr)
         end if

         ! The inner operator is I - D^-1 A rather than D^-1 A, so finish
         ! other = cur - D^-1 A cur
         ! cur still holds the value we did the product with
         ! This is the arithmetic of the I - D^-1 A matshell, done blockwise
         if (neumann_inner) then
            call MatScale(other_mat, PFLARE_MINUS_ONE, ierr)
            call MatAXPY(other_mat, PFLARE_ONE, cur_mat, SAME_NONZERO_PATTERN, ierr)
         end if

         ! Compute other = B * cur + alpha_n-i-1 r_0
         ! Only the axpy can be skipped for a zero coefficient
         if (mat_ctx%coefficients(order) /= 0d0) then
            call MatAXPY(other_mat, mat_ctx%coefficients(order), x_mat, SAME_NONZERO_PATTERN, ierr)
         end if

         ! The result of this order is the input of the next
         swap_mat = cur_mat
         cur_mat = other_mat
         other_mat = swap_mat
      end do

      call MatCopy(cur_mat, y_mat, SAME_NONZERO_PATTERN, ierr)

      block_applied = .TRUE.

   end subroutine petsc_horner_block

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_poly_newton_mf(mat, x, y)

      ! Applies a matrix polynomial matrix-free as an inverse
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      integer :: errorcode
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%real_roots)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! Apply polynomial
      call petsc_newton(mat_ctx%mat, &
               mat_ctx%real_roots, mat_ctx%imag_roots, &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_TWO), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_THREE), &               
               x, y) 

   end subroutine petsc_matvec_poly_newton_mf     

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_right_scale_poly_newton_mf(mat, x, y)

      ! Applies a Newton polynomial matrix-free with a right diagonal scaling added
      ! q(mat_ctx%mat_scaled) D^-1, as an inverse
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      integer :: errorcode
      PetscErrorCode :: ierr      
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%real_roots)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! ~~~~~~~~~~~~
      ! We want to apply q(mat_ctx%mat_scaled) D^-1
      ! ~~~~~~~~~~~~

      ! Doing MF_VEC_RHS = D^-1 x 
      call VecPointwiseDivide(mat_ctx%mf_temp_vec(MF_VEC_RHS), x, &
               mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)            

      ! and now we apply our polynomial
      ! q(mat_ctx%mat_scaled) to MF_VEC_RHS (D^-1 x)
      call petsc_newton(mat_ctx%mat_scaled, &
               mat_ctx%real_roots, mat_ctx%imag_roots, &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_TWO), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_THREE), &
               mat_ctx%mf_temp_vec(MF_VEC_RHS), y)      

   end subroutine petsc_matvec_right_scale_poly_newton_mf    

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_poly_newton_residual_mf(mat, x, y)

      ! Applies a matrix polynomial matrix-free as an inverse and computes the residual
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      PetscErrorCode :: ierr
      integer :: errorcode
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%real_roots)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! Apply polynomial
      call petsc_newton_residual(mat_ctx%mat, &
               mat_ctx%real_roots, mat_ctx%imag_roots, &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_TWO), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_THREE), &               
               x, y) 

   end subroutine petsc_matvec_poly_newton_residual_mf   

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_matvec_right_scale_poly_newton_residual_mf(mat, x, y)

      ! Applies a Newton polynomial matrix-free with a right diagonal scaling added
      ! q(mat_ctx%mat_scaled) D^-1, as an inverse and computes the residual
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: mat
      type(tVec) :: x
      type(tVec) :: y

      ! Local
      integer :: errorcode
      PetscErrorCode :: ierr      
      type(mat_ctxtype), pointer :: mat_ctx => null()

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      call MatShellGetContext(mat, mat_ctx, ierr)
      if (.NOT. associated(mat_ctx%real_roots)) then
         print *, "Polynomial coefficients in context aren't found"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! ~~~~~~~~~~~~
      ! We want to apply q(mat_ctx%mat_scaled) D^-1 and then compute a residual
      ! ~~~~~~~~~~~~

      ! Doing MF_VEC_RHS = D^-1 x 
      call VecPointwiseDivide(mat_ctx%mf_temp_vec(MF_VEC_RHS), x, &
               mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)            

      ! and now we apply our polynomial
      ! q(mat_ctx%mat_scaled) to MF_VEC_RHS (D^-1 x)
      call petsc_newton_residual(mat_ctx%mat_scaled, &
               mat_ctx%real_roots, mat_ctx%imag_roots, &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_TWO), &
               mat_ctx%mf_temp_vec(MF_VEC_TEMP_THREE), &
               mat_ctx%mf_temp_vec(MF_VEC_RHS), y)   
               
      call VecPointwiseMult(y, y, mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)                   

   end subroutine petsc_matvec_right_scale_poly_newton_residual_mf     

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_newton(mat, real_roots, imag_roots, temp_vec, temp_vec_two, temp_vec_three, x, y)

      ! Applies a gmres polynomial in the newton basis matrix-free as an inverse
      ! The roots are stored in real_roots, imag_roots in the input matshell
      ! Based on Loe 2021 Toward efficient polynomial preconditioning for GMRES
      ! This is Algorithm 3 in Loe
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)              :: mat
      PetscReal, dimension(:), intent(in) :: real_roots, imag_roots
      type(tVec), intent(in)              :: temp_vec, temp_vec_two, temp_vec_three
      type(tVec)                          :: x
      type(tVec)                          :: y

      ! Local
      integer :: i
      PetscErrorCode :: ierr      

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! temp_vec = x
      call VecCopy(x, temp_vec, ierr)
      ! y = 0
      call VecSet(y, PFLARE_ZERO, ierr)

      ! ~~~~~~~~~~~~
      ! Iterate over the i
      ! ~~~~~~~~~~~~
      i = 1
      do while (i .le. size(real_roots) - 1)

         ! If real this is easy
         if (imag_roots(i) == 0d0) then

            ! Skips zero eigenvalues - calculate_gmres_polynomial_roots_newton 
            ! sets numerically zero roots to exactly zero (relative to ||H||)
            if (real_roots(i) == 0d0) then
               i = i + 1
               cycle
            end if

            ! y = y + theta_i * temp_vec
            call VecAXPY(y, &
                     PFLARE_ONE/real_roots(i), &
                     temp_vec, ierr)   
                                          
            ! temp_vec_two = A * temp_vec
            call MatMult(mat, temp_vec, temp_vec_two, ierr)
            ! temp_vec = temp_vec - theta_i * temp_vec_two
            call VecAXPY(temp_vec, &
                     PFLARE_MINUS_ONE/real_roots(i), &
                     temp_vec_two, ierr) 

            i = i + 1

         ! If imaginary, then have to combine the e'val and its
         ! complex conjugate to keep the arithmetic real
         ! Relies on the complex conjugate being next to each other
         else

            ! A complex pair is never zero as its imaginary part is nonzero

            ! temp_vec_two = A * temp_vec
            call MatMult(mat, temp_vec, temp_vec_two, ierr)    
            ! temp_vec_two = 2 * Re(theta_i) * temp_vec - temp_vec_two
            call VecAXPBY(temp_vec_two, &
                  2 * real_roots(i), &
                  PFLARE_MINUS_ONE, &
                  temp_vec, ierr)

            ! y = y + 1/(Re(theta_i)^2 + Imag(theta_i)^2) * temp_vec_two
            call VecAXPY(y, &
                     PFLARE_ONE/(real_roots(i)**2 + imag_roots(i)**2), &
                     temp_vec_two, ierr)  
                     
            if (i .le. size(real_roots) - 2) then
               ! temp_vec_three = A * temp_vec_two
               call MatMult(mat, temp_vec_two, temp_vec_three, ierr)    

               ! temp_vec = temp_vec - 1/(Re(theta_i)^2 + Imag(theta_i)^2) * temp_vec_three
               call VecAXPY(temp_vec, &
                        PFLARE_MINUS_ONE/(real_roots(i)**2 + imag_roots(i)**2), &
                        temp_vec_three, ierr)               
            end if

            ! Skip two evals
            i = i + 2

         end if
      end do

      ! Final step if last root is real
      if (imag_roots(size(real_roots)) == 0d0) then

         ! Skips zero eigenvalues
         if (real_roots(size(real_roots)) /= 0d0) then

            ! y = y + theta_i * temp_vec
            call VecAXPBY(y, &
                     PFLARE_ONE/real_roots(size(real_roots)), &
                     PFLARE_ONE, &
                     temp_vec, ierr) 
         end if
      end if

   end subroutine petsc_newton

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_newton_residual(mat, real_roots, imag_roots, temp_vec, temp_vec_two, temp_vec_three, x, y)

      ! Applies a gmres residual polynomial in the newton basis matrix-free as an inverse
      ! This is different than petsc_newton which applies p(A)v, 
      ! whereas this routine applies pi(A)v
      ! This is (a slightly modified) Algorithm 1 in Loe and saves some flops when we don't need the solution
      ! just the residual
      ! y = A x

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)              :: mat
      PetscReal, dimension(:), intent(in) :: real_roots, imag_roots
      type(tVec), intent(in)              :: temp_vec, temp_vec_two, temp_vec_three
      type(tVec)                          :: x
      type(tVec)                          :: y

      ! Local
      integer :: order
      PetscErrorCode :: ierr      

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! y = x
      call VecCopy(x, y, ierr)

      ! ~~~~~~~~~~~~
      ! Iterate over the order
      ! ~~~~~~~~~~~~
      order = 1
      ! Does every e'val in this loop unlike when we apply p(A)v
      do while (order .le. size(real_roots))

         ! If real this is easy
         if (imag_roots(order) == 0d0) then

            ! Skips zero eigenvalues - calculate_gmres_polynomial_roots_newton 
            ! sets numerically zero roots to exactly zero (relative to ||H||)
            if (real_roots(order) == 0d0) then
               order = order + 1
               cycle
            end if

            ! temp_vec_two = A * y
            call MatMult(mat, y, temp_vec_two, ierr)            

            ! y = y - theta_i * temp_vec_two
            call VecAXPY(y, &
                     PFLARE_MINUS_ONE/real_roots(order), &
                     temp_vec_two, ierr)

            order = order + 1

         ! If imaginary, then have to combine the e'val and its
         ! complex conjugate to keep the arithmetic real
         ! Relies on the complex conjugate being next to each other
         else

            ! A complex pair is never zero as its imaginary part is nonzero
            
            ! temp_vec_two = A * y
            call MatMult(mat, y, temp_vec_two, ierr)   

            ! temp_vec = A * temp_vec_two
            call MatMult(mat, temp_vec_two, temp_vec, ierr)              

            ! temp_vec = temp_vec - 2 * Re(theta_i) * temp_vec_two
            call VecAXPY(temp_vec, &
                  -2 * real_roots(order), &
                  temp_vec_two, ierr)

            ! y = y + 1/(Re(theta_i)^2 + Imag(theta_i)^2) * temp_vec
            call VecAXPY(y, &
                     PFLARE_ONE/(real_roots(order)**2 + imag_roots(order)**2), &
                     temp_vec, ierr)

            ! Skip two evals
            order = order + 2

         end if
      end do

   end subroutine petsc_newton_residual

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine petsc_newton_block(mat_ctx, x_mat, y_mat, recip_diag, block_applied, &
                  shift_mat)

      ! Applies a gmres polynomial in the newton basis matrix-free as an inverse
      ! for a block of right hand sides, x_mat, ie the multiple rhs version of petsc_newton
      ! The roots are stored in real_roots, imag_roots in the input matshell
      ! Based on Loe 2021 Toward efficient polynomial preconditioning for GMRES
      ! This is Algorithm 3 in Loe
      ! The matvecs of petsc_newton become sparse matrix-dense matrix products (SpMM)
      ! y_mat = A x_mat

      ! If recip_diag is not null we are applying the diagonally scaled polynomial
      ! q(D^-1 A), with the mat passed in the *unscaled* A and recip_diag = D^-1.
      ! We do this rather than running the products on the D^-1 A matshell, as every
      ! product on a shell degrades to a column by column matvec. The caller must have
      ! already scaled the block of rhs, ie x_mat = D^-1 X
      ! Every product below is therefore scaled by D^-1 immediately after it is computed
      ! and before the result is used for anything else - that is exactly the arithmetic
      ! of the inner D^-1 A matshell, done blockwise

      ! Multi-shift: shift_mat is as in petsc_horner_block, every product
      ! A v becomes A v + shift_mat .* v and the scaling is per column

      ! block_applied comes back false (with y_mat untouched) if the block of rhs we've
      ! been given has no product with mat, so the caller can fall back to a column by
      ! column apply

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(mat_ctxtype), intent(inout)    :: mat_ctx
      type(tMat)                          :: x_mat
      type(tMat)                          :: y_mat
      type(tVec)                          :: recip_diag
      logical, intent(out)                :: block_applied
      type(tMat), optional                :: shift_mat

      ! Local
      PetscReal, dimension(:), pointer :: real_roots, imag_roots
      type(tMat) :: temp_mat, temp_mat_two, temp_mat_three
      integer :: i, nroots
      logical :: scaled
      PetscErrorCode :: ierr

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      block_applied = .FALSE.
      scaled = .NOT. PetscObjectIsNull(recip_diag)
      real_roots => mat_ctx%real_roots
      imag_roots => mat_ctx%imag_roots
      nroots = size(real_roots)

      temp_mat       = mat_ctx%mf_temp_mat(MF_MAT_TEMP)
      temp_mat_two   = mat_ctx%mf_temp_mat(MF_MAT_TEMP_TWO)
      temp_mat_three = mat_ctx%mf_temp_mat(MF_MAT_TEMP_THREE)

      ! If we have more than one root we have to do products as we iterate over
      ! the roots - make sure they are attached (they stay attached between
      ! applies, only the numeric phase runs below)
      ! This has to happen before we write any values into the temporaries, as the
      ! symbolic product may set them up
      if (nroots > 1) then
         call ensure_block_kernel_products(mat_ctx, MF_MAT_TEMP_THREE, block_applied)
         if (.NOT. block_applied) return
         block_applied = .FALSE.
      end if

      ! temp_mat = x_mat
      call MatCopy(x_mat, temp_mat, SAME_NONZERO_PATTERN, ierr)
      ! y_mat = 0
      call MatZeroEntries(y_mat, ierr)

      ! ~~~~~~~~~~~~
      ! Iterate over the i
      ! ~~~~~~~~~~~~
      i = 1
      do while (i .le. nroots - 1)

         ! If real this is easy
         if (imag_roots(i) == 0d0) then

            ! Skips zero eigenvalues - calculate_gmres_polynomial_roots_newton
            ! sets numerically zero roots to exactly zero (relative to ||H||)
            if (real_roots(i) == 0d0) then
               i = i + 1
               cycle
            end if

            ! y_mat = y_mat + theta_i * temp_mat
            call MatAXPY(y_mat, &
                     PFLARE_ONE/real_roots(i), &
                     temp_mat, SAME_NONZERO_PATTERN, ierr)

            ! temp_mat_two = A * temp_mat
            call MatProductNumeric(temp_mat_two, ierr)
            call shift_and_scale(temp_mat_two, temp_mat)

            ! temp_mat = temp_mat - theta_i * temp_mat_two
            call MatAXPY(temp_mat, &
                     PFLARE_MINUS_ONE/real_roots(i), &
                     temp_mat_two, SAME_NONZERO_PATTERN, ierr)

            i = i + 1

         ! If imaginary, then have to combine the e'val and its
         ! complex conjugate to keep the arithmetic real
         ! Relies on the complex conjugate being next to each other
         else

            ! A complex pair is never zero as its imaginary part is nonzero

            ! temp_mat_two = A * temp_mat
            call MatProductNumeric(temp_mat_two, ierr)
            call shift_and_scale(temp_mat_two, temp_mat)

            ! temp_mat_two = 2 * Re(theta_i) * temp_mat - temp_mat_two
            call MatScale(temp_mat_two, PFLARE_MINUS_ONE, ierr)
            call MatAXPY(temp_mat_two, &
                  PFLARE_TWO * real_roots(i), &
                  temp_mat, SAME_NONZERO_PATTERN, ierr)

            ! y_mat = y_mat + 1/(Re(theta_i)^2 + Imag(theta_i)^2) * temp_mat_two
            call MatAXPY(y_mat, &
                     PFLARE_ONE/(real_roots(i)**2 + imag_roots(i)**2), &
                     temp_mat_two, SAME_NONZERO_PATTERN, ierr)

            if (i .le. nroots - 2) then
               ! temp_mat_three = A * temp_mat_two
               call MatProductNumeric(temp_mat_three, ierr)
               call shift_and_scale(temp_mat_three, temp_mat_two)

               ! temp_mat = temp_mat - 1/(Re(theta_i)^2 + Imag(theta_i)^2) * temp_mat_three
               call MatAXPY(temp_mat, &
                        PFLARE_MINUS_ONE/(real_roots(i)**2 + imag_roots(i)**2), &
                        temp_mat_three, SAME_NONZERO_PATTERN, ierr)
            end if

            ! Skip two evals
            i = i + 2

         end if
      end do

      ! Final step if last root is real
      if (imag_roots(nroots) == 0d0) then

         ! Skips zero eigenvalues
         if (real_roots(nroots) /= 0d0) then

            ! y_mat = y_mat + theta_i * temp_mat
            call MatAXPY(y_mat, &
                     PFLARE_ONE/real_roots(nroots), &
                     temp_mat, SAME_NONZERO_PATTERN, ierr)
         end if
      end if

      block_applied = .TRUE.

   contains

      subroutine shift_and_scale(prod_mat, in_mat)

         ! Finishes an inner operator apply after the product prod_mat = A in_mat
         ! ie adds the multi-shift and does the diagonal scaling, if any

         type(tMat) :: prod_mat, in_mat

         if (present(shift_mat)) then
            if (scaled) then
               call mat_dense_shift_scale(mat_ctx%mat, prod_mat, shift_mat, in_mat, &
                        mat_ctx%mf_temp_vec(MF_VEC_DIAG))
            else
               call mat_dense_shift_scale(mat_ctx%mat, prod_mat, shift_mat, in_mat)
            end if
         else if (scaled) then
            call MatDiagonalScale(prod_mat, recip_diag, PETSC_NULL_VEC, ierr)
         end if

      end subroutine shift_and_scale

   end subroutine petsc_newton_block

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine shell_poly_block_apply(shell_mat, x_mat, y_mat, block_applied, shift_mat)

      ! Applies one of the matrix-free gmres polynomial inverses to a block of
      ! right hand sides, x_mat, ie the multiple rhs version of the matvecs
      ! petsc_matvec_poly_mf / petsc_matvec_right_scale_poly_mf and their newton equivalents
      ! The shell_mat passed in is the matshell built by build_gmres_polynomial_inverse
      ! (or its newton equivalent) and we dispatch on what its context contains

      ! block_applied comes back false (with y_mat untouched) whenever we can't do a
      ! block apply, and the caller must then apply column by column instead

      ! The polynomials with a right diagonal scaling store an inner matshell in
      ! mat_ctx%mat_scaled and the block kernels below deliberately bypass it - they do
      ! real products with the unscaled mat_ctx%mat and then apply the rest of the inner
      ! shell's arithmetic themselves (a product on a shell would degrade to a column by
      ! column matvec). That means the kernels have to be told which inner operator they
      ! are emulating - mat_ctx%neumann_inner picks I - D^-1 A (the Neumann polynomial,
      ! see Neumann_Poly.F90) rather than D^-1 A (the diagonally scaled gmres polynomials)
      ! Any new inner operator variant must add to that flag rather than reuse it,
      ! otherwise the bypass will silently give the wrong answer

      ! Multi-shift (see AIR_MultiShift.F90): with shift_mat present, column j is given
      ! the polynomial (with the same coefficients/roots) of A + diag(shift_mat(:,j))
      ! rather than of A. If the polynomial is diagonally scaled, D^-1 is replaced by the
      ! per column reciprocal of the shifted diagonal, 1 / (diag(A) + shift_mat(:,j))

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! Input
      type(tMat), intent(in)    :: shell_mat
      type(tMat)                :: x_mat
      type(tMat)                :: y_mat
      logical, intent(out)      :: block_applied
      type(tMat), optional      :: shift_mat

      ! Local
      PetscErrorCode :: ierr
      integer :: n_temps
      logical :: scaled
      type(mat_ctxtype), pointer :: mat_ctx => null()
      ! The block of rhs and the D^-1 we hand to the kernels
      ! kernel_recip is left null in the unscaled case
      type(tMat) :: kernel_x, temp_mat
      type(tVec) :: kernel_recip, temp_vec

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      block_applied = .FALSE.
      call MatShellGetContext(shell_mat, mat_ctx, ierr)

      ! Are we applying q(D^-1 A) D^-1 rather than just q(A)?
      temp_mat = mat_ctx%mat_scaled
      scaled = .NOT. PetscObjectIsNull(temp_mat)

      kernel_x = x_mat

      if (scaled) then

         ! Lazily build somewhere to store D^-1
         temp_vec = mat_ctx%mf_vec_diag_recip
         if (PetscObjectIsNull(temp_vec)) then
            call VecDuplicate(mat_ctx%mf_temp_vec(MF_VEC_DIAG), temp_vec, ierr)
            ! The new handle has to go back into the context, or we would create
            ! (and leak) a new vec on every apply
            mat_ctx%mf_vec_diag_recip = temp_vec
         end if
         ! We have to refresh the values every apply - the diagonal in MF_VEC_DIAG is
         ! updated in place whenever the matshell is reused with the same nonzero
         ! pattern, and there is no hook that would let us know that has happened
         call VecCopy(mat_ctx%mf_temp_vec(MF_VEC_DIAG), temp_vec, ierr)
         call VecReciprocal(temp_vec, ierr)
         kernel_recip = temp_vec
      end if

      ! ~~~~~~~~~~~~
      ! Dispatch on what sort of polynomial is in the context
      ! The newton basis needs three dense temporaries, the power/arnoldi/neumann
      ! basis two (the horner iteration ping-pongs between them)
      ! The Neumann polynomial has to be checked first, as it also has coefficients
      ! ~~~~~~~~~~~~
      if (mat_ctx%neumann_inner) then
         ! The Neumann polynomial is q(I - D^-1 A) D^-1 with coefficients of one and is
         ! always built with its inner matshell, so we should always have a scaled apply
         ! here - don't rely on that though, we can't emulate the inner operator without
         ! the diagonal
         if (.NOT. scaled) return
         if (.NOT. associated(mat_ctx%coefficients)) return
         n_temps = 2
      else if (associated(mat_ctx%real_roots)) then
         n_temps = 3
      else if (associated(mat_ctx%coefficients)) then
         n_temps = 2
      else
         ! Nothing we know how to apply blockwise
         return
      end if

      ! Make the dense temporaries, plus somewhere to put D^-1 X if we need it
      call ensure_block_temp_mats(mat_ctx, x_mat, n_temps, ierr, need_rhs=scaled)

      ! Do the right diagonal scaling on the whole block, ie MF_MAT_RHS = D^-1 X
      if (scaled) then
         call MatCopy(x_mat, mat_ctx%mf_temp_mat(MF_MAT_RHS), SAME_NONZERO_PATTERN, ierr)
         if (present(shift_mat)) then
            call mat_dense_shift_scale(mat_ctx%mat, mat_ctx%mf_temp_mat(MF_MAT_RHS), shift_mat, &
                     diag_vec=mat_ctx%mf_temp_vec(MF_VEC_DIAG))
         else
            call MatDiagonalScale(mat_ctx%mf_temp_mat(MF_MAT_RHS), kernel_recip, PETSC_NULL_VEC, ierr)
         end if
         kernel_x = mat_ctx%mf_temp_mat(MF_MAT_RHS)
      end if

      ! The optional shift_mat is passed straight through - an absent
      ! optional argument stays absent in the callee
      if (mat_ctx%neumann_inner) then

         ! Neumann polynomial - horner with an inner operator of I - D^-1 A
         call petsc_horner_block(mat_ctx, kernel_x, y_mat, kernel_recip, &
                  .TRUE., block_applied, shift_mat)

      else if (associated(mat_ctx%real_roots)) then

         ! Newton basis
         call petsc_newton_block(mat_ctx, kernel_x, y_mat, kernel_recip, block_applied, &
                  shift_mat)

      else

         ! Power/arnoldi basis
         call petsc_horner_block(mat_ctx, kernel_x, y_mat, kernel_recip, &
                  .FALSE., block_applied, shift_mat)

      end if

   end subroutine shell_poly_block_apply

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine mat_dense_shift_scale(op_mat, y_mat, s_mat, x_mat, diag_vec)

      ! The per column diagonal shift of a multi-shift block apply, in one pass:
      !    y_mat = y_mat + s_mat .* x_mat                if x_mat is present
      !    y_mat(i,j) = y_mat(i,j) / (diag(i) + s(i,j))  if diag_vec is present
      ! ie after y = A x this gives (A + diag(s_j)) x_j, and then the diagonal scaling by
      ! the reciprocal of the shifted diagonal, without storing that reciprocal
      ! op_mat is the operator the blocks belong to, it decides if we run with kokkos

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~
      type(tMat), intent(in)     :: op_mat
      type(tMat)                 :: y_mat, s_mat
      type(tMat), optional       :: x_mat
      type(tVec), optional       :: diag_vec

#if defined(PETSC_HAVE_KOKKOS)
      PetscErrorCode :: ierr
      MatType :: mat_type
      integer(c_long_long) :: y_arr, s_arr, x_arr, d_arr
      integer(c_int) :: done_int
      integer :: errorcode
      type(tMat) :: y_cpu
      PetscReal :: normy, norm_ref
#endif
      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

#if defined(PETSC_HAVE_KOKKOS)
      call MatGetType(op_mat, mat_type, ierr)
      if (mat_type == MATMPIAIJKOKKOS .OR. mat_type == MATSEQAIJKOKKOS .OR. &
            mat_type == MATAIJKOKKOS) then

         if (kokkos_debug()) call MatDuplicate(y_mat, MAT_COPY_VALUES, y_cpu, ierr)

         y_arr = y_mat%v
         s_arr = s_mat%v
         x_arr = 0
         if (present(x_mat)) x_arr = x_mat%v
         d_arr = 0
         if (present(diag_vec)) d_arr = diag_vec%v
         call mat_dense_shift_scale_kokkos(y_arr, x_arr, s_arr, d_arr, done_int)
         ! A block in host memory the device can't access
         if (done_int == 0) call mat_dense_shift_scale_cpu(y_mat, s_mat, x_mat, diag_vec)

         if (kokkos_debug()) then
            call mat_dense_shift_scale_cpu(y_cpu, s_mat, x_mat, diag_vec)
            call MatNorm(y_cpu, NORM_FROBENIUS, norm_ref, ierr)
            call MatAXPY(y_cpu, PFLARE_MINUS_ONE, y_mat, SAME_NONZERO_PATTERN, ierr)
            call MatNorm(y_cpu, NORM_FROBENIUS, normy, ierr)
            if (normy > PFLARE_TOL_MATFREE_13 * max(norm_ref, PFLARE_ONE)) then
               print *, "Kokkos and CPU versions of mat_dense_shift_scale do not match"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            call MatDestroy(y_cpu, ierr)
         end if
         return
      end if
#endif

      call mat_dense_shift_scale_cpu(y_mat, s_mat, x_mat, diag_vec)

   end subroutine mat_dense_shift_scale

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine mat_dense_shift_scale_cpu(y_mat, s_mat, x_mat, diag_vec)

      ! The cpu version of mat_dense_shift_scale

      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~
      type(tMat)                 :: y_mat, s_mat
      type(tMat), optional       :: x_mat
      type(tVec), optional       :: diag_vec

      PetscErrorCode :: ierr
      PetscInt :: local_rows, local_cols, j_loc
      PetscScalar, pointer :: y_array(:,:), s_array(:,:), x_array(:,:)
      PetscScalar, pointer :: d_array(:)
      ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~

      ! With no local rows petsc hands back an unassociated pointer
      call MatGetLocalSize(y_mat, local_rows, local_cols, ierr)
      if (local_rows == 0) return

      ! The petsc fortran interface only hands back a dense array when the leading
      ! dimension matches the number of local rows
      call MatDenseGetArray(y_mat, y_array, ierr)
      call MatDenseGetArrayRead(s_mat, s_array, ierr)
      if (present(x_mat)) then
         call MatDenseGetArrayRead(x_mat, x_array, ierr)
         y_array = y_array + s_array * x_array
         call MatDenseRestoreArrayRead(x_mat, x_array, ierr)
      end if
      if (present(diag_vec)) then
         call VecGetArrayRead(diag_vec, d_array, ierr)
         do j_loc = 1, size(y_array, 2)
            y_array(:, j_loc) = y_array(:, j_loc) / (d_array + s_array(:, j_loc))
         end do
         call VecRestoreArrayRead(diag_vec, d_array, ierr)
      end if
      call MatDenseRestoreArrayRead(s_mat, s_array, ierr)
      call MatDenseRestoreArray(y_mat, y_array, ierr)

   end subroutine mat_dense_shift_scale_cpu

end module gmres_poly_apply
