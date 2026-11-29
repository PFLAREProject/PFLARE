module approx_inverse_setup

   use petscmat
   use tsqr, only: tsqr_buffers
   use pflare_parameters, only: &
         PFLAREINV_POWER, PFLAREINV_ARNOLDI, PFLAREINV_NEWTON, PFLAREINV_NEWTON_NO_EXTRA, &
         PFLAREINV_NEWTON_ADAPTIVE, PFLAREINV_NEWTON_COMPOSITE, &
         PFLAREINV_NEUMANN, PFLAREINV_WJACOBI, PFLAREINV_JACOBI, PFLAREINV_L1JACOBI, &
         PFLAREINV_SAI, PFLAREINV_ISAI, AIR_Z_PRODUCT, &
         MF_VEC_DIAG, MF_VEC_TEMP, MF_VEC_RHS, MF_VEC_TEMP_TWO, MF_VEC_TEMP_THREE
   use gmres_poly, only: &
         start_gmres_polynomial_coefficients_power, &
         calculate_gmres_polynomial_coefficients_arnoldi, &
         build_gmres_polynomial_inverse
   use gmres_poly_apply, only: petsc_matvec_da_poly_mf, destroy_transpose_mat, &
         petsc_matvec_poly_newton_mf, petsc_matvec_poly_transpose_mf, &
         petsc_matvec_composite_mf, petsc_matvec_composite_transpose_mf
   use c_petsc_interfaces, only: pflare_composite_op_create_c, pflare_composite_op_set_mats_c, &
         pflare_composite_op_destroy_c
   use gmres_poly_newton, only: &
         build_gmres_polynomial_newton_inverse, &
         calculate_gmres_polynomial_roots_newton, &
         NEWTON_ROOTS_NONE, NEWTON_ROOTS_POF, NEWTON_ROOTS_ADAPTIVE
   use neumann_poly, only: calculate_and_build_neumann_polynomial_inverse
   use weighted_jacobi, only: calculate_and_build_weighted_jacobi_inverse
   use sai_z, only: calculate_and_build_sai
   use repartition, only: MatMPICreateNonemptySubcomm
   use petsc_helper, only: destroy_matrix_reuse, mat_create_vec_device, is_raw_shell
   use matshell_data_type, only: mat_ctxtype

#include "petsc/finclude/petscmat.h"
      
   implicit none
   public

   contains

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine calculate_and_build_approximate_inverse(matrix, inverse_type, &
                  poly_order, inverse_sparsity_order, &
                  matrix_free, diag_scale_polys, subcomm, &
                  inv_matrix, coefficients, arnoldi_block_size, composite_outer_order)

      ! Builds an approximate inverse
      ! inverse_type:
      ! PFLAREINV_POWER - GMRES polynomial with the power basis 
      ! PFLAREINV_ARNOLDI - GMRES polynomial with the arnoldi basis 
      ! PFLAREINV_NEWTON - GMRES polynomial with the newton basis with extra roots for stability - can only be used matrix-free atm      
      ! PFLAREINV_NEWTON_NO_EXTRA - GMRES polynomial with the newton basis with no extra roots - can only be used matrix-free atm      
      ! PFLAREINV_NEWTON_ADAPTIVE - GMRES polynomial with the newton basis, with the degree and the extra roots chosen adaptively
      ! PFLAREINV_NEWTON_COMPOSITE - Two-level composite of adaptive newton polynomials, q1(A) q2(A q1(A)), with q1
      !   of order poly_order and q2 of order composite_outer_order - can only be used matrix-free
      ! PFLAREINV_NEUMANN - Neumann polynomial
      ! PFLAREINV_SAI - SAI
      ! PFLAREINV_ISAI - Incomplete SAI (ie a restricted additive schwartz)
      ! PFLAREINV_WJACOBI - Weighted Jacobi with weight 4 / ( 3 * || D^(-1/2) * A * D^(-1/2) ||_inf )
      ! PFLAREINV_JACOBI - Unweighted Jacobi
      ! PFLAREINV_L1JACOBI - l1 Jacobi with inverse sign(a_ii) / sum_j |a_ij|
      ! composite_outer_order (optional) - the order of the outer polynomial of the composite type
      ! arnoldi_block_size (optional) - for the Newton basis types, the number of Krylov vectors the
      !   Arnoldi builds at a time (an s-step Arnoldi); zero or absent is the ordinary Arnoldi
      ! This is just a wrapper around the start and finish routines below
      ! No opportunity to put work between the async comms
      ! If you want to do that, you will have to call the individual routines
      !
      ! Optional coefficients argument:
      !   - If present and associated on entry: the existing coefficients are reused and
      !     start_approximate_inverse is skipped entirely. buffers is set up manually
      !     (subcomm=.FALSE., buffers%matrix = matrix with ref incremented) so that
      !     finish_approximate_inverse can clean up normally. For a matrix-free inverse
      !     the matshell takes (and owns) a copy, the caller keeps ownership of theirs.
      !   - If present but not associated on entry: fresh coefficients are computed, a
      !     heap allocation is made, and on return the pointer is associated with that
      !     allocation. For matrix-free the matshell owns that allocation and frees it
      !     in reset_inverse_mat, so the caller must take a copy rather than keep the
      !     pointer (the C binding does); otherwise the caller takes ownership of it.
      !   - If absent: existing behaviour. The matshell takes ownership of heap-allocated
      !     coefficients (matrix-free case) or stack storage is used (assembled case).
      !   - Non-polynomial inverse types (SAI, ISAI, WJACOBI, JACOBI, L1JACOBI) have no coefficients:
      !     supplied coefficients are ignored and none are allocated or returned, so
      !     coefficients is left unassociated if it was not associated on entry.

      ! ~~~~~~
      type(tMat), intent(in)                                        :: matrix
      integer, intent(in)                                           :: inverse_type, poly_order
      integer, intent(in)                                           :: inverse_sparsity_order
      logical, intent(in)                                           :: matrix_free, diag_scale_polys, subcomm
      type(tMat), intent(inout)                                     :: inv_matrix
      ! This pointer must be declared contiguous, as we require coefficients
      ! to be contiguous in build_gmres_polynomial_newton_inverse as 
      ! we muck about with the rank and if this pointer is not declared
      ! contiguous it creates a temporary copy which then disappears and
      ! we segfault when trying to apply mf
      PetscReal, dimension(:, :), contiguous, pointer, optional, intent(inout) :: coefficients
      integer, intent(in), optional                                 :: arnoldi_block_size, composite_outer_order

      type(tsqr_buffers)                           :: buffers
      PetscReal, dimension(:, :), contiguous, pointer   :: work_coefficients
      PetscReal, dimension(poly_order + 1, 1), target   :: coefficients_stack
      type(mat_ctxtype), pointer :: mat_ctx => null()
      PetscErrorCode :: ierr
      type(tMat) :: reuse_mat, inv_matrix_temp
      type(tMat), dimension(:), pointer :: reuse_submatrices => null()
      logical :: heap_allocated, coefficients_supplied, poly_type, matrix_free_shell
      integer :: poly_order_eff, inverse_sparsity_order_eff
      PetscInt :: global_rows, global_cols

      ! ~~~~~~  

      ! Only the polynomial types have coefficients. The other types (SAI, ISAI, WJACOBI, JACOBI, L1JACOBI)
      ! don't allocate, return or take ownership of any
      poly_type = inverse_type_is_polynomial(inverse_type)
      ! Only the polynomial types build a matshell when applied matrix-free
      ! The other types (e.g., Jacobi) ignore matrix_free and are always assembled
      ! so we must not touch a matshell context for them
      matrix_free_shell = matrix_free .AND. poly_type

      ! For matrices with size smaller than the subspace size (ie polynomial order + 1)
      ! the gmres polynomials can only go up to the matrix size (at which point they are 
      ! (close to) an exact solver), so clamp the order like setup_gmres_poly_data does for PCAIR
      ! Also make sure we aren't trying to take sparsity bigger than the clamped order
      poly_order_eff = poly_order
      inverse_sparsity_order_eff = inverse_sparsity_order
      ! The Neumann polynomial doesn't build a Krylov subspace so doesn't need clamping
      if (poly_type .AND. inverse_type /= PFLAREINV_NEUMANN) then
         call MatGetSize(matrix, global_rows, global_cols, ierr)
         if (poly_order_eff + 1 > global_rows) then
            poly_order_eff = int(global_rows - 1)
         end if
         if (inverse_sparsity_order_eff > poly_order_eff) then
            inverse_sparsity_order_eff = poly_order_eff
         end if
      end if

      ! This is diabolical - In petsc 3.22, they changed the way to test for 
      ! a null matrix in fortran
      ! Fortran variables are initialized such that they are not PETSC_NULL_MAT
      ! but such that PetscObjectIsNull returns true
      ! Unfortunately, we call this routine from C
      ! I can't seem to find a way to have the C matrix not be PETSC_NULL_MAT
      ! the first time into this routine - I've tried different ways of setting 
      ! the matrix to null in C (or not setting it at all)
      ! If it is PETSC_NULL_MAT then this triggers a null pointer check 
      ! in the mat creation routines  
      ! So we test here if we were given a null matrix
      ! If we weren't, then we copy the pointer to matrix we were given
      ! If we were, then inv_matrix_temp will be null, but in the Fortran way
      ! We then copy the pointer of inv_matrix_temp back into inv_matrix after we're done
      if (inv_matrix /= PETSC_NULL_MAT) then
         inv_matrix_temp = inv_matrix
      end if

      ! The inverse is always returned on the same comm as the input matrix
      ! but some methods benefit from having their intermediate calculations 
      ! done on a subcomm
      buffers%subcomm = subcomm
      ! Don't do any overlapping of comms, if you want that call the start/finish yourself   

      ! Careful not to write present(coefficients) .AND. associated(coefficients)
      ! in one expression - fortran does not short-circuit, so associated() can be
      ! evaluated on an absent optional and segfault
      coefficients_supplied = .FALSE.
      if (present(coefficients)) then
         if (associated(coefficients)) coefficients_supplied = .TRUE.
      end if

      if (coefficients_supplied) then

         ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
         ! Reuse path: valid coefficients supplied by the caller;
         ! skip start_approximate_inverse entirely to avoid calling
         ! PetscObjectReference on a potential null matrix.
         ! Replicate the non-subcomm setup that start_approximate_inverse
         ! would have done so that finish_approximate_inverse can clean up normally.
         ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
         ! A matshell points at its coefficients for as long as it lives, but the
         ! caller is free to replace theirs before the next setup (e.g.,
         ! PCPFLAREINVSetPolyCoeffs frees the stored ones), so give the matshell a
         ! copy of its own, just like it has in the fresh path below
         ! The builders free any coefficients the matshell already owns
         if (matrix_free_shell) then
            allocate(work_coefficients(size(coefficients, 1), size(coefficients, 2)))
            work_coefficients = coefficients
         else
            work_coefficients => coefficients
         end if
         buffers%on_subcomm = .FALSE.
         buffers%matrix     = matrix
         call PetscObjectReference(matrix, ierr)
         call finish_approximate_inverse(matrix, inverse_type, &
                     poly_order_eff, inverse_sparsity_order_eff, &
                     buffers, work_coefficients, &
                     matrix_free, diag_scale_polys, &
                     reuse_mat, reuse_submatrices, inv_matrix_temp)
         ! The matshell owns its copy and frees it in reset_inverse_mat
         if (matrix_free_shell) then
            call MatShellGetContext(inv_matrix_temp, mat_ctx, ierr)
            mat_ctx%own_coefficients = .TRUE.
            ! The caller's coefficients are always the ones the inverse applies
            ! (the Neumann polynomial sets its own to one)
            coefficients = work_coefficients
         end if

      else

         ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
         ! Fresh computation path
         ! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
         ! Heap-allocate when: matrix-free (matshell will hold the pointer),
         ! coefficients are being returned to the caller, or Newton basis (2 columns).
         ! Otherwise, stack storage suffices (unless the order has been clamped,
         ! as the stack storage is sized with the unclamped order). Non-polynomial types
         ! never touch the coefficients, so they just get the (unused) stack storage.
         heap_allocated = poly_type .AND. (matrix_free .OR. poly_order_eff /= poly_order .OR. &
                          (present(coefficients) .AND. .NOT. coefficients_supplied) .OR. &
                          inverse_type == PFLAREINV_NEWTON .OR. inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
                          inverse_type == PFLAREINV_NEWTON_ADAPTIVE .OR. inverse_type == PFLAREINV_NEWTON_COMPOSITE)
         if (heap_allocated) then
            if (inverse_type == PFLAREINV_NEWTON_COMPOSITE) then
               ! The roots of the two polynomials, real and imaginary parts of each
               allocate(work_coefficients(poly_order_eff + 1, 4))
            else if (inverse_type == PFLAREINV_NEWTON .OR. inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
            inverse_type == PFLAREINV_NEWTON_ADAPTIVE) then
               ! Newton basis needs storage for real and imaginary roots
               allocate(work_coefficients(poly_order_eff + 1, 2))
            else
               allocate(work_coefficients(poly_order_eff + 1, 1))
            end if
         else
            work_coefficients => coefficients_stack
         end if

         ! Start the calculation
         call start_approximate_inverse(matrix, inverse_type, &
                     poly_order_eff, diag_scale_polys, &
                     buffers, work_coefficients, arnoldi_block_size, composite_outer_order)
         ! Finish it
         call finish_approximate_inverse(matrix, inverse_type, &
                     poly_order_eff, inverse_sparsity_order_eff, &
                     buffers, work_coefficients, &
                     matrix_free, diag_scale_polys, &
                     reuse_mat, reuse_submatrices, inv_matrix_temp)

         if (.NOT. poly_type) then
            ! No coefficients to return; leave coefficients unassociated
         else if (matrix_free_shell) then
            call MatShellGetContext(inv_matrix_temp, mat_ctx, ierr)
            ! The matshell always owns its coefficients and frees them via deallocate
            ! in reset_inverse_mat. When present(coefficients), the C binding is
            ! responsible for making its own C-malloc copy before this pointer is freed.
            mat_ctx%own_coefficients = .TRUE.
            if (present(coefficients)) coefficients => work_coefficients
         else if (present(coefficients)) then
            ! Return heap-allocated coefficients to caller
            coefficients => work_coefficients
         else if (heap_allocated) then
            ! Heap-allocated (Newton assembled path) but not needed further: free
            deallocate(work_coefficients)
         end if

      end if

      if (.NOT. PetscObjectIsNull(reuse_mat)) then
         call destroy_matrix_reuse(reuse_mat, reuse_submatrices)
      end if

      ! Copy the pointer - see comment above about petsc 3.22
      inv_matrix = inv_matrix_temp

   end subroutine calculate_and_build_approximate_inverse    

! -------------------------------------------------------------------------------------------------------------------------------

   pure logical function inverse_type_is_polynomial(inverse_type)

      ! Returns true if the inverse type is a polynomial, ie one that has coefficients
      ! and builds a matshell when applied matrix-free. The other types (SAI, ISAI,
      ! WJACOBI, JACOBI, L1JACOBI) have no coefficients and are always assembled
      ! Also called from C through inverse_type_is_polynomial_c

      ! ~~~~~~
      integer, intent(in) :: inverse_type
      ! ~~~~~~

      inverse_type_is_polynomial = inverse_type == PFLAREINV_POWER .OR. &
                                   inverse_type == PFLAREINV_ARNOLDI .OR. &
                                   inverse_type == PFLAREINV_NEWTON .OR. &
                                   inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
                                   inverse_type == PFLAREINV_NEWTON_ADAPTIVE .OR. &
                                   inverse_type == PFLAREINV_NEWTON_COMPOSITE .OR. &
                                   inverse_type == PFLAREINV_NEUMANN

   end function inverse_type_is_polynomial

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine start_approximate_inverse(matrix, inverse_type, poly_order, diag_scale_polys, &
                  buffers, coefficients, arnoldi_block_size, composite_outer_order)

      ! Starts the assembly of an approximate inverse
      ! We have different types of inverses we can use
      ! Have to call finish_approximate_inverse before it can be used
      ! arnoldi_block_size (optional) is the block size of the s-step Arnoldi of the Newton
      ! basis types, with zero or absent the ordinary Arnoldi
      ! composite_outer_order (optional) is the order of the outer polynomial of the composite type

      ! ~~~~~~
      type(tMat), intent(in)                             :: matrix
      integer, intent(in)                                :: inverse_type, poly_order
      logical, intent(in)                                :: diag_scale_polys
      type(tsqr_buffers), intent(inout)                  :: buffers 
      PetscReal, dimension(:, :), pointer, intent(inout) :: coefficients
      integer, intent(in), optional                      :: arnoldi_block_size, composite_outer_order

      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX, MPI_COMM_BUFFERS_MATRIX
      VecType :: vtype
      PetscInt :: local_rows, local_cols, global_rows, global_cols
      integer :: errorcode, n_roots, n_cols
      type(mat_ctxtype), pointer :: mat_ctx_da=>null()
      ! ~~~~~~    

      if (buffers%subcomm .AND. inverse_type == PFLAREINV_POWER) then
         print *, "There is no reason to use a subcomm with the power basis, turn off subcomm"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)         
      end if

      if (buffers%subcomm .AND. &
            (inverse_type == PFLAREINV_ARNOLDI .OR. &
            inverse_type == PFLAREINV_NEWTON .OR. &
            inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
            inverse_type == PFLAREINV_NEWTON_ADAPTIVE .OR. &
            inverse_type == PFLAREINV_NEWTON_COMPOSITE)) then

         ! Create a version of matrix on a subcomm and store it in buffers%matrix
         ! If all ranks have entries, then this just returns a pointer to the original 
         ! matrix (ie buffers%matrix = matrix) with the reference counter incremented
         ! If not, then a copy is taken on a subcomm with ranks that have entries
         ! That is the matrix we use to start our polynomial coefficient calculation
         ! But *importantly* the inverse matrix we create is always on MPI_COMM_WORLD
         ! I did try building a mg hierarchy that progressively moved onto smaller 
         ! subcomms with processor agglomeration, but it ended up expensive
         ! This way, only the reductions done in the coefficient calculation happen on 
         ! the subcomm
         ! On any rank that isn't part of this subcomm, we then need to comm the coefficients 
         ! to those ranks, as petsc in debug mode checks that matscale (and mataxpy) all use
         ! the same coefficient, even if the matrix doesn't have any rows and hence wouldn't use them    
         call MatMPICreateNonemptySubcomm(matrix, buffers%on_subcomm, buffers%matrix)     
      else

         buffers%matrix = matrix
         ! Increase the reference counter
         call PetscObjectReference(matrix, ierr)          
      end if     

      ! ~~~~~~~~~~~~~~~
      ! ~~~~~~~~~~~~~~~

      ! If we're on the subcomm, we don't need to do anything
      if (.NOT. PetscObjectIsNull(buffers%matrix)) then

         ! Have to dynamically allocate this
         allocate(mat_ctx_da)
         mat_ctx_da%mat_scaled = buffers%matrix           

         ! If we want to diagonally scale (ie apply Jacobi preconditioned gmres polynomial)
         if ((inverse_type == PFLAREINV_POWER .OR. &
             inverse_type == PFLAREINV_ARNOLDI .OR. &
             inverse_type == PFLAREINV_NEWTON .OR. &
             inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
             inverse_type == PFLAREINV_NEWTON_ADAPTIVE) .AND. &
             diag_scale_polys) then             

            ! ~~~~~~~~~~~~~
            ! Now we allocate a new matshell that applies a diagonally scaled version of 
            ! the matrix to compute the coefficients
            ! ~~~~~~~~~~~~~       
            ! Get the comm on the buffers matrix (which may be a subcomm)
            call PetscObjectGetComm(buffers%matrix, MPI_COMM_BUFFERS_MATRIX, ierr)                
      
            ! Get the sizes
            call MatGetLocalSize(buffers%matrix, local_rows, local_cols, ierr)
            call MatGetSize(buffers%matrix, global_rows, global_cols, ierr)                
            
            ! Create the matshell
            call MatCreateShell(MPI_COMM_BUFFERS_MATRIX, local_rows, local_cols, global_rows, global_cols, &
                        mat_ctx_da, mat_ctx_da%mat_scaled, ierr)
            ! The subroutine petsc_matvec_da_poly_mf applies D^-1 A
            call MatShellSetOperation(mat_ctx_da%mat_scaled, &
                        MATOP_MULT, petsc_matvec_da_poly_mf, ierr)

            call MatAssemblyBegin(mat_ctx_da%mat_scaled, MAT_FINAL_ASSEMBLY, ierr)
            call MatAssemblyEnd(mat_ctx_da%mat_scaled, MAT_FINAL_ASSEMBLY, ierr)   
            ! Have to make sure to set the type of vectors the shell creates
            call MatGetVecType(buffers%matrix, vtype, ierr)
            call MatShellSetVecType(mat_ctx_da%mat_scaled, vtype, ierr)
            
            ! Create temporary vector we use during horner
            ! Make sure to use matrix here to get the right type (as the shell doesn't know about gpus)            
            call mat_create_vec_device(buffers%matrix, .TRUE., mat_ctx_da%mf_temp_vec(MF_VEC_DIAG))
            ! Get the diagonal
            call MatGetDiagonal(buffers%matrix, mat_ctx_da%mf_temp_vec(MF_VEC_DIAG), ierr)    
            ! This is the matrix whose inverse we are applying (just copying the pointer here)
            mat_ctx_da%mat = buffers%matrix

         end if

         ! ~~~~~~~~~
         ! mat_ctx_da%mat_scaled now contains a shell that just does D^-1 A
         ! We compute the coefficients with that and then finish_approximate_inverse builds
         ! whatever matrix it needs to compute the appropriate inverse with those coeffs
         ! ~~~~~~~~~

         ! Gmres poylnomial with power basis
         if (inverse_type == PFLAREINV_POWER) then

            ! Only does one reduction in parallel
            ! Want to start the coefficient calculation asap, as we have a non-blocking
            ! all reduce in it
            call start_gmres_polynomial_coefficients_power(mat_ctx_da%mat_scaled, poly_order, &
                  buffers, coefficients(:, 1))         

         ! Gmres polynomial with arnoldi basis
         else if (inverse_type == PFLAREINV_ARNOLDI) then

            ! Does lots of reductions in parallel
            call calculate_gmres_polynomial_coefficients_arnoldi(mat_ctx_da%mat_scaled, poly_order, coefficients(:, 1))

         ! Gmres polynomial with Newton basis with extra added roots for stability - Can only use matrix-free
         else if (inverse_type == PFLAREINV_NEWTON) then

            ! Does lots of reductions in parallel
            call calculate_gmres_polynomial_roots_newton(mat_ctx_da%mat_scaled, poly_order, NEWTON_ROOTS_POF, coefficients, &
                     arnoldi_block_size)

         ! Gmres polynomial with Newton basis without extra added roots - Can only use matrix-free
         else if (inverse_type == PFLAREINV_NEWTON_NO_EXTRA) then

            ! Does lots of reductions in parallel
            call calculate_gmres_polynomial_roots_newton(mat_ctx_da%mat_scaled, poly_order, NEWTON_ROOTS_NONE, coefficients, &
                     arnoldi_block_size)

         ! Gmres polynomial with Newton basis, with the degree and the extra roots chosen adaptively
         else if (inverse_type == PFLAREINV_NEWTON_ADAPTIVE) then

            ! Does lots of reductions in parallel
            call calculate_gmres_polynomial_roots_newton(mat_ctx_da%mat_scaled, poly_order, NEWTON_ROOTS_ADAPTIVE, coefficients, &
                     arnoldi_block_size)

         ! Two-level composite of adaptive newton polynomials - Can only use matrix-free
         else if (inverse_type == PFLAREINV_NEWTON_COMPOSITE) then

            if (diag_scale_polys) then
               print *, "The newton_composite inverse type cannot be diagonally scaled"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if
            if (.NOT. present(composite_outer_order)) then
               print *, "The newton_composite inverse type needs the order of its outer polynomial"
               call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
            end if

            ! Does lots of reductions in parallel, for each of the two polynomials
            call calculate_gmres_polynomial_roots_composite(mat_ctx_da%mat_scaled, poly_order, composite_outer_order, &
                     coefficients, arnoldi_block_size)
         end if

         ! Destroy the shell matrix
         if ((inverse_type == PFLAREINV_POWER .OR. &
             inverse_type == PFLAREINV_ARNOLDI .OR. &
             inverse_type == PFLAREINV_NEWTON .OR. &
             inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
             inverse_type == PFLAREINV_NEWTON_ADAPTIVE) .AND. &
             diag_scale_polys) then

            call VecDestroy(mat_ctx_da%mf_temp_vec(MF_VEC_DIAG), ierr)             
            call MatDestroy(mat_ctx_da%mat_scaled, ierr)
         end if
         deallocate(mat_ctx_da)           
      end if

      ! If we ended up on a subcomm, we need to comm the coefficients back to 
      ! MPI_COMM_MATRIX
      ! Both the arnoldi and newton basis have already finished their comms, so we can start an 
      ! all reduce here and conclude it in finish_approximate_inverse
      ! The power basis however does not yet have its coefficients finished, so we have to do all the 
      ! comms in finish (although it doesn't really make sense to move onto a subcomm for the power basis
      ! given it only does one reduction on MPI_COMM_MATRIX anyway)
      ! Gmres polynomial with arnoldi basis
      if (buffers%on_subcomm) then

         ! Get the comm
         call PetscObjectGetComm(matrix, MPI_COMM_MATRIX, ierr)       
         buffers%request = MPI_REQUEST_NULL

         if (inverse_type == PFLAREINV_ARNOLDI) then

            ! We know rank 0 will always have the coefficients, just broadcast them to everyone on MPI_COMM_MATRIX
            ! Some of the ranks on MPI_COMM_MATRIX will already have the coefficients, but I'm not going 
            ! to bother creating an intercommunicator to send the coefficients from any rank on the comm of buffers%matrix
            ! to the comm of ranks which aren't in MPI_COMM_MATRIX but are in buffers%matrix
            call MPI_Ibcast(coefficients, size(coefficients, 1), MPIU_REAL, 0, &
                     MPI_COMM_MATRIX, buffers%request, errorcode)

         ! Gmres polynomial with Newton basis - Can only use matrix-free
         else if (inverse_type == PFLAREINV_NEWTON .OR. inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
         inverse_type == PFLAREINV_NEWTON_ADAPTIVE .OR. inverse_type == PFLAREINV_NEWTON_COMPOSITE) then

            ! The ranks on the subcomm may have resized coefficients to hold extra roots
            ! so the ranks not on the subcomm need to match that size before the broadcast
            ! The composite has four columns, the roots of its inner then its outer polynomial
            n_roots = size(coefficients, 1)
            n_cols  = size(coefficients, 2)
            call MPI_Bcast(n_roots, 1, MPI_INTEGER, 0, MPI_COMM_MATRIX, errorcode)
            if (n_roots /= size(coefficients, 1)) then
               deallocate(coefficients)
               allocate(coefficients(n_roots, n_cols))
            end if

            ! Have to broadcast the 2D real and imaginary roots
            call MPI_Ibcast(coefficients, size(coefficients, 1) * size(coefficients, 2), MPIU_REAL, 0, &
                     MPI_COMM_MATRIX, buffers%request, errorcode)
         end if
      end if  

   end subroutine start_approximate_inverse

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine finish_approximate_inverse(matrix, inverse_type, &
                  poly_order, inverse_sparsity_order, &
                  buffers, coefficients, &
                  matrix_free, diag_scale_polys, reuse_mat, reuse_submatrices, inv_matrix)

      ! Finish the assembly of an approximate inverse

      ! ~~~~~~
      type(tMat), intent(in)                            :: matrix
      integer, intent(in)                               :: inverse_type, poly_order
      integer, intent(in)                               :: inverse_sparsity_order
      type(tsqr_buffers), intent(inout)                 :: buffers      
      PetscReal, dimension(:, :), pointer, contiguous, intent(inout) :: coefficients
      logical, intent(in)                               :: matrix_free, diag_scale_polys
      type(tMat), intent(inout)                         :: reuse_mat, inv_matrix
      type(tMat), dimension(:), pointer, intent(inout)  :: reuse_submatrices

      logical :: incomplete
      PetscErrorCode :: ierr
      integer :: errorcode
#if defined(PETSC_USE_MPI_F08)
      MPIU_Status :: status
#else
      MPIU_Status, dimension(MPI_STATUS_SIZE) :: status
#endif

      ! ~~~~~~    

      ! ~~~~~~~~~~~~
      ! For any calculations started in start_approximate_inverse that happen on 
      ! a subcomm, we need to finish the broadcasts
      ! ~~~~~~~~~~~~
      if (buffers%on_subcomm .AND. buffers%request /= MPI_REQUEST_NULL) then

         ! Finish the non-blocking comms
         call mpi_wait(buffers%request, &
                        status, errorcode)
            
         if (errorcode /= MPI_SUCCESS) then
            print *, "mpi_wait failed"
            call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)         
         end if    
         buffers%request = MPI_REQUEST_NULL           
      end if

      ! ~~~~~~~~~~~~

      ! Gmres poylnomial with power or arnoldi basis
      if (inverse_type == PFLAREINV_POWER .OR. inverse_type == PFLAREINV_ARNOLDI) then

         call build_gmres_polynomial_inverse(matrix, poly_order, &
                  buffers, coefficients(:, 1), &
                  inverse_sparsity_order, matrix_free, diag_scale_polys, &
                  reuse_mat, reuse_submatrices, inv_matrix)  

      ! Gmres polynomial with newton basis
      else if (inverse_type == PFLAREINV_NEWTON .OR. inverse_type == PFLAREINV_NEWTON_NO_EXTRA .OR. &
      inverse_type == PFLAREINV_NEWTON_ADAPTIVE) then

         call build_gmres_polynomial_newton_inverse(matrix, poly_order, &
                           coefficients, &
                           inverse_sparsity_order, matrix_free, diag_scale_polys, reuse_mat, reuse_submatrices, &
                           inv_matrix)         

      ! Two-level composite of adaptive newton polynomials
      else if (inverse_type == PFLAREINV_NEWTON_COMPOSITE) then

         call build_gmres_polynomial_composite_inverse(matrix, coefficients, &
                           matrix_free, diag_scale_polys, inv_matrix)

      ! Neumann polynomial
      else if (inverse_type == PFLAREINV_NEUMANN) then

         coefficients = 1d0
         call calculate_and_build_neumann_polynomial_inverse(matrix, poly_order, &
                     buffers, coefficients(:, 1), inverse_sparsity_order, matrix_free, &
                     reuse_mat, reuse_submatrices, inv_matrix)
                 
      ! Sparse approximate inverse
      else if (inverse_type == PFLAREINV_SAI .OR. inverse_type == PFLAREINV_ISAI) then

         ! ~~~~~~~~~~~
         ! ~~~~~~~~~~~               

         if (inverse_type == PFLAREINV_SAI) then
            incomplete = .FALSE.
         
         ! Incomplete sparse approximate inverse
         ! This is equivalent to a one-level restricted additive schwartz
         ! where each subdomain is a single unknown with the overlap 
         ! given by neighbouring unknowns            
         else
            incomplete = .TRUE.
         end if

         call calculate_and_build_sai(matrix, inverse_sparsity_order, incomplete, &
                  reuse_mat, reuse_submatrices, inv_matrix)
         
      ! Weighted jacobi
      else if (inverse_type == PFLAREINV_WJACOBI) then

         call calculate_and_build_weighted_jacobi_inverse(matrix, PFLAREINV_WJACOBI, inv_matrix)

      ! Unweighted jacobi
      else if (inverse_type == PFLAREINV_JACOBI) then

         call calculate_and_build_weighted_jacobi_inverse(matrix, PFLAREINV_JACOBI, inv_matrix)

      ! l1 jacobi
      else if (inverse_type == PFLAREINV_L1JACOBI) then

         call calculate_and_build_weighted_jacobi_inverse(matrix, PFLAREINV_L1JACOBI, inv_matrix)

      end if

      ! If we were on a subcomm we created a copy of our matrix, if not we incremented 
      ! the reference counter
      call MatDestroy(buffers%matrix, ierr)            

   end subroutine finish_approximate_inverse
   
   ! -------------------------------------------------------------------------------------------------------------------------------

   recursive subroutine reset_inverse_mat(matrix)

      ! Resets the matrix

      ! ~~~~~~
      type(tMat), intent(inout) :: matrix
      type(tMat) :: composite_inner, composite_op, composite_outer

      PetscErrorCode :: ierr
      integer :: i_loc
      MatType:: mat_type
      type(mat_ctxtype), pointer :: mat_ctx=>null(), mat_ctx_scaled=>null()
      type(tMat) :: temp_mat, temp_mat_local
      type(tVec) :: temp_vec
      ! ~~~~~~

      if (.NOT. PetscObjectIsNull(matrix)) then
         call MatGetType(matrix, mat_type, ierr)
         ! If its a matshell, make sure to delete its ctx
         ! A raw shell (an assembled inverse kept as device data) cleans up after itself
         if (mat_type==MATSHELL .AND. .NOT. is_raw_shell(matrix)) then
            call MatShellGetContext(matrix, mat_ctx, ierr)

            ! The two-level composite owns three more shells
            ! The outer polynomial applies B, so it goes before B, and B applies the inner polynomial
            ! mat_ctx is a saved pointer (it has an initialiser), so the recursive calls
            ! change what it points at and we have to get it again afterwards
            if (mat_ctx%is_composite) then
               composite_inner = mat_ctx%composite_inner
               composite_op    = mat_ctx%composite_op
               composite_outer = mat_ctx%composite_outer
               call reset_inverse_mat(composite_outer)
               if (.NOT. PetscObjectIsNull(composite_op)) then
                  ierr = pflare_composite_op_destroy_c(composite_op%v)
               end if
               call reset_inverse_mat(composite_inner)
               call MatShellGetContext(matrix, mat_ctx, ierr)
            end if

            if (mat_ctx%own_coefficients) then
               deallocate(mat_ctx%coefficients)
               mat_ctx%coefficients => null()
            end if
            call VecDestroy(mat_ctx%mf_temp_vec(MF_VEC_TEMP), ierr)

            ! Both newton and neumann polynomials use some extra temporary vectors
            temp_mat = mat_ctx%mat_scaled
            if (.NOT. PetscObjectIsNull(temp_mat) .OR. &
                     associated(mat_ctx%real_roots)) then
               
               call VecDestroy(mat_ctx%mf_temp_vec(MF_VEC_RHS), ierr)
               call VecDestroy(mat_ctx%mf_temp_vec(MF_VEC_DIAG), ierr)
               call VecDestroy(mat_ctx%mf_temp_vec(MF_VEC_TEMP_TWO), ierr)
               call VecDestroy(mat_ctx%mf_temp_vec(MF_VEC_TEMP_THREE), ierr)
            end if

            ! Any dense scratch blocks built by a multiple rhs (block) apply
            ! These are only ever created by the block applies, so this is a no-op
            ! for the jacobi/PCAIR matshells
            ! The destroys go through local copies of the handles (the context fields
            ! expand too long inside the PetscObjectIsNull macro), and destroy nulls
            ! the local copy, not the context field - so always copy the nulled
            ! handle back so no dangling handles are left in the context
            do i_loc = 1, size(mat_ctx%mf_temp_mat)
               temp_mat = mat_ctx%mf_temp_mat(i_loc)
               if (.NOT. PetscObjectIsNull(temp_mat)) then
                  ! The block kernels attach products that hold references between
                  ! the scratch mats - the horner ping-pong pair reference each
                  ! other, so plain destroys would leave a reference cycle alive -
                  ! clear the products first to break it
                  ! The parallel aij x dense numeric attaches its own inner product
                  ! to the local dense block, which recreates the same cycle between
                  ! the local blocks - clear that one too (for seq dense the local
                  ! matrix is the mat itself, so this is just a repeat clear)
                  call MatProductClear(temp_mat, ierr)
                  call MatDenseGetLocalMatrix(temp_mat, temp_mat_local, ierr)
                  call MatProductClear(temp_mat_local, ierr)
                  call MatDestroy(temp_mat, ierr)
                  mat_ctx%mf_temp_mat(i_loc) = temp_mat
               end if
            end do
            temp_vec = mat_ctx%mf_vec_diag_recip
            if (.NOT. PetscObjectIsNull(temp_vec)) then
               call VecDestroy(temp_vec, ierr)
               mat_ctx%mf_vec_diag_recip = temp_vec
            end if

            ! Any transposed twin built by a transposed apply (MATOP_MULT_TRANSPOSE)
            ! This is a no-op unless someone has actually done a PCApplyTranspose
            call destroy_transpose_mat(mat_ctx, ierr)

            ! Neumann polynomial has extra context that needs deleting
            temp_mat = mat_ctx%mat_scaled
            if (.NOT. PetscObjectIsNull(temp_mat)) then
               call MatShellGetContext(temp_mat, mat_ctx_scaled, ierr)
               deallocate(mat_ctx_scaled)
               call MatDestroy(temp_mat, ierr)
               mat_ctx%mat_scaled = temp_mat
            end if
            deallocate(mat_ctx)
         end if               
         call MatDestroy(matrix, ierr)       
      end if  
      
   end subroutine reset_inverse_mat

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine repoint_mf_poly_inverse(inv_matrix, matrix)

      ! Points a matrix-free power, arnoldi or newton polynomial inverse (and its inner diagonally
      ! scaled shell, if it has one) at matrix
      ! These shells only keep a copy of the handle of the matrix they were built with, so this is
      ! needed if that matrix is replaced by another with the same entries (raw_shell_assemble)

      ! ~~~~~~
      type(tMat), intent(in) :: inv_matrix, matrix

      PetscErrorCode :: ierr
      type(mat_ctxtype), pointer :: mat_ctx=>null(), mat_ctx_scaled=>null()
      type(tMat) :: temp_mat
      ! ~~~~~~

      call MatShellGetContext(inv_matrix, mat_ctx, ierr)
      mat_ctx%mat = matrix
      temp_mat = mat_ctx%mat_scaled
      if (.NOT. PetscObjectIsNull(temp_mat)) then
         call MatShellGetContext(temp_mat, mat_ctx_scaled, ierr)
         mat_ctx_scaled%mat = matrix
      end if

      ! The two-level composite: its inner polynomial and B = A q1(A) both apply the matrix
      ! (the outer polynomial applies B, which hasn't changed identity)
      if (mat_ctx%is_composite) then
         ierr = pflare_composite_op_set_mats_c(mat_ctx%composite_op%v, matrix%v, mat_ctx%composite_inner%v)
         call MatShellGetContext(mat_ctx%composite_inner, mat_ctx_scaled, ierr)
         mat_ctx_scaled%mat = matrix
      end if

   end subroutine repoint_mf_poly_inverse

   ! -------------------------------------------------------------------------------------------------------------------------------

   pure integer function composite_n_roots(coefficients, first_col)

      ! The number of roots one of the two polynomials of the composite stores in coefficients,
      ! in columns first_col (real parts) and first_col + 1 (imaginary parts): the index of the
      ! last root that isn't exactly zero. Zero roots are never applied, and the rows past
      ! the last root of the polynomial with fewer roots are padding. At least one

      ! ~~~~~~
      PetscReal, dimension(:, :), intent(in) :: coefficients
      integer, intent(in)                    :: first_col
      integer :: i_loc
      ! ~~~~~~

      composite_n_roots = 1
      do i_loc = size(coefficients, 1), 1, -1
         if (coefficients(i_loc, first_col) /= 0d0 .OR. coefficients(i_loc, first_col + 1) /= 0d0) then
            composite_n_roots = i_loc
            exit
         end if
      end do

   end function composite_n_roots

   ! -------------------------------------------------------------------------------------------------------------------------------

   subroutine ensure_composite_level_shell(op_matrix, vec_matrix, shell)

      ! Makes sure shell is a matshell that applies a newton polynomial of op_matrix matrix-free,
      ! for one of the two levels of the composite, and points it at op_matrix
      ! Its roots are set by the caller. vec_matrix is an assembled matrix with the same
      ! layout, used to create the temporary vectors with the right type (op_matrix can be a shell)

      ! ~~~~~~
      type(tMat), intent(in)    :: op_matrix, vec_matrix
      type(tMat), intent(inout) :: shell

      PetscInt :: global_rows, global_cols, local_rows, local_cols
      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX
      VecType :: vtype
      type(mat_ctxtype), pointer :: level_ctx => null()
      ! ~~~~~~

      if (PetscObjectIsNull(shell)) then

         call PetscObjectGetComm(vec_matrix, MPI_COMM_MATRIX, ierr)
         call MatGetLocalSize(vec_matrix, local_rows, local_cols, ierr)
         call MatGetSize(vec_matrix, global_rows, global_cols, ierr)

         ! Have to dynamically allocate this
         allocate(level_ctx)
         call MatCreateShell(MPI_COMM_MATRIX, local_rows, local_cols, global_rows, global_cols, &
                     level_ctx, shell, ierr)
         ! The same callbacks as the matrix-free newton polynomials without diagonal scaling
         call MatShellSetOperation(shell, MATOP_MULT, petsc_matvec_poly_newton_mf, ierr)
         call MatShellSetOperation(shell, MATOP_MULT_TRANSPOSE, petsc_matvec_poly_transpose_mf, ierr)
         call MatAssemblyBegin(shell, MAT_FINAL_ASSEMBLY, ierr)
         call MatAssemblyEnd(shell, MAT_FINAL_ASSEMBLY, ierr)
         ! Have to make sure to set the type of vectors the shell creates
         call MatGetVecType(vec_matrix, vtype, ierr)
         call MatShellSetVecType(shell, vtype, ierr)

         call mat_create_vec_device(vec_matrix, .FALSE., level_ctx%mf_temp_vec(MF_VEC_TEMP))
         call mat_create_vec_device(vec_matrix, .FALSE., level_ctx%mf_temp_vec(MF_VEC_TEMP_THREE))
         call mat_create_vec_device(vec_matrix, .TRUE., level_ctx%mf_temp_vec(MF_VEC_TEMP_TWO))
      else
         call MatShellGetContext(shell, level_ctx, ierr)
      end if

      ! This is the matrix whose inverse the level applies (just copying the pointer here)
      level_ctx%mat = op_matrix
      ! The composite shell owns the roots
      level_ctx%own_coefficients = .FALSE.

   end subroutine ensure_composite_level_shell

   ! -------------------------------------------------------------------------------------------------------------------------------

   subroutine calculate_gmres_polynomial_roots_composite(matrix, poly_order, outer_order, coefficients, arnoldi_block_size)

      ! Computes the roots of the two polynomials of the two-level composite, q1(A) q2(B) with
      ! B = A q1(A). q1 is an adaptive newton polynomial of order poly_order for the matrix and
      ! q2 one of order outer_order for B, each computed by the routine that computes the
      ! newton_adaptive type, the second on a matshell for B
      ! On return coefficients has four columns, the real and imaginary parts of the roots of q1
      ! and then of q2, with zero rows where one has fewer roots than the other

      ! ~~~~~~
      type(tMat), intent(in)                             :: matrix
      integer, intent(in)                                :: poly_order, outer_order
      PetscReal, dimension(:, :), pointer, intent(inout) :: coefficients
      integer, intent(in), optional                      :: arnoldi_block_size

      PetscReal, dimension(:, :), contiguous, pointer :: inner_roots, outer_roots
      type(tMat) :: inner_shell, op_mat
      type(mat_ctxtype), pointer :: level_ctx => null()
      integer :: outer_order_eff, n_inner, n_outer, errorcode
      PetscInt :: global_rows, global_cols
      PetscErrorCode :: ierr
      ! ~~~~~~

      if (outer_order < 0) then
         print *, "The order of the outer polynomial of the newton_composite inverse type must not be negative"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! Like the order of the inner polynomial, the outer one can only go up to the matrix size
      call MatGetSize(matrix, global_rows, global_cols, ierr)
      outer_order_eff = outer_order
      if (outer_order_eff + 1 > global_rows) outer_order_eff = int(global_rows - 1)

      ! ~~~~~~~
      ! The inner polynomial q1, for the matrix
      ! ~~~~~~~
      allocate(inner_roots(poly_order + 1, 2))
      call calculate_gmres_polynomial_roots_newton(matrix, poly_order, NEWTON_ROOTS_ADAPTIVE, inner_roots, &
               arnoldi_block_size)

      ! ~~~~~~~
      ! A temporary matshell for q1(A) and one for B = A q1(A)
      ! ~~~~~~~
      n_inner = composite_n_roots(inner_roots, 1)
      call ensure_composite_level_shell(matrix, matrix, inner_shell)
      call MatShellGetContext(inner_shell, level_ctx, ierr)
      level_ctx%real_roots => inner_roots(1:n_inner, 1)
      level_ctx%imag_roots => inner_roots(1:n_inner, 2)
      level_ctx%coefficients => inner_roots(1:n_inner, 1)

      ierr = pflare_composite_op_create_c(matrix%v, inner_shell%v, op_mat%v)
      if (ierr /= 0) then
         print *, "Creating the preconditioned operator of the newton_composite inverse type failed"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! ~~~~~~~
      ! The outer polynomial q2, for B
      ! ~~~~~~~
      allocate(outer_roots(outer_order_eff + 1, 2))
      call calculate_gmres_polynomial_roots_newton(op_mat, outer_order_eff, NEWTON_ROOTS_ADAPTIVE, outer_roots, &
               arnoldi_block_size)

      ierr = pflare_composite_op_destroy_c(op_mat%v)
      call reset_inverse_mat(inner_shell)

      ! ~~~~~~~
      ! Both sets of roots go back in the one array
      ! ~~~~~~~
      n_inner = size(inner_roots, 1)
      n_outer = size(outer_roots, 1)
      deallocate(coefficients)
      allocate(coefficients(max(n_inner, n_outer), 4))
      coefficients = 0d0
      coefficients(1:n_inner, 1:2) = inner_roots
      coefficients(1:n_outer, 3:4) = outer_roots
      deallocate(inner_roots, outer_roots)

   end subroutine calculate_gmres_polynomial_roots_composite

   ! -------------------------------------------------------------------------------------------------------------------------------

   subroutine build_gmres_polynomial_composite_inverse(matrix, coefficients, matrix_free, diag_scale_polys, inv_matrix)

      ! Builds the matshell that applies the two-level composite polynomial q1(A) q2(B), B = A q1(A),
      ! from the roots of the two polynomials in coefficients (see calculate_gmres_polynomial_roots_composite)
      ! Can only be applied matrix-free
      ! If inv_matrix already exists it is reused and pointed at the matrix and the coefficients,
      ! which may have been reallocated since the last setup

      ! ~~~~~~
      type(tMat), intent(in)                                        :: matrix
      PetscReal, dimension(:, :), target, contiguous, intent(inout) :: coefficients
      logical, intent(in)                                           :: matrix_free, diag_scale_polys
      type(tMat), intent(inout)                                     :: inv_matrix

      PetscInt :: global_rows, global_cols, local_rows, local_cols
      integer :: errorcode
      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX
      VecType :: vtype
      type(mat_ctxtype), pointer :: mat_ctx => null()
      type(tMat) :: temp_mat
      ! ~~~~~~

      if (.NOT. matrix_free) then
         print *, "The newton_composite inverse type can only be applied matrix-free"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      if (diag_scale_polys) then
         print *, "The newton_composite inverse type cannot be diagonally scaled"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if
      if (size(coefficients, 2) /= 4) then
         print *, "The newton_composite inverse type needs coefficients with four columns"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! If not re-using
      if (PetscObjectIsNull(inv_matrix)) then

         call PetscObjectGetComm(matrix, MPI_COMM_MATRIX, ierr)
         call MatGetLocalSize(matrix, local_rows, local_cols, ierr)
         call MatGetSize(matrix, global_rows, global_cols, ierr)

         ! Have to dynamically allocate this
         allocate(mat_ctx)
         mat_ctx%is_composite = .TRUE.
         call MatCreateShell(MPI_COMM_MATRIX, local_rows, local_cols, global_rows, global_cols, &
                     mat_ctx, inv_matrix, ierr)
         call MatShellSetOperation(inv_matrix, MATOP_MULT, petsc_matvec_composite_mf, ierr)
         call MatShellSetOperation(inv_matrix, MATOP_MULT_TRANSPOSE, petsc_matvec_composite_transpose_mf, ierr)
         call MatAssemblyBegin(inv_matrix, MAT_FINAL_ASSEMBLY, ierr)
         call MatAssemblyEnd(inv_matrix, MAT_FINAL_ASSEMBLY, ierr)
         ! Have to make sure to set the type of vectors the shell creates
         call MatGetVecType(matrix, vtype, ierr)
         call MatShellSetVecType(inv_matrix, vtype, ierr)
         ! Holds q2(B) x between the two polynomials
         call mat_create_vec_device(matrix, .FALSE., mat_ctx%mf_temp_vec(MF_VEC_TEMP))

      ! Reusing
      else
         call MatShellGetContext(inv_matrix, mat_ctx, ierr)
      end if

      ! Free old owned coefficients before reassigning, as the newton builder does
      if (mat_ctx%own_coefficients .AND. associated(mat_ctx%coefficients)) then
         deallocate(mat_ctx%coefficients)
         mat_ctx%coefficients => null()
      end if

      mat_ctx%mat = matrix

      ! ~~~~~~~
      ! q1(A)
      ! ~~~~~~~
      temp_mat = mat_ctx%composite_inner
      call ensure_composite_level_shell(matrix, matrix, temp_mat)
      mat_ctx%composite_inner = temp_mat

      ! ~~~~~~~
      ! B = A q1(A)
      ! ~~~~~~~
      temp_mat = mat_ctx%composite_op
      if (PetscObjectIsNull(temp_mat)) then
         ierr = pflare_composite_op_create_c(matrix%v, mat_ctx%composite_inner%v, temp_mat%v)
         mat_ctx%composite_op = temp_mat
      else
         ierr = pflare_composite_op_set_mats_c(temp_mat%v, matrix%v, mat_ctx%composite_inner%v)
      end if
      if (ierr /= 0) then
         print *, "Creating the preconditioned operator of the newton_composite inverse type failed"
         call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
      end if

      ! ~~~~~~~
      ! q2(B)
      ! ~~~~~~~
      temp_mat = mat_ctx%composite_outer
      call ensure_composite_level_shell(mat_ctx%composite_op, matrix, temp_mat)
      mat_ctx%composite_outer = temp_mat

      ! Point the three shells at the roots
      ! The coefficients may have been reallocated since the last setup
      call point_mf_composite_roots(mat_ctx, coefficients)

   end subroutine build_gmres_polynomial_composite_inverse

   ! -------------------------------------------------------------------------------------------------------------------------------

   subroutine point_mf_composite_roots(mat_ctx, coefficients)

      ! Points the context of a two-level composite matshell, and those of its two
      ! polynomial matshells, at the roots in coefficients (the real and imaginary parts
      ! of the roots of the inner polynomial in columns 1 and 2, of the outer in 3 and 4)
      ! This must be called whenever the coefficients are reallocated, otherwise the
      ! matshells are left pointing at freed memory
      ! Whether the composite matshell owns the coefficients is set by the caller in
      ! mat_ctx%own_coefficients, which this doesn't change

      ! ~~~~~~
      type(mat_ctxtype), intent(inout)                              :: mat_ctx
      PetscReal, dimension(:, :), target, contiguous, intent(inout) :: coefficients

      type(mat_ctxtype), pointer :: level_ctx => null()
      integer :: n_inner, n_outer
      PetscErrorCode :: ierr
      ! ~~~~~~

      ! Pointer remapping turns the 2D coefficients into the 1D mat_ctx%coefficients
      ! If the caller sets mat_ctx%own_coefficients, the context reset deallocates
      ! through this pointer, which frees the whole 2D array
      mat_ctx%coefficients(1:4*size(coefficients, 1)) => coefficients(:, :)

      ! Each polynomial is only given its own roots, without the padding
      n_inner = composite_n_roots(coefficients, 1)
      n_outer = composite_n_roots(coefficients, 3)

      call MatShellGetContext(mat_ctx%composite_inner, level_ctx, ierr)
      level_ctx%real_roots => coefficients(1:n_inner, 1)
      level_ctx%imag_roots => coefficients(1:n_inner, 2)
      level_ctx%coefficients => coefficients(1:n_inner, 1)

      call MatShellGetContext(mat_ctx%composite_outer, level_ctx, ierr)
      level_ctx%real_roots => coefficients(1:n_outer, 3)
      level_ctx%imag_roots => coefficients(1:n_outer, 4)
      level_ctx%coefficients => coefficients(1:n_outer, 3)

   end subroutine point_mf_composite_roots

   ! -------------------------------------------------------------------------------------------------------------------------------

end module approx_inverse_setup

