!
!  Tests that the fixed fraction DDC (-pc_air_ddc_fraction) doesn't swap
!  almost every local F point to C when almost every F row has the same
!  diagonal dominance ratio.
!
!  The DDC bins the ratios rather than sorting them and swaps every row in
!  the bin the fraction lands in and above. It used to only fall back to
!  swapping the fraction if that would have swapped every local F point, so
!  when almost every F row had the same ratio it swapped nearly all of
!  them. This happened on structured grid upwind DG (e.g., adv_dg_upwind
!  with -dm_plex_simplex 0 -adv_dg_petscspace_degree 1), where the PMISR
!  gives an Aff whose only entries are the weak connections, which are the
!  same in every interior row, and the coarsening collapsed to an F
!  fraction below 1% on every level. It now swaps only the fraction if the
!  bin would swap at least PFLARE_DDC_MAX_SWAP_SHARE of the local F points.
!
!  The operator has unit diagonal, strongly couples the pairs of rows
!  (2k, 2k+1) with -1, and weakly couples every row to both rows of the
!  next pair with -0.25. With a strong threshold of 0.5 the strength graph
!  is just the pairs, so the PMISR makes exactly one point of each pair F.
!  Every F row then has exactly one weak F-F connection, to the F point of
!  the next pair, and so a diagonal dominance ratio of 0.25, apart from
!  the last pair which has a ratio of 0. No ratio is greater than one, so
!  the DDC should swap only the fraction of the F points.
!
!  We compute the splitting with no DDC iterations and with one, which
!  start from the same PMISR splitting, and check the number of local F
!  points swapped. Use an even number of rows on each rank.
!
      program main

      use petscmat
      use cf_splitting, only: compute_cf_splitting, CF_PMISR_DDC

#include "petsc/finclude/petscmat.h"

      implicit none

      Mat            :: A
      IS             :: is_fine, is_coarse
      PetscInt       :: n, i, rstart, rend, n_f_pmisr, n_f_ddc, max_swap, pair_start
      PetscInt, parameter :: one = 1, two = 2, three = 3, four = 4
      PetscScalar, parameter :: s_one = 1d0, s_weak = 0.25d0
      PetscReal, parameter :: strong_threshold = 0.5d0, ddc_fraction = real(0.1d0, kind=PETSC_REAL_KIND)
      integer, parameter  :: max_luby_steps = -1
      integer :: errorcode, local_fail, global_fail
      PetscErrorCode :: ierr
      PetscBool      :: flg

      call PetscInitialize(PETSC_NULL_CHARACTER, ierr)

      n = 2000
      call PetscOptionsGetInt(PETSC_NULL_OPTIONS, PETSC_NULL_CHARACTER, '-n', n, flg, ierr)

      ! ~~~~~~~~~~~~
      ! Build the operator
      ! MatSetFromOptions means -mat_type aijkokkos is honoured
      ! ~~~~~~~~~~~~
      call MatCreate(PETSC_COMM_WORLD, A, ierr)
      call MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, n, n, ierr)
      call MatSetFromOptions(A, ierr)
      call MatSeqAIJSetPreallocation(A, four, PETSC_NULL_INTEGER_ARRAY, ierr)
      call MatMPIAIJSetPreallocation(A, four, PETSC_NULL_INTEGER_ARRAY, two, PETSC_NULL_INTEGER_ARRAY, ierr)
      call MatSetUp(A, ierr)

      call MatGetOwnershipRange(A, rstart, rend, ierr)
      do i = rstart, rend-1
         call MatSetValue(A, i, i, s_one, INSERT_VALUES, ierr)
         ! The other row of the pair
         if (mod(i, two) == 0) then
            call MatSetValue(A, i, i+one, -s_one, INSERT_VALUES, ierr)
            pair_start = i
         else
            call MatSetValue(A, i, i-one, -s_one, INSERT_VALUES, ierr)
            pair_start = i - one
         end if
         ! Both rows of the next pair
         if (pair_start + three < n) then
            call MatSetValue(A, i, pair_start+two, -s_weak, INSERT_VALUES, ierr)
            call MatSetValue(A, i, pair_start+three, -s_weak, INSERT_VALUES, ierr)
         end if
      end do
      call MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY, ierr)
      call MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY, ierr)

      ! ~~~~~~~~~~~~
      ! The PMISR splitting with no DDC
      ! ~~~~~~~~~~~~
      call compute_cf_splitting(A, .FALSE., &
               strong_threshold, max_luby_steps, &
               CF_PMISR_DDC, 0, ddc_fraction, &
               is_fine, is_coarse)
      call ISGetLocalSize(is_fine, n_f_pmisr, ierr)
      call ISDestroy(is_fine, ierr)
      call ISDestroy(is_coarse, ierr)

      ! ~~~~~~~~~~~~
      ! The same PMISR splitting followed by one DDC iteration
      ! ~~~~~~~~~~~~
      call compute_cf_splitting(A, .FALSE., &
               strong_threshold, max_luby_steps, &
               CF_PMISR_DDC, 1, ddc_fraction, &
               is_fine, is_coarse)
      call ISGetLocalSize(is_fine, n_f_ddc, ierr)
      call ISDestroy(is_fine, ierr)
      call ISDestroy(is_coarse, ierr)

      ! The DDC swaps int(fraction * local F points) rows
      max_swap = int(real(n_f_pmisr, kind=PETSC_REAL_KIND) * ddc_fraction, kind=kind(max_swap))

      local_fail = 0
      if (n_f_ddc > n_f_pmisr .OR. n_f_pmisr - n_f_ddc > max_swap) then
         print *, "DDC swapped ", n_f_pmisr - n_f_ddc, " of ", n_f_pmisr, &
                  " local F points, more than the fraction allows: ", max_swap
         local_fail = 1
      end if
      call MPI_Allreduce(local_fail, global_fail, 1, MPI_INTEGER, MPI_MAX, PETSC_COMM_WORLD, errorcode)

      call MatDestroy(A, ierr)

      if (global_fail /= 0) call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)

      call PetscFinalize(ierr)

      end program main
