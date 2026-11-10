module pcair_shell

   use petscksp
   use c_petsc_interfaces, only: c_PCGetStructureFlag, PCGetSetupCalled_c, PCMarkNotSetUp_c, &
         create_multishift_restrictor_c
   use pcair_data_type, only: pc_air_multigrid_data, air_options
   use air_mg_setup, only: setup_air_pcmg
   use air_data_type_routines, only: reset_air_data, destroy_air_data, resize_air_data, &
         destroy_multishift_data
   use air_diagonal_update, only: update_air_diag
   use air_multishift, only: setup_air_multishift
   use iso_c_binding, only: c_int
   use air_mg_stats, only: print_stats

#include "petsc/finclude/petscksp.h"

   implicit none

   public
   contains

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine create_pc_air_shell(pc_air_data, pc)
      
      ! Sets the PCShell that knows how to setup itself up and re-use
      ! pc should have been obtained from a call to KSPGetPC
      ! pc_air_data should have been created outside this routine

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)   :: pc_air_data
      type(tPC), intent(inout)                     :: pc

      PetscErrorCode :: ierr
      MPIU_Comm :: MPI_COMM_MATRIX

      ! ~~~~~~  

      ! Set the pc as a shell
      call PCSetType(pc, PCSHELL, ierr)
      ! Set the pc_air_data
      call PCShellSetContext(pc, pc_air_data, ierr)
      ! Set the apply routine
      call PCShellSetApply(pc, PCApply_AIR_Shell, ierr)
      ! Set the transposed apply routine
      call PCShellSetApplyTranspose(pc, PCApplyTranspose_AIR_Shell, ierr)
      ! Set the destroy routine
      call PCShellSetDestroy(pc, PCDestroy_AIR_Shell, ierr)
      ! Set the setup routine
      call PCShellSetSetUp(pc, PCSetUp_AIR_Shell, ierr)
      ! Set the view routine
      call PCShellSetView(pc, PCView_AIR_Shell, ierr)
      ! Annoyingly there is no ability to set a reset routine
      ! in fortran, so if we want to call the equivalent of a 
      ! reset on our pcshell we need to manually call reset_pc_air_data

      ! Create our underlying PCMG object
      call PetscObjectGetComm(pc, MPI_COMM_MATRIX, ierr)    
      call PCCreate(MPI_COMM_MATRIX, pc_air_data%pcmg, ierr)

   end subroutine create_pc_air_shell

! -------------------------------------------------------------------------------------------------------------------------------   

   subroutine destroy_pc_air_data(pc_air_data)

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data

      PetscErrorCode :: ierr
      ! ~~~~~~    

      call destroy_air_data(pc_air_data%air_data)
      ! Destroy the underlying pcmg
      call PCDestroy(pc_air_data%pcmg, ierr)  

   end subroutine destroy_pc_air_data
   
! -------------------------------------------------------------------------------------------------------------------------------   

   subroutine reset_pc_air_data(pc_air_data)

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data

      PetscErrorCode :: ierr
      ! ~~~~~~    

      ! Reset the air data
      call reset_air_data(pc_air_data%air_data)
      ! We reset the underlying pcmg
      call PCReset(pc_air_data%pcmg, ierr)  

   end subroutine reset_pc_air_data
   
! -------------------------------------------------------------------------------------------------------------------------------   

   subroutine reset_pc_air_data_reuse(pc_air_data)

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data

      PetscErrorCode :: ierr
      ! ~~~~~~    

      ! Reset the air data but keep the reuse
      call reset_air_data(pc_air_data%air_data, keep_reuse = .TRUE.)
      ! We reset the underlying pcmg
      call PCReset(pc_air_data%pcmg, ierr)  

   end subroutine reset_pc_air_data_reuse    

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine setup_pc_air_data(pc_air_data, amat, pmat)

      ! Builds the hierarchy and, if we're doing diagonal updates, keeps 
      ! the diagonal of the pmat it was built from

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data
      type(tMat), intent(in)                        :: amat, pmat

      PetscErrorCode :: ierr
      ! ~~~~~~    

      call setup_air_pcmg(amat, pmat, pc_air_data%air_data, pc_air_data%pcmg)

      if (can_diag_update_pc_air_data(pc_air_data)) then
         call MatCreateVecs(pmat, PETSC_NULL_VEC, pc_air_data%air_data%diag_update_base_pmat, ierr)
         call MatGetDiagonal(pmat, pc_air_data%air_data%diag_update_base_pmat, ierr)
      end if

   end subroutine setup_pc_air_data

! -------------------------------------------------------------------------------------------------------------------------------

   logical function can_diag_update_pc_air_data(pc_air_data)

      ! Can we update the existing hierarchy given only the diagonal of the pmat has changed
      ! With a single level or when smoothing all the unknowns we just rebuild
      ! If we're reusing the sparsity we always rebuild with reuse, which is more accurate

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(in)    :: pc_air_data
      ! ~~~~~~    

      can_diag_update_pc_air_data = pc_air_data%air_data%options%diag_update .AND. &
               .NOT. pc_air_data%air_data%options%reuse_sparsity .AND. &
               pc_air_data%air_data%no_levels > 1 .AND. &
               .NOT. pc_air_data%air_data%options%full_smoothing_up_and_down

   end function can_diag_update_pc_air_data

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine diag_update_pc_air_data(pc_air_data, pmat)

      ! Updates the hierarchy with the change in the diagonal of the pmat since the
      ! hierarchy was built, trusting that nothing else in the pmat has changed

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data
      type(tMat), intent(in)                        :: pmat

      ! ~~~~~~    

      call update_air_diag(pc_air_data%air_data, pmat)
      ! A multi-shift is stored relative to the current hierarchy, so recompute it
      if (pc_air_data%air_data%multishift_active) then
         call set_multishift_pc_air_data(pc_air_data, pc_air_data%air_data%ms_dshift)
      end if
      ! The polynomial orders can change with an update, so print the stats as a setup does
      ! This is collective so call it on all ranks
      if (pc_air_data%air_data%options%print_stats_timings) then
         call print_stats(pc_air_data%air_data, pc_air_data%pcmg)
      end if

   end subroutine diag_update_pc_air_data

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine set_multishift_pc_air_data(pc_air_data, dshift)

      ! Sets up a multi-shift (see AIR_MultiShift.F90) from the dense block of shifts dshift
      ! The block applies go through the underlying PCMG as normal, with the restrictors
      ! of the PCMG swapped for matshells that apply the per column R scaling to a dense
      ! block

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data
      type(tMat), intent(in)                        :: dshift
      ! ~~~~~~

      ! Put back the original restrictors before the shells they are wrapped in go
      call uninstall_multishift_pcmg(pc_air_data)
      call setup_air_multishift(pc_air_data%air_data, dshift)
      call install_multishift_pcmg(pc_air_data)

   end subroutine set_multishift_pc_air_data

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine clear_multishift_pc_air_data(pc_air_data)

      ! Removes any multi-shift

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data
      ! ~~~~~~

      call uninstall_multishift_pcmg(pc_air_data)
      call destroy_multishift_data(pc_air_data%air_data)

   end subroutine clear_multishift_pc_air_data

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine install_multishift_pcmg(pc_air_data)

      ! Swaps the restrictors of the PCMG for matshells that do R (C_l .* B) on a dense block
      ! The smoothers and coarse grid solver are our own pcshells, which pick up the shifts
      ! from the air data. With a symmetric hierarchy R = P^T is never scaled

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data

      integer :: our_level, no_levels, errorcode
      integer(c_int) :: error_int
      PetscInt :: petsc_level
      PetscErrorCode :: ierr
      type(tMat) :: shell
      type(tVec) :: diag_vec
      ! ~~~~~~

      if (pc_air_data%air_data%options%symmetric) return
      no_levels = pc_air_data%air_data%no_levels
      allocate(pc_air_data%air_data%ms_restrict_shell(no_levels))
      do our_level = 1, no_levels - 1
         ! The current diagonal of A_ff, the shell keeps its own reference
         call MatCreateVecs(pc_air_data%air_data%A_ff(our_level), PETSC_NULL_VEC, diag_vec, ierr)
         call MatGetDiagonal(pc_air_data%air_data%A_ff(our_level), diag_vec, ierr)
         call create_multishift_restrictor_c(pc_air_data%air_data%restrictors(our_level)%v, &
                  pc_air_data%air_data%ms_shift_f(our_level)%v, &
                  pc_air_data%air_data%diag_update_base_aff(our_level)%v, diag_vec%v, &
                  pc_air_data%air_data%is_fine_index(our_level)%v, shell%v, error_int)
         call VecDestroy(diag_vec, ierr)
         if (error_int /= 0) then
            print *, "Failed to create the multi-shift restrictor"
            call MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER, errorcode)
         end if
         pc_air_data%air_data%ms_restrict_shell(our_level) = shell
         petsc_level = no_levels - our_level
         call PCMGSetRestriction(pc_air_data%pcmg, petsc_level, shell, ierr)
      end do

   end subroutine install_multishift_pcmg

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine uninstall_multishift_pcmg(pc_air_data)

      ! Puts the original restrictors back in the PCMG

      ! ~~~~~~
      type(pc_air_multigrid_data), intent(inout)    :: pc_air_data

      integer :: our_level, no_levels
      PetscInt :: petsc_level
      PetscErrorCode :: ierr
      ! ~~~~~~

      if (.NOT. allocated(pc_air_data%air_data%ms_restrict_shell)) return
      no_levels = pc_air_data%air_data%no_levels
      do our_level = 1, no_levels - 1
         petsc_level = no_levels - our_level
         call PCMGSetRestriction(pc_air_data%pcmg, petsc_level, pc_air_data%air_data%restrictors(our_level), ierr)
      end do

   end subroutine uninstall_multishift_pcmg

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCSetUp_AIR_Shell(pc, ierr)
      
      ! Setup our shell PC

      ! ~~~~~~
      type(tPC), intent(inout) :: pc
      PetscErrorCode, intent(inout)   :: ierr

      type(tMat)                 :: amat, pmat
      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()
      integer                    :: structure_flag
      PetscInt                   :: setupcalled

      ! ~~~~~~  

      ! Get the preconditioner matrix
      call PCGetOperators(pc, amat, pmat, ierr)
      ! Get the PC structure flag, either SAME_NONZERO_PATTERN or DIFFERENT_NONZERO_PATTERN
      call c_PCGetStructureFlag(pc%v, structure_flag)
      call PCGetSetupCalled_c(pc%v, setupcalled)
      ! Get the PC shell context
      call PCShellGetContext(pc, pc_air_data, ierr)

      ! We need to call the setup routines
      if (setupcalled == 0) then

         call setup_pc_air_data(pc_air_data, amat, pmat)

      ! We can possibly re-use some of the setup
      else

         ! If we've got a different non-zero pattern we've got to 
         ! start again 
         ! DIFFERENT_NONZERO_PATTERN = 0
         if (structure_flag == 0) then

            ! Reset the air data
            call reset_pc_air_data(pc_air_data)
            ! Set it up again
            call setup_pc_air_data(pc_air_data, amat, pmat)

         ! If we've been told only the diagonal of the pmat changes 
         ! we can just update the existing hierarchy
         ! SAME_NONZERO_PATTERN = 2
         else if (structure_flag == 2 .AND. can_diag_update_pc_air_data(pc_air_data)) then

            call diag_update_pc_air_data(pc_air_data, pmat)

         ! We can re-use the sparsity
         ! SAME_NONZERO_PATTERN = 2
         else if (structure_flag == 2) then

            if (pc_air_data%air_data%options%reuse_sparsity) then
               ! Reset the air data but keep any reuse data we need
               call reset_pc_air_data_reuse(pc_air_data)
            else
               ! Otherwise we can't reuse anything so reset the air data
               call reset_pc_air_data(pc_air_data)               
            end if
            ! Set it up again
            call setup_pc_air_data(pc_air_data, amat, pmat)

         end if
      end if

   end subroutine PCSetUp_AIR_Shell


! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCApply_AIR_Shell(pc, x, y, ierr)
      
      ! Apply our shell PC

      ! ~~~~~~
      type(tPC), intent(in)    :: pc
      type(tVec), intent(in)   :: x, y
      PetscErrorCode, intent(inout)   :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~  

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Just apply the pcmg
      call PCApply(pc_air_data%pcmg, x, y, ierr)

   end subroutine PCApply_AIR_Shell

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCApplyTranspose_AIR_Shell(pc, x, y, ierr)

      ! Apply the transpose of our shell PC
      ! Just like the forward apply we hand this straight to the pcmg - petsc's
      ! transposed cycles are the transpose of the forward ones, given the
      ! transposed smoother and transposed residual setup_air_pcmg registers

      ! ~~~~~~
      type(tPC), intent(in)    :: pc
      type(tVec), intent(in)   :: x, y
      PetscErrorCode, intent(inout)   :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Just apply the transpose of the pcmg
      call PCApplyTranspose(pc_air_data%pcmg, x, y, ierr)

   end subroutine PCApplyTranspose_AIR_Shell

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCDestroy_AIR_Shell(pc, ierr)
      
      ! Destroy our shell PC

      ! ~~~~~~
      type(tPC), intent(in)    :: pc
      PetscErrorCode, intent(inout)   :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~  

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Destroy the air data
      call destroy_pc_air_data(pc_air_data)
      ! Destroy the data structure
      deallocate(pc_air_data)

   end subroutine PCDestroy_AIR_Shell

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCReset_AIR_Shell(pc, ierr)
      
      ! Reset our shell PC

      ! ~~~~~~
      type(tPC), intent(in)    :: pc
      PetscErrorCode, intent(inout)   :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~  

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Destroy the air data
      call reset_pc_air_data(pc_air_data)

   end subroutine PCReset_AIR_Shell   
   
! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCSetMaxLevels_AIR_Shell(pc, max_levels, ierr)

      ! Reset our shell PC and change the maximum number of levels it can have,
      ! which reallocates the per-level storage

      ! ~~~~~~
      type(tPC), intent(in)    :: pc
      integer, intent(in)      :: max_levels
      PetscErrorCode, intent(inout)   :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Destroy the air data
      call reset_pc_air_data(pc_air_data)
      ! And then its storage
      call resize_air_data(pc_air_data%air_data, max_levels)

   end subroutine PCSetMaxLevels_AIR_Shell

! -------------------------------------------------------------------------------------------------------------------------------

   subroutine PCView_AIR_Shell(pc, viewer, ierr)
      
      ! Views our shell PC

      ! ~~~~~~
      type(tPC), intent(in)            :: pc
      type(tPetscViewer), intent(in)   :: viewer
      PetscErrorCode, intent(inout)           :: ierr

      type(pc_air_multigrid_data), pointer  :: pc_air_data=>null()

      ! ~~~~~~  

      ! Get the PC context
      call PCShellGetContext(pc, pc_air_data, ierr)
      ! Just call the pcmg view
      call PCView(pc_air_data%pcmg, viewer, ierr)

   end subroutine PCView_AIR_Shell    

! -------------------------------------------------------------------------------------------------------------------------------

end module pcair_shell
