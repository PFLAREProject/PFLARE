module c_petsc_interfaces

   use iso_c_binding
   use petscsys

#include "petsc/finclude/petscsys.h"

   implicit none

   public

   ! -------------------------------------------------------------------------------------------------------------------------------
   ! -------------------------------------------------------------------------------------------------------------------------------
   ! Contains interfaces to C functions defined in C_routines.cpp which 
   ! are used to get around a lack of some PETSc fortran interfaces
   ! -------------------------------------------------------------------------------------------------------------------------------
   ! -------------------------------------------------------------------------------------------------------------------------------      

   interface

      subroutine GenerateIS_ProcAgglomeration_c(proc_stride, global_size, local_size_reduced, start) &
         bind(c, name="GenerateIS_ProcAgglomeration_c")
         use iso_c_binding
         PetscInt, value :: proc_stride
         PetscInt, value :: global_size
         PetscInt :: local_size_reduced, start

      end subroutine GenerateIS_ProcAgglomeration_c         
 
   end interface 
   
   interface   
      
      subroutine MatPartitioning_c(A_array, n_parts, proc_stride, index) &
         bind(c, name="MatPartitioning_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt, value :: n_parts
         PetscInt :: proc_stride
         integer(c_long_long) :: index
      end subroutine MatPartitioning_c         
 
   end interface  

   interface

      subroutine repartition_device_kokkos(A_array, n_parts, proc_stride, debug_int, keep_targets_int, &
                  index, targets_handle) &
         bind(c, name="repartition_device_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt, value :: n_parts
         PetscInt :: proc_stride
         integer(c_int), value :: debug_int, keep_targets_int
         integer(c_long_long) :: index
         integer(c_long_long) :: targets_handle
      end subroutine repartition_device_kokkos

   end interface

   interface

      subroutine repartition_targets_index_kokkos(targets_handle, index) &
         bind(c, name="repartition_targets_index_kokkos")
         use iso_c_binding
         integer(c_long_long) :: targets_handle
         integer(c_long_long) :: index
      end subroutine repartition_targets_index_kokkos

   end interface

   interface

      subroutine repartition_targets_free_kokkos(targets_handle) &
         bind(c, name="repartition_targets_free_kokkos")
         use iso_c_binding
         integer(c_long_long) :: targets_handle
      end subroutine repartition_targets_free_kokkos

   end interface

   interface

      subroutine repartition_migrate_kokkos(targets_handle, A_array, move_a_int, R_array, move_r_int, replace_int) &
         bind(c, name="repartition_migrate_kokkos")
         use iso_c_binding
         integer(c_long_long) :: targets_handle
         integer(c_long_long) :: A_array, R_array
         integer(c_int), value :: move_a_int, move_r_int, replace_int
      end subroutine repartition_migrate_kokkos

      subroutine raw_shell_copy_kokkos(A_array, B_array) &
         bind(c, name="raw_shell_copy_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, B_array
      end subroutine raw_shell_copy_kokkos

   end interface

   interface

      subroutine one_point_shell_repartition_kokkos(P_array, targets_handle) &
         bind(c, name="one_point_shell_repartition_kokkos")
         use iso_c_binding
         integer(c_long_long) :: P_array
         integer(c_long_long) :: targets_handle
      end subroutine one_point_shell_repartition_kokkos

   end interface
   
   interface   
      
      function MatMPICreateNonemptySubcomm_c(A_array, on_subcomm, root, B_array) &
         bind(c, name="MatMPICreateNonemptySubcomm_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int)       :: on_subcomm, root
         integer(c_long_long) :: B_array
         PetscErrorCode       :: MatMPICreateNonemptySubcomm_c
      end function MatMPICreateNonemptySubcomm_c         
 
   end interface

   interface   
      
      subroutine c_PCGetStructureFlag(A_array, flag) &
         bind(c, name="c_PCGetStructureFlag")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int) :: flag
      end subroutine c_PCGetStructureFlag
 
   end interface
   
   interface   
      
      subroutine PCGetSetupCalled_c(A_array, setupcalled) &
         bind(c, name="PCGetSetupCalled_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt :: setupcalled
      end subroutine PCGetSetupCalled_c         
 
   end interface

   interface   
      
      subroutine PCMarkNotSetUp_c(A_array) &
         bind(c, name="PCMarkNotSetUp_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
      end subroutine PCMarkNotSetUp_c         
 
   end interface   

   interface   
      
      function vec_duplicate_vecs_c(template_array, m, vecs_array) &
         bind(c, name="vec_duplicate_vecs_c")
         use iso_c_binding
         integer(c_long_long) :: template_array
         PetscInt, value :: m
         integer(c_long_long), dimension(*) :: vecs_array
         PetscErrorCode :: vec_duplicate_vecs_c
      end function vec_duplicate_vecs_c

      function mat_create_vec_device_c(A_array, left, vec_array) &
         bind(c, name="mat_create_vec_device_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int), value :: left
         integer(c_long_long) :: vec_array
         PetscErrorCode :: mat_create_vec_device_c
      end function mat_create_vec_device_c

      function pflare_composite_op_create_c(A_array, inner_array, B_array) &
         bind(c, name="pflare_composite_op_create_c")
         use iso_c_binding
         integer(c_long_long) :: A_array, inner_array, B_array
         PetscErrorCode :: pflare_composite_op_create_c
      end function pflare_composite_op_create_c

      function pflare_composite_op_set_mats_c(B_array, A_array, inner_array) &
         bind(c, name="pflare_composite_op_set_mats_c")
         use iso_c_binding
         integer(c_long_long) :: B_array, A_array, inner_array
         PetscErrorCode :: pflare_composite_op_set_mats_c
      end function pflare_composite_op_set_mats_c

      function pflare_composite_op_destroy_c(B_array) &
         bind(c, name="pflare_composite_op_destroy_c")
         use iso_c_binding
         integer(c_long_long) :: B_array
         PetscErrorCode :: pflare_composite_op_destroy_c
      end function pflare_composite_op_destroy_c

      function mat_shell_set_device_vecs_c(A_array) &
         bind(c, name="mat_shell_set_device_vecs_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscErrorCode :: mat_shell_set_device_vecs_c
      end function mat_shell_set_device_vecs_c

      function vec_create_sized_device_c(A_array, n, global_n, vec_array) &
         bind(c, name="vec_create_sized_device_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt, value :: n, global_n
         integer(c_long_long) :: vec_array
         PetscErrorCode :: vec_create_sized_device_c
      end function vec_create_sized_device_c

      function MatGetDiagonalOnly_c(A_array, diag_only) &
         bind(c, name="MatGetDiagonalOnly_c")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int) :: diag_only
         PetscErrorCode :: MatGetDiagonalOnly_c
      end function MatGetDiagonalOnly_c

   end interface

   interface

      subroutine mat_fine_block_diagonal_only_kokkos(A_array, kokkos_is_views_handle, &
                     our_level, diag_only) &
         bind(c, name="mat_fine_block_diagonal_only_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         type(c_ptr), value :: kokkos_is_views_handle
         integer(c_int), value :: our_level
         integer(c_int) :: diag_only
      end subroutine mat_fine_block_diagonal_only_kokkos

   end interface

   interface   
      
      subroutine remove_small_from_sparse_kokkos(A_array, tol, B_array, &
                     relative_max_row_tolerance_int, lump_int, allow_drop_diagonal_int, &
                     allow_diag_strength_int, allow_alias_int) &
         bind(c, name="remove_small_from_sparse_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscReal, value :: tol
         integer(c_long_long) :: B_array
         integer(c_int), value :: relative_max_row_tolerance_int
         integer(c_int), value :: lump_int
         integer(c_int), value :: allow_drop_diagonal_int, allow_diag_strength_int
         integer(c_int), value :: allow_alias_int
      end subroutine remove_small_from_sparse_kokkos         
 
   end interface

   interface   
      
      subroutine remove_from_sparse_match_kokkos(A_array, B_array, lump_int, alpha_int, alpha) &
         bind(c, name="remove_from_sparse_match_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
         integer(c_int), value :: lump_int, alpha_int
         ! PetscReal by public-API contract (kept coherent with remove_from_sparse_match)
         PetscReal, value :: alpha
      end subroutine remove_from_sparse_match_kokkos
 
   end interface   

   interface   
      
      subroutine MatSetAllValues_kokkos(A_array, val) &
         bind(c, name="MatSetAllValues_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscScalar, value :: val
      end subroutine MatSetAllValues_kokkos
 
   end interface

   interface

      subroutine generate_identity_kokkos(A_array, B_array) &
         bind(c, name="generate_identity_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
      end subroutine generate_identity_kokkos

   end interface

   interface

      subroutine mat_duplicate_structure_kokkos(A_array, B_array) &
         bind(c, name="mat_duplicate_structure_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
      end subroutine mat_duplicate_structure_kokkos

   end interface
   
   interface

      subroutine create_VecISCopyLocal_kokkos(max_levels_input, handle) &
         bind(c, name="create_VecISCopyLocal_kokkos")
         use iso_c_binding
         integer(c_int), value :: max_levels_input
         type(c_ptr) :: handle
      end subroutine create_VecISCopyLocal_kokkos

   end interface

   interface

      subroutine destroy_VecISCopyLocal_kokkos(handle) &
         bind(c, name="destroy_VecISCopyLocal_kokkos")
         use iso_c_binding
         type(c_ptr) :: handle
      end subroutine destroy_VecISCopyLocal_kokkos

   end interface

   interface

      subroutine set_VecISCopyLocal_kokkos_our_level(handle, our_level, global_row_start, index_fine, index_coarse) &
         bind(c, name="set_VecISCopyLocal_kokkos_our_level")
         use iso_c_binding
         type(c_ptr), value :: handle
         integer(c_int), value :: our_level
         PetscInt, value :: global_row_start
         integer(c_long_long) :: index_fine
         integer(c_long_long) :: index_coarse
      end subroutine set_VecISCopyLocal_kokkos_our_level

   end interface

   interface

      subroutine VecISCopyLocal_kokkos(handle, our_level, fine_int, vfull, mode_int, vreduced) &
         bind(c, name="VecISCopyLocal_kokkos")
         use iso_c_binding
         type(c_ptr), value :: handle
         integer(c_int), value :: our_level, fine_int, mode_int
         integer(c_long_long) :: vfull
         integer(c_long_long) :: vreduced
      end subroutine VecISCopyLocal_kokkos

   end interface

   interface

      subroutine mat_iscopy_local_kokkos(handle, our_level, fine_int, xfull, mode_int, xreduced, done) &
         bind(c, name="mat_iscopy_local_kokkos")
         use iso_c_binding
         type(c_ptr), value :: handle
         integer(c_int), value :: our_level, fine_int, mode_int
         integer(c_long_long) :: xfull
         integer(c_long_long) :: xreduced
         integer(c_int) :: done
      end subroutine mat_iscopy_local_kokkos

   end interface

   interface   
      
      subroutine create_cf_is_kokkos(A_array, index_fine, index_coarse) &
         bind(c, name="create_cf_is_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: index_fine
         integer(c_long_long) :: index_coarse
      end subroutine create_cf_is_kokkos         
 
   end interface   

   interface   

      subroutine pmisr_from_matrix_kokkos(A_array, strong_threshold, strength_int, symmetrize_int, &
            pmis_int, zero_measure_c_point_int, max_luby_steps, measure_local) &
         bind(c, name="pmisr_from_matrix_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscReal, value :: strong_threshold
         integer(c_int), value :: strength_int, symmetrize_int, pmis_int, zero_measure_c_point_int
         integer(c_int), value :: max_luby_steps
         type(c_ptr), value :: measure_local
      end subroutine pmisr_from_matrix_kokkos

   end interface     

   interface   
      
      subroutine MatDiagDomRatio_kokkos(A_array, max_dd_ratio_achieved, local_rows_aff) &
         bind(c, name="MatDiagDomRatio_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscReal :: max_dd_ratio_achieved
         PetscInt :: local_rows_aff
      end subroutine MatDiagDomRatio_kokkos
 
   end interface

   interface   
      
      subroutine ddc_kokkos(A_array, fraction_swap, max_dd_ratio, max_dd_ratio_achieved, &
            random_numbers_ptr) &
         bind(c, name="ddc_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscReal, value :: fraction_swap
         PetscReal, value :: max_dd_ratio
         PetscReal, value :: max_dd_ratio_achieved
         type(c_ptr), value :: random_numbers_ptr
      end subroutine ddc_kokkos
 
   end interface 
   
   interface   
      
      subroutine copy_cf_markers_d2h(cf_markers_local) &
         bind(c, name="copy_cf_markers_d2h")
         use iso_c_binding
         type(c_ptr), value :: cf_markers_local
      end subroutine copy_cf_markers_d2h         
 
   end interface 
   
   interface   
      
      subroutine copy_diag_dom_ratio_d2h(diag_dom_ratio_local) &
         bind(c, name="copy_diag_dom_ratio_d2h")
         use iso_c_binding
         type(c_ptr), value :: diag_dom_ratio_local
      end subroutine copy_diag_dom_ratio_d2h
 
   end interface

   interface   
      
      subroutine cf_markers_from_fine_is_kokkos(A_array, is_fine_array) &
         bind(c, name="cf_markers_from_fine_is_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: is_fine_array
      end subroutine cf_markers_from_fine_is_kokkos

   end interface   

   interface   
      
      subroutine delete_device_cf_markers() &
         bind(c, name="delete_device_cf_markers")
         use iso_c_binding
      end subroutine delete_device_cf_markers         
 
   end interface       

   interface   
      
      subroutine delete_device_diag_dom_ratio() &
         bind(c, name="delete_device_diag_dom_ratio")
         use iso_c_binding
      end subroutine delete_device_diag_dom_ratio
 
   end interface

   interface   
      
      subroutine compute_P_from_W_kokkos(A_array, global_row_start, indices_fine, &
                     indices_coarse, identity_int, reuse_int, B_array) &
         bind(c, name="compute_P_from_W_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, indices_fine, indices_coarse
         integer(c_long_long) :: B_array
         PetscInt, value :: global_row_start
         integer(c_int), value :: identity_int, reuse_int
      end subroutine compute_P_from_W_kokkos         
 
   end interface   

   interface   
      
      subroutine generate_one_point_with_one_entry_from_sparse_kokkos(A_array, B_array) &
         bind(c, name="generate_one_point_with_one_entry_from_sparse_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, B_array
      end subroutine generate_one_point_with_one_entry_from_sparse_kokkos

   end interface

   interface

      subroutine generate_one_point_P_from_sparse_kokkos(A_array, global_row_start, indices_fine, &
                     indices_coarse, shell_int, B_array) &
         bind(c, name="generate_one_point_P_from_sparse_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, indices_fine, indices_coarse
         integer(c_long_long) :: B_array
         PetscInt, value :: global_row_start
         integer(c_int), value :: shell_int
      end subroutine generate_one_point_P_from_sparse_kokkos

   end interface

   interface

      subroutine one_point_shell_nnzs_kokkos(A_array, nnzs_local, nnzs_nonlocal) &
         bind(c, name="one_point_shell_nnzs_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt :: nnzs_local, nnzs_nonlocal
      end subroutine one_point_shell_nnzs_kokkos

   end interface

   interface

      subroutine one_point_shell_assemble_kokkos(A_array, B_array) &
         bind(c, name="one_point_shell_assemble_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, B_array
      end subroutine one_point_shell_assemble_kokkos

   end interface

   interface

      subroutine is_one_point_shell_kokkos(A_array, result_int) &
         bind(c, name="is_one_point_shell_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int) :: result_int
      end subroutine is_one_point_shell_kokkos

   end interface
   
   interface   
      
      subroutine compute_R_from_Z_kokkos(A_array, global_row_start, indices_fine, &
                     indices_coarse, indices_orig, identity_int, reuse_int, reuse_indices_int, &
                     drop_int, tol, B_array) &
         bind(c, name="compute_R_from_Z_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, indices_fine, indices_coarse, indices_orig
         integer(c_long_long) :: B_array
         PetscInt, value :: global_row_start
         integer(c_int), value :: identity_int, reuse_int, reuse_indices_int, drop_int
         PetscReal, value :: tol
      end subroutine compute_R_from_Z_kokkos         

      subroutine compute_R_from_A_diag_kokkos(A_array, kokkos_is_views_handle, our_level, &
                     inv_diag_vec, tol, B_array, raw_shell_int) &
         bind(c, name="compute_R_from_A_diag_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, inv_diag_vec, B_array
         type(c_ptr), value :: kokkos_is_views_handle
         integer(c_int), value :: our_level, raw_shell_int
         PetscReal, value :: tol
      end subroutine compute_R_from_A_diag_kokkos
 
   end interface
   
   interface   
      
      subroutine mat_mult_powers_share_sparsity_kokkos(A_array, poly_order, poly_sparsity_order, &
                  coefficients, reuse_int_reuse_mat, reuse_array, reuse_int_cmat, B_array) &
         bind(c, name="mat_mult_powers_share_sparsity_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array, reuse_array
         integer(c_int), value :: poly_order, poly_sparsity_order
         type(c_ptr), value :: coefficients
         integer(c_int), value :: reuse_int_cmat, reuse_int_reuse_mat
      end subroutine mat_mult_powers_share_sparsity_kokkos

      subroutine mat_mult_powers_share_sparsity_raw_kokkos(A_array, poly_order, &
                  coefficients, reuse_int_reuse_mat, reuse_array, raw_handle) &
         bind(c, name="mat_mult_powers_share_sparsity_raw_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: reuse_array, raw_handle
         integer(c_int), value :: poly_order
         type(c_ptr), value :: coefficients
         integer(c_int), value :: reuse_int_reuse_mat
      end subroutine mat_mult_powers_share_sparsity_raw_kokkos

   end interface

   interface

      subroutine mat_mult_powers_share_sparsity_newton_kokkos(A_array, sparsity_array, prod_save_array, &
                  prod_save_exists_int, num_terms, poly_sparsity_order, &
                  coefficients, status_output, output_first_complex_int, &
                  reuse_int_reuse_mat, reuse_array, B_array) &
         bind(c, name="mat_mult_powers_share_sparsity_newton_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, sparsity_array, prod_save_array
         integer(c_long_long) :: B_array, reuse_array
         integer(c_int), value :: prod_save_exists_int, num_terms, poly_sparsity_order
         type(c_ptr), value :: coefficients, status_output
         integer(c_int), value :: output_first_complex_int
         integer(c_int), value :: reuse_int_reuse_mat
      end subroutine mat_mult_powers_share_sparsity_newton_kokkos

   end interface

   interface

      subroutine sstep_fused_dots_kokkos(vecs_array, l_start, n_left, r_start, n_right, w_vec, with_w, &
                  out, w_norm_sq, done) &
         bind(c, name="sstep_fused_dots_kokkos")
         use iso_c_binding
         integer(c_long_long), dimension(*) :: vecs_array
         integer(c_int), value :: l_start, n_left, r_start, n_right, with_w
         integer(c_long_long) :: w_vec
         type(c_ptr), value :: out
         PetscReal :: w_norm_sq
         integer(c_int) :: done
      end subroutine sstep_fused_dots_kokkos

      subroutine sstep_project_kokkos(vecs_array, n_old, n_cols, X, done) &
         bind(c, name="sstep_project_kokkos")
         use iso_c_binding
         integer(c_long_long), dimension(*) :: vecs_array
         integer(c_int), value :: n_old, n_cols
         type(c_ptr), value :: X
         integer(c_int) :: done
      end subroutine sstep_project_kokkos

   end interface

   interface

      subroutine sstep_apply_inverse_kokkos(vecs_array, n_old, n_cols, R_inv, done) &
         bind(c, name="sstep_apply_inverse_kokkos")
         use iso_c_binding
         integer(c_long_long), dimension(*) :: vecs_array
         integer(c_int), value :: n_old, n_cols
         type(c_ptr), value :: R_inv
         integer(c_int) :: done
      end subroutine sstep_apply_inverse_kokkos

   end interface

   interface

      subroutine calculate_and_build_sai_z_kokkos(A_ff_array, A_cf_array, sparsity_array, &
                  reuse_int_reuse_mat, reuse_array, z_array, no_approx_solve_int) &
         bind(c, name="calculate_and_build_sai_z_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_ff_array, A_cf_array, sparsity_array
         integer(c_long_long) :: reuse_array, z_array
         integer(c_int), value :: reuse_int_reuse_mat
         integer(c_int), value :: no_approx_solve_int
      end subroutine calculate_and_build_sai_z_kokkos

   end interface

   interface

      subroutine mat_duplicate_copy_plus_diag_kokkos(A_array, reuse_int, B_array) &
         bind(c, name="mat_duplicate_copy_plus_diag_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
         integer(c_int), value :: reuse_int
      end subroutine mat_duplicate_copy_plus_diag_kokkos         
 
   end interface   

   interface

      subroutine mat_mult_one_entry_per_row_kokkos(A_array, B_array, success_int, C_array) &
         bind(c, name="mat_mult_one_entry_per_row_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, B_array
         integer(c_int) :: success_int
         integer(c_long_long) :: C_array
      end subroutine mat_mult_one_entry_per_row_kokkos

   end interface

   interface

      subroutine mat_mult_r_one_point_ap_kokkos(R_array, A_array, B_array, success_int, C_array) &
         bind(c, name="mat_mult_r_one_point_ap_kokkos")
         use iso_c_binding
         integer(c_long_long) :: R_array, A_array, B_array
         integer(c_int) :: success_int
         integer(c_long_long) :: C_array
      end subroutine mat_mult_r_one_point_ap_kokkos

   end interface

   interface

      subroutine mat_mult_r_one_point_ap_raw_kokkos(R_array, A_array, B_array, success_int, raw_handle) &
         bind(c, name="mat_mult_r_one_point_ap_raw_kokkos")
         use iso_c_binding
         integer(c_long_long) :: R_array, A_array, B_array
         integer(c_int) :: success_int
         integer(c_long_long) :: raw_handle
      end subroutine mat_mult_r_one_point_ap_raw_kokkos

   end interface

   interface

      subroutine rap_raw_drop_kokkos(raw_handle, tol, B_array, relative_max_row_tol_int, lump_int, &
               allow_drop_diagonal_int, allow_diag_strength_int, allow_alias_int, raw_shell_int) &
         bind(c, name="rap_raw_drop_kokkos")
         use iso_c_binding
         integer(c_long_long) :: raw_handle
         PetscReal, value :: tol
         integer(c_long_long) :: B_array
         integer(c_int), value :: relative_max_row_tol_int, lump_int, allow_drop_diagonal_int
         integer(c_int), value :: allow_diag_strength_int, allow_alias_int, raw_shell_int
      end subroutine rap_raw_drop_kokkos

      subroutine raw_shell_kind_kokkos(A_array, kind) &
         bind(c, name="raw_shell_kind_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_int) :: kind
      end subroutine raw_shell_kind_kokkos

      subroutine raw_shell_nnzs_kokkos(A_array, nnzs_local, nnzs_nonlocal) &
         bind(c, name="raw_shell_nnzs_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         PetscInt :: nnzs_local, nnzs_nonlocal
      end subroutine raw_shell_nnzs_kokkos

      subroutine raw_shell_assemble_kokkos(A_array) &
         bind(c, name="raw_shell_assemble_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
      end subroutine raw_shell_assemble_kokkos

   end interface

   interface

      subroutine mat_mult_raw_kokkos(A_array, B_array, raw_handle) &
         bind(c, name="mat_mult_raw_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array, B_array
         integer(c_long_long) :: raw_handle
      end subroutine mat_mult_raw_kokkos

      subroutine raw_copy_to_mat_kokkos(raw_handle, B_array) &
         bind(c, name="raw_copy_to_mat_kokkos")
         use iso_c_binding
         integer(c_long_long) :: raw_handle
         integer(c_long_long) :: B_array
      end subroutine raw_copy_to_mat_kokkos

      subroutine mat_mult_mat_raw_kokkos(A_array, b_handle, raw_handle) &
         bind(c, name="mat_mult_mat_raw_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: b_handle, raw_handle
      end subroutine mat_mult_mat_raw_kokkos

      subroutine raw_shell_from_handle_kokkos(raw_handle, B_array) &
         bind(c, name="raw_shell_from_handle_kokkos")
         use iso_c_binding
         integer(c_long_long) :: raw_handle
         integer(c_long_long) :: B_array
      end subroutine raw_shell_from_handle_kokkos

      subroutine raw_free_kokkos(raw_handle) &
         bind(c, name="raw_free_kokkos")
         use iso_c_binding
         integer(c_long_long) :: raw_handle
      end subroutine raw_free_kokkos

      subroutine compute_R_from_raw_Z_drop_kokkos(raw_handle, scale, global_row_start, indices_fine, &
                     indices_coarse, indices_orig, tol, B_array, raw_shell_int) &
         bind(c, name="compute_R_from_raw_Z_drop_kokkos")
         use iso_c_binding
         integer(c_long_long) :: raw_handle
         PetscReal, value :: scale
         PetscInt, value :: global_row_start
         integer(c_long_long) :: indices_fine, indices_coarse, indices_orig
         PetscReal, value :: tol
         integer(c_long_long) :: B_array
         integer(c_int), value :: raw_shell_int
      end subroutine compute_R_from_raw_Z_drop_kokkos

   end interface

   interface   
      
      subroutine MatAXPY_kokkos(A_array, alpha, B_array) &
         bind(c, name="MatAXPY_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
         PetscScalar, value :: alpha
      end subroutine MatAXPY_kokkos         
 
   end interface
   
   interface   
      
      subroutine MatCreateSubMatrix_kokkos(A_array, is_row, is_col, &
                     reuse_int, B_array, &
                     kokkos_is_views_handle, &
                     our_level, is_row_fine_int, is_col_fine_int, raw_shell_int) &
         bind(c, name="MatCreateSubMatrix_kokkos")
         use iso_c_binding
         integer(c_long_long) :: A_array
         integer(c_long_long) :: B_array
         integer(c_long_long) :: is_row, is_col
         type(c_ptr), value :: kokkos_is_views_handle
         integer(c_int), value :: our_level, is_row_fine_int, is_col_fine_int, reuse_int, raw_shell_int

      end subroutine MatCreateSubMatrix_kokkos

   end interface

! -------------------------------------------------------------------------------------------------------------------------------

end module c_petsc_interfaces

