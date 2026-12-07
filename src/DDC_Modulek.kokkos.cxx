// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"
#include <iostream>

// The definition of the device copy of the cf markers on a given level 
// is stored in Device_Datak.kokkos.cxx and imported as extern from 
// kokkos_helper.hpp

//------------------------------------------------------------------------------------------------------------------------

// The (zero-based) bin of a diagonal dominance ratio, with n_bins - 1 bins between 0 and 1
// and a ratio of exactly 1 going in the last of those bins
// The top bin takes the ratios greater than 1, along with negative or NaN ratios
// Those rows are not diagonally dominant and we always swap all of them
// We test in floating point first so we never convert NaN or a huge value to an int
KOKKOS_INLINE_FUNCTION int ddc_bin(const PetscReal ratio, const int n_bins)
{
   if (ratio >= 0 && ratio <= 1)
   {
      // This is done in PetscReal so that in single precision we get the same bin as the cpu version
      const int bin = int(floor(ratio * PetscReal(n_bins - 1)));
      return bin < n_bins - 2 ? bin : n_bins - 2;
   }
   return n_bins - 1;
}

//------------------------------------------------------------------------------------------------------------------------

// ddc cleanup but on the device - uses the global variable cf_markers_local_d
// This no longer copies back to the host pointer cf_markers_local at the end
// You have to explicitly call copy_cf_markers_d2h(cf_markers_local) to do this
PETSC_INTERN void ddc_kokkos(Mat *input_mat, const PetscReal fraction_swap, const PetscReal max_dd_ratio, const PetscReal max_dd_ratio_achieved, PetscReal *random_numbers)
{
   // Can't use the global directly within the parallel 
   // regions on the device
   intKokkosView cf_markers_d = cf_markers_local_d;  
   PetscScalarKokkosView diag_dom_ratio_d = diag_dom_ratio_local_d;
   PetscIntKokkosView is_fine_local_d;

   const int match_cf = -1; // F_POINT == -1
   create_cf_is_device_kokkos(input_mat, match_cf, is_fine_local_d);
   PetscInt local_rows_aff = is_fine_local_d.extent(0);

   bool trigger_dd_ratio_compute = max_dd_ratio > 0;
   auto exec = PetscGetKokkosExecutionSpace();   

   // Do a fixed alpha_diag
   PetscInt search_size;
   if (fraction_swap < 0) {
      // We have to look through all the local rows
      search_size = local_rows_aff;
   }
   // Or pick alpha_diag based on the worst % of rows
   else {
      // Only need to go through the biggest % of indices
      PetscInt one = 1;
      
      // If we are trying to hit a given max_dd_ratio, then we need to continue coarsening, even
      // if we only change one dof at a time
      if (trigger_dd_ratio_compute)
      {
         search_size = std::max(one, static_cast<PetscInt>(double(local_rows_aff) * fraction_swap));
      }
      // If we're not trying to hit a given max_dd_ratio, then if fraction_swap is small
      // we allow it to just not swap anything if the number of local rows is small
      // This stops many lower levels in parallel where we are only changing one dof at a time
      else
      {
         search_size = static_cast<PetscInt>(double(local_rows_aff) * fraction_swap);
      }
   }
   
   if (trigger_dd_ratio_compute) 
   {
      // ~~~~~~~~~~~~~~~
      // Ratio not met - use PMIS-based independent set to swap F points
      // This mirrors the CPU ddc_cpu logic when trigger_dd_ratio_compute is true
      // We build an independent set in Aff + Aff^T with a measure given by the
      // diagonal dominance ratio, swap those to C points, and let the outer loop
      // recompute
      // The set is built straight from A rather than an extracted Aff: every point other than
      // the F points still above the target ratio starts out assigned, so the only edges are
      // the entries of Aff, and the local and global orders of the F points are those of Aff,
      // so the ties break the same way
      // ~~~~~~~~~~~~~~~
      {
         PetscInt local_rows, local_cols;
         PetscCallVoid(MatGetLocalSize(*input_mat, &local_rows, &local_cols));

         // The measure and cf_markers for the rows of A
         // Assigned (as C) unless they're an F point that may swap
         PetscScalarKokkosView measure_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "measure_d"), local_rows);
         intKokkosView cf_markers_swap_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "cf_markers_swap_d"), local_rows);
         Kokkos::deep_copy(exec, measure_d, PETSC_MAX_REAL);
         Kokkos::deep_copy(exec, cf_markers_swap_d, 1);

         // Copy the random numbers from host to device
         // These are generated in the Fortran wrapper so CPU and Kokkos use the same randoms
         // The random number of an F point is that of its row in Aff
         PetscScalarKokkosViewHost random_h(random_numbers, local_rows_aff);
         PetscScalarKokkosView random_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "random_d"), local_rows_aff);
         Kokkos::deep_copy(exec, random_d, random_h);
         PetscCallVoid(PetscLogCpuToGpu(local_rows_aff * sizeof(PetscReal)));

         const PetscReal max_scale = std::max(10.0, max_dd_ratio_achieved * 2.0);
         const PetscReal target_ratio = max_dd_ratio;

         // Build the measure:
         // The PMISR tags the smallest measure as F points
         // So we feed in measure = max(10, max_achieved*2) - (diag_dom_ratio - random/1e10)
         // which picks the biggest diagonal dominance ratio
         // We have to ensure abs(measure) >= 1 as PMISR sets anything with measure < 1 as F directly
         // Points already below the target ratio keep a measure of PETSC_MAX_REAL and stay C
         // so they won't be swapped
         Kokkos::parallel_for(
            Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA(PetscInt i) {
               if (!(diag_dom_ratio_d(i) < target_ratio)) {
                  const PetscInt row = is_fine_local_d(i);
                  measure_d(row) = max_scale - (diag_dom_ratio_d(i) - random_d(i) / 1e10);
                  cf_markers_swap_d(row) = 0;
               }
         });

         // As many steps as necessary
         pmisr_existing_measure_from_matrix_kokkos(input_mat, -1, measure_d, cf_markers_swap_d);

         // Swap the F-tagged points in cf_markers_d
         Kokkos::parallel_for(
            Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA(PetscInt i) {
               const PetscInt idx = is_fine_local_d(i);
               if (cf_markers_swap_d(idx) == -1) cf_markers_d(idx) *= -1; // F_POINT
         });
         Kokkos::fence();
      }
      return;
   }

   // Can't put this above because of collective operations in parallel (namely the MatDiagDomRatio_kokkos)
   // If we have local points to swap
   if (search_size > 0)
   {
      // If we reach here then we want to swap some local F points to C points

      // Do a fixed alpha_diag
      if (fraction_swap < 0)
      {
         const PetscReal swap_dom_val = -fraction_swap;

         // Go and swap F points to C points
         Kokkos::parallel_for(
            Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA(PetscInt i) {

               if (diag_dom_ratio_d(i) != 0.0 && diag_dom_ratio_d(i) >= swap_dom_val)
               {
                  // This is the actual numbering in A, rather than Aff
                  PetscInt idx = is_fine_local_d(i);
                  cf_markers_d(idx) *= -1;
               }
         });
      }
      // Otherwise swap the worst search_size rows
      else
      {
         // Create device memory for bins
         auto dom_bins_d = PetscIntKokkosView("dom_bins_d", 1001);
         Kokkos::deep_copy(exec, dom_bins_d, 0);
         const int n_bins = dom_bins_d.extent(0);

         // Bin the diagonal dominance ratio
         Kokkos::parallel_for(
            Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA(PetscInt i) {

            // Rows that only have a diagonal entry are never swapped, so we don't bin them
            // Has to be atomic as many threads from different rows
            // may be writing to the same bin
            if (diag_dom_ratio_d(i) != 0.0) Kokkos::atomic_add(&dom_bins_d(ddc_bin(diag_dom_ratio_d(i), n_bins)), 1);
         });

         // Parallel scan to inclusive sum the number of entries we have in 
         // the bins
         Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n_bins), KOKKOS_LAMBDA (const PetscInt i, PetscInt& update, const bool final) {
            // Inclusive scan
            update += dom_bins_d(i);         
            if (final) {
               dom_bins_d(i) = update; // only update array on final pass
            }
         });        

         // Now if we reduce how many are > the search_size, we know the bin boundary we want
         // This is the (zero-based) bin that the n_th element is in
         int bin_boundary = 0;  
         Kokkos::parallel_reduce ("ReductionBin", Kokkos::RangePolicy<>(exec, 0, n_bins), KOKKOS_LAMBDA (const int i, int& update) {
            if (dom_bins_d(i) > dom_bins_d(n_bins-1) - search_size) update++;
         }, bin_boundary);   
         bin_boundary = n_bins - bin_boundary;

         // The number of rows in the bins below bin_boundary, in those up to and including it
         // and in all the bins
         PetscInt sum_below = 0, sum_upto = 0, sum_all = 0;
         Kokkos::parallel_reduce ("ReductionBinCounts", Kokkos::RangePolicy<>(exec, 0, n_bins), KOKKOS_LAMBDA (const int i, PetscInt& below, PetscInt& upto, PetscInt& all) {
            if (i == bin_boundary - 1) below += dom_bins_d(i);
            if (i == bin_boundary) upto += dom_bins_d(i);
            if (i == n_bins - 1) all += dom_bins_d(i);
         }, sum_below, sum_upto, sum_all);

         // We swap every row in the bins above bin_boundary, and then only as many rows
         // from bin_boundary itself as we need to swap search_size rows in total
         // Unless they have a ratio greater than 1, we never swap more than search_size rows,
         // so we can never swap every F point (unless the fraction asks for that), e.g., if
         // every row has the same ratio they are all in one bin
         // We always swap all the rows with a ratio greater than 1 (the top bin), even if
         // that is more than search_size rows
         const int64_t bin_count = sum_upto - sum_below;
         const int64_t bin_swap = (bin_boundary == n_bins - 1) ? bin_count : search_size - (sum_all - sum_upto);

         // If we have fewer than search_size rows that aren't just a diagonal entry
         // then we swap all of them
         const int bin_first = (sum_all < search_size) ? -1 : bin_boundary;

         // Go and swap F points to C points
         // We don't sort within bin_boundary, the rows in it have the same ratio to within
         // the width of a bin
         // Instead we take bin_swap of its bin_count rows evenly spaced in the local ordering,
         // rather than the first bin_swap rows, so the rows we swap are not all next to each other
         // The scan counts the rows of bin_boundary in the local ordering
         Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA (const PetscInt i, int64_t& bin_seen, const bool final) {

            // Rows that only have a diagonal entry are never swapped
            if (diag_dom_ratio_d(i) == 0.0) return;

            const int bin = ddc_bin(diag_dom_ratio_d(i), n_bins);
            bool swap = bin > bin_first;
            if (bin == bin_first)
            {
               bin_seen++;
               swap = (bin_seen * bin_swap) / bin_count != ((bin_seen - 1) * bin_swap) / bin_count;
            }
            if (final && swap)
            {
               // This is the actual numbering in A, rather than Aff
               PetscInt idx = is_fine_local_d(i);
               cf_markers_d(idx) *= -1;
            }
         });
      }
      // Ensure we're done before we exit
      Kokkos::fence(); 
   }   

   return;
}

//------------------------------------------------------------------------------------------------------------------------