// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"
#include <iostream>

// The definition of the device copy of the cf markers on a given level 
// is stored in Device_Datak.kokkos.cxx and imported as extern from 
// kokkos_helper.hpp

//------------------------------------------------------------------------------------------------------------------------

// If the fixed fraction DDC would swap at least this share of the local F points, because
// many rows are in the same bin, it only swaps the fraction
// Must match PFLARE_DDC_MAX_SWAP_SHARE in Pflare_Parameters.F90
static constexpr PetscReal ddc_max_swap_share = 0.7;

// The (zero-based) bin of a diagonal dominance ratio, with n_bins bins between 0 and 1
// The top bin also takes ratios above one, along with negative or NaN ratios
// We test in floating point first so we never convert NaN or a huge value to an int
// This is done in PetscReal so that in single precision we get the same bin as the cpu version
KOKKOS_INLINE_FUNCTION int ddc_bin(const PetscReal ratio, const int n_bins)
{
   const PetscReal scaled = ratio * PetscReal(n_bins);
   if (scaled >= 0 && scaled < PetscReal(n_bins - 1)) return int(floor(scaled));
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

      // Create device memory for bins
      auto dom_bins_d = PetscIntKokkosView("dom_bins_d", 1000);
      Kokkos::deep_copy(exec, dom_bins_d, 0);
      const int n_bins = dom_bins_d.extent(0);

      // Bin the diagonal dominance ratio
      if (fraction_swap > 0)
      {
         Kokkos::parallel_for(
            Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA(PetscInt i) {

            // Let's bin the entry
            // Has to be atomic as many threads from different rows
            // may be writing to the same bin
            Kokkos::atomic_add(&dom_bins_d(ddc_bin(diag_dom_ratio_d(i), n_bins)), 1);
         });
      }

      PetscReal swap_dom_val;
      // If we only swap search_size rows, the (zero-based) bin the n_th element is in,
      // the number of rows in it and the number of those to swap
      bool cap_swap = false;
      int bin_first = 0;
      int64_t bin_count = 0, bin_swap = 0;
      // Do a fixed alpha_diag
      if (fraction_swap < 0){
         swap_dom_val = -fraction_swap;
      }
      // Otherwise swap everything bigger than a fixed fraction
      else{

         // Parallel scan to inclusive sum the number of entries we have in 
         // the bins
         Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, dom_bins_d.extent(0)), KOKKOS_LAMBDA (const PetscInt i, PetscInt& update, const bool final) {
            // Inclusive scan
            update += dom_bins_d(i);         
            if (final) {
               dom_bins_d(i) = update; // only update array on final pass
            }
         });        

         // Now if we reduce how many are > the search_size, we know the bin boundary we want
         int bin_boundary = 0;  
         Kokkos::parallel_reduce ("ReductionBin", Kokkos::RangePolicy<>(exec, 0, dom_bins_d.extent(0)), KOKKOS_LAMBDA (const int i, int& update) {
            if (dom_bins_d(i) > dom_bins_d(dom_bins_d.extent(0)-1) - search_size) update++;
         }, bin_boundary);   

         bin_boundary = dom_bins_d.extent(0) - bin_boundary;                
         swap_dom_val = double(bin_boundary) / double(dom_bins_d.extent(0));

         // That can swap many more rows than search_size, if many rows are in the same bin
         // e.g., if every row has the same ratio we would be left with no local F points at all
         // This also happens if almost every row has the same ratio, e.g., on a structured grid
         // where the first pass gives an Aff with the same weak connections in every interior row
         // and only the boundary rows differ
         // If it would swap at least ddc_max_swap_share of the local F points we only
         // swap search_size rows instead
         PetscInt swap_count = 0;
         Kokkos::parallel_reduce ("ReductionSwapCount", Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA (const PetscInt i, PetscInt& update) {
            if (diag_dom_ratio_d(i) != 0.0 && diag_dom_ratio_d(i) >= swap_dom_val) update++;
         }, swap_count);
         cap_swap = swap_count > search_size &&
               PetscReal(swap_count) >= ddc_max_swap_share * PetscReal(local_rows_aff);

         if (cap_swap)
         {
            // The rows with a ratio greater than 1 are not diagonally dominant and we always
            // swap all of them, even if that is more than search_size rows
            // The rows with a ratio of zero (only a diagonal in Aff) are never swapped
            PetscInt above_one_count = 0, zero_count = 0;
            Kokkos::parallel_reduce ("ReductionAboveOne", Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA (const PetscInt i, PetscInt& above, PetscInt& zero) {
               if (diag_dom_ratio_d(i) > 1) above++;
               if (diag_dom_ratio_d(i) == 0.0) zero++;
            }, above_one_count, zero_count);

            // The zero rows are all in the bottom bin, take them out of the inclusive sums
            // so we never count them below
            if (zero_count > 0)
            {
               Kokkos::parallel_for(
                  Kokkos::RangePolicy<>(exec, 0, n_bins), KOKKOS_LAMBDA(const int i) {
                     dom_bins_d(i) -= zero_count;
               });
            }

            // The number of non-zero rows with a ratio of 1 or less, and how many of them we still have to swap
            const PetscInt le_one_count = local_rows_aff - above_one_count - zero_count;
            const PetscInt cap_size = search_size - above_one_count;

            // If there are none left to swap, bin_first is above the top bin
            bin_first = n_bins;
            bin_count = 1;
            bin_swap = 0;
            if (cap_size > 0)
            {
               // Find which bin the n_th element of those rows is in
               // The rows with a ratio greater than 1 are all in the top bin, so the
               // inclusive sums of the bins below the top bin don't include them
               int bin_boundary_cap = 0;
               Kokkos::parallel_reduce ("ReductionBinCap", Kokkos::RangePolicy<>(exec, 0, n_bins - 1), KOKKOS_LAMBDA (const int i, int& update) {
                  if (dom_bins_d(i) <= le_one_count - cap_size) update++;
               }, bin_boundary_cap);

               // The number of rows in the bins below bin_boundary_cap, and in those up to and including it
               PetscInt sum_below = 0, sum_upto = 0;
               Kokkos::parallel_reduce ("ReductionBinCounts", Kokkos::RangePolicy<>(exec, 0, n_bins), KOKKOS_LAMBDA (const int i, PetscInt& below, PetscInt& upto) {
                  if (i == bin_boundary_cap - 1) below += dom_bins_d(i);
                  if (i == bin_boundary_cap) upto += dom_bins_d(i);
               }, sum_below, sum_upto);
               if (bin_boundary_cap == n_bins - 1) sum_upto = le_one_count;

               // We swap every row in the bins above bin_boundary_cap, and then only as many rows
               // from bin_boundary_cap itself as we need to swap cap_size rows in total
               bin_first = bin_boundary_cap;
               bin_count = sum_upto - sum_below;
               bin_swap = cap_size - (le_one_count - sum_upto);
            }
         }
      }

      // Go and swap F points to C points
      if (!cap_swap)
      {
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
      // Only swap search_size rows
      else
      {
         // We don't sort within bin_first
         // Instead we take bin_swap of its bin_count rows evenly spaced in the local ordering,
         // rather than the first bin_swap rows, so the rows we swap are not all next to each other
         // The scan counts the rows of bin_first in the local ordering
         Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, local_rows_aff), KOKKOS_LAMBDA (const PetscInt i, int64_t& bin_seen, const bool final) {

            // We always swap the rows with a ratio greater than 1
            // and never swap a row that only has a diagonal in Aff
            bool swap = diag_dom_ratio_d(i) != 0.0;
            if (swap && !(diag_dom_ratio_d(i) > 1))
            {
               const int bin = ddc_bin(diag_dom_ratio_d(i), n_bins);
               swap = bin > bin_first;
               if (bin == bin_first)
               {
                  bin_seen++;
                  swap = (bin_seen * bin_swap) / bin_count != ((bin_seen - 1) * bin_swap) / bin_count;
               }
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