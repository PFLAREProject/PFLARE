#if !defined (REPARTITION_KOKKOS_DEF_H)
#define REPARTITION_KOKKOS_DEF_H

// Shared by the device partitioner (Repartitionk.kokkos.cxx) and the device migration
// (Repartition_Migratek.kokkos.cxx)

#include "kokkos_helper.hpp"

#if !defined(PETSC_HAVE_MPIUNI)

// Defined in C_PETSc_Routines.c
PETSC_INTERN void RepartitionIndexFromRanks_c(MPI_Comm comm, IS *proc_is, IS *index);

using Int64KokkosView = Kokkos::View<PetscInt64 *, DefaultMemorySpace>;
using CharKokkosView = Kokkos::View<char *, DefaultMemorySpace>;
using KeyKokkosView = Kokkos::View<uint64_t *, DefaultMemorySpace>;

// Runs row_body(t, i) once for every row i in [0, nrows), one thread per row with vector lanes
// for the row's entries (the same pattern as pmisr_rows_team_vector)
template <class RowBody>
void rp_rows_team_vector(const PetscInt nrows, const double avg_row_nnz, const RowBody &row_body)
{
   if (nrows == 0) return;
   auto exec = PetscGetKokkosExecutionSpace();
   int vector_length = 1;
   while (2 * vector_length <= avg_row_nnz && vector_length < 32) vector_length *= 2;
   vector_length = std::min(vector_length, Kokkos::TeamPolicy<>::vector_length_max());
   auto body = KOKKOS_LAMBDA(const KokkosTeamMemberType &t) {
      const PetscInt row_start = static_cast<PetscInt>(t.league_rank()) * t.team_size();
      const PetscInt row_end = row_start + t.team_size() < nrows ? row_start + t.team_size() : nrows;
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, row_start, row_end), [&](const PetscInt i) { row_body(t, i); });
   };
   Kokkos::TeamPolicy<> probe(exec, 1, 1, vector_length);
   int team_size = std::max(1, 256 / vector_length);
   team_size = std::min(team_size, probe.team_size_max(body, Kokkos::ParallelForTag()));
   const int league_size = static_cast<int>((nrows + team_size - 1) / team_size);
   Kokkos::parallel_for(Kokkos::TeamPolicy<>(exec, league_size, team_size, vector_length), body);
}

// ~~~~~~~~~~~~
// The result of the partitioner kept on the device (a "targets handle"), and what the device
// migration works out from it the first time it is needed (rp_number_rows)
// ~~~~~~~~~~~~
struct RepartitionTargets {
   MPI_Comm comm = MPI_COMM_NULL;
   // The number of local rows and the rank each one goes to
   PetscInt n = 0;
   PetscIntKokkosView newproc_d;
   // Every row stays where it is (nothing to merge)
   bool identity = false;

   // Filled by rp_number_rows
   bool numbered = false;
   // The local rows ordered by the rank they go to, then by row: the rows for one rank are one
   // "segment" of this order
   PetscIntKokkosView perm_d;
   // The new global number of every local row
   PetscIntKokkosView newnum_d;
   // One entry per segment, in increasing rank: the rank, and where the segment starts in perm_d
   // (seg_first has one more entry, n, after the last segment; seg_first_d is a device copy)
   std::vector<PetscMPIInt> seg_rank;
   std::vector<PetscInt> seg_first;
   PetscIntKokkosView seg_first_d;
   // One entry per rank that sends rows here, in increasing rank: the rank and how many rows
   std::vector<PetscMPIInt> src_rank;
   std::vector<PetscInt> src_rows;
   // This rank's rows in the new layout
   PetscInt new_n = 0, new_start = 0;
};

// The index set that migrates the rows with MatCreateSubMatrix from the target rank of every
// local row, as the ParMETIS path makes it (this is the only host copy of the targets)
inline void rp_index_from_targets(MPI_Comm comm, const PetscInt n, const PetscIntKokkosView &newproc_d, IS *index)
{
   PetscInt *newproc_idx;
   PetscCallAbort(comm, PetscMalloc1(n, &newproc_idx));
   if (n > 0)
   {
      Kokkos::deep_copy(Kokkos::View<PetscInt *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(newproc_idx, n), newproc_d);
      PetscCallAbort(comm, PetscLogGpuToCpu(n * sizeof(PetscInt)));
   }
   IS proc_is;
   PetscCallAbort(comm, ISCreateGeneral(comm, n, newproc_idx, PETSC_OWN_POINTER, &proc_is));
   RepartitionIndexFromRanks_c(comm, &proc_is, index);
}

#endif

#endif
