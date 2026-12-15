// Our petsc kokkos definitions - has to go first
#include "repartition_kokkos.hpp"
#include <petscblaslapack.h>
#include <Kokkos_Sort.hpp>
#include <KokkosSparse_SortCrs.hpp>
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <vector>


//------------------------------------------------------------------------------------------------------------------------
// Device partitioner for PCAIR processor agglomeration (-pc_air_processor_agglom_type device)
//
// Input: a square parallel Kokkos AIJ matrix (or a raw shell) and new_size. Output: the IS that
// MatCreateSubMatrix uses to move every row to its new rank, as the ParMETIS path produces, or
// the target rank of every row left on the device (a targets handle) for the device migration
// (Repartition_Migratek.kokkos.cxx), which moves the matrices to their new ranks without the host.
// Goal: new_size groups of rows, each holding at most 1.05x the average nonzeros, with few
// nonzeros whose row and column are in different groups (the "cut").
//
// Step 1 (device and host, small): the groups start from clumps of rows.
//   a. With more than 24 ranks, each rank counts the nonzeros it has into every other rank,
//      giving a rank graph that is gathered on one rank. That rank splits the ranks into
//      blocks of about 16, or bigger if needed for a block to make about 4 groups or more
//      (up to 256 ranks; with more ranks than that merging into each handful of groups,
//      every block is one group of whole ranks) (a few candidates: runs of consecutive ranks, plus METIS on the rank graph if PETSc has
//      ParMETIS, improved by moving and swapping single ranks, rp_refine_grouping, about
//      linear in the number of ranks). Each block gets a whole number of the groups, and
//      ranks then move between neighbouring blocks so each block's nonzeros match that
//      number. With 24 ranks or fewer there is one block and no rank graph.
//   b. In each block that makes more than one group, every rank cuts its rows into clumps on
//      the device, grown from seeds over the local entries. A block has 128 clumps for each
//      of its groups (at most 4096), shared between its ranks by their nonzeros: 64 a rank
//      when 16 ranks merge into 8, down to one a rank when very many merge. On a rank with
//      very many rows, small clumps (16 times the entries of a row) are grown first and the
//      clumps are grown over those, which bounds the passes. It then sends its clump graph
//      (the nonzeros of each clump and between clumps: a few thousand numbers) to the first
//      rank of its block. That rank splits the block's clump graph into the block's groups
//      by recursive spectral bisection (rp_spectral_parts; a Lanczos iteration and a small
//      LAPACK eigensolve), improves the split by moving single clumps, and sends each
//      clump's group back. It also tries the groups of whole ranks that rp_group_ranks makes
//      on the same graph (which calls METIS on that small graph if PETSc has ParMETIS and
//      the block has more than 10 ranks) and keeps them if their cut is lower. So the groups
//      can cut through ranks along the strong couplings, which grouping whole ranks cannot,
//      and no rank ever holds more than its block's clump graph (the block's clump budget
//      plus one vertex for each of its ranks).
//   Merging onto one rank skips all of this.
// Step 2 (flow, only if a group is over 1.05x the average): the group weights are evened
//   out by a diffusion on the graph of groups, moving whole layers of rows inward from the
//   group boundaries (see "Step 2, the flow" before the sweeps).
// Step 3 (device, up to 20 sweeps): rows near group boundaries move, in the style of Jet.
//   Each sweep counts the connections of each row to every group (its own entries and the
//   entries pointing at it), proposes moves that gain, rechecks each proposal assuming
//   higher-priority neighbours also move (the "afterburner"), lets each group take rows only
//   while it has room, then lets overweight groups shed their cheapest rows to lighter
//   neighbours. The best partition seen (balanced first, then lowest cut) is kept.
// Finally each group goes to the rank that already holds most of its nonzeros.
//
// Memory: the matrix is only read in place (no copy, transpose or migration). Counts for
// entries that point at a row from other ranks are pushed to ghost rows and sent back along
// the matrix's halo PetscSF (through its multi-SF). Extra device memory scales with rows,
// ghosts and halo pairs, not nonzeros. The largest part is a record of (group, count) slots
// for every row, ghost and halo pair: 4 slots (9 ints) to start with. A row that touches more
// other groups than that does not move that sweep; only if more than 1% of the rows do (a
// small level split into many groups) are the slots doubled on every rank, up to 16 (33 ints).
// Step 1 adds two ints and a byte per row while the clumps grow, then two ints per row and one
// per ghost until the clumps have their groups (all freed before the sweeps), two ints per
// ghost for the clump graph, two ints for each clump a rank of this rank's block could have
// (64 times the ranks of the block), an int per rank, and a clump graph of at most 64 x (64 +
// the clumps of the block next to this rank) counts. With blocks, the rank graph adds an int
// and a 64 bit int per ghost.
// On top of that, every rank holds a few numbers per group (the per-sweep reduction is over the
// groups) and, during the flow, a few per flow edge (every rank gets the flows); the per-layer
// weights and each batch's work are only over the edges out of this rank's own groups.
//
// Ranks without rows run exactly the same code as the ranks with rows, with empty arrays:
// the same PetscSF calls on the halo SF and its multi-SF, and the same reductions on the
// matrix's communicator, in the same order (they add zeros). Every decision that changes
// what is communicated is taken from reduced values or from the layout, so all ranks follow the
// same branches.
// That works with any PetscSF type (neighbourhood collectives included) and needs no
// communicator of the ranks with rows.
//------------------------------------------------------------------------------------------------------------------------

#if !defined(PETSC_HAVE_MPIUNI)

namespace {

// Number of loss buckets used by the rebalance
constexpr int RP_BUCKETS = 16;
// No limit on what a group takes
constexpr PetscInt64 RP_BIG = PETSC_INT64_MAX / 4;
// The count of same group entries and of cut entries of a row are summed in one 64 bit integer
constexpr PetscInt64 RP_CUT_ONE = PetscInt64(1) << 32;
// The top bit of the own group count of a row's record: some slot add for the row failed
constexpr int RP_OWN_OVF = std::numeric_limits<int>::min(), RP_OWN_MASK = std::numeric_limits<int>::max();
// The most (group, count) slots a row has
constexpr int RP_MAX_SLOTS = 16;
// The slots only grow if more than one row in this many touches more groups than they hold
constexpr PetscInt64 rp_ovf_fraction = 100;
// The flow (see "Step 2, the flow"): at most this many rounds, layers labelled between
// communications, layers in all, and iterations of the diffusion solve
constexpr int rp_flow_rounds = 3, rp_flow_batch = 32, rp_flow_max_layers = 8192, rp_flow_cg_its = 2000;
// Step 1 (see the top of the file): the ranks in a block, the most clumps a rank makes and how
// many clumps a new group should be made of, the rows of a small clump as a multiple of the
// non-zeros of a row (and the fewest), the fewest small clumps in a clump for small clumps to
// be used at all, the most passes that grow the small clumps and the clumps, and the most
// Lanczos steps of the spectral split
constexpr int rp_block_ranks = 16, rp_clumps_max = 64, rp_clumps_per_group = 128;
// The fewest groups a block should make, the most ranks in a block that is split into clumps,
// and the most clumps the ranks of a block share
constexpr int rp_block_groups_min = 4, rp_block_ranks_max = 256, rp_block_clumps = 4096;
constexpr PetscInt rp_small_stencils = 16, rp_small_rows_min = 64, rp_small_per_clump = 16;
constexpr int rp_grow_small = 64, rp_grow_large = 64, rp_lanczos_max = 150;
// A row or small clump that no clump has reached yet
constexpr int RP_NO_CLUMP = std::numeric_limits<int>::max();
// Sort keys are group (20 bits), priority (12 bits), local row (32 bits)
constexpr int RP_PRIO_MAX = 4095;
constexpr uint64_t RP_NOKEY = ~uint64_t(0);
// Row states within a sweep:
//  FREE        may propose a move
//  LOCKED      moved last sweep, so it cannot propose this sweep (stops rows bouncing back)
//  MOVER       proposal survived the afterburner; moves unless its target group is full
//  LP_MARGINAL in the gain bucket of a full group that is shared out; accepted in priority order
//  RB_CAND     in an overweight group, with a lighter neighbouring group to go to
//  RB_MARGINAL rebalance candidate in the shared-out loss bucket
//  RB_TAKEN    will move in the rebalance
//  SKIP        touches more other groups than its slots hold, so its counts are
//              incomplete: it does not move this sweep, in the moves or the rebalance
// Every row is back to FREE, LOCKED or SKIP at the end of a sweep.
constexpr char RP_FREE = 0, RP_LOCKED = 1, RP_MOVER = 2, RP_LP_MARGINAL = 3, RP_RB_CAND = 4, RP_RB_MARGINAL = 5, RP_RB_TAKEN = 6;
constexpr char RP_SKIP = 7;


// As rp_rows_team_vector, and returns the sum of what row_body(t, i, sum) adds to sum (add it
// in a Kokkos::single(Kokkos::PerThread(t), ...)), with one reduction rather than an atomic per row
template <class RowBody>
PetscInt64 rp_rows_team_vector_sum(const PetscInt nrows, const double avg_row_nnz, const RowBody &row_body)
{
   PetscInt64 result = 0;
   if (nrows == 0) return result;
   auto exec = PetscGetKokkosExecutionSpace();
   int vector_length = 1;
   while (2 * vector_length <= avg_row_nnz && vector_length < 32) vector_length *= 2;
   vector_length = std::min(vector_length, Kokkos::TeamPolicy<>::vector_length_max());
   auto body = KOKKOS_LAMBDA(const KokkosTeamMemberType &t, PetscInt64 &team_sum) {
      const PetscInt row_start = static_cast<PetscInt>(t.league_rank()) * t.team_size();
      const PetscInt row_end = row_start + t.team_size() < nrows ? row_start + t.team_size() : nrows;
      PetscInt64 rows_sum = 0;
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(t, row_start, row_end), [&](const PetscInt i, PetscInt64 &sum) { row_body(t, i, sum); }, rows_sum);
      Kokkos::single(Kokkos::PerTeam(t), [&]() { team_sum += rows_sum; });
   };
   Kokkos::TeamPolicy<> probe(exec, 1, 1, vector_length);
   int team_size = std::max(1, 256 / vector_length);
   team_size = std::min(team_size, probe.team_size_max(body, Kokkos::ParallelReduceTag()));
   const int league_size = static_cast<int>((nrows + team_size - 1) / team_size);
   Kokkos::parallel_reduce(Kokkos::TeamPolicy<>(exec, league_size, team_size, vector_length), body, result);
   return result;
}

// What rp_rows_scratch_sum hands its body: add(i, x) adds x to entry i of the output, summed in
// the team's scratch memory first, either densely or (for a long output) in a small hash table
// of the entries the team's rows touch, falling back to a global atomic if that is full
struct RpAdder {
   PetscInt64 *dense = nullptr;
   int *keys = nullptr;
   PetscInt64 *vals = nullptr;
   int hash_size = 0;
   PetscInt64 *global = nullptr;
   KOKKOS_INLINE_FUNCTION void operator()(const int i, const PetscInt64 x) const
   {
      if (dense)
      {
         Kokkos::atomic_add(&dense[i], x);
         return;
      }
      const unsigned h = (static_cast<unsigned>(i) * 2654435761u) % static_cast<unsigned>(hash_size);
      for (int probe = 0; probe < 32; probe++)
      {
         const int slot = static_cast<int>((h + probe) % static_cast<unsigned>(hash_size));
         int key = Kokkos::atomic_load(&keys[slot]);
         if (key == -1) key = Kokkos::atomic_compare_exchange(&keys[slot], -1, i);
         if (key == -1 || key == i)
         {
            Kokkos::atomic_add(&vals[slot], x);
            return;
         }
      }
      Kokkos::atomic_add(&global[i], x);
   }
};

// Runs body(v, add) for every row v in [0, n), where body adds into entries of out with add (see
// RpAdder). Many rows adding to the same few entries with global atomics serialise, so each
// team sums its rows in scratch memory and then adds each entry it touched to out once. A
// rank's rows only touch a few entries even when out is long (one per group), so a long out
// is summed in a small hash table rather than densely
template <class Body>
void rp_rows_scratch_sum(const PetscInt n, const Int64KokkosView &out, const Body &body)
{
   const size_t m = out.extent(0);
   if (n == 0 || m == 0) return;
   auto exec = PetscGetKokkosExecutionSpace();
   using ScratchI64 = Kokkos::View<PetscInt64 *, ScratchSpace, Kokkos::MemoryUnmanaged>;
   using ScratchInt = Kokkos::View<int *, ScratchSpace, Kokkos::MemoryUnmanaged>;
   const int hash_size = 1024;
   const bool dense = m <= static_cast<size_t>(hash_size);
   const size_t bytes = dense ? ScratchI64::shmem_size(m) : ScratchI64::shmem_size(hash_size) + ScratchInt::shmem_size(hash_size);
   const PetscInt rows_per_team = 2048;
   const int league_size = static_cast<int>((n + rows_per_team - 1) / rows_per_team);
   PetscInt64 *global = out.data();
   Kokkos::parallel_for(Kokkos::TeamPolicy<>(exec, league_size, Kokkos::AUTO).set_scratch_size(0, Kokkos::PerTeam(bytes)), \
            KOKKOS_LAMBDA(const KokkosTeamMemberType &t) {
      RpAdder add;
      add.global = global;
      ScratchI64 vals(t.team_scratch(0), dense ? m : static_cast<size_t>(hash_size));
      ScratchInt keys;
      const int n_entries = dense ? static_cast<int>(m) : hash_size;
      if (dense) add.dense = vals.data();
      else
      {
         keys = ScratchInt(t.team_scratch(0), hash_size);
         add.keys = keys.data();
         add.vals = vals.data();
         add.hash_size = hash_size;
      }
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, n_entries), [&](const int i) {
         vals(i) = 0;
         if (!dense) keys(i) = -1;
      });
      t.team_barrier();
      const PetscInt start = static_cast<PetscInt>(t.league_rank()) * rows_per_team;
      const PetscInt end = start + rows_per_team < n ? start + rows_per_team : n;
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, start, end), [&](const PetscInt v) { body(v, add); });
      t.team_barrier();
      Kokkos::parallel_for(Kokkos::TeamThreadRange(t, n_entries), [&](const int i) {
         if (vals(i) == 0) return;
         Kokkos::atomic_add(&global[dense ? i : keys(i)], vals(i));
      });
   });
}

// Sends records (a group then k numbers) to the owners of their groups and returns r numbers
// per record. For each group, the owner calls
//    reply(g, n, ranks, data, out)
// with the n records for g in increasing rank of the sender (ranks[i], data[i] its k numbers)
// and fills out[i] (r numbers) for each. Only the ranks that send or own a record exchange
// messages, so the volume is the records, not the number of groups. Collective
template <class Reply>
void rp_owner_exchange(MPI_Comm comm, const std::vector<PetscMPIInt> &owner, const int k, const int r, \
         const std::vector<PetscInt64> &records, std::vector<PetscInt64> &replies, const Reply &reply)
{
   const int rk = 1 + k;
   const size_t n_rec = records.size() / rk;
   // Our records in order of their owners
   std::vector<size_t> order(n_rec);
   for (size_t i = 0; i < n_rec; i++) order[i] = i;
   std::stable_sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
      return owner[records[a * rk]] < owner[records[b * rk]];
   });
   std::vector<PetscMPIInt> to_rank;
   std::vector<PetscMPIInt> to_count;
   std::vector<PetscInt64> send(records.size());
   for (size_t i = 0; i < n_rec; i++)
   {
      const PetscMPIInt o = owner[records[order[i] * rk]];
      if (to_rank.empty() || to_rank.back() != o)
      {
         to_rank.push_back(o);
         to_count.push_back(0);
      }
      to_count.back()++;
      std::copy(records.begin() + order[i] * rk, records.begin() + (order[i] + 1) * rk, send.begin() + i * rk);
   }
   PetscMPIInt n_from = 0, *from_rank = NULL, *from_count = NULL;
   PetscCallAbort(comm, PetscCommBuildTwoSided(comm, 1, MPI_INT, static_cast<PetscMPIInt>(to_rank.size()), to_rank.data(), to_count.data(), \
            &n_from, &from_rank, &from_count));
   PetscMPIInt tag_send, tag_reply;
   PetscCallAbort(comm, PetscCommGetNewTag(comm, &tag_send));
   PetscCallAbort(comm, PetscCommGetNewTag(comm, &tag_reply));

   // The records for the groups we own
   std::vector<size_t> from_start(n_from + 1, 0);
   for (PetscMPIInt f = 0; f < n_from; f++) from_start[f + 1] = from_start[f] + from_count[f];
   std::vector<PetscInt64> got(from_start[n_from] * rk);
   std::vector<MPI_Request> req;
   for (PetscMPIInt f = 0; f < n_from; f++)
   {
      req.emplace_back();
      PetscCallMPIAbort(comm, MPI_Irecv(got.data() + from_start[f] * rk, from_count[f] * rk, MPIU_INT64, from_rank[f], tag_send, comm, &req.back()));
   }
   size_t pos = 0;
   for (size_t t = 0; t < to_rank.size(); t++)
   {
      req.emplace_back();
      PetscCallMPIAbort(comm, MPI_Isend(send.data() + pos * rk, to_count[t] * rk, MPIU_INT64, to_rank[t], tag_send, comm, &req.back()));
      pos += to_count[t];
   }
   PetscCallMPIAbort(comm, MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE));
   req.clear();

   // Each group with the records for it in increasing rank of the sender
   struct Entry {
      PetscInt64 g;
      PetscMPIInt rank;
      size_t at;
   };
   std::vector<Entry> entries;
   for (PetscMPIInt f = 0; f < n_from; f++)
   {
      for (size_t i = from_start[f]; i < from_start[f + 1]; i++) entries.push_back({got[i * rk], from_rank[f], i});
   }
   std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) { return a.g != b.g ? a.g < b.g : a.rank < b.rank; });
   std::vector<PetscInt64> answer(from_start[n_from] * r);
   std::vector<PetscMPIInt> ranks;
   std::vector<const PetscInt64 *> data;
   std::vector<PetscInt64 *> out;
   for (size_t i = 0; i < entries.size();)
   {
      size_t j = i;
      ranks.clear();
      data.clear();
      out.clear();
      for (; j < entries.size() && entries[j].g == entries[i].g; j++)
      {
         ranks.push_back(entries[j].rank);
         data.push_back(got.data() + entries[j].at * rk + 1);
         out.push_back(answer.data() + entries[j].at * r);
      }
      reply(static_cast<int>(entries[i].g), static_cast<int>(j - i), ranks.data(), data.data(), out.data());
      i = j;
   }

   // The answers back to the senders, in the order they sent their records
   std::vector<PetscInt64> back(n_rec * r);
   pos = 0;
   for (size_t t = 0; t < to_rank.size(); t++)
   {
      req.emplace_back();
      PetscCallMPIAbort(comm, MPI_Irecv(back.data() + pos * r, to_count[t] * r, MPIU_INT64, to_rank[t], tag_reply, comm, &req.back()));
      pos += to_count[t];
   }
   for (PetscMPIInt f = 0; f < n_from; f++)
   {
      req.emplace_back();
      PetscCallMPIAbort(comm, MPI_Isend(answer.data() + from_start[f] * r, from_count[f] * r, MPIU_INT64, from_rank[f], tag_reply, comm, &req.back()));
   }
   PetscCallMPIAbort(comm, MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE));
   PetscCallAbort(comm, PetscFree(from_rank));
   PetscCallAbort(comm, PetscFree(from_count));
   replies.assign(n_rec * r, 0);
   for (size_t i = 0; i < n_rec; i++) std::copy(back.begin() + i * r, back.begin() + (i + 1) * r, replies.begin() + order[i] * r);
}

// The connections of every row (local and ghost) are kept in tab as records of rec = 1 + 2 * chunk
// ints: the number of entries that join the row to rows of its own group, then chunk
// (group + 1, count) slots for the other groups it touches. If some row touches more groups
// than that, tab holds several such records per row, one block of n_rows records after another
// (the own group count is only used in the first; its top bit, RP_OWN_OVF, says a slot add for
// the row failed). The records have a fixed size so that they always go through the halo with
// the same MPI datatype
// Where slot s of a row is in tab
KOKKOS_INLINE_FUNCTION PetscInt64 rp_slot_index(const PetscInt row, const int s, const int chunk, const int rec, const PetscInt n_rows)
{
   return (static_cast<PetscInt64>(s / chunk) * n_rows + row) * rec + 1 + 2 * (s % chunk);
}

// Adds count to row's slot for group, claiming an empty slot if the group has none yet
// Safe to call from many threads at once. Returns false if every slot is taken by another group
KOKKOS_INLINE_FUNCTION bool rp_slot_add(const intKokkosView &tab, const PetscInt row, const int chunk, const int rec, const PetscInt n_rows, \
               const int n_slots, const int group, const int count)
{
   int s = group % n_slots;
   for (int p = 0; p < n_slots; p++)
   {
      const PetscInt64 idx = rp_slot_index(row, s, chunk, rec, n_rows);
      int *slot = &tab(idx);
      int cur = Kokkos::atomic_load(slot);
      if (cur == 0)
      {
         cur = Kokkos::atomic_compare_exchange(slot, 0, group + 1);
         if (cur == 0) cur = group + 1;
      }
      if (cur == group + 1)
      {
         Kokkos::atomic_add(&tab(idx + 1), count);
         return true;
      }
      s++;
      if (s == n_slots) s = 0;
   }
   return false;
}

// The contribution of neighbour c to the gain of row r's proposed move from lab_r to dest_r,
// assuming c has already moved if it also proposed a move and has priority over r (higher
// gain, then lower global row). +1 if c ends in r's target, -1 if it ends in r's current group.
KOKKOS_INLINE_FUNCTION int rp_afterburner(const int lab_r, const int dest_r, const int gain_r, const PetscInt gid_r, \
               const int lab_c, const int dest_c, const int gain_c, const PetscInt gid_c)
{
   const bool higher = dest_c >= 0 && (gain_c > gain_r || (gain_c == gain_r && gid_c < gid_r));
   const int lab_after = higher ? dest_c : lab_c;
   return (lab_after == dest_r ? 1 : 0) - (lab_after == lab_r ? 1 : 0);
}

// The bucket of a loss (or, in the move step, a gain): exact up to 3, then two buckets per
// power of two
KOKKOS_INLINE_FUNCTION int rp_loss_bucket(const int loss)
{
   if (loss <= 0) return 0;
   if (loss < 4) return loss;
   int e = 2;
   while ((loss >> (e + 1)) != 0) e++;
   const int b = 4 + 2 * (e - 2) + ((loss >> (e - 1)) & 1);
   return b > RP_BUCKETS - 1 ? RP_BUCKETS - 1 : b;
}

// The sort key of a row: group (20 bits), priority (12 bits), local row (32 bits; the caller
// checks the local rows fit)
KOKKOS_INLINE_FUNCTION uint64_t rp_key(const int group, const int prio, const PetscInt row)
{
   const int p = prio < 0 ? 0 : (prio > RP_PRIO_MAX ? RP_PRIO_MAX : prio);
   return (static_cast<uint64_t>(group) << 44) | (static_cast<uint64_t>(p) << 32) | static_cast<uint64_t>(row);
}

// Scratch for rp_ordered_accept, grown as needed and reused between sweeps
struct RpOrderScratch {
   KeyKokkosView keys;
   Int64KokkosView cum, gbase;
};

// Shares out each group's allowance (allow_d, in nonzeros) among the rows this rank offers it.
// The rows with a key (group | priority | local row, key_of(row) != RP_NOKEY) are sorted, so
// each group's rows are in priority order. A running sum of their nonzeros then rejects
// (st_d = reject_state) every row past the allowance. before_rule: a row is kept if the rows
// before it are still under the allowance (lets the last row overshoot). Used for the full
// groups in the move step and both halves of the rebalance. allow_d is indexed by the group in
// the key: the target group, except in the first half of the rebalance, where it is the group
// the rows leave. max_selected is an upper bound on the number of rows with a key. Purely
// local: no communication
template <class KeyOf>
void rp_ordered_accept(const PetscInt n, const PetscInt max_selected, const KeyOf &key_of, const bool before_rule, \
               const Int64KokkosView &allow_d, const CharKokkosView &st_d, const char reject_state, \
               const PetscInt *li, const PetscInt *ni, RpOrderScratch &scratch)
{
   auto exec = PetscGetKokkosExecutionSpace();
   if (n == 0 || max_selected == 0) return;
   if (static_cast<PetscInt>(scratch.keys.extent(0)) < max_selected)
   {
      scratch.keys = KeyKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_keys"), max_selected);
      scratch.cum = Int64KokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_cum"), max_selected);
   }
   KeyKokkosView keys_d = scratch.keys;
   Int64KokkosView cum_d = scratch.cum, gbase_d = scratch.gbase;

   // The keys of the selected rows, packed
   PetscInt m = 0;
   Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt &upd, const bool final) {
      const uint64_t key = key_of(v);
      if (key != RP_NOKEY)
      {
         if (final) keys_d(upd) = key;
         upd++;
      }
   }, m);
   if (m == 0) return;
   Kokkos::sort(exec, Kokkos::subview(keys_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(m))));

   // The running non-zeros in sorted order, and its value where each group starts
   Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, m), KOKKOS_LAMBDA(const PetscInt i, PetscInt64 &upd, const bool final) {
      const uint64_t key = keys_d(i);
      const PetscInt v = static_cast<PetscInt>(key & 0xffffffffULL);
      const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
      if (final)
      {
         if (i == 0 || (keys_d(i - 1) >> 44) != (key >> 44)) gbase_d(key >> 44) = upd;
         cum_d(i) = upd + w;
      }
      upd += w;
   });

   Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, m), KOKKOS_LAMBDA(const PetscInt i) {
      const uint64_t key = keys_d(i);
      const PetscInt v = static_cast<PetscInt>(key & 0xffffffffULL);
      const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
      const PetscInt64 incl = cum_d(i) - gbase_d(key >> 44);
      const PetscInt64 allow = allow_d(key >> 44);
      const bool ok = before_rule ? (incl - w < allow) : (incl <= allow);
      if (!ok) st_d(v) = reject_state;
   });
}

// The most weight a group of ranks can have and count as balanced: tol times the average
PetscInt64 rp_group_limit(const std::vector<PetscInt64> &vw, const int n_groups, const double tol)
{
   PetscInt64 total = 0;
   for (const PetscInt64 w : vw) total += w;
   return static_cast<PetscInt64>(std::floor(tol * static_cast<double>(total) / n_groups));
}

// The weight a group has over the limit (0 if none)
inline PetscInt64 rp_over(const PetscInt64 w, const PetscInt64 limit) { return w > limit ? w - limit : 0; }

// Scores a grouping of the rank graph: the total weight of the groups over the limit, the
// weight of the edges between groups (the cut) and whether a group has no ranks
void rp_score_grouping(const std::vector<int> &gp, const int n_groups, const PetscInt64 limit, const std::vector<PetscInt64> &vw, \
               const std::vector<PetscInt> &xadj, const std::vector<PetscInt> &adjncy, const std::vector<PetscInt64> &ew, \
               PetscInt64 &over, PetscInt64 &cut, bool &has_empty)
{
   const int n_ranks = static_cast<int>(vw.size());
   std::vector<PetscInt64> wg(n_groups, 0);
   std::vector<int> size(n_groups, 0);
   for (int p = 0; p < n_ranks; p++)
   {
      wg[gp[p]] += vw[p];
      size[gp[p]]++;
   }
   has_empty = false;
   over = 0;
   for (int g = 0; g < n_groups; g++)
   {
      over += rp_over(wg[g], limit);
      if (size[g] == 0) has_empty = true;
   }
   cut = 0;
   for (int p = 0; p < n_ranks; p++)
   {
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (adjncy[k] > p && gp[adjncy[k]] != gp[p]) cut += ew[k];
      }
   }
}

// Is a grouping with this weight over the limit and cut better than another: a grouping with
// every group within the limit beats one without; between two within it the lower cut wins,
// otherwise the less weight over the limit (then the lower cut). Summing the weight over the
// limit, rather than taking the heaviest group, means every change that relieves an
// overweight group counts, even when other groups are just as heavy
bool rp_grouping_better(const PetscInt64 over, const PetscInt64 cut, const PetscInt64 over_other, const PetscInt64 cut_other)
{
   if ((over == 0) != (over_other == 0)) return over == 0;
   if (over != over_other) return over < over_other;
   return cut < cut_other;
}

// Improves a grouping of the rank graph by moving one rank at a time to a neighbouring group,
// or swapping it with a rank of a neighbouring group, while that helps (see
// rp_grouping_better). No group is ever emptied. It runs on one rank while the others wait, so
// its work is bounded by a fixed multiple of the size of the rank graph, however dense:
//  - each rank keeps its connection to every group it touches (a short list, updated when a
//    neighbour changes group)
//  - a look at a rank only tries the few groups it is most connected to, and swaps with its
//    few most connected neighbours in each (or the members of a small group)
//  - after the first pass over all the ranks only those next to a change are looked at again
//  - it stops once the lists scanned add up to work_per_edge times the edges of the graph
void rp_refine_grouping(std::vector<int> &gp, const int n_groups, const PetscInt64 limit, const std::vector<PetscInt64> &vw, \
               const std::vector<PetscInt> &xadj, const std::vector<PetscInt> &adjncy, const std::vector<PetscInt64> &ew)
{
   const int n_ranks = static_cast<int>(vw.size());
   // The groups tried per look, the swap partners tried per group, and a small group (all of
   // whose members are tried as swap partners)
   const size_t groups_per_look = 8, swaps_per_group = 8, small_group = 8;
   // The work allowed, in list entries scanned per edge (and per rank) of the rank graph
   const PetscInt64 work_per_edge = 100;

   std::vector<PetscInt64> wg(n_groups, 0);
   // The ranks of each group, and where each rank is in its group's list
   std::vector<std::vector<int>> members(n_groups);
   std::vector<size_t> member_pos(n_ranks);
   PetscInt64 total = 0, cut = 0;
   for (int p = 0; p < n_ranks; p++)
   {
      wg[gp[p]] += vw[p];
      member_pos[p] = members[gp[p]].size();
      members[gp[p]].push_back(p);
      total += vw[p];
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (adjncy[k] > p && gp[adjncy[k]] != gp[p]) cut += ew[k];
      }
   }
   if (total == 0) return;
   PetscInt64 over = 0;
   for (int g = 0; g < n_groups; g++) over += rp_over(wg[g], limit);

   PetscInt64 work = 0;
   const PetscInt64 max_work = work_per_edge * (static_cast<PetscInt64>(adjncy.size()) + n_ranks);

   // The weight of the edges from each rank to each group it touches
   std::vector<std::vector<std::pair<int, PetscInt64>>> to_group(n_ranks);
   auto to_group_add = [&](const int p, const int g, const PetscInt64 w) {
      auto &list = to_group[p];
      work += static_cast<PetscInt64>(list.size()) + 1;
      for (size_t i = 0; i < list.size(); i++)
      {
         if (list[i].first != g) continue;
         list[i].second += w;
         if (list[i].second == 0)
         {
            list[i] = list.back();
            list.pop_back();
         }
         return;
      }
      list.emplace_back(g, w);
   };
   // The connections of r to groups a and b, in one scan
   auto conn2 = [&](const int r, const int a, const int b, PetscInt64 &ca, PetscInt64 &cb) {
      ca = 0;
      cb = 0;
      work += static_cast<PetscInt64>(to_group[r].size()) + 1;
      for (const auto &e : to_group[r])
      {
         if (e.first == a) ca = e.second;
         else if (e.first == b) cb = e.second;
      }
   };
   for (int p = 0; p < n_ranks; p++)
   {
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++) to_group_add(p, gp[adjncy[k]], ew[k]);
   }
   // The weight of the edge from the rank being looked at to each rank (0 if none), set for
   // its neighbours during the look
   std::vector<PetscInt64> edge_to(n_ranks, 0);
   auto over_after = [&](const int a, const int b, const PetscInt64 wa, const PetscInt64 wb) {
      return over - rp_over(wg[a], limit) - rp_over(wg[b], limit) + rp_over(wa, limit) + rp_over(wb, limit);
   };

   // The ranks still to look at, first all of them in order
   std::deque<int> queue;
   std::vector<char> queued(n_ranks, 1);
   for (int p = 0; p < n_ranks; p++) queue.push_back(p);
   auto requeue = [&](const int p) {
      if (queued[p]) return;
      queued[p] = 1;
      queue.push_back(p);
   };
   // Moves rank from one group to another
   auto change = [&](const int rank, const int from, const int to) {
      gp[rank] = to;
      wg[from] -= vw[rank];
      wg[to] += vw[rank];
      auto &list = members[from];
      const int last = list.back();
      list[member_pos[rank]] = last;
      member_pos[last] = member_pos[rank];
      list.pop_back();
      member_pos[rank] = members[to].size();
      members[to].push_back(rank);
      for (PetscInt k = xadj[rank]; k < xadj[rank + 1]; k++)
      {
         to_group_add(adjncy[k], from, -ew[k]);
         to_group_add(adjncy[k], to, ew[k]);
         requeue(adjncy[k]);
      }
      requeue(rank);
   };

   std::vector<std::pair<PetscInt64, int>> groups_tried, partners;
   while (!queue.empty() && work < max_work)
   {
      const int p = queue.front();
      queue.pop_front();
      queued[p] = 0;
      const int a = gp[p];
      const PetscInt64 deg = xadj[p + 1] - xadj[p];
      work += 2 * deg + static_cast<PetscInt64>(to_group[p].size()) + 1;
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++) edge_to[adjncy[k]] = ew[k];

      // The groups p is most connected to, other than its own
      PetscInt64 conn_pa = 0;
      groups_tried.clear();
      for (const auto &e : to_group[p])
      {
         if (e.first == a) conn_pa = e.second;
         else groups_tried.emplace_back(e.second, e.first);
      }
      if (groups_tried.size() > groups_per_look)
      {
         std::nth_element(groups_tried.begin(), groups_tried.begin() + groups_per_look, groups_tried.end(), std::greater<>());
         groups_tried.resize(groups_per_look);
      }

      // The best change for this rank: r is the rank it swaps with, or -1 for a move
      int best_b = -1, best_r = -1;
      PetscInt64 best_over = over, best_cut = cut;
      for (const auto &gb : groups_tried)
      {
         const int b = gb.second;
         const PetscInt64 conn_pb = gb.first;
         // Move p to b
         if (members[a].size() > 1)
         {
            const PetscInt64 new_cut = cut + conn_pa - conn_pb;
            const PetscInt64 new_over = over_after(a, b, wg[a] - vw[p], wg[b] + vw[p]);
            if (rp_grouping_better(new_over, new_cut, best_over, best_cut))
            {
               best_over = new_over;
               best_cut = new_cut;
               best_b = b;
               best_r = -1;
            }
         }
         // Swap p with a rank of b: every rank of a small group, else its most connected
         // neighbours there
         partners.clear();
         if (members[b].size() <= small_group)
         {
            for (const int r : members[b]) partners.emplace_back(edge_to[r], r);
         }
         else
         {
            for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
            {
               if (gp[adjncy[k]] == b) partners.emplace_back(ew[k], static_cast<int>(adjncy[k]));
            }
            if (partners.size() > swaps_per_group)
            {
               std::nth_element(partners.begin(), partners.begin() + swaps_per_group, partners.end(), std::greater<>());
               partners.resize(swaps_per_group);
            }
         }
         for (const auto &pr : partners)
         {
            const int r = pr.second;
            PetscInt64 conn_ra, conn_rb;
            conn2(r, a, b, conn_ra, conn_rb);
            const PetscInt64 new_cut = cut + conn_pa - conn_pb + conn_rb - conn_ra + 2 * pr.first;
            const PetscInt64 new_over = over_after(a, b, wg[a] - vw[p] + vw[r], wg[b] + vw[p] - vw[r]);
            if (rp_grouping_better(new_over, new_cut, best_over, best_cut))
            {
               best_over = new_over;
               best_cut = new_cut;
               best_b = b;
               best_r = r;
            }
         }
      }
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++) edge_to[adjncy[k]] = 0;
      if (best_b < 0) continue;
      change(p, a, best_b);
      if (best_r >= 0) change(best_r, best_b, a);
      over = best_over;
      cut = best_cut;
   }
}

// The eigenvalues (in d on return, increasing) and eigenvectors (column j of z is z[i * m + j])
// of the symmetric tridiagonal matrix with diagonal d and off diagonal e (e[i] joins i and
// i + 1), from LAPACK. Returns false if it did not converge
bool rp_tridiag_eig(std::vector<double> &d, const std::vector<double> &e, std::vector<double> &z)
{
   const int m = static_cast<int>(d.size());
   z.assign(static_cast<size_t>(m) * m, 0.0);
   if (m == 0) return true;
   PetscBLASInt bm, info = 0;
   PetscCallAbort(PETSC_COMM_SELF, PetscBLASIntCast(m, &bm));
   std::vector<PetscReal> dr(m), er(m, 0.0), zr(static_cast<size_t>(m) * m), work(2 * static_cast<size_t>(m) + 2);
   for (int i = 0; i < m; i++) dr[i] = static_cast<PetscReal>(d[i]);
   for (int i = 0; i < m - 1; i++) er[i] = static_cast<PetscReal>(e[i]);
   LAPACKREALstev_("V", &bm, dr.data(), er.data(), zr.data(), &bm, work.data(), &info);
   if (info != 0) return false;
   for (int i = 0; i < m; i++)
   {
      d[i] = static_cast<double>(dr[i]);
      // LAPACK stores the eigenvectors by column
      for (int c = 0; c < m; c++) z[static_cast<size_t>(i) * m + c] = static_cast<double>(zr[static_cast<size_t>(c) * m + i]);
   }
   return true;
}

// A vector that orders the vertices of a small weighted graph for cutting it in two: close to
// the eigenvector of the smallest eigenvalue of the graph Laplacian among the vectors that sum
// to zero (the Fiedler vector), from at most rp_lanczos_max Lanczos steps with full
// reorthogonalisation. Vertices joined by heavy edges get close values, so cutting the order
// in two cuts light edges. The graph is symmetric (xadj, adj, ew). Deterministic
void rp_fiedler(const int nv, const std::vector<int> &xadj, const std::vector<int> &adj, const std::vector<double> &ew, \
               std::vector<double> &f)
{
   f.assign(nv, 0.0);
   for (int i = 0; i < nv; i++) f[i] = i;
   if (nv <= 2) return;
   const int m_max = std::min(nv - 1, rp_lanczos_max);
   std::vector<std::vector<double>> V;
   std::vector<double> alpha, beta, w(nv);
   // Take the mean out of a vector
   auto no_mean = [&](std::vector<double> &x) {
      double mean = 0.0;
      for (int i = 0; i < nv; i++) mean += x[i];
      mean /= nv;
      for (int i = 0; i < nv; i++) x[i] -= mean;
   };
   auto norm = [&](const std::vector<double> &x) {
      double sum = 0.0;
      for (int i = 0; i < nv; i++) sum += x[i] * x[i];
      return sqrt(sum);
   };
   // The size of the Laplacian, to tell when the Lanczos vectors span an invariant subspace
   double scale = 0.0;
   for (int i = 0; i < nv; i++)
   {
      double deg = 0.0;
      for (int k = xadj[i]; k < xadj[i + 1]; k++) deg += ew[k];
      scale = std::max(scale, deg);
   }
   if (scale == 0.0) return;
   // A fixed start with no particular structure
   std::vector<double> v(nv);
   for (int i = 0; i < nv; i++) v[i] = static_cast<double>((static_cast<unsigned>(i) * 2654435761u) >> 8 & 0xffffu) / 65536.0 - 0.5;
   no_mean(v);
   double nrm = norm(v);
   if (nrm == 0.0) return;
   for (int i = 0; i < nv; i++) v[i] /= nrm;
   V.push_back(v);
   for (int j = 0; j < m_max; j++)
   {
      const std::vector<double> &vj = V[j];
      // w = L vj
      for (int i = 0; i < nv; i++)
      {
         double sum = 0.0;
         for (int k = xadj[i]; k < xadj[i + 1]; k++) sum += ew[k] * (vj[i] - vj[adj[k]]);
         w[i] = sum;
      }
      double a = 0.0;
      for (int i = 0; i < nv; i++) a += w[i] * vj[i];
      alpha.push_back(a);
      // Orthogonalise against every vector so far, twice, and against the constant
      for (int pass = 0; pass < 2; pass++)
      {
         for (size_t q = 0; q < V.size(); q++)
         {
            double dot = 0.0;
            for (int i = 0; i < nv; i++) dot += w[i] * V[q][i];
            for (int i = 0; i < nv; i++) w[i] -= dot * V[q][i];
         }
         no_mean(w);
      }
      nrm = norm(w);
      if (nrm <= 1e-10 * scale || j == m_max - 1) break;
      beta.push_back(nrm);
      for (int i = 0; i < nv; i++) w[i] /= nrm;
      V.push_back(w);
   }
   // The Ritz vector of the smallest Ritz value
   const int m = static_cast<int>(alpha.size());
   std::vector<double> d = alpha, e = beta, z;
   if (!rp_tridiag_eig(d, e, z)) return;
   int pick = 0;
   for (int j = 1; j < m; j++)
   {
      if (d[j] < d[pick]) pick = j;
   }
   f.assign(nv, 0.0);
   for (int j = 0; j < m; j++)
   {
      const double c = z[static_cast<size_t>(j) * m + pick];
      for (int i = 0; i < nv; i++) f[i] += c * V[j][i];
   }
   // Fix the sign, so the order does not depend on the eigensolver's choice
   int big = 0;
   for (int i = 1; i < nv; i++)
   {
      if (fabs(f[i]) > fabs(f[big])) big = i;
   }
   if (f[big] < 0.0)
   {
      for (int i = 0; i < nv; i++) f[i] = -f[i];
   }
}

// Splits the vertices of a small weighted graph into k groups of about equal weight with light
// edges between them, by recursive spectral bisection: the vertices are ordered by rp_fiedler
// and cut where the running weight passes the share of the first half of the groups, then each
// side is split in the same way. vw are the vertex weights; the graph is symmetric (xadj, adj,
// ew). Every group gets at least one vertex if there are at least k. part is 0 to k - 1
void rp_spectral_parts(const std::vector<PetscInt64> &vw, const std::vector<int> &xadj, const std::vector<int> &adj, \
               const std::vector<double> &ew, const int k, std::vector<int> &part)
{
   const int nv = static_cast<int>(vw.size());
   part.assign(nv, 0);
   struct Piece {
      std::vector<int> verts;
      int k, first;
   };
   std::vector<Piece> todo;
   {
      Piece all;
      all.verts.resize(nv);
      for (int i = 0; i < nv; i++) all.verts[i] = i;
      all.k = k;
      all.first = 0;
      todo.push_back(std::move(all));
   }
   std::vector<int> pos(nv, -1);
   while (!todo.empty())
   {
      Piece piece = std::move(todo.back());
      todo.pop_back();
      const int np = static_cast<int>(piece.verts.size());
      if (piece.k <= 1)
      {
         for (int i = 0; i < np; i++) part[piece.verts[i]] = piece.first;
         continue;
      }
      // No more vertices than groups: one each
      if (np <= piece.k)
      {
         for (int i = 0; i < np; i++) part[piece.verts[i]] = piece.first + i;
         continue;
      }
      // The graph of this piece
      for (int i = 0; i < np; i++) pos[piece.verts[i]] = i;
      std::vector<int> sx(np + 1, 0), sa;
      std::vector<double> sw;
      for (int i = 0; i < np; i++)
      {
         const int v = piece.verts[i];
         for (int e = xadj[v]; e < xadj[v + 1]; e++)
         {
            if (pos[adj[e]] < 0) continue;
            sa.push_back(pos[adj[e]]);
            sw.push_back(ew[e]);
         }
         sx[i + 1] = static_cast<int>(sa.size());
      }
      for (int i = 0; i < np; i++) pos[piece.verts[i]] = -1;
      std::vector<double> f;
      rp_fiedler(np, sx, sa, sw, f);
      std::vector<int> order(np);
      for (int i = 0; i < np; i++) order[i] = i;
      std::sort(order.begin(), order.end(), [&](const int a, const int b) { return f[a] != f[b] ? f[a] < f[b] : a < b; });
      // Cut where the running weight reaches the share of the first k1 groups, leaving each
      // side at least as many vertices as it has groups
      const int k1 = piece.k / 2;
      long double total = 0.0L, run = 0.0L;
      for (int i = 0; i < np; i++) total += static_cast<long double>(vw[piece.verts[i]]);
      const long double want = total * k1 / piece.k;
      int n_left = 0;
      while (n_left < np && run < want) run += static_cast<long double>(vw[piece.verts[order[n_left++]]]);
      n_left = std::min(std::max(n_left, k1), np - (piece.k - k1));
      Piece left, right;
      left.k = k1;
      left.first = piece.first;
      right.k = piece.k - k1;
      right.first = piece.first + k1;
      for (int i = 0; i < n_left; i++) left.verts.push_back(piece.verts[order[i]]);
      for (int i = n_left; i < np; i++) right.verts.push_back(piece.verts[order[i]]);
      // Keep the vertices of each piece in increasing order, so the result does not depend on
      // the order the pieces are split in
      std::sort(left.verts.begin(), left.verts.end());
      std::sort(right.verts.begin(), right.verts.end());
      todo.push_back(std::move(left));
      todo.push_back(std::move(right));
   }
}

// The weight of the edges of a small symmetric graph between different groups (each edge once)
// and the weight of the heaviest group over the average
void rp_score_parts(const std::vector<PetscInt64> &vw, const std::vector<int> &xadj, const std::vector<int> &adj, \
               const std::vector<double> &ew, const int k, const std::vector<int> &part, double &cut, double &imbalance)
{
   const int nv = static_cast<int>(vw.size());
   std::vector<long double> w(k, 0.0L);
   long double total = 0.0L, twice_cut = 0.0L, wmax = 0.0L;
   for (int v = 0; v < nv; v++)
   {
      w[part[v]] += static_cast<long double>(vw[v]);
      total += static_cast<long double>(vw[v]);
      for (int e = xadj[v]; e < xadj[v + 1]; e++)
      {
         if (part[adj[e]] != part[v]) twice_cut += ew[e];
      }
   }
   for (int g = 0; g < k; g++) wmax = std::max(wmax, w[g]);
   cut = static_cast<double>(twice_cut / 2);
   imbalance = total > 0 ? static_cast<double>(wmax * k / total) : 1.0;
}

// Improves a split of a small weighted graph into k groups by moving one vertex at a time to
// the neighbouring group it is most joined to, if that lowers the cut, keeps every group
// within tol of the average weight and does not empty a group. A few passes over the vertices
// in order (each move sees the ones before it), so the result is deterministic
void rp_refine_parts(const std::vector<PetscInt64> &vw, const std::vector<int> &xadj, const std::vector<int> &adj, \
               const std::vector<double> &ew, const int k, const double tol, std::vector<int> &part)
{
   const int nv = static_cast<int>(vw.size());
   if (k <= 1) return;
   std::vector<long double> w(k, 0.0L);
   std::vector<int> count(k, 0);
   long double total = 0.0L;
   for (int v = 0; v < nv; v++)
   {
      w[part[v]] += static_cast<long double>(vw[v]);
      count[part[v]]++;
      total += static_cast<long double>(vw[v]);
   }
   const long double limit = tol * total / k;
   // The weight of the edges from one vertex to each group it touches
   std::vector<double> conn(k, 0.0);
   std::vector<int> touched;
   for (int pass = 0; pass < 10; pass++)
   {
      int moved = 0;
      for (int v = 0; v < nv; v++)
      {
         const int from = part[v];
         if (count[from] <= 1) continue;
         touched.clear();
         for (int e = xadj[v]; e < xadj[v + 1]; e++)
         {
            const int g = part[adj[e]];
            if (conn[g] == 0.0) touched.push_back(g);
            conn[g] += ew[e];
         }
         int best = -1;
         for (const int g : touched)
         {
            if (g == from || conn[g] <= conn[from]) continue;
            if (w[g] + static_cast<long double>(vw[v]) > limit) continue;
            if (best < 0 || conn[g] > conn[best] || (conn[g] == conn[best] && g < best)) best = g;
         }
         for (const int g : touched) conn[g] = 0.0;
         if (best < 0) continue;
         part[v] = best;
         w[from] -= static_cast<long double>(vw[v]);
         w[best] += static_cast<long double>(vw[v]);
         count[from]--;
         count[best]++;
         moved++;
      }
      if (moved == 0) break;
   }
}

// Step 1 on the host: the group (0 to n_groups - 1 on return) of each active rank
// The rank graph has the non-zeros of each rank as vertex weights and the non-zeros between
// two ranks (both directions summed) as edge weights
void rp_group_ranks(const int n_groups_wanted, const int exhaustive_max, const std::vector<PetscInt64> &vw, \
               const std::vector<PetscInt> &xadj, const std::vector<PetscInt> &adjncy, const std::vector<PetscInt64> &ew, \
               std::vector<int> &gp, int &n_groups)
{
   const int n_ranks = static_cast<int>(vw.size());
   gp.assign(n_ranks, 0);
   n_groups = n_groups_wanted;
   PetscInt64 over, cut;
   bool has_empty;

   // Nothing to merge
   if (n_groups >= n_ranks)
   {
      for (int p = 0; p < n_ranks; p++) gp[p] = p;
      n_groups = n_ranks;
      return;
   }
   if (n_groups <= 1)
   {
      n_groups = 1;
      return;
   }

   // Groups within 20% of the average weight count as balanced enough: among those the lowest
   // cut wins, as step 2 then evens the groups out by moving rows (rp_grouping_better)
   const PetscInt64 limit = rp_group_limit(vw, n_groups, 1.2);

   // A few ranks: try every way of splitting them into exactly n_groups groups (in the order of
   // the restricted growth strings) and keep the best
   if (n_ranks <= exhaustive_max)
   {
      std::vector<int> a(n_ranks, 0);
      bool have_best = false;
      PetscInt64 best_over = 0, best_cut = 0;
      std::function<void(int, int)> rec = [&](const int i, const int m) {
         if (i == n_ranks)
         {
            if (m != n_groups) return;
            rp_score_grouping(a, n_groups, limit, vw, xadj, adjncy, ew, over, cut, has_empty);
            if (!have_best || rp_grouping_better(over, cut, best_over, best_cut))
            {
               have_best = true;
               best_over = over;
               best_cut = cut;
               gp = a;
            }
            return;
         }
         if (n_ranks - i < n_groups - m) return;
         for (int v = 0; v < std::min(m + 1, n_groups); v++)
         {
            a[i] = v;
            rec(i + 1, std::max(m, v + 1));
         }
      };
      rec(1, 1);
      return;
   }

   // More ranks: a few candidate groupings
   std::vector<std::vector<int>> trials;

   // Consecutive ranks, cut where the running weight passes each multiple of the average
   {
      PetscInt64 total = 0, run = 0;
      for (int p = 0; p < n_ranks; p++) total += vw[p];
      std::vector<int> t(n_ranks, 0);
      for (int p = 0; p < n_ranks; p++)
      {
         // The group of the midpoint of this rank's weight
         const long double mid = static_cast<long double>(run) + 0.5L * static_cast<long double>(vw[p]);
         int g = total > 0 ? static_cast<int>(mid * n_groups / static_cast<long double>(total)) : 0;
         // Leave enough ranks for the groups still to come, and never skip a group
         g = std::min(g, n_groups - 1);
         // The first rank starts group 0 however heavy it is, so no group is left empty
         g = p > 0 ? std::min(g, t[p - 1] + 1) : 0;
         g = std::max(g, n_groups - (n_ranks - p));
         t[p] = g;
         run += vw[p];
      }
      trials.push_back(t);
   }

#if defined(PETSC_HAVE_PARMETIS)
   // METIS through PETSc on a one rank adjacency matrix, with and without the edge weights
   {
      // The weights have to fit in a PetscInt
      PetscInt64 total_v = 0, total_e = 0;
      for (int p = 0; p < n_ranks; p++) total_v += vw[p];
      for (size_t k = 0; k < ew.size(); k++) total_e += ew[k];
      int shift_v = 0, shift_e = 0;
      while ((total_v >> shift_v) >= (PetscInt64(1) << 30)) shift_v++;
      while ((total_e >> shift_e) >= (PetscInt64(1) << 30)) shift_e++;

      for (int use_edge_weights = 1; use_edge_weights >= 0; use_edge_weights--)
      {
         PetscInt *ia, *ja, *values, *vwgt;
         Mat adj;
         MatPartitioning mpart;
         IS is_part;
         const PetscInt *part_idx;
         PetscCallAbort(PETSC_COMM_SELF, PetscMalloc1(n_ranks + 1, &ia));
         PetscCallAbort(PETSC_COMM_SELF, PetscMalloc1(adjncy.size(), &ja));
         // Without edge weights the graph gets no values: PETSc's ParMETIS wrapper drops the vertex
         // weights too if it has values but is told not to use them
         values = NULL;
         if (use_edge_weights) PetscCallAbort(PETSC_COMM_SELF, PetscMalloc1(adjncy.size(), &values));
         PetscCallAbort(PETSC_COMM_SELF, PetscMalloc1(n_ranks, &vwgt));
         for (int p = 0; p <= n_ranks; p++) ia[p] = xadj[p];
         for (size_t k = 0; k < adjncy.size(); k++)
         {
            ja[k] = adjncy[k];
            if (values) values[k] = static_cast<PetscInt>(std::max<PetscInt64>(ew[k] >> shift_e, 1));
         }
         for (int p = 0; p < n_ranks; p++) vwgt[p] = static_cast<PetscInt>(std::max<PetscInt64>(vw[p] >> shift_v, 1));
         // The matrix and the partitioning take ownership of the arrays
         PetscCallAbort(PETSC_COMM_SELF, MatCreateMPIAdj(PETSC_COMM_SELF, n_ranks, n_ranks, ia, ja, values, &adj));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningCreate(PETSC_COMM_SELF, &mpart));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningSetAdjacency(mpart, adj));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningSetType(mpart, MATPARTITIONINGPARMETIS));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningSetNParts(mpart, n_groups));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningSetVertexWeights(mpart, vwgt));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningSetUseEdgeWeights(mpart, use_edge_weights ? PETSC_TRUE : PETSC_FALSE));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningApply(mpart, &is_part));
         PetscCallAbort(PETSC_COMM_SELF, ISGetIndices(is_part, &part_idx));
         std::vector<int> t(n_ranks);
         for (int p = 0; p < n_ranks; p++) t[p] = static_cast<int>(part_idx[p]);
         PetscCallAbort(PETSC_COMM_SELF, ISRestoreIndices(is_part, &part_idx));
         PetscCallAbort(PETSC_COMM_SELF, ISDestroy(&is_part));
         PetscCallAbort(PETSC_COMM_SELF, MatPartitioningDestroy(&mpart));
         PetscCallAbort(PETSC_COMM_SELF, MatDestroy(&adj));
         trials.push_back(t);
      }
   }
#endif

   // Keep the best candidate, then improve it by moving and swapping single ranks (METIS has
   // few settings through PETSc and does poorly on a graph this small). Only the best is
   // refined, as the refinement is the costly part with many ranks
   int pick = -1;
   PetscInt64 pick_over = 0, pick_cut = 0;
   for (size_t i = 0; i < trials.size(); i++)
   {
      // A candidate that leaves a group empty cannot be used (the consecutive one never does:
      // it starts at group 0, never skips a group and leaves enough ranks for the rest)
      rp_score_grouping(trials[i], n_groups, limit, vw, xadj, adjncy, ew, over, cut, has_empty);
      if (has_empty) continue;
      if (pick < 0 || rp_grouping_better(over, cut, pick_over, pick_cut))
      {
         pick = static_cast<int>(i);
         pick_over = over;
         pick_cut = cut;
      }
   }
   if (pick < 0) SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_PLIB, "Device repartitioner: no rank grouping without an empty group");
   gp = trials[pick];
   rp_refine_grouping(gp, n_groups, limit, vw, xadj, adjncy, ew);
}


} // namespace

//------------------------------------------------------------------------------------------------------------------------

// Computes the index set that repartitions input_mat onto new_size groups of rows, each placed
// on one rank, as MatPartitioning_c does with ParMETIS
// Collective on the matrix's comm. proc_stride is not used: each group goes to the rank that
// holds most of it, so the active ranks after this are not every proc_stride-th rank.
// If keep_targets_int is set the index set is not made (index is NULL): the target rank of every
// row stays on the device in targets_handle, for repartition_migrate_kokkos and
// one_point_shell_repartition_kokkos (repartition_targets_index_kokkos still makes the index set
// from it for anything that needs it; free it with repartition_targets_free_kokkos)
PETSC_INTERN void repartition_device_kokkos(Mat *input_mat, const PetscInt new_size, PetscInt *proc_stride, const int debug_int, \
               const int keep_targets_int, IS *index, void **targets_handle)
{
   (void)proc_stride;
   AIJDeviceAccess acc;
   const double time_start = MPI_Wtime();
   aij_device_access_get(*input_mat, acc);
   MPI_Comm comm = acc.comm;
   PetscMPIInt comm_size, comm_rank;
   PetscCallMPIAbort(comm, MPI_Comm_size(comm, &comm_size));
   PetscCallMPIAbort(comm, MPI_Comm_rank(comm, &comm_rank));
   if (!acc.mpi) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos needs a parallel matrix");
   // The local index of a column has to be the local index of its row
   if (acc.row_start != acc.col_start || acc.local_rows != acc.local_cols) {
      SETERRABORT(comm, PETSC_ERR_ARG_SIZ, "repartition_device_kokkos needs a square matrix with matching row and column layouts");
   }
   const PetscInt n = acc.local_rows, ng = acc.cols_ao, ntot = n + ng;
   // The sort keys of rp_ordered_accept hold the local row in 32 bits
   if (static_cast<PetscInt64>(n) > static_cast<PetscInt64>(0xffffffffLL)) {
      SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos handles at most 2^32 - 1 local rows");
   }
   const PetscInt row_start = acc.row_start;
   const PetscInt *li = acc.local_i, *lj = acc.local_j, *ni = acc.nonlocal_i, *nj = acc.nonlocal_j;
   PetscSF sf = acc.sf;
   auto exec = PetscGetKokkosExecutionSpace();

   // The cap on the sweeps, the most ranks whose groupings are all tried in step 1 and
   // the number of (group, count) slots in a record sent back along the halo
   const int max_sweeps = 20, exhaustive_max = 10, slots_per_record = 4;
   const int patience = 8;
   const double imb_limit = 1.05;

   // The target rank of every local row
   PetscIntKokkosView newproc_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_newproc"), n);

   // The ranks that hold rows; everyone can tell which they are from the layout
   const PetscInt *ranges;
   PetscCallAbort(comm, MatGetOwnershipRanges(*input_mat, &ranges));
   std::vector<PetscMPIInt> active;
   for (PetscMPIInt r = 0; r < comm_size; r++)
   {
      if (ranges[r + 1] > ranges[r]) active.push_back(r);
   }
   const int n_active = static_cast<int>(active.size());
   // Our place in the list of active ranks, -1 if we have no rows
   const int me = n > 0 ? static_cast<int>(std::lower_bound(active.begin(), active.end(), comm_rank) - active.begin()) : -1;
   // The number of groups we make
   const int n_groups_max = std::max(1, std::min(static_cast<int>(new_size), n_active));
   // Nothing to merge (asked for at least as many ranks as hold rows, which happens when ranks
   // were left empty by the coarsening): every row stays where it is, with no partitioning
   const bool identity = n_groups_max >= n_active;
   if (identity)
   {
      Kokkos::deep_copy(exec, newproc_d, static_cast<PetscInt>(comm_rank));
      exec.fence();
   }

   if (n_active > 0 && !identity)
   {
      // The first active rank groups the ranks and places the groups
      const PetscMPIInt root = active[0];
      const PetscInt64 my_nnz = static_cast<PetscInt64>(acc.nnz_local) + static_cast<PetscInt64>(acc.nnz_nonlocal);
      const double avg_nnz = n > 0 ? static_cast<double>(my_nnz) / n : 0.0;

      // Small host <-> device copies
      auto d2h_i64 = [&](PetscInt64 *dst, const Int64KokkosView &src, const size_t count) {
         if (count == 0) return;
         Kokkos::deep_copy(Kokkos::View<PetscInt64 *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(dst, count), \
                  Kokkos::subview(src, std::make_pair(static_cast<size_t>(0), count)));
         PetscCallAbort(comm, PetscLogGpuToCpu(count * sizeof(PetscInt64)));
      };
      auto h2d_int = [&](const intKokkosView &dst, const int *src, const size_t count) {
         if (count == 0) return;
         Kokkos::deep_copy(Kokkos::subview(dst, std::make_pair(static_cast<size_t>(0), count)), \
                  Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(src, count));
         PetscCallAbort(comm, PetscLogCpuToGpu(count * sizeof(int)));
      };
      // Gathers a list of int64s from every rank on root (the ranks without rows send none);
      // on root, displs gives where each rank's list starts in all
      std::vector<PetscMPIInt> counts, displs;
      std::vector<PetscInt64> all;
      auto gather_on_root = [&](const std::vector<PetscInt64> &send) {
         PetscMPIInt send_count = static_cast<PetscMPIInt>(send.size());
         counts.assign(comm_rank == root ? comm_size : 0, 0);
         displs.assign(comm_rank == root ? comm_size + 1 : 0, 0);
         PetscCallMPIAbort(comm, MPI_Gather(&send_count, 1, MPI_INT, counts.data(), 1, MPI_INT, root, comm));
         all.clear();
         if (comm_rank == root)
         {
            for (int p = 0; p < comm_size; p++) displs[p + 1] = displs[p] + counts[p];
            all.resize(displs[comm_size]);
         }
         PetscCallMPIAbort(comm, MPI_Gatherv(send.data(), send_count, MPIU_INT64, all.data(), counts.data(), displs.data(), MPIU_INT64, root, comm));
      };

      // ~~~~~~~~~~~~
      // Step 1a: blocks of ranks
      // With more than about rp_block_ranks ranks, the ranks are grouped into blocks on the rank
      // graph (the non-zeros of each rank, and the non-zeros between each pair of ranks), and
      // each block makes its share of the new groups from its own rows (step 1b). So nothing
      // bigger than the rank graph is ever gathered on one rank
      // ~~~~~~~~~~~~
      const int G = n_groups_max;
      if (G >= (1 << 20)) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos handles at most 2^20 groups");
      // The clumps of a rank are numbered from rp_clumps_max times its place among the active ranks
      if (static_cast<PetscInt64>(n_active) * rp_clumps_max >= static_cast<PetscInt64>(std::numeric_limits<int>::max())) {
         SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos: too many ranks for the clump numbering");
      }
      const bool use_blocks = G > 1 && n_active > rp_block_ranks + rp_block_ranks / 2;
      // The clumps a rank makes. A block has a budget of rp_clumps_per_group clumps for each of
      // its groups (at most rp_block_clumps), shared between its ranks by their non-zeros, so
      // the clump graph its leader splits stays about that big however many ranks the block
      // has: a rank gets at least one clump and at most rp_clumps_max (or its rows). With one
      // block (no rank graph, so no weights) every rank gets the same
      auto clumps_of = [&](const PetscInt64 rank_nnz, const PetscInt rows, const PetscInt64 block_nnz, const int groups) {
         const PetscInt64 budget = std::min<PetscInt64>(rp_block_clumps, static_cast<PetscInt64>(rp_clumps_per_group) * groups);
         PetscInt64 c;
         if (!use_blocks) c = (budget + n_active - 1) / n_active;
         else if (block_nnz <= 0) c = 1;
         // budget * rank_nnz / block_nnz, rounded up, without overflowing 64 bits
         else c = static_cast<PetscInt64>(ceill(static_cast<long double>(budget) * static_cast<long double>(rank_nnz) / static_cast<long double>(block_nnz)));
         c = std::max<PetscInt64>(c, use_blocks ? 1 : 2);
         c = std::min<PetscInt64>(c, rp_clumps_max);
         return static_cast<int>(std::min<PetscInt64>(c, rows));
      };
      // The block of each active rank, the number of groups each block makes and its non-zeros
      std::vector<int> block_of(n_active, 0), block_groups(1, G);
      std::vector<PetscInt64> block_nnz(1, 0);
      int n_blocks = 1;
      if (use_blocks)
      {
         // The non-zeros that point at each ghost, then at each neighbouring rank
         // (the ghosts are sorted by global column, so each rank's ghosts are together)
         std::vector<PetscInt64> rank_graph_send;
         if (n > 0)
         {
            rank_graph_send.push_back(my_nnz);
            intKokkosView ghost_count_d("rp_ghost_count", ng);
            Int64KokkosView ghost_prefix_d("rp_ghost_prefix", ng + 1);
            rp_rows_team_vector(n, avg_nnz, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v) {
               Kokkos::parallel_for(Kokkos::ThreadVectorRange(t, ni[v], ni[v + 1]), [&](const PetscInt k) {
                  Kokkos::atomic_add(&ghost_count_d(nj[k]), 1);
               });
            });
            Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, ng), KOKKOS_LAMBDA(const PetscInt i, PetscInt64 &upd, const bool final) {
               upd += ghost_count_d(i);
               if (final) ghost_prefix_d(i + 1) = upd;
            });
            std::vector<PetscInt64> ghost_prefix(ng + 1, 0);
            d2h_i64(ghost_prefix.data(), ghost_prefix_d, ng + 1);
            ghost_prefix[0] = 0;
            for (int q = 0; q < n_active; q++)
            {
               if (q == me) continue;
               const PetscInt lo = std::lower_bound(acc.colmap, acc.colmap + ng, ranges[active[q]]) - acc.colmap;
               const PetscInt hi = std::lower_bound(acc.colmap, acc.colmap + ng, ranges[active[q] + 1]) - acc.colmap;
               if (hi > lo)
               {
                  rank_graph_send.push_back(q);
                  rank_graph_send.push_back(ghost_prefix[hi] - ghost_prefix[lo]);
               }
            }
         }

         // Gather the rank graph on root, which makes the blocks. The answer comes back as the
         // number of blocks, the block of each active rank, and the groups and non-zeros of
         // each block
         std::vector<PetscInt64> blocking(1 + 3 * static_cast<size_t>(n_active), 0);
         gather_on_root(rank_graph_send);
         if (comm_rank == root)
         {
            // The symmetric graph, with both directions of each pair of ranks summed
            std::vector<PetscInt64> vw(n_active);
            std::vector<std::map<int, PetscInt64>> edges(n_active);
            for (int p = 0; p < n_active; p++)
            {
               const int lo = displs[active[p]], hi = displs[active[p] + 1];
               vw[p] = all[lo];
               for (int k = lo + 1; k < hi; k += 2)
               {
                  const int q = static_cast<int>(all[k]);
                  edges[p][q] += all[k + 1];
                  edges[q][p] += all[k + 1];
               }
            }
            std::vector<PetscInt> xadj(n_active + 1, 0), adjncy;
            std::vector<PetscInt64> ew;
            for (int p = 0; p < n_active; p++)
            {
               for (const auto &e : edges[p])
               {
                  adjncy.push_back(e.first);
                  ew.push_back(e.second);
               }
               xadj[p + 1] = static_cast<PetscInt>(adjncy.size());
            }
            // About rp_block_ranks ranks in a block, but few enough blocks that each makes
            // about rp_block_groups_min groups or more: when many ranks merge into few groups
            // the blocks get bigger (and their ranks fewer clumps each, see clumps_of), so the
            // groups are still made of clumps and not of whole ranks
            int n_blocks_wanted = std::max(1, std::min((n_active + rp_block_ranks / 2) / rp_block_ranks, G / rp_block_groups_min));
            // Unless that makes a block of very many ranks (more than rp_block_ranks_max ranks
            // merging into a handful of groups): its leader would split a graph that grows with
            // the ranks, alone. Then every block is one group, made of whole ranks on this
            // graph, as before there were clumps
            if (n_active / n_blocks_wanted > rp_block_ranks_max) n_blocks_wanted = G;
            std::vector<int> gp;
            int n_found;
            rp_group_ranks(n_blocks_wanted, exhaustive_max, vw, xadj, adjncy, ew, gp, n_found);
            // Number the blocks that are used 0, 1, ... in the order of their labels
            std::vector<int> relabel(n_blocks_wanted + n_active, -1);
            for (int p = 0; p < n_active; p++) relabel[gp[p]] = 0;
            int n_used = 0;
            for (size_t b = 0; b < relabel.size(); b++)
            {
               if (relabel[b] == 0) relabel[b] = n_used++;
            }
            std::vector<int> blk(n_active), members(n_used, 0);
            std::vector<PetscInt64> wb(n_used, 0);
            PetscInt64 wtot = 0;
            for (int p = 0; p < n_active; p++)
            {
               blk[p] = relabel[gp[p]];
               wb[blk[p]] += vw[p];
               members[blk[p]]++;
               wtot += vw[p];
            }
            // The groups of each block: its share of the non-zeros, rounded so they add up to G
            // (largest remainders first), at least one
            std::vector<PetscInt64> gb(n_used, 1);
            std::vector<long double> share(n_used, 0.0L);
            PetscInt64 g_sum = 0;
            for (int b = 0; b < n_used; b++)
            {
               share[b] = wtot > 0 ? static_cast<long double>(G) * static_cast<long double>(wb[b]) / static_cast<long double>(wtot) : 1.0L;
               gb[b] = std::max<PetscInt64>(1, static_cast<PetscInt64>(share[b]));
               g_sum += gb[b];
            }
            // Give or take a group where the count is furthest from the share
            {
               while (g_sum != G)
               {
                  int pick = -1;
                  for (int b = 0; b < n_used; b++)
                  {
                     if (g_sum > G && gb[b] <= 1) continue;
                     const long double rem = share[b] - static_cast<long double>(gb[b]);
                     if (pick < 0 || (g_sum < G ? rem > share[pick] - static_cast<long double>(gb[pick]) : rem < share[pick] - static_cast<long double>(gb[pick]))) pick = b;
                  }
                  if (pick < 0) SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_PLIB, "Device repartitioner: the blocks cannot make the groups asked for");
                  gb[pick] += g_sum < G ? 1 : -1;
                  g_sum += g_sum < G ? 1 : -1;
               }
            }
            // No block can make more groups than it has clumps. The clumps of a block depend
            // on its number of groups (its budget), and every rank works out its own from the
            // groups broadcast below, so the check has to use the same numbers: the clumps of
            // block b if it made g groups. It runs before the ranks move between the blocks,
            // so that the moves aim at the groups each block really makes, and again after
            auto enforce_clumps = [&]() {
               std::vector<std::vector<int>> members_of(n_used);
               for (int p = 0; p < n_active; p++) members_of[blk[p]].push_back(p);
               auto clumps_at = [&](const int b, const PetscInt64 g) {
                  PetscInt64 c = 0;
                  for (const int p : members_of[b]) c += clumps_of(vw[p], ranges[active[p] + 1] - ranges[active[p]], wb[b], static_cast<int>(g));
                  return c;
               };
               // Each block's share of the groups, from its non-zeros as they are now
               for (int b = 0; b < n_used; b++)
               {
                  share[b] = wtot > 0 ? static_cast<long double>(G) * static_cast<long double>(wb[b]) / static_cast<long double>(wtot) : 1.0L;
               }
               // Take groups from a block until it has the clumps for them (it has at least
               // one clump for each of its ranks, so this stops)
               for (int b = 0; b < n_used; b++)
               {
                  while (gb[b] > 1 && gb[b] > clumps_at(b, gb[b]))
                  {
                     gb[b]--;
                     g_sum--;
                  }
               }
               // And give them to the blocks that can make one more, where the count is
               // furthest below the share (more groups never means fewer clumps)
               while (g_sum < G)
               {
                  int pick = -1;
                  for (int b = 0; b < n_used; b++)
                  {
                     if (gb[b] + 1 > clumps_at(b, gb[b] + 1)) continue;
                     const long double rem = share[b] - static_cast<long double>(gb[b]);
                     if (pick < 0 || rem > share[pick] - static_cast<long double>(gb[pick])) pick = b;
                  }
                  if (pick < 0) SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_PLIB, "Device repartitioner: the blocks cannot make the groups asked for");
                  gb[pick]++;
                  g_sum++;
               }
            };
            enforce_clumps();
            // A block now holds a whole number of groups, but its non-zeros are not that many
            // times the average group: its groups would all start too heavy or too light. So
            // ranks move between neighbouring blocks, from a block over its target (its groups
            // times the average group) to one that is less over, while that brings the two
            // closer to their targets. A few passes over the ranks in order
            if (wtot > 0)
            {
               std::vector<long double> dev(n_used);
               std::vector<std::pair<int, PetscInt64>> joins;
               for (int b = 0; b < n_used; b++) dev[b] = static_cast<long double>(wb[b]) - static_cast<long double>(wtot) * static_cast<long double>(gb[b]) / G;
               for (int pass = 0; pass < 20; pass++)
               {
                  int moved = 0;
                  for (int p = 0; p < n_active; p++)
                  {
                     const int from = blk[p];
                     if (members[from] <= 1 || dev[from] <= 0.0L) continue;
                     const long double w = static_cast<long double>(vw[p]);
                     // The weight of this rank's edges into each neighbouring block, in one scan
                     // (a rank touches few blocks)
                     joins.clear();
                     for (PetscInt e = xadj[p]; e < xadj[p + 1]; e++)
                     {
                        const int to = blk[adjncy[e]];
                        if (to == from) continue;
                        size_t at = 0;
                        while (at < joins.size() && joins[at].first != to) at++;
                        if (at == joins.size()) joins.push_back({to, 0});
                        joins[at].second += ew[e];
                     }
                     // The neighbouring block that gains most, then the one this rank is most joined to
                     int best = -1;
                     long double best_gain = 0.0L;
                     PetscInt64 best_join = 0;
                     for (const auto &jn : joins)
                     {
                        const int to = jn.first;
                        // The drop in the sum of the squared distances from the targets
                        const long double gain = 2.0L * w * (dev[from] - dev[to] - w);
                        if (gain <= 0.0L) continue;
                        const PetscInt64 join = jn.second;
                        if (best < 0 || gain > best_gain || (gain == best_gain && (join > best_join || (join == best_join && to < best))))
                        {
                           best = to;
                           best_gain = gain;
                           best_join = join;
                        }
                     }
                     if (best < 0) continue;
                     blk[p] = best;
                     dev[from] -= w;
                     dev[best] += w;
                     wb[from] -= vw[p];
                     wb[best] += vw[p];
                     members[from]--;
                     members[best]++;
                     moved++;
                  }
                  if (moved == 0) break;
               }
            }
            // The moves change the blocks, so check again with the blocks as they are now
            // (this rarely changes anything)
            enforce_clumps();
            blocking[0] = n_used;
            for (int p = 0; p < n_active; p++) blocking[1 + p] = blk[p];
            for (int b = 0; b < n_used; b++)
            {
               blocking[1 + n_active + b] = gb[b];
               blocking[1 + 2 * static_cast<size_t>(n_active) + b] = wb[b];
            }
         }
         PetscCallMPIAbort(comm, MPI_Bcast(blocking.data(), static_cast<PetscMPIInt>(blocking.size()), MPIU_INT64, root, comm));
         n_blocks = static_cast<int>(blocking[0]);
         block_groups.resize(n_blocks);
         block_nnz.resize(n_blocks);
         for (int p = 0; p < n_active; p++) block_of[p] = static_cast<int>(blocking[1 + p]);
         for (int b = 0; b < n_blocks; b++)
         {
            block_groups[b] = static_cast<int>(blocking[1 + n_active + b]);
            block_nnz[b] = blocking[1 + 2 * static_cast<size_t>(n_active) + b];
         }
      }
      // The first group of each block, the rank that leads it (its first rank) and, for each
      // group, that leader: the rank that answers for the group in the sweeps
      std::vector<int> group_first(n_blocks + 1, 0);
      for (int b = 0; b < n_blocks; b++) group_first[b + 1] = group_first[b] + block_groups[b];
      if (group_first[n_blocks] != G) SETERRABORT(comm, PETSC_ERR_PLIB, "The device repartitioning made the wrong number of groups");
      std::vector<PetscMPIInt> leader(n_blocks, -1), owner(G, -1);
      bool any_split = false;
      for (int p = n_active - 1; p >= 0; p--) leader[block_of[p]] = active[p];
      for (int b = 0; b < n_blocks; b++)
      {
         if (leader[b] < 0) SETERRABORT(comm, PETSC_ERR_PLIB, "The device repartitioning left a block of ranks empty");
         for (int g = group_first[b]; g < group_first[b + 1]; g++) owner[g] = leader[b];
         any_split = any_split || block_groups[b] > 1;
      }
      const int my_block = me >= 0 ? block_of[me] : -1;
      const int my_groups = me >= 0 ? block_groups[my_block] : 0;

      // ~~~~~~~~~~~~
      // The group of every row (the ghosts after the local rows)
      // ~~~~~~~~~~~~
      intKokkosView lab_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_lab"), ntot);
      Kokkos::deep_copy(exec, lab_d, me >= 0 ? group_first[my_block] : 0);

      // Sends the first n entries of data (in units of unit) to the ghosts after them
      auto halo_forward = [&](MPI_Datatype unit, int *data, const int ints_per_row) {
         PetscCallAbort(comm, sf_sync_before_begin_kokkos());
         PetscCallAbort(comm, PetscSFBcastWithMemTypeBegin(sf, unit, PETSC_MEMTYPE_KOKKOS, data, \
                  PETSC_MEMTYPE_KOKKOS, data + static_cast<PetscInt64>(n) * ints_per_row, MPI_REPLACE));
         PetscCallAbort(comm, PetscSFBcastEnd(sf, unit, data, data + static_cast<PetscInt64>(n) * ints_per_row, MPI_REPLACE));
         PetscCallAbort(comm, sf_sync_after_end_kokkos());
      };

      // ~~~~~~~~~~~~
      // Step 1b: the groups of each block, made of clumps of rows
      // In a block that makes more than one group:
      //  1. each rank grows its clumps from seeds spread through its rows: a row joins the
      //     clump of a neighbouring local row, one layer a pass. With very many rows in a
      //     clump, small clumps are grown first and the clumps over those (see small_rows),
      //     which bounds the passes. Whatever is left after the passes allowed joins the seed
      //     nearest in the numbering. Where clumps meet, the lower one wins, so the result
      //     does not depend on the threads
      //  2. each rank counts the non-zeros of each clump and those between its clumps and
      //     the clumps of its block, and sends them to the block's leader
      //  3. the leader splits the clump graph into the block's groups (rp_spectral_parts)
      //     and sends each clump's group back
      // In a block that makes one group the rows already have it
      // ~~~~~~~~~~~~
      const double time_clumps = MPI_Wtime();
      double time_grown = time_clumps, time_graph = time_clumps;
      int grow_passes[2] = {0, 0};
      // The clumps this rank makes
      int nl = 0;
      if (any_split)
      {
         // The clump (numbered over all the ranks) of every row and ghost
         intKokkosView clump_d;
         const int clump_base = me >= 0 ? me * rp_clumps_max : 0;
         nl = (n > 0 && my_groups > 1) ? clumps_of(my_nnz, n, block_nnz[my_block], my_groups) : 0;
         // With one clump every row is in it: nothing to grow
         if (nl > 1)
         {
            const double avg_local = static_cast<double>(acc.nnz_local) / n;
            // The rows of a small clump, and the small clumps (one for each run of that many rows).
            // A small clump has to be much bigger than the reach of one row's entries: a pass
            // takes every row one entry away, so small clumps of about a row's entries end up
            // woven through each other, and so do the clumps made of them (seen on LUMI: three
            // times the cut). If the clumps are not much bigger than that again, they grow
            // straight over the rows (a small clump is then one row, and is not stored)
            const PetscInt small_wanted = std::max<PetscInt>(rp_small_rows_min, static_cast<PetscInt>(rp_small_stencils * avg_nnz));
            const PetscInt small_rows = (n / nl) / small_wanted >= rp_small_per_clump ? small_wanted : 1;
            const bool direct = small_rows == 1;
            const PetscInt ns_long = (n + small_rows - 1) / small_rows;
            if (ns_long >= static_cast<PetscInt>(std::numeric_limits<int>::max())) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos: too many small clumps on a rank");
            const int ns = static_cast<int>(ns_long);
            // The small clumps in a clump
            const int per_clump = ns / nl;

            // Growing: lab is the clump of each vertex (RP_NO_CLUMP if none yet), next collects
            // the clumps that reach an unreached vertex this pass (the lowest wins) and fresh
            // marks the vertices reached in the last pass. Only those push their clump on, and
            // only unreached rows look for one, so a pass reads the entries of the rows at
            // and beyond the front, not every entry
            // The small clump of each row: the seed of run j is the row in its middle
            intKokkosView small_d;
            if (!direct)
            {
               small_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_small"), n);
               intKokkosView small_next_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_small_next"), n);
               CharKokkosView small_fresh_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_small_fresh"), n);
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  const PetscInt run = v / small_rows;
                  const PetscInt mid = run * small_rows + small_rows / 2;
                  const PetscInt seed = mid < n ? mid : n - 1;
                  small_d(v) = v == seed ? static_cast<int>(run) : RP_NO_CLUMP;
                  small_next_d(v) = RP_NO_CLUMP;
                  small_fresh_d(v) = v == seed ? 1 : 0;
               });
               // One seed in every run
               PetscInt64 left = static_cast<PetscInt64>(n) - ns;
               while (left > 0 && grow_passes[0] < rp_grow_small)
               {
                  rp_rows_team_vector(n, avg_local, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v) {
                     const int cv = small_d(v);
                     if (cv != RP_NO_CLUMP && !small_fresh_d(v)) return;
                     Kokkos::parallel_for(Kokkos::ThreadVectorRange(t, li[v], li[v + 1]), [&](const PetscInt k) {
                        const PetscInt u = lj[k];
                        const int cu = small_d(u);
                        if (cv != RP_NO_CLUMP)
                        {
                           if (cu == RP_NO_CLUMP) Kokkos::atomic_min(&small_next_d(u), cv);
                        }
                        else if (cu != RP_NO_CLUMP) Kokkos::atomic_min(&small_next_d(v), cu);
                     });
                  });
                  PetscInt64 reached = 0;
                  Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt64 &sum) {
                     char fresh = 0;
                     if (small_d(v) == RP_NO_CLUMP && small_next_d(v) != RP_NO_CLUMP)
                     {
                        small_d(v) = small_next_d(v);
                        fresh = 1;
                        sum++;
                     }
                     small_fresh_d(v) = fresh;
                  }, reached);
                  grow_passes[0]++;
                  if (reached == 0) break;
                  left -= reached;
               }
               // Whatever was not reached joins the seed of its own run
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  if (small_d(v) == RP_NO_CLUMP) small_d(v) = static_cast<int>(v / small_rows);
               });
            }

            // The clump of each small clump: the seed of clump c is the small clump in the middle
            // of the c-th run of per_clump small clumps
            intKokkosView large_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_large"), ns);
            {
               intKokkosView large_next_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_large_next"), ns);
               CharKokkosView large_fresh_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_large_fresh"), ns);
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, ns), KOKKOS_LAMBDA(const int j) {
                  const bool seed = j % per_clump == per_clump / 2 && j / per_clump < nl;
                  large_d(j) = seed ? j / per_clump : RP_NO_CLUMP;
                  large_next_d(j) = RP_NO_CLUMP;
                  large_fresh_d(j) = seed ? 1 : 0;
               });
               PetscInt64 left = static_cast<PetscInt64>(ns) - nl;
               while (left > 0 && grow_passes[1] < rp_grow_large)
               {
                  rp_rows_team_vector(n, avg_local, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v) {
                     const int sv = direct ? static_cast<int>(v) : small_d(v);
                     const int cv = large_d(sv);
                     if (cv != RP_NO_CLUMP && !large_fresh_d(sv)) return;
                     Kokkos::parallel_for(Kokkos::ThreadVectorRange(t, li[v], li[v + 1]), [&](const PetscInt k) {
                        const int su = direct ? static_cast<int>(lj[k]) : small_d(lj[k]);
                        if (su == sv) return;
                        const int cu = large_d(su);
                        if (cv != RP_NO_CLUMP)
                        {
                           if (cu == RP_NO_CLUMP) Kokkos::atomic_min(&large_next_d(su), cv);
                        }
                        else if (cu != RP_NO_CLUMP) Kokkos::atomic_min(&large_next_d(sv), cu);
                     });
                  });
                  PetscInt64 reached = 0;
                  Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, ns), KOKKOS_LAMBDA(const int j, PetscInt64 &sum) {
                     char fresh = 0;
                     if (large_d(j) == RP_NO_CLUMP && large_next_d(j) != RP_NO_CLUMP)
                     {
                        large_d(j) = large_next_d(j);
                        fresh = 1;
                        sum++;
                     }
                     large_fresh_d(j) = fresh;
                  }, reached);
                  grow_passes[1]++;
                  if (reached == 0) break;
                  left -= reached;
               }
            }
            // The work views of the growth are freed by now, before the clumps of the rows
            // and ghosts are allocated
            clump_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_clump"), ntot);
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, ntot), KOKKOS_LAMBDA(const PetscInt v) {
               if (v >= n)
               {
                  clump_d(v) = clump_base;
                  return;
               }
               const int j = direct ? static_cast<int>(v) : small_d(v);
               int c = large_d(j);
               if (c == RP_NO_CLUMP) c = j / per_clump < nl ? j / per_clump : nl - 1;
               clump_d(v) = clump_base + c;
            });
         }
         else
         {
            clump_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_clump"), ntot);
            Kokkos::deep_copy(exec, clump_d, clump_base);
         }
         halo_forward(MPI_INT, clump_d.data(), 1);
         exec.fence();
         time_grown = MPI_Wtime();

         // The clump graph of this rank: the non-zeros of each clump, the non-zeros from each
         // clump to each other clump of this rank, and to each clump of another rank of the block
         std::vector<PetscInt64> records, replies;
         if (nl > 0)
         {
            // Number the ghost clumps of our block 0, 1, ... in increasing order (-1 for a
            // ghost of another block), on the device: a slot for every clump a rank of the
            // block could have, marked if one of our ghosts is in it, then counted
            std::vector<int> block_pos(n_active, -1), block_ranks;
            for (int p = 0; p < n_active; p++)
            {
               if (block_of[p] != my_block) continue;
               block_pos[p] = static_cast<int>(block_ranks.size());
               block_ranks.push_back(p);
            }
            const size_t n_slots = block_ranks.size() * static_cast<size_t>(rp_clumps_max);
            if (n_slots >= static_cast<size_t>(std::numeric_limits<int>::max())) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos: too many ranks in a block");
            intKokkosView block_pos_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_block_pos"), n_active);
            h2d_int(block_pos_d, block_pos.data(), n_active);
            intKokkosView slot_mark_d("rp_slot_mark", n_slots), slot_index_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_slot_index"), n_slots);
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, ng), KOKKOS_LAMBDA(const PetscInt g) {
               const int id = clump_d(n + g);
               const int pos = block_pos_d(id / rp_clumps_max);
               // Every writer writes the same value
               if (pos >= 0) slot_mark_d(pos * rp_clumps_max + id % rp_clumps_max) = 1;
            });
            int n_near = 0;
            Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, static_cast<int>(n_slots)), KOKKOS_LAMBDA(const int i, int &upd, const bool final) {
               if (final) slot_index_d(i) = slot_mark_d(i) ? upd : -1;
               upd += slot_mark_d(i);
            }, n_near);
            intKokkosView ghost_index_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_ghost_index"), ng);
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, ng), KOKKOS_LAMBDA(const PetscInt g) {
               const int id = clump_d(n + g);
               const int pos = block_pos_d(id / rp_clumps_max);
               ghost_index_d(g) = pos >= 0 ? slot_index_d(pos * rp_clumps_max + id % rp_clumps_max) : -1;
            });
            // The clumps that were marked, in order, on the host
            std::vector<int> slot_index(n_slots), near(n_near);
            if (n_slots > 0)
            {
               Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(slot_index.data(), n_slots), slot_index_d);
               PetscCallAbort(comm, PetscLogGpuToCpu(n_slots * sizeof(int)));
            }
            for (size_t i = 0; i < n_slots; i++)
            {
               if (slot_index[i] >= 0) near[slot_index[i]] = block_ranks[i / rp_clumps_max] * rp_clumps_max + static_cast<int>(i % rp_clumps_max);
            }
            const size_t n_graph = static_cast<size_t>(nl) * (1 + static_cast<size_t>(nl) + n_near);
            if (n_graph >= static_cast<size_t>(std::numeric_limits<int>::max())) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos: the clump graph of a rank is too big");
            Int64KokkosView graph_d("rp_clump_graph", n_graph);
            const int off_local = nl, off_near = nl + nl * nl;
            rp_rows_scratch_sum(n, graph_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
               const int c = clump_d(v) - clump_base;
               add(c, (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]));
               for (PetscInt k = li[v]; k < li[v + 1]; k++)
               {
                  const int c2 = clump_d(lj[k]) - clump_base;
                  if (c2 != c) add(off_local + c * nl + c2, 1);
               }
               for (PetscInt k = ni[v]; k < ni[v + 1]; k++)
               {
                  const int gi = ghost_index_d(nj[k]);
                  if (gi >= 0) add(off_near + c * n_near + gi, 1);
               }
            });
            std::vector<PetscInt64> graph(n_graph, 0);
            d2h_i64(graph.data(), graph_d, n_graph);
            // A record is the block, then a clump, its non-zeros and -1, or two clumps and the
            // non-zeros from the first to the second. The clumps first, in order
            for (int c = 0; c < nl; c++)
            {
               const PetscInt64 rec4[4] = {my_block, clump_base + c, graph[c], -1};
               records.insert(records.end(), rec4, rec4 + 4);
            }
            for (int c = 0; c < nl; c++)
            {
               for (int c2 = 0; c2 < nl; c2++)
               {
                  const PetscInt64 count = graph[off_local + static_cast<size_t>(c) * nl + c2];
                  if (count == 0) continue;
                  const PetscInt64 rec4[4] = {my_block, clump_base + c, clump_base + c2, count};
                  records.insert(records.end(), rec4, rec4 + 4);
               }
               for (int gi = 0; gi < n_near; gi++)
               {
                  const PetscInt64 count = graph[off_near + static_cast<size_t>(c) * n_near + gi];
                  if (count == 0) continue;
                  const PetscInt64 rec4[4] = {my_block, clump_base + c, near[gi], count};
                  records.insert(records.end(), rec4, rec4 + 4);
               }
            }
         }
         time_graph = MPI_Wtime();
         // The leader of each block splits its clump graph; a clump's record comes back as its group
         rp_owner_exchange(comm, leader, 3, 1, records, replies, \
                  [&](const int b, const int n_rec, const PetscMPIInt *, const PetscInt64 *const *data, PetscInt64 *const *out) {
            // The clumps in increasing number
            std::vector<std::pair<PetscInt64, int>> verts;
            for (int i = 0; i < n_rec; i++)
            {
               out[i][0] = 0;
               if (data[i][2] < 0) verts.push_back({data[i][0], i});
            }
            std::sort(verts.begin(), verts.end());
            const int nv = static_cast<int>(verts.size());
            auto find = [&](const PetscInt64 id) {
               const auto it = std::lower_bound(verts.begin(), verts.end(), std::make_pair(id, -1));
               return (it != verts.end() && it->first == id) ? static_cast<int>(it - verts.begin()) : -1;
            };
            std::vector<PetscInt64> vw(nv);
            for (int v = 0; v < nv; v++) vw[v] = data[verts[v].second][1];
            // The symmetric graph: both directions of each pair of clumps summed
            struct Edge {
               int a, b;
               double w;
            };
            std::vector<Edge> edges;
            for (int i = 0; i < n_rec; i++)
            {
               if (data[i][2] < 0) continue;
               const int a = find(data[i][0]), c = find(data[i][1]);
               if (a < 0 || c < 0 || a == c) continue;
               edges.push_back({a, c, static_cast<double>(data[i][2])});
               edges.push_back({c, a, static_cast<double>(data[i][2])});
            }
            std::sort(edges.begin(), edges.end(), [](const Edge &x, const Edge &y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
            std::vector<int> xadj(nv + 1, 0), adj;
            std::vector<double> ew;
            for (size_t e = 0; e < edges.size(); e++)
            {
               if (e > 0 && edges[e].a == edges[e - 1].a && edges[e].b == edges[e - 1].b) ew.back() += edges[e].w;
               else
               {
                  adj.push_back(edges[e].b);
                  ew.push_back(edges[e].w);
                  xadj[edges[e].a + 1]++;
               }
            }
            for (int v = 0; v < nv; v++) xadj[v + 1] += xadj[v];
            const int kb = block_groups[b];
            std::vector<int> part;
            rp_spectral_parts(vw, xadj, adj, ew, kb, part);
            rp_refine_parts(vw, xadj, adj, ew, kb, 1.03, part);
            // The other candidate: groups of whole ranks, which on a level whose entries do
            // not reach far can have a lower cut than anything made of clumps. Kept if its cut
            // is lower and its groups are within 10% of the average (the flow evens them out)
            {
               // The ranks of the block in increasing order, and the rank graph
               std::vector<int> rank_of(nv), ranks_here;
               for (int v = 0; v < nv; v++) rank_of[v] = static_cast<int>(verts[v].first / rp_clumps_max);
               ranks_here = rank_of;
               std::sort(ranks_here.begin(), ranks_here.end());
               ranks_here.erase(std::unique(ranks_here.begin(), ranks_here.end()), ranks_here.end());
               const int nr = static_cast<int>(ranks_here.size());
               if (nr >= kb)
               {
                  for (int v = 0; v < nv; v++) rank_of[v] = static_cast<int>(std::lower_bound(ranks_here.begin(), ranks_here.end(), rank_of[v]) - ranks_here.begin());
                  std::vector<PetscInt64> rw(nr, 0);
                  std::vector<std::map<int, PetscInt64>> redges(nr);
                  for (int v = 0; v < nv; v++)
                  {
                     rw[rank_of[v]] += vw[v];
                     for (int e = xadj[v]; e < xadj[v + 1]; e++)
                     {
                        // Each direction holds the sum of both, so count one of them
                        if (rank_of[adj[e]] > rank_of[v])
                        {
                           redges[rank_of[v]][rank_of[adj[e]]] += static_cast<PetscInt64>(ew[e]);
                           redges[rank_of[adj[e]]][rank_of[v]] += static_cast<PetscInt64>(ew[e]);
                        }
                     }
                  }
                  std::vector<PetscInt> rxadj(nr + 1, 0), radj;
                  std::vector<PetscInt64> rew;
                  for (int p = 0; p < nr; p++)
                  {
                     for (const auto &e : redges[p])
                     {
                        radj.push_back(e.first);
                        rew.push_back(e.second);
                     }
                     rxadj[p + 1] = static_cast<PetscInt>(radj.size());
                  }
                  std::vector<int> gp;
                  int n_found = 0;
                  rp_group_ranks(kb, exhaustive_max, rw, rxadj, radj, rew, gp, n_found);
                  if (n_found == kb)
                  {
                     std::vector<int> whole(nv);
                     for (int v = 0; v < nv; v++) whole[v] = gp[rank_of[v]];
                     double cut_clumps, imb_clumps, cut_whole, imb_whole;
                     rp_score_parts(vw, xadj, adj, ew, kb, part, cut_clumps, imb_clumps);
                     rp_score_parts(vw, xadj, adj, ew, kb, whole, cut_whole, imb_whole);
                     if (cut_whole < cut_clumps && imb_whole <= 1.1) part = whole;
                  }
               }
            }
            for (int v = 0; v < nv; v++) out[verts[v].second][0] = group_first[b] + part[v];
         });
         if (nl > 0)
         {
            // Our clumps' records came first
            std::vector<int> clump_group(nl);
            for (int c = 0; c < nl; c++) clump_group[c] = static_cast<int>(replies[c]);
            intKokkosView clump_group_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_clump_group"), nl);
            h2d_int(clump_group_d, clump_group.data(), nl);
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
               lab_d(v) = clump_group_d(clump_d(v) - clump_base);
            });
         }
      }

      // The non-zeros of each group and their total
      std::vector<PetscInt64> W(G, 0);
      {
         std::vector<PetscInt64> w_loc(G, 0);
         if (n > 0)
         {
            Int64KokkosView w_loc_d("rp_w_loc", G);
            rp_rows_scratch_sum(n, w_loc_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
               add(lab_d(v), (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]));
            });
            d2h_i64(w_loc.data(), w_loc_d, G);
         }
         PetscCallMPIAbort(comm, MPI_Allreduce(w_loc.data(), W.data(), G, MPIU_INT64, MPI_SUM, comm));
      }
      PetscInt64 total = 0;
      for (int g = 0; g < G; g++) total += W[g];
      // A group may hold up to limit non-zeros
      const PetscInt64 limit = static_cast<PetscInt64>(floor(imb_limit * static_cast<double>(total) / G));
      const PetscInt64 avg_floor = total / G;
      // The quality of the partition is reported with -info
      if (total > 0)
      {
         const PetscInt64 wmax = *std::max_element(W.begin(), W.end());
         PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: %d ranks with rows into %d groups in %d blocks (%d clumps and %d and %d passes on this rank), imbalance after grouping the clumps %.4f, %.4f s (growing %.4f, clump graph %.4f, split %.4f)\n", \
                  n_active, G, n_blocks, nl, grow_passes[0], grow_passes[1], static_cast<double>(wmax) * G / static_cast<double>(total), MPI_Wtime() - time_clumps, \
                  time_grown - time_clumps, time_graph - time_grown, MPI_Wtime() - time_graph));
      }

      // The best partition seen and its score
      PetscInt64 best_cut = -1;
      double best_imb = 0.0;
      bool best_balanced = false;
      std::vector<PetscInt64> best_W = W;

      if (G > 1)
      {
         // The counts that come back along the halo are gathered with the halo's multi-SF, which
         // PETSc builds from the halo and keeps with it
         PetscSF msf;
         PetscCallAbort(comm, PetscSFGetMultiSF(sf, &msf));
         PetscCallAbort(comm, PetscSFSetUp(msf));

         // The global column of each ghost on the device (a raw shell already has it there)
         PetscIntKokkosView garray_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_garray"), ng);
         if (ng > 0)
         {
            if (acc.colmap_d) {
               Kokkos::deep_copy(exec, garray_d, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(acc.colmap_d, ng));
            }
            else
            {
               Kokkos::deep_copy(exec, garray_d, PetscIntConstKokkosViewHost(acc.colmap, ng));
               PetscCallAbort(comm, PetscLogCpuToGpu(ng * sizeof(PetscInt)));
            }
         }

         halo_forward(MPI_INT, lab_d.data(), 1);

         // ~~~~~~~~~~~~
         // Step 3: boundary sweeps (the loop after the flow; what is set up here the flow uses too)
         // Each sweep:
         //  1. count: each row's same-group entries, plus (group, count) slots for other groups, in
         //     both directions (row v's entry to u counts for v and for u); the cut entries are
         //     summed into red_d
         //  2. send the ghost rows' records back to their owners (multi-SF) and merge them
         //  3. propose: each row's most connected other group; a candidate if not locked and the loss
         //     is under a quarter of its own-group count (the afterburner can make it a gain)
         //  4. afterburner: recompute each proposal's gain assuming higher-priority neighbours move;
         //     keep proposals that do not lose
         //  5. one Allreduce: weight changes, offers to and from each group, cut, rows moved and
         //     how many rows overflowed their slots. Score the current partition and keep the best
         //  6. a group offered more than its room takes the highest-gain rows first (buckets of gain;
         //     ranks take turns in the shared bucket). The buckets go only to the group's owner
         //     (rp_owner_exchange), so their volume is what each rank offers, not every group
         //  7. move, and lock the moved rows for the next sweep
         //  8. rebalance: groups over the limit shed their cheapest rows to lighter neighbours
         //     (again through the owners)
         //  9. send the new groups to the ghosts
         // So a sweep has one Allreduce of 3G+3 numbers (and one of G when a group is offered more
         // than its room), plus up to three owner exchanges.
         // Stop after 20 sweeps, after two sweeps in a row move nothing, or after 8 sweeps without
         // improvement.
         // ~~~~~~~~~~~~
         MPI_Datatype pair_type, rec_type;
         PetscCallMPIAbort(comm, MPI_Type_contiguous(2, MPI_INT, &pair_type));
         PetscCallMPIAbort(comm, MPI_Type_commit(&pair_type));

         // Why the multi-SF: a ghost's record is a list of (group, count) slots in whatever order the
         // sending rank filled them, so records from different senders cannot be added entry by entry
         // (MPI_SUM). The multi-SF gives every (owner row, sending rank) pair its own root slot, so the
         // owner receives each sender's record separately and merges them by group on the device
         // (moff_d gives where each row's received records start).
         const PetscInt *degree;
         PetscCallAbort(comm, PetscSFComputeDegreeBegin(sf, &degree));
         PetscCallAbort(comm, PetscSFComputeDegreeEnd(sf, &degree));
         PetscIntKokkosView moff_d("rp_moff", n + 1);
         PetscInt n_multi_scan = 0;
         if (n > 0)
         {
            PetscIntKokkosView degree_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_degree"), n);
            Kokkos::deep_copy(degree_d, PetscIntConstKokkosViewHost(degree, n));
            PetscCallAbort(comm, PetscLogCpuToGpu(n * sizeof(PetscInt)));
            Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt i, PetscInt &upd, const bool final) {
               upd += degree_d(i);
               if (final) moff_d(i + 1) = upd;
            }, n_multi_scan);
         }
         const PetscInt n_multi = n_multi_scan;

         intKokkosView best_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_best"), n);
         // gd_d holds (gain, target group) per row and ghost, with target -1 if the row is not
         // proposing; in the rebalance it holds (loss, target)
         intKokkosView gd_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_gd"), 2 * static_cast<size_t>(ntot));
         // g2_d holds the afterburner gain of each row (the ghost entries collect the
         // contributions pushed to them before they are summed back to their owners)
         intKokkosView g2_d("rp_g2", ntot);
         CharKokkosView st_d("rp_st", n);
         // The per-sweep reduction: the change in each group's weight, then the weight offered
         // to and leaving each group, then the cut, the rows moved and whether a slot overflowed
         const int i_cut = 3 * G, i_moved = 3 * G + 1, i_ovf = 3 * G + 2, n_red = 3 * G + 3;
         const PetscInt64 rows_glob = acc.global_rows;
         Int64KokkosView red_d("rp_red", n_red);
         // The small uploads to the device go through one staging buffer: for each group its
         // index among the full or heavy groups (-1 if it is not one), its weight, the bucket
         // threshold and its allowance
         const size_t s_over = 0, s_w = G, s_thr = 2 * static_cast<size_t>(G), s_allow = 3 * static_cast<size_t>(G);
         Int64KokkosView stage_d("rp_stage", 4 * static_cast<size_t>(G));
         std::vector<PetscInt64> stage_h(4 * static_cast<size_t>(G), 0);
         auto upload = [&](const size_t lo, const size_t hi) {
            Kokkos::deep_copy(Kokkos::subview(stage_d, std::make_pair(lo, hi)), \
                     Kokkos::View<const PetscInt64 *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(stage_h.data() + lo, hi - lo));
            PetscCallAbort(comm, PetscLogCpuToGpu((hi - lo) * sizeof(PetscInt64)));
         };
         Int64KokkosView over_d = Kokkos::subview(stage_d, std::make_pair(s_over, s_w));
         Int64KokkosView w_d = Kokkos::subview(stage_d, std::make_pair(s_w, s_thr));
         Int64KokkosView thr_d = Kokkos::subview(stage_d, std::make_pair(s_thr, s_allow));
         Int64KokkosView allow_d = Kokkos::subview(stage_d, std::make_pair(s_allow, 4 * static_cast<size_t>(G)));
         Int64KokkosView rb_d("rp_rb", 2 * static_cast<size_t>(G));
         Int64KokkosView hist_d;
         RpOrderScratch scratch;
         scratch.gbase = Int64KokkosView("rp_gbase", G);

         // The slots of every row, and the records gathered for the local rows
         // One record per row to start with, more (up to RP_MAX_SLOTS slots) if a row touches
         // more groups than fit
         const int chunk = std::min(G, slots_per_record), rec = 1 + 2 * chunk;
         int n_slots = chunk;
         PetscCallMPIAbort(comm, MPI_Type_contiguous(rec, MPI_INT, &rec_type));
         PetscCallMPIAbort(comm, MPI_Type_commit(&rec_type));
         intKokkosView tab_d, mroot_d;
         auto alloc_slots = [&]() {
            const size_t n_rec = static_cast<size_t>(n_slots / chunk) * rec;
            // Free the old ones first
            tab_d = intKokkosView();
            mroot_d = intKokkosView();
            tab_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_tab"), static_cast<size_t>(ntot) * n_rec);
            mroot_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_mroot"), static_cast<size_t>(n_multi) * n_rec);
         };
         alloc_slots();

         std::vector<PetscInt64> red_loc(n_red), red_glob(n_red);
         std::vector<PetscInt64> rb_loc(2 * static_cast<size_t>(G));
         std::vector<PetscInt64> hist_loc, dw_loc(G), dw_glob(G);

         // Turn taking: when more is offered to a group than fits, the ranks are served in turn,
         // in increasing rank, or decreasing on odd sweeps so no rank always gets the room first.
         // A rank's share is the room minus what the ranks ahead of it offer (not what they end up
         // taking, which would need another round), so a shared bucket can be left part empty.
         // This is worked out by an owner rank for each group (the leader of its block) from the
         // offers sent to it (rp_owner_exchange), so it never needs a reduction over all groups
         // The ranks with a record for a group in turn order
         auto in_turn = [](const int n_c, const bool rev, const int i) { return rev ? n_c - 1 - i : i; };
         std::vector<PetscInt64> records, replies;

         // ~~~~~~~~~~~~
         // Step 2, the flow: before the sweeps, even out the group weights, which step 1 (whole
         // clumps, or whole ranks) can leave apart: the sweeps only move a boundary layer of rows each, so on big levels
         // they cannot fix a large imbalance. Only run while a group is over the limit, for at
         // most rp_flow_rounds rounds. Each round:
         //  1. How much moves where: one rank solves a diffusion on the graph of groups,
         //     L x = W - average, with each pair of neighbouring groups weighted by the entries
         //     between them and the average taken over each connected piece of that graph (a
         //     group with no neighbours keeps its weight). Group a sends f_ab = w_ab (x_a - x_b)
         //     to each neighbour b with x_a > x_b; for a converged solve these add up to each
         //     group's excess, so the flows aim every group at the average. No group sends
         //     more than it holds (its flows are scaled down if they would).
         //  2. Which rows move: the rows of each sending group are labelled by their distance in
         //     layers from the boundary they send across, following entries both ways (pull: a
         //     row's own entries; push: other rows' entries pointing at it, sent back to the
         //     owners of ghost rows). Layers advance inside each rank, and only every
         //     rp_flow_batch layers (and after layer 0) are the ghosts refreshed and the pushes
         //     sent back. A row taken at layer d always has a taken neighbour of the same flow at
         //     an earlier layer (d - 1 within a rank), so what moves stays attached to the
         //     receiving group.
         //  3. Each flow takes its nearest layers until it has its amount; the last layer is
         //     shared out between the ranks in turn. The owner of the sending group adds up the
         //     layer weights each batch (rp_owner_exchange), finds that last layer and each
         //     rank's share, and tells the ranks; a flow stops growing once it is met, or once a
         //     batch finds no more rows for it (then it takes all it found). Labelling stops when
         //     no flow is still growing. A rank that never hears its flow's last layer only has
         //     rows before it, so it takes all of them.
         //  4. The rows move. If the heaviest group ends no lighter than before the round, the
         //     round is undone and the flow stops.
         // ~~~~~~~~~~~~
         for (int round = 0; round < rp_flow_rounds; round++)
         {
            const PetscInt64 wmax0 = *std::max_element(W.begin(), W.end());
            if (total > 0)
            {
               PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: flow round %d starts at imbalance %.4f\n", round, \
                        static_cast<double>(wmax0) * G / static_cast<double>(total)));
            }
            if (wmax0 <= limit) break;
            const double t_round = MPI_Wtime();
            // The partition before this round, to go back to if the round makes it worse
            const std::vector<PetscInt64> W_before = W;
            Kokkos::deep_copy(exec, best_d, Kokkos::subview(lab_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))));

            // ~~~~~~~~~~~~
            // 1. The pairs of neighbouring groups and the entries between them, from the boundary
            // rows: each such row's (up to 4) other groups with its entries in each, as keys
            // (group, other group, count) sorted and summed per pair. Temporary: an int per row
            // and the keys of the boundary rows
            // ~~~~~~~~~~~~
            const uint64_t m20 = (uint64_t(1) << 20) - 1;
            intKokkosView n_other_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_n_other"), n);
            PetscInt n_keys = 0;
            Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt &upd) {
               const int lv = lab_d(v);
               int gs[4] = {-1, -1, -1, -1}, m = 0;
               for (PetscInt k = li[v]; k < li[v + 1] + (ni[v + 1] - ni[v]) && m < 4; k++)
               {
                  const int lu = k < li[v + 1] ? lab_d(lj[k]) : lab_d(n + nj[ni[v] + (k - li[v + 1])]);
                  if (lu == lv) continue;
                  bool seen = false;
                  for (int i = 0; i < m; i++) seen = seen || gs[i] == lu;
                  if (!seen) gs[m++] = lu;
               }
               n_other_d(v) = m;
               upd += m;
            }, n_keys);
            KeyKokkosView pk_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_pk"), n_keys);
            Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt &upd, const bool final) {
               const int m = n_other_d(v);
               if (final && m > 0)
               {
                  const int lv = lab_d(v);
                  int gs[4] = {-1, -1, -1, -1}, cs[4] = {0, 0, 0, 0};
                  for (PetscInt k = li[v]; k < li[v + 1] + (ni[v + 1] - ni[v]); k++)
                  {
                     const int lu = k < li[v + 1] ? lab_d(lj[k]) : lab_d(n + nj[ni[v] + (k - li[v + 1])]);
                     if (lu == lv) continue;
                     for (int i = 0; i < m; i++)
                     {
                        if (gs[i] == lu)
                        {
                           cs[i]++;
                           break;
                        }
                        if (gs[i] < 0)
                        {
                           gs[i] = lu;
                           cs[i] = 1;
                           break;
                        }
                     }
                  }
                  for (int i = 0; i < m; i++)
                  {
                     const uint64_t c = static_cast<uint64_t>(cs[i]) < m20 ? static_cast<uint64_t>(cs[i]) : m20;
                     pk_d(upd + i) = (static_cast<uint64_t>(lv) << 40) | (static_cast<uint64_t>(gs[i]) << 20) | c;
                  }
               }
               upd += m;
            });
            n_other_d = intKokkosView();
            if (n_keys > 0) Kokkos::sort(exec, pk_d);
            // Where each pair's run of keys starts, then each run summed by one thread
            PetscInt n_pairs = 0;
            Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n_keys), KOKKOS_LAMBDA(const PetscInt i, PetscInt &upd) {
               if (i == 0 || (pk_d(i) >> 20) != (pk_d(i - 1) >> 20)) upd++;
            }, n_pairs);
            PetscIntKokkosView run_start_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_run_start"), n_pairs + 1);
            Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n_keys), KOKKOS_LAMBDA(const PetscInt i, PetscInt &upd, const bool final) {
               if (i == 0 || (pk_d(i) >> 20) != (pk_d(i - 1) >> 20))
               {
                  if (final) run_start_d(upd) = i;
                  upd++;
               }
            });
            Kokkos::deep_copy(exec, Kokkos::subview(run_start_d, n_pairs), n_keys);
            Int64KokkosView pair_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_pair"), 2 * static_cast<size_t>(n_pairs));
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n_pairs), KOKKOS_LAMBDA(const PetscInt p) {
               PetscInt64 sum = 0;
               for (PetscInt i = run_start_d(p); i < run_start_d(p + 1); i++) sum += static_cast<PetscInt64>(pk_d(i) & m20);
               pair_d(2 * p) = static_cast<PetscInt64>(pk_d(run_start_d(p)) >> 20);
               pair_d(2 * p + 1) = sum;
            });
            std::vector<PetscInt64> pair_send(2 * static_cast<size_t>(n_pairs));
            d2h_i64(pair_send.data(), pair_d, 2 * static_cast<size_t>(n_pairs));
            pk_d = KeyKokkosView();
            pair_d = Int64KokkosView();
            run_start_d = PetscIntKokkosView();
            gather_on_root(pair_send);

            // The diffusion on the graph of groups, on the root
            std::vector<PetscInt64> flows;
            if (comm_rank == root)
            {
               // The graph of groups as CSR, both directions, with the pairs from all ranks summed
               std::vector<std::vector<std::pair<int, double>>> lists(G);
               for (size_t i = 0; i + 1 < all.size(); i += 2)
               {
                  const int a = static_cast<int>(static_cast<uint64_t>(all[i]) >> 20), b = static_cast<int>(all[i] & static_cast<PetscInt64>(m20));
                  lists[a].emplace_back(b, static_cast<double>(all[i + 1]));
                  lists[b].emplace_back(a, static_cast<double>(all[i + 1]));
               }
               std::vector<PetscInt64> adj_ptr(G + 1, 0);
               std::vector<int> adj_idx;
               std::vector<double> adj_w;
               for (int g = 0; g < G; g++)
               {
                  auto &l = lists[g];
                  std::sort(l.begin(), l.end());
                  for (size_t i = 0; i < l.size(); i++)
                  {
                     if (i > 0 && l[i].first == l[i - 1].first) adj_w.back() += l[i].second;
                     else
                     {
                        adj_idx.push_back(l[i].first);
                        adj_w.push_back(l[i].second);
                     }
                  }
                  adj_ptr[g + 1] = static_cast<PetscInt64>(adj_idx.size());
                  std::vector<std::pair<int, double>>().swap(l);
               }
               // The connected pieces of the graph of groups, and the average of each
               std::vector<int> comp(G, -1);
               std::vector<double> comp_sum, comp_n;
               std::vector<int> stack;
               for (int g = 0; g < G; g++)
               {
                  if (comp[g] >= 0) continue;
                  const int c = static_cast<int>(comp_sum.size());
                  comp_sum.push_back(0.0);
                  comp_n.push_back(0.0);
                  comp[g] = c;
                  stack.push_back(g);
                  while (!stack.empty())
                  {
                     const int a = stack.back();
                     stack.pop_back();
                     comp_sum[c] += static_cast<double>(W[a]);
                     comp_n[c] += 1.0;
                     for (PetscInt64 k = adj_ptr[a]; k < adj_ptr[a + 1]; k++)
                     {
                        if (comp[adj_idx[k]] < 0)
                        {
                           comp[adj_idx[k]] = c;
                           stack.push_back(adj_idx[k]);
                        }
                     }
                  }
               }
               // Conjugate gradients with the diagonal as preconditioner, until no group is off by
               // more than 0.1% of the average weight (or rp_flow_cg_its iterations; the next round
               // does the rest)
               const double tol = 1e-3 * static_cast<double>(total) / G;
               std::vector<double> x(G, 0.0), r(G), z(G), pv(G), ap(G), dinv(G, 0.0);
               for (int g = 0; g < G; g++)
               {
                  double d = 0.0;
                  for (PetscInt64 k = adj_ptr[g]; k < adj_ptr[g + 1]; k++) d += adj_w[k];
                  dinv[g] = d > 0 ? 1.0 / d : 0.0;
                  r[g] = static_cast<double>(W[g]) - comp_sum[comp[g]] / comp_n[comp[g]];
                  z[g] = dinv[g] * r[g];
               }
               pv = z;
               double rz = 0.0;
               for (int g = 0; g < G; g++) rz += r[g] * z[g];
               for (int it = 0; it < rp_flow_cg_its && rz > 0; it++)
               {
                  double rmax = 0.0;
                  for (int g = 0; g < G; g++) rmax = std::max(rmax, std::abs(r[g]));
                  if (rmax <= tol) break;
                  double pap = 0.0;
                  for (int g = 0; g < G; g++)
                  {
                     double lp = 0.0;
                     for (PetscInt64 k = adj_ptr[g]; k < adj_ptr[g + 1]; k++) lp += adj_w[k] * (pv[g] - pv[adj_idx[k]]);
                     ap[g] = lp;
                     pap += pv[g] * lp;
                  }
                  if (!(pap > 0)) break;
                  const double alpha = rz / pap;
                  double rzn = 0.0;
                  for (int g = 0; g < G; g++)
                  {
                     x[g] += alpha * pv[g];
                     r[g] -= alpha * ap[g];
                     z[g] = dinv[g] * r[g];
                     rzn += r[g] * z[g];
                  }
                  for (int g = 0; g < G; g++) pv[g] = z[g] + (rzn / rz) * pv[g];
                  rz = rzn;
               }
               // The flows, each group's scaled down if they add up to more than it holds
               for (int a = 0; a < G; a++)
               {
                  double out = 0.0;
                  for (PetscInt64 k = adj_ptr[a]; k < adj_ptr[a + 1]; k++)
                  {
                     const double f = adj_w[k] * (x[a] - x[adj_idx[k]]);
                     if (std::isfinite(f) && f > 0) out += f;
                  }
                  const double scale = out > static_cast<double>(W[a]) ? static_cast<double>(W[a]) / out : 1.0;
                  for (PetscInt64 k = adj_ptr[a]; k < adj_ptr[a + 1]; k++)
                  {
                     const double f = scale * adj_w[k] * (x[a] - x[adj_idx[k]]);
                     if (!std::isfinite(f) || f < 1.0) continue;
                     flows.push_back(a);
                     flows.push_back(adj_idx[k]);
                     flows.push_back(llround(f));
                  }
               }
            }
            PetscInt64 n_flow = static_cast<PetscInt64>(flows.size() / 3);
            PetscCallMPIAbort(comm, MPI_Bcast(&n_flow, 1, MPIU_INT64, root, comm));
            flows.resize(3 * n_flow);
            if (n_flow > 0) PetscCallMPIAbort(comm, MPI_Bcast(flows.data(), static_cast<PetscMPIInt>(3 * n_flow), MPIU_INT64, root, comm));
            const int E = static_cast<int>(n_flow);
            if (E == 0) break;
            // Every rank gets every flow, and the sort keys of rp_ordered_accept hold an edge in
            // 20 bits; with more edges the sweeps are left to balance on their own
            if (E >= (1 << 20))
            {
               PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: flow skipped, %d edges between groups\n", E));
               break;
            }
            // The edges by source group (the root made them in order of the source); the owner of
            // an edge is the owner of its source group
            std::vector<PetscInt64> out_ptr(G + 1, 0), e_f(E);
            std::vector<int> e_dst(E);
            std::vector<PetscMPIInt> owner_e(E);
            for (int e = 0; e < E; e++)
            {
               const int src = static_cast<int>(flows[3 * e]);
               e_dst[e] = static_cast<int>(flows[3 * e + 1]);
               e_f[e] = flows[3 * e + 2];
               owner_e[e] = owner[src];
               out_ptr[src + 1]++;
            }
            for (int g = 0; g < G; g++) out_ptr[g + 1] += out_ptr[g];
            Int64KokkosView out_ptr_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_out_ptr"), G + 1);
            intKokkosView e_dst_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_e_dst"), E);
            Kokkos::deep_copy(out_ptr_d, Kokkos::View<const PetscInt64 *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(out_ptr.data(), G + 1));
            Kokkos::deep_copy(e_dst_d, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(e_dst.data(), E));
            PetscCallAbort(comm, PetscLogCpuToGpu((G + 1) * sizeof(PetscInt64) + E * sizeof(int)));

            // This rank's edges: those out of the groups its rows are in. Every edge a row here is
            // labelled with, or follows, is one (its group is the row's group), so the per-edge
            // device arrays and the work of each batch are over these alone (marks and labels
            // keep the global edge, as they go to other ranks). le_d: the local index of an
            // edge, -1 if it is not one of ours
            std::vector<int> loc_e, le(E, -1);
            {
               CharKokkosView present_d("rp_present", G);
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  present_d(lab_d(v)) = 1;
               });
               std::vector<char> present(G);
               Kokkos::deep_copy(Kokkos::View<char *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(present.data(), G), present_d);
               PetscCallAbort(comm, PetscLogGpuToCpu(G * sizeof(char)));
               for (int a = 0; a < G; a++)
               {
                  if (!present[a]) continue;
                  for (PetscInt64 e = out_ptr[a]; e < out_ptr[a + 1]; e++)
                  {
                     le[e] = static_cast<int>(loc_e.size());
                     loc_e.push_back(static_cast<int>(e));
                  }
               }
            }
            const int n_le = static_cast<int>(loc_e.size());
            intKokkosView le_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_le"), E);
            Kokkos::deep_copy(le_d, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(le.data(), E));
            PetscCallAbort(comm, PetscLogCpuToGpu(E * sizeof(int)));
            // The edges this rank owns (the owner of an edge's source group answers for it)
            std::vector<int> own_e;
            for (int e = 0; e < E; e++)
            {
               if (owner_e[e] == comm_rank) own_e.push_back(e);
            }

            // ~~~~~~~~~~~~
            // 2. and 3. The layers, in batches
            // ~~~~~~~~~~~~
            // dt_d: (layer, edge) of every row and ghost, -1 if not labelled; mark_d: the edge + 1
            // pushed to a row; done_d: 1 once a flow has stopped growing; lw_d: this rank's weight
            // labelled for each edge in each layer of the batch (both by local edge)
            intKokkosView dt_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_dt"), 2 * static_cast<size_t>(ntot));
            Kokkos::deep_copy(exec, dt_d, -1);
            intKokkosView mark_d("rp_mark", ntot), done_d("rp_done", n_le);
            Int64KokkosView lw_d("rp_lw", static_cast<size_t>(n_le) * rp_flow_batch);
            // What this rank knows of each flow: its last layer (-1 if not heard), its share of
            // that layer, and whether it has stopped growing. On the owner (kept apart, as the
            // owner usually also labels rows for its flows): the last layer once found, the
            // weight labelled so far and whether the flow is open
            std::vector<PetscInt64> thr(E, -1), allow(E, 0), own_thr(E, -1), cum(E, 0);
            std::vector<int> done(E, 0), open(E, 0);
            for (const int e : own_e) open[e] = 1;
            std::vector<int> heard(E, 0), done_loc(n_le, 0);
            auto reduce_marks = [&]() {
               PetscCallAbort(comm, sf_sync_before_begin_kokkos());
               PetscCallAbort(comm, PetscSFReduceWithMemTypeBegin(sf, MPI_INT, PETSC_MEMTYPE_KOKKOS, mark_d.data() + n, \
                        PETSC_MEMTYPE_KOKKOS, mark_d.data(), MPI_MAX));
               PetscCallAbort(comm, PetscSFReduceEnd(sf, MPI_INT, mark_d.data() + n, mark_d.data(), MPI_MAX));
               PetscCallAbort(comm, sf_sync_after_end_kokkos());
               Kokkos::deep_copy(exec, Kokkos::subview(mark_d, std::make_pair(static_cast<size_t>(n), static_cast<size_t>(ntot))), 0);
            };
            // The end of a batch of `in_batch` layers starting at layer `first`: the layer weights
            // go to the owners, which find each flow's last layer and each rank's share. Returns
            // whether any flow is still growing (the same on every rank)
            int in_batch = 0, first = 0;
            auto batch_done = [&]() {
               const size_t m = static_cast<size_t>(n_le) * in_batch;
               std::vector<PetscInt64> lw(m);
               d2h_i64(lw.data(), lw_d, m);
               Kokkos::deep_copy(exec, lw_d, 0);
               records.clear();
               for (int l = 0; l < n_le; l++)
               {
                  bool any = false;
                  for (int j = 0; j < in_batch && !any; j++) any = lw[static_cast<size_t>(j) * n_le + l] != 0;
                  if (!any) continue;
                  records.push_back(loc_e[l]);
                  for (int j = 0; j < rp_flow_batch; j++) records.push_back(j < in_batch ? lw[static_cast<size_t>(j) * n_le + l] : 0);
               }
               for (const int e : own_e) heard[e] = 0;
               rp_owner_exchange(comm, owner_e, rp_flow_batch, 3, records, replies, \
                        [&](const int e, const int n_c, const PetscMPIInt *, const PetscInt64 *const *h, PetscInt64 *const *out) {
                  heard[e] = 1;
                  for (int i = 0; i < n_c; i++)
                  {
                     out[i][0] = own_thr[e];
                     out[i][1] = 0;
                     out[i][2] = 1;
                  }
                  if (!open[e]) return;
                  for (int j = 0; j < in_batch; j++)
                  {
                     PetscInt64 tot = 0;
                     for (int i = 0; i < n_c; i++) tot += h[i][j];
                     if (cum[e] + tot >= e_f[e])
                     {
                        // This is the last layer: the ranks share what is still needed in turn
                        own_thr[e] = first + j;
                        PetscInt64 ahead = 0;
                        const PetscInt64 rem = e_f[e] - cum[e];
                        for (int t = 0; t < n_c; t++)
                        {
                           const int i = in_turn(n_c, round % 2 == 1, t);
                           out[i][0] = own_thr[e];
                           out[i][1] = std::max<PetscInt64>(rem - ahead, 0);
                           ahead += h[i][j];
                        }
                        open[e] = 0;
                        return;
                     }
                     cum[e] += tot;
                  }
                  for (int i = 0; i < n_c; i++) out[i][2] = 0;
               });
               // An open flow that found no rows in this batch cannot grow: it takes all it found
               for (const int e : own_e)
               {
                  if (open[e] && !heard[e]) open[e] = 0;
               }
               for (size_t i = 0; i < replies.size() / 3; i++)
               {
                  const int e = static_cast<int>(records[i * (1 + rp_flow_batch)]);
                  // A share, once heard, is kept: a later reply for a closed flow (to rows this
                  // rank labelled after it closed, which are past its last layer) carries no share
                  if (replies[3 * i] >= 0 && thr[e] < 0)
                  {
                     thr[e] = replies[3 * i];
                     allow[e] = replies[3 * i + 1];
                  }
                  done[e] = static_cast<int>(replies[3 * i + 2]);
               }
               for (int l = 0; l < n_le; l++) done_loc[l] = done[loc_e[l]];
               Kokkos::deep_copy(done_d, Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(done_loc.data(), n_le));
               PetscCallAbort(comm, PetscLogCpuToGpu(n_le * sizeof(int)));
               int open_loc = 0, open_glob = 0;
               for (const int e : own_e) open_loc += open[e];
               PetscCallMPIAbort(comm, MPI_Allreduce(&open_loc, &open_glob, 1, MPI_INT, MPI_SUM, comm));
               first += in_batch;
               in_batch = 0;
               return open_glob > 0;
            };

            // Layer 0, push: each row marks its neighbours in other groups that send to its group
            // (the highest edge wins, as with pull below)
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt u) {
               const int lu = lab_d(u);
               for (PetscInt k = li[u]; k < li[u + 1] + (ni[u + 1] - ni[u]); k++)
               {
                  const PetscInt v = k < li[u + 1] ? lj[k] : n + nj[ni[u] + (k - li[u + 1])];
                  const int a = lab_d(v);
                  if (v == u || a == lu) continue;
                  for (PetscInt64 e = out_ptr_d(a); e < out_ptr_d(a + 1); e++)
                  {
                     if (e_dst_d(e) == lu) Kokkos::atomic_max(&mark_d(v), static_cast<int>(e) + 1);
                  }
               }
            });
            reduce_marks();
            // Layer 0, pull, and set
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
               const int a = lab_d(v);
               const PetscInt64 e0 = out_ptr_d(a), e1 = out_ptr_d(a + 1);
               if (e0 == e1) return;
               int best_e = mark_d(v) - 1;
               for (PetscInt k = li[v]; k < li[v + 1] + (ni[v + 1] - ni[v]); k++)
               {
                  const int lu = k < li[v + 1] ? lab_d(lj[k]) : lab_d(n + nj[ni[v] + (k - li[v + 1])]);
                  if (lu == a) continue;
                  for (PetscInt64 e = e0; e < e1; e++)
                  {
                     if (e_dst_d(e) == lu && static_cast<int>(e) > best_e) best_e = static_cast<int>(e);
                  }
               }
               if (best_e < 0) return;
               dt_d(2 * v) = 0;
               dt_d(2 * v + 1) = best_e;
               Kokkos::atomic_add(&lw_d(le_d(best_e)), static_cast<PetscInt64>((li[v + 1] - li[v]) + (ni[v + 1] - ni[v])));
            });
            Kokkos::deep_copy(exec, Kokkos::subview(mark_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))), 0);
            in_batch = 1;
            bool growing = batch_done();

            // More layers inward, while a flow is still growing. At the first layer of a batch the
            // ghosts have just been refreshed, so a row may follow a ghost labelled at any layer
            // of the batch before; inside a batch only rows of the layer before are followed
            int L = 0;
            while (growing && L < rp_flow_max_layers)
            {
               const bool comm_now = in_batch == 0;
               if (comm_now) halo_forward(pair_type, dt_d.data(), 2);
               L++;
               const int prev = L - 1, cur = L;
               const size_t slot = static_cast<size_t>(in_batch) * n_le;
               // Push from the last layer to unlabelled rows of the same group
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt u) {
                  if (dt_d(2 * u) != prev) return;
                  const int lu = lab_d(u), e = dt_d(2 * u + 1);
                  if (done_d(le_d(e))) return;
                  for (PetscInt k = li[u]; k < li[u + 1] + (ni[u + 1] - ni[u]); k++)
                  {
                     const PetscInt v = k < li[u + 1] ? lj[k] : n + nj[ni[u] + (k - li[u + 1])];
                     if (v == u || lab_d(v) != lu || dt_d(2 * v) >= 0) continue;
                     Kokkos::atomic_max(&mark_d(v), e + 1);
                  }
               });
               if (comm_now) reduce_marks();
               // Pull, and set. Reading dt_d of rows other threads are labelling is safe: a row
               // being labelled has neither -1 nor prev once it changes, and is not followed
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  if (dt_d(2 * v) >= 0) return;
                  const int a = lab_d(v);
                  if (out_ptr_d(a) == out_ptr_d(a + 1)) return;
                  // A mark pushed before its flow stopped growing can arrive after (at the next
                  // batch): it no longer counts
                  int e = mark_d(v) - 1;
                  if (e >= 0 && done_d(le_d(e))) e = -1;
                  for (PetscInt k = li[v]; k < li[v + 1] + (ni[v + 1] - ni[v]); k++)
                  {
                     const PetscInt u = k < li[v + 1] ? lj[k] : n + nj[ni[v] + (k - li[v + 1])];
                     if (u == v || lab_d(u) != a) continue;
                     const int du = dt_d(2 * u);
                     const bool from = u >= n && comm_now ? (du >= 0 && du < cur) : du == prev;
                     if (!from || du < 0 || done_d(le_d(dt_d(2 * u + 1)))) continue;
                     if (dt_d(2 * u + 1) > e) e = dt_d(2 * u + 1);
                  }
                  if (e < 0) return;
                  dt_d(2 * v) = cur;
                  dt_d(2 * v + 1) = e;
                  Kokkos::atomic_add(&lw_d(slot + le_d(e)), static_cast<PetscInt64>((li[v + 1] - li[v]) + (ni[v + 1] - ni[v])));
               });
               Kokkos::deep_copy(exec, Kokkos::subview(mark_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))), 0);
               in_batch++;
               if (in_batch == rp_flow_batch) growing = batch_done();
            }
            if (in_batch > 0) batch_done();
            const int n_layers = L + 1;

            // ~~~~~~~~~~~~
            // 4. Move: each row labelled before its flow's last layer, and its rank's share of that
            // layer (a flow whose last layer this rank never heard takes all it labelled)
            // ~~~~~~~~~~~~
            std::vector<PetscInt64> thr_loc(n_le), allow_loc(n_le);
            for (int l = 0; l < n_le; l++)
            {
               thr_loc[l] = thr[loc_e[l]] < 0 ? std::numeric_limits<int>::max() : thr[loc_e[l]];
               allow_loc[l] = allow[loc_e[l]];
            }
            Int64KokkosView thr_e_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_thr_e"), n_le);
            Int64KokkosView allow_e_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_allow_e"), n_le);
            Kokkos::deep_copy(thr_e_d, Kokkos::View<const PetscInt64 *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(thr_loc.data(), n_le));
            Kokkos::deep_copy(allow_e_d, Kokkos::View<const PetscInt64 *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(allow_loc.data(), n_le));
            PetscCallAbort(comm, PetscLogCpuToGpu(2 * n_le * sizeof(PetscInt64)));
            PetscInt64 marginal = 0;
            Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt64 &upd) {
               st_d(v) = RP_FREE;
               const int d = dt_d(2 * v);
               if (d < 0) return;
               const PetscInt64 t = thr_e_d(le_d(dt_d(2 * v + 1)));
               if (d < t) st_d(v) = RP_RB_TAKEN;
               else if (d == t)
               {
                  st_d(v) = RP_RB_MARGINAL;
                  upd++;
               }
            }, marginal);
            RpOrderScratch fscratch;
            fscratch.gbase = Int64KokkosView("rp_fgbase", n_le);
            rp_ordered_accept(n, static_cast<PetscInt>(marginal), KOKKOS_LAMBDA(const PetscInt v) {
               if (st_d(v) != RP_RB_MARGINAL) return RP_NOKEY;
               return rp_key(le_d(dt_d(2 * v + 1)), 0, v);
            }, false, allow_e_d, st_d, RP_FREE, li, ni, fscratch);
            rp_rows_scratch_sum(n, red_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
               if (st_d(v) != RP_RB_TAKEN && st_d(v) != RP_RB_MARGINAL) return;
               const int b = e_dst_d(dt_d(2 * v + 1));
               const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
               add(b, w);
               add(lab_d(v), -w);
               lab_d(v) = b;
               st_d(v) = RP_FREE;
            });
            d2h_i64(dw_loc.data(), red_d, G);
            PetscCallMPIAbort(comm, MPI_Allreduce(dw_loc.data(), dw_glob.data(), G, MPIU_INT64, MPI_SUM, comm));
            for (int g = 0; g < G; g++) W[g] += dw_glob[g];
            Kokkos::deep_copy(exec, red_d, 0);

            // A round that leaves the heaviest group no lighter is undone, and the flow stops
            const PetscInt64 wmax1 = *std::max_element(W.begin(), W.end());
            const bool worse = wmax1 >= wmax0;
            if (worse)
            {
               Kokkos::deep_copy(exec, Kokkos::subview(lab_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))), best_d);
               W = W_before;
            }
            halo_forward(MPI_INT, lab_d.data(), 1);
            PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: flow round %d edges %d layers %d time %.4f%s\n", round, E, n_layers, \
                     MPI_Wtime() - t_round, worse ? " (undone, no better)" : ""));
            if (worse) break;
         }

         int sweep = 0, since = 0, quiet = 0;
         bool evaluated = false;
         while (true)
         {
            const bool last = sweep >= max_sweeps;
            const int K = n_slots, R = rec, n_chunks = n_slots / chunk;
            intKokkosView tab = tab_d, mroot = mroot_d;

            // ~~~~~~~~~~~~
            // The connections of every row to its own group and to the other groups, in both
            // directions: an entry of row v in column u counts for v with the group of u and
            // for u with the group of v. A failed slot add marks the row's record
            // (RP_OWN_OVF). The cut entries are summed into red_d
            // ~~~~~~~~~~~~
            if (!last) Kokkos::deep_copy(exec, tab, 0);
            const PetscInt64 cut_loc = rp_rows_team_vector_sum(n, avg_nnz, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v, PetscInt64 &cut_sum) {
               const int lv = lab_d(v);
               PetscInt64 packed_l = 0, packed_nl = 0;
               Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, li[v], li[v + 1]), [&](const PetscInt k, PetscInt64 &sum) {
                  const PetscInt u = lj[k];
                  if (u == v) return;
                  const int lu = lab_d(u);
                  if (lu == lv)
                  {
                     sum += 1;
                     if (!last) Kokkos::atomic_add(&tab(static_cast<PetscInt64>(u) * R), 1);
                  }
                  else
                  {
                     sum += RP_CUT_ONE;
                     if (!last)
                     {
                        if (!rp_slot_add(tab, v, chunk, R, ntot, K, lu, 1)) Kokkos::atomic_or(&tab(static_cast<PetscInt64>(v) * R), RP_OWN_OVF);
                        if (!rp_slot_add(tab, u, chunk, R, ntot, K, lv, 1)) Kokkos::atomic_or(&tab(static_cast<PetscInt64>(u) * R), RP_OWN_OVF);
                     }
                  }
               }, packed_l);
               Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, ni[v], ni[v + 1]), [&](const PetscInt k, PetscInt64 &sum) {
                  const PetscInt u = n + nj[k];
                  const int lu = lab_d(u);
                  if (lu == lv)
                  {
                     sum += 1;
                     if (!last) Kokkos::atomic_add(&tab(static_cast<PetscInt64>(u) * R), 1);
                  }
                  else
                  {
                     sum += RP_CUT_ONE;
                     if (!last)
                     {
                        if (!rp_slot_add(tab, v, chunk, R, ntot, K, lu, 1)) Kokkos::atomic_or(&tab(static_cast<PetscInt64>(v) * R), RP_OWN_OVF);
                        if (!rp_slot_add(tab, u, chunk, R, ntot, K, lv, 1)) Kokkos::atomic_or(&tab(static_cast<PetscInt64>(u) * R), RP_OWN_OVF);
                     }
                  }
               }, packed_nl);
               Kokkos::single(Kokkos::PerThread(t), [&]() {
                  const PetscInt64 packed = packed_l + packed_nl;
                  if (!last) Kokkos::atomic_add(&tab(static_cast<PetscInt64>(v) * R), static_cast<int>(packed & 0xffffffffLL));
                  cut_sum += packed >> 32;
               });
            });
            Kokkos::deep_copy(exec, Kokkos::subview(red_d, i_cut), cut_loc);

            if (!last)
            {
               // The counts for our ghosts go back to the ranks that own them
               for (int c = 0; c < n_chunks; c++)
               {
                  int *leaf = tab.data() + (static_cast<PetscInt64>(c) * ntot + n) * R;
                  int *root_data = mroot.data() + static_cast<PetscInt64>(c) * n_multi * R;
                  PetscCallAbort(comm, sf_sync_before_begin_kokkos());
                  PetscCallAbort(comm, PetscSFReduceWithMemTypeBegin(msf, rec_type, PETSC_MEMTYPE_KOKKOS, leaf, PETSC_MEMTYPE_KOKKOS, root_data, MPI_REPLACE));
                  PetscCallAbort(comm, PetscSFReduceEnd(msf, rec_type, leaf, root_data, MPI_REPLACE));
                  PetscCallAbort(comm, sf_sync_after_end_kokkos());
               }

               // ~~~~~~~~~~~~
               // Add them in, then each row's most connected other group (ties to the lower
               // group) and whether it proposes to move there. A row whose counts are
               // incomplete (a slot add failed, here or on a rank that has it as a ghost)
               // does not move this sweep
               // ~~~~~~~~~~~~
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, ntot), KOKKOS_LAMBDA(const PetscInt v) {
                  g2_d(v) = 0;
                  if (v >= n) return;
                  const PetscInt64 base = static_cast<PetscInt64>(v) * R;
                  bool ovf = tab(base) < 0;
                  int own = tab(base) & RP_OWN_MASK;
                  for (PetscInt r = moff_d(v); r < moff_d(v + 1); r++)
                  {
                     const int m_own = mroot(static_cast<PetscInt64>(r) * R);
                     ovf = ovf || m_own < 0;
                     own += m_own & RP_OWN_MASK;
                     for (int s = 0; s < K; s++)
                     {
                        const PetscInt64 idx = rp_slot_index(r, s, chunk, R, n_multi);
                        const int g1 = mroot(idx);
                        if (g1 != 0 && !rp_slot_add(tab, v, chunk, R, ntot, K, g1 - 1, mroot(idx + 1))) ovf = true;
                     }
                  }
                  tab(base) = own;
                  if (ovf)
                  {
                     Kokkos::atomic_add(&red_d(i_ovf), PetscInt64(1));
                     // Also a locked row: it would be FREE after the moves, and the rebalance
                     // must not use its incomplete counts either
                     st_d(v) = RP_SKIP;
                     gd_d(2 * v) = 0;
                     gd_d(2 * v + 1) = -1;
                     return;
                  }
                  if (st_d(v) == RP_SKIP) st_d(v) = RP_FREE;
                  int best_g = -1, best_c = 0;
                  for (int s = 0; s < K; s++)
                  {
                     const PetscInt64 idx = rp_slot_index(v, s, chunk, R, ntot);
                     const int g1 = tab(idx);
                     if (g1 == 0) continue;
                     const int c = tab(idx + 1);
                     if (c > best_c || (c == best_c && g1 - 1 < best_g))
                     {
                        best_c = c;
                        best_g = g1 - 1;
                     }
                  }
                  const int gain = best_c - own;
                  const bool cand = best_g >= 0 && st_d(v) != RP_LOCKED && gain >= -(own / 4);
                  gd_d(2 * v) = gain;
                  gd_d(2 * v + 1) = cand ? best_g : -1;
               });

               // ~~~~~~~~~~~~
               // Recompute the gain of each proposal assuming the neighbours with priority
               // have moved, pushing along the entries as before
               // ~~~~~~~~~~~~
               halo_forward(pair_type, gd_d.data(), 2);
               rp_rows_team_vector(n, avg_nnz, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v) {
                  const int lv = lab_d(v), gv = gd_d(2 * v), dv = gd_d(2 * v + 1);
                  const PetscInt gid_v = row_start + v;
                  int sum_l = 0, sum_nl = 0;
                  Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, li[v], li[v + 1]), [&](const PetscInt k, int &sum) {
                     const PetscInt u = lj[k];
                     if (u == v) return;
                     const int du = gd_d(2 * u + 1);
                     if (dv < 0 && du < 0) return;
                     const int lu = lab_d(u), gu = gd_d(2 * u);
                     const PetscInt gid_u = row_start + u;
                     if (dv >= 0) sum += rp_afterburner(lv, dv, gv, gid_v, lu, du, gu, gid_u);
                     if (du >= 0)
                     {
                        const int change = rp_afterburner(lu, du, gu, gid_u, lv, dv, gv, gid_v);
                        if (change != 0) Kokkos::atomic_add(&g2_d(u), change);
                     }
                  }, sum_l);
                  Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, ni[v], ni[v + 1]), [&](const PetscInt k, int &sum) {
                     const PetscInt u = n + nj[k];
                     const int du = gd_d(2 * u + 1);
                     if (dv < 0 && du < 0) return;
                     const int lu = lab_d(u), gu = gd_d(2 * u);
                     const PetscInt gid_u = garray_d(nj[k]);
                     if (dv >= 0) sum += rp_afterburner(lv, dv, gv, gid_v, lu, du, gu, gid_u);
                     if (du >= 0)
                     {
                        const int change = rp_afterburner(lu, du, gu, gid_u, lv, dv, gv, gid_v);
                        if (change != 0) Kokkos::atomic_add(&g2_d(u), change);
                     }
                  }, sum_nl);
                  Kokkos::single(Kokkos::PerThread(t), [&]() {
                     if (sum_l + sum_nl != 0) Kokkos::atomic_add(&g2_d(v), sum_l + sum_nl);
                  });
               });
               PetscCallAbort(comm, sf_sync_before_begin_kokkos());
               PetscCallAbort(comm, PetscSFReduceWithMemTypeBegin(sf, MPI_INT, PETSC_MEMTYPE_KOKKOS, g2_d.data() + n, \
                        PETSC_MEMTYPE_KOKKOS, g2_d.data(), MPI_SUM));
               PetscCallAbort(comm, PetscSFReduceEnd(sf, MPI_INT, g2_d.data() + n, g2_d.data(), MPI_SUM));
               PetscCallAbort(comm, sf_sync_after_end_kokkos());

               // The proposals that still do not lose, and the weight they offer to and take
               // from each group
               rp_rows_scratch_sum(n, red_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
                  const int dv = gd_d(2 * v + 1);
                  if (dv >= 0 && g2_d(v) >= 0)
                  {
                     const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                     st_d(v) = RP_MOVER;
                     add(G + dv, w);
                     add(2 * G + lab_d(v), w);
                  }
               });
            }

            // ~~~~~~~~~~~~
            // One reduction over all the ranks: the change in each group's weight from the
            // sweep before, what this sweep offers to and takes from each group, the cut, the
            // rows moved by the sweep before and whether a slot overflowed
            // ~~~~~~~~~~~~
            d2h_i64(red_loc.data(), red_d, n_red);
            PetscCallMPIAbort(comm, MPI_Allreduce(red_loc.data(), red_glob.data(), n_red, MPIU_INT64, MPI_SUM, comm));
            Kokkos::deep_copy(exec, red_d, 0);
            for (int g = 0; g < G; g++) W[g] += red_glob[g];
            const PetscInt64 *in_glob = red_glob.data() + G, *out_glob = red_glob.data() + 2 * G;

            // Score the partition as it stands: balanced beats unbalanced, then the lower cut
            if (!evaluated)
            {
               const PetscInt64 cut = red_glob[i_cut], moved = red_glob[i_moved];
               PetscInt64 wmax = 0;
               for (int g = 0; g < G; g++) wmax = std::max(wmax, W[g]);
               const double imb = total > 0 ? static_cast<double>(wmax) * G / static_cast<double>(total) : 1.0;
               const bool balanced = imb <= imb_limit + 1e-12;
               PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: sweep %d imbalance %.4f cut %lld rows moved %lld rows over their slots %lld\n", \
                        sweep, imb, static_cast<long long>(cut), static_cast<long long>(moved), static_cast<long long>(red_glob[i_ovf])));
               bool better = best_cut < 0;
               if (!better)
               {
                  better = (balanced && !best_balanced) || (balanced == best_balanced && \
                           ((balanced && cut < best_cut) || (!balanced && imb < best_imb - 1e-9)));
               }
               if (better)
               {
                  best_cut = cut;
                  best_imb = imb;
                  best_balanced = balanced;
                  best_W = W;
                  Kokkos::deep_copy(exec, best_d, Kokkos::subview(lab_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))));
                  since = 0;
               }
               else
               {
                  since++;
               }
               // Rows locked by the last moves are free again in the next sweep, so stop only
               // after two sweeps in a row move nothing
               quiet = moved == 0 ? quiet + 1 : 0;
               if (sweep > 0 && (since >= patience || quiet >= 2)) break;
            }
            if (last) break;

            // A row that touched more other groups than it has slots has incomplete counts, and
            // does not move this sweep. If more than one row in rp_ovf_fraction did, double the
            // slots on every rank (up to the cap) and redo this sweep without moving or scoring
            // anything. A few such rows (where several groups meet) are not worth the memory
            if (red_glob[i_ovf] * rp_ovf_fraction > rows_glob && n_slots < RP_MAX_SLOTS)
            {
               n_slots = std::min(2 * n_slots, RP_MAX_SLOTS);
               // Drop this sweep's references too, so the old tables are freed before the new ones
               tab = intKokkosView();
               mroot = intKokkosView();
               alloc_slots();
               evaluated = true;
               // The proposals are made again
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  if (st_d(v) == RP_MOVER) st_d(v) = RP_FREE;
               });
               continue;
            }
            evaluated = false;

            // ~~~~~~~~~~~~
            // A group takes the rows offered to it up to its limit, allowing for what is
            // leaving it. If it is offered more, it takes the highest gains first: whole
            // buckets of gain while they fit, then the ranks take turns to fill what is
            // left from the next bucket, each with its highest gains first
            // The room counts every row proposing to leave a group as leaving; if some of
            // those are refused by their own target, the group can end over the limit until
            // the rebalance pulls it back
            // ~~~~~~~~~~~~
            const bool reverse = sweep % 2 == 1;
            int n_con = 0;
            for (int g = 0; g < G; g++) stage_h[s_over + g] = in_glob[g] > limit - W[g] + out_glob[g] ? n_con++ : -1;
            const bool constrained_any = n_con > 0;
            if (constrained_any)
            {
               const size_t n_hist = static_cast<size_t>(n_con) * RP_BUCKETS;
               if (hist_d.extent(0) < n_hist)
               {
                  hist_d = Int64KokkosView();
                  hist_d = Int64KokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_hist"), n_hist);
               }
               hist_loc.assign(n_hist, 0);
               Int64KokkosView hist = hist_d;
               Kokkos::deep_copy(exec, hist, 0);
               upload(s_over, s_w);
               // The weight offered to those groups by bucket of gain
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  if (st_d(v) != RP_MOVER) return;
                  const PetscInt64 c = over_d(gd_d(2 * v + 1));
                  if (c < 0) return;
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  Kokkos::atomic_add(&hist(c * RP_BUCKETS + rp_loss_bucket(g2_d(v))), w);
               });
               d2h_i64(hist_loc.data(), hist, n_hist);
               // The weight this rank offers each of those groups by gain bucket goes to the
               // group's owner, which works out the bucket b to share out (those above it are
               // taken whole, those below get nothing) and each rank's share of b
               records.clear();
               for (int g = 0; g < G; g++)
               {
                  stage_h[s_thr + g] = -1;
                  stage_h[s_allow + g] = 0;
                  const PetscInt64 c = stage_h[s_over + g];
                  if (c < 0) continue;
                  const PetscInt64 *h = hist_loc.data() + static_cast<size_t>(c) * RP_BUCKETS;
                  if (std::all_of(h, h + RP_BUCKETS, [](const PetscInt64 x) { return x == 0; })) continue;
                  records.push_back(g);
                  records.insert(records.end(), h, h + RP_BUCKETS);
               }
               rp_owner_exchange(comm, owner, RP_BUCKETS, 2, records, replies, \
                        [&](const int g, const int n_c, const PetscMPIInt *, const PetscInt64 *const *h, PetscInt64 *const *out) {
                  const PetscInt64 room = limit - W[g] + out_glob[g];
                  PetscInt64 cum = 0;
                  int b = RP_BUCKETS - 1;
                  for (; b > 0; b--)
                  {
                     PetscInt64 tot = 0;
                     for (int i = 0; i < n_c; i++) tot += h[i][b];
                     if (cum + tot > room) break;
                     cum += tot;
                  }
                  PetscInt64 ahead = 0;
                  for (int t = 0; t < n_c; t++)
                  {
                     const int i = in_turn(n_c, reverse, t);
                     out[i][0] = b;
                     out[i][1] = std::max<PetscInt64>(room - cum - ahead, 0);
                     ahead += h[i][b];
                  }
               });
               for (size_t i = 0; i < replies.size() / 2; i++)
               {
                  const PetscInt64 g = records[i * (1 + RP_BUCKETS)];
                  stage_h[s_thr + g] = replies[2 * i];
                  stage_h[s_allow + g] = replies[2 * i + 1];
               }
               upload(s_thr, 4 * static_cast<size_t>(G));
               PetscInt64 marginal = 0;
               Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt64 &upd) {
                  if (st_d(v) != RP_MOVER) return;
                  const PetscInt64 thr = thr_d(gd_d(2 * v + 1));
                  if (thr < 0) return;
                  const int b = rp_loss_bucket(g2_d(v));
                  if (b < thr)
                  {
                     st_d(v) = RP_FREE;
                  }
                  else if (b == thr)
                  {
                     st_d(v) = RP_LP_MARGINAL;
                     upd++;
                  }
               }, marginal);
               rp_ordered_accept(n, static_cast<PetscInt>(marginal), KOKKOS_LAMBDA(const PetscInt v) {
                  if (st_d(v) != RP_LP_MARGINAL) return RP_NOKEY;
                  return rp_key(gd_d(2 * v + 1), RP_PRIO_MAX - (g2_d(v) > RP_PRIO_MAX ? RP_PRIO_MAX : g2_d(v)), v);
               }, false, allow_d, st_d, RP_FREE, li, ni, scratch);
            }

            // Move the rows; they are locked for the next sweep
            rp_rows_scratch_sum(n, red_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
               if (st_d(v) == RP_MOVER || st_d(v) == RP_LP_MARGINAL)
               {
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  const int dv = gd_d(2 * v + 1);
                  add(dv, w);
                  add(lab_d(v), -w);
                  add(i_moved, PetscInt64(1));
                  lab_d(v) = dv;
                  st_d(v) = RP_LOCKED;
               }
               else if (st_d(v) != RP_SKIP)
               {
                  st_d(v) = RP_FREE;
               }
            });

            // The weights after those moves. If every group had room for all it was offered
            // they follow from the offers; otherwise they need a second reduction
            if (constrained_any)
            {
               d2h_i64(dw_loc.data(), red_d, G);
               PetscCallMPIAbort(comm, MPI_Allreduce(dw_loc.data(), dw_glob.data(), G, MPIU_INT64, MPI_SUM, comm));
               for (int g = 0; g < G; g++) W[g] += dw_glob[g];
            }
            else
            {
               for (int g = 0; g < G; g++) W[g] += in_glob[g] - out_glob[g];
            }
            // They are up to date, so those moves are not counted again
            Kokkos::deep_copy(exec, Kokkos::subview(red_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(G))), 0);

            // ~~~~~~~~~~~~
            // Rebalance: the groups over the limit push their boundary rows that cost the
            // least into neighbouring groups that are lighter, until they are down to the average
            // ~~~~~~~~~~~~
            int n_over = 0;
            for (int g = 0; g < G; g++) stage_h[s_over + g] = W[g] > limit ? n_over++ : -1;
            if (n_over > 0)
            {
               const size_t n_hist = static_cast<size_t>(n_over) * RP_BUCKETS;
               if (hist_d.extent(0) < n_hist)
               {
                  hist_d = Int64KokkosView();
                  hist_d = Int64KokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_hist"), n_hist);
               }
               hist_loc.assign(n_hist, 0);
               Int64KokkosView hist = hist_d;
               Kokkos::deep_copy(exec, hist, 0);
               for (int g = 0; g < G; g++) stage_h[s_w + g] = W[g];
               upload(s_over, s_thr);

               // The rows of those groups that were not just moved, each with the lighter group
               // it is most connected to and what moving there loses. The connections are the
               // ones counted at the start of the sweep, before the moves above
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  const int lv = lab_d(v);
                  if (st_d(v) != RP_FREE || over_d(lv) < 0) return;
                  const PetscInt64 base = static_cast<PetscInt64>(v) * R;
                  const PetscInt64 w_own = w_d(lv);
                  int best_g = -1, best_c = 0;
                  for (int s = 0; s < K; s++)
                  {
                     const PetscInt64 idx = rp_slot_index(v, s, chunk, R, ntot);
                     const int g1 = tab(idx);
                     if (g1 == 0 || w_d(g1 - 1) >= w_own) continue;
                     const int c = tab(idx + 1);
                     if (c > best_c || (c == best_c && g1 - 1 < best_g))
                     {
                        best_c = c;
                        best_g = g1 - 1;
                     }
                  }
                  if (best_g < 0) return;
                  const int loss = tab(base) - best_c;
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  gd_d(2 * v) = loss;
                  gd_d(2 * v + 1) = best_g;
                  st_d(v) = RP_RB_CAND;
                  Kokkos::atomic_add(&hist(over_d(lv) * RP_BUCKETS + rp_loss_bucket(loss)), w);
               });

               // The weight of those rows by loss bucket goes to each group's owner, which
               // finds the bucket b to share out (the cheaper ones are shed whole, while they fit
               // in the group's excess over the average) and each rank's share of b
               d2h_i64(hist_loc.data(), hist, n_hist);
               records.clear();
               for (int g = 0; g < G; g++)
               {
                  stage_h[s_thr + g] = 0;
                  stage_h[s_allow + g] = 0;
                  const PetscInt64 o = stage_h[s_over + g];
                  if (o < 0) continue;
                  const PetscInt64 *h = hist_loc.data() + static_cast<size_t>(o) * RP_BUCKETS;
                  if (std::all_of(h, h + RP_BUCKETS, [](const PetscInt64 x) { return x == 0; })) continue;
                  records.push_back(g);
                  records.insert(records.end(), h, h + RP_BUCKETS);
               }
               rp_owner_exchange(comm, owner, RP_BUCKETS, 2, records, replies, \
                        [&](const int g, const int n_c, const PetscMPIInt *, const PetscInt64 *const *h, PetscInt64 *const *out) {
                  const PetscInt64 excess = W[g] - avg_floor;
                  PetscInt64 cum = 0;
                  int b = 0;
                  for (; b < RP_BUCKETS; b++)
                  {
                     PetscInt64 tot = 0;
                     for (int i = 0; i < n_c; i++) tot += h[i][b];
                     if (cum + tot > excess) break;
                     cum += tot;
                  }
                  PetscInt64 ahead = 0;
                  for (int t = 0; t < n_c; t++)
                  {
                     const int i = in_turn(n_c, reverse, t);
                     out[i][0] = b;
                     out[i][1] = b < RP_BUCKETS ? excess - cum - ahead : 0;
                     if (b < RP_BUCKETS) ahead += h[i][b];
                  }
               });
               for (size_t i = 0; i < replies.size() / 2; i++)
               {
                  const PetscInt64 g = records[i * (1 + RP_BUCKETS)];
                  stage_h[s_thr + g] = replies[2 * i];
                  stage_h[s_allow + g] = replies[2 * i + 1];
               }
               upload(s_thr, 4 * static_cast<size_t>(G));
               PetscInt64 marginal = 0;
               Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt64 &upd) {
                  if (st_d(v) != RP_RB_CAND) return;
                  const PetscInt64 b = rp_loss_bucket(gd_d(2 * v)), thr = thr_d(lab_d(v));
                  if (b < thr)
                  {
                     st_d(v) = RP_RB_TAKEN;
                  }
                  else if (b == thr)
                  {
                     st_d(v) = RP_RB_MARGINAL;
                     upd++;
                  }
                  else
                  {
                     st_d(v) = RP_FREE;
                  }
               }, marginal);
               rp_ordered_accept(n, static_cast<PetscInt>(marginal), KOKKOS_LAMBDA(const PetscInt v) {
                  if (st_d(v) != RP_RB_MARGINAL) return RP_NOKEY;
                  return rp_key(lab_d(v), gd_d(2 * v), v);
               }, true, allow_d, st_d, RP_FREE, li, ni, scratch);

               // And another: the weight shed towards each group and the heaviest group
               // shedding to it
               PetscInt64 taken = 0;
               Kokkos::deep_copy(exec, rb_d, 0);
               Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v, PetscInt64 &upd) {
                  if (st_d(v) != RP_RB_MARGINAL && st_d(v) != RP_RB_TAKEN) return;
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  const int dv = gd_d(2 * v + 1);
                  st_d(v) = RP_RB_TAKEN;
                  Kokkos::atomic_add(&rb_d(2 * dv), w);
                  Kokkos::atomic_max(&rb_d(2 * dv + 1), w_d(lab_d(v)));
                  upd++;
               }, taken);
               d2h_i64(rb_loc.data(), rb_d, 2 * static_cast<size_t>(G));

               // A receiving group takes rows up to the limit, or, if already full, up to
               // halfway between its weight and the heaviest group sending to it. That lets
               // weight flow along a chain of full groups instead of stalling; halfway is where the
               // two would meet if all the weight came from that group. Again the ranks take
               // turns if there is more than fits, worked out by the receiving group's owner
               records.clear();
               for (int g = 0; g < G; g++)
               {
                  stage_h[s_allow + g] = RP_BIG;
                  if (rb_loc[2 * g] == 0) continue;
                  records.push_back(g);
                  records.push_back(rb_loc[2 * g]);
                  records.push_back(rb_loc[2 * g + 1]);
               }
               rp_owner_exchange(comm, owner, 2, 1, records, replies, \
                        [&](const int g, const int n_c, const PetscMPIInt *, const PetscInt64 *const *h, PetscInt64 *const *out) {
                  PetscInt64 tot = 0, heaviest = 0;
                  for (int i = 0; i < n_c; i++)
                  {
                     tot += h[i][0];
                     heaviest = std::max(heaviest, h[i][1]);
                  }
                  const PetscInt64 cap = std::max(limit, (W[g] + heaviest) / 2) - W[g];
                  PetscInt64 ahead = 0;
                  for (int t = 0; t < n_c; t++)
                  {
                     const int i = in_turn(n_c, reverse, t);
                     out[i][0] = tot > cap ? std::max<PetscInt64>(cap - ahead, 0) : RP_BIG;
                     ahead += h[i][0];
                  }
               });
               bool constrained_loc = false;
               for (size_t i = 0; i < replies.size(); i++)
               {
                  stage_h[s_allow + records[3 * i]] = replies[i];
                  if (replies[i] < RP_BIG) constrained_loc = true;
               }
               // Only this rank's rows are refused here, so only the ranks that offer too much look
               if (constrained_loc)
               {
                  upload(s_allow, 4 * static_cast<size_t>(G));
                  rp_ordered_accept(n, static_cast<PetscInt>(taken), KOKKOS_LAMBDA(const PetscInt v) {
                     if (st_d(v) != RP_RB_TAKEN) return RP_NOKEY;
                     const int dv = gd_d(2 * v + 1);
                     if (allow_d(dv) >= RP_BIG) return RP_NOKEY;
                     return rp_key(dv, gd_d(2 * v), v);
                  }, false, allow_d, st_d, RP_FREE, li, ni, scratch);
               }
               rp_rows_scratch_sum(n, red_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
                  if (st_d(v) != RP_RB_TAKEN) return;
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  const int dv = gd_d(2 * v + 1);
                  add(dv, w);
                  add(lab_d(v), -w);
                  add(i_moved, PetscInt64(1));
                  lab_d(v) = dv;
                  st_d(v) = RP_LOCKED;
               });
            }

            // The new groups go to the ghosts
            halo_forward(MPI_INT, lab_d.data(), 1);
            sweep++;
         }

         // Back to the best partition seen
         Kokkos::deep_copy(exec, Kokkos::subview(lab_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))), best_d);
         PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: kept imbalance %.4f cut %lld after %d sweeps with %d slots\n", \
                  best_imb, static_cast<long long>(best_cut), sweep, n_slots));

         PetscCallMPIAbort(comm, MPI_Type_free(&pair_type));
         PetscCallMPIAbort(comm, MPI_Type_free(&rec_type));
      }

      // ~~~~~~~~~~~~
      // When debugging, check the cut and the group weights we tracked against a plain
      // recomputation on the host from the final groups
      // ~~~~~~~~~~~~
      if (debug_int != 0 && G > 1)
      {
         halo_forward(MPI_INT, lab_d.data(), 1);
         Kokkos::View<int *, Kokkos::HostSpace> lab_h("rp_lab_h", ntot);
         Kokkos::View<PetscInt *, Kokkos::HostSpace> li_h("rp_li_h", n + 1), lj_h("rp_lj_h", acc.nnz_local);
         Kokkos::View<PetscInt *, Kokkos::HostSpace> ni_h("rp_ni_h", n + 1), nj_h("rp_nj_h", acc.nnz_nonlocal);
         Kokkos::deep_copy(lab_h, lab_d);
         if (n > 0)
         {
            Kokkos::deep_copy(li_h, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(li, n + 1));
            Kokkos::deep_copy(lj_h, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(lj, acc.nnz_local));
            Kokkos::deep_copy(ni_h, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(ni, n + 1));
            Kokkos::deep_copy(nj_h, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(nj, acc.nnz_nonlocal));
         }
         std::vector<PetscInt64> check_loc(G + 1, 0), check_glob(G + 1, 0);
         for (PetscInt v = 0; v < n; v++)
         {
            if (lab_h(v) < 0 || lab_h(v) >= G) SETERRABORT(comm, PETSC_ERR_PLIB, "Device repartitioning gave a row a group out of range");
            check_loc[lab_h(v)] += (li_h(v + 1) - li_h(v)) + (ni_h(v + 1) - ni_h(v));
            for (PetscInt k = li_h(v); k < li_h(v + 1); k++)
            {
               if (lab_h(lj_h(k)) != lab_h(v)) check_loc[G]++;
            }
            for (PetscInt k = ni_h(v); k < ni_h(v + 1); k++)
            {
               if (lab_h(n + nj_h(k)) != lab_h(v)) check_loc[G]++;
            }
         }
         PetscCallMPIAbort(comm, MPI_Allreduce(check_loc.data(), check_glob.data(), G + 1, MPIU_INT64, MPI_SUM, comm));
         bool same = check_glob[G] == best_cut;
         for (int g = 0; g < G; g++) same = same && check_glob[g] == best_W[g];
         if (!same) SETERRABORT(comm, PETSC_ERR_PLIB, "Kokkos and CPU do not match in the device repartitioning (cut or group weights)");
      }

      // ~~~~~~~~~~~~
      // Each group goes on the rank that holds most of its non-zeros: the pairs of group and
      // rank are taken heaviest first, skipping groups and ranks that are already used
      // ~~~~~~~~~~~~
      std::vector<int> target(G, -1);
      {
         std::vector<PetscInt64> overlap(G, 0), send;
         if (n > 0)
         {
            Int64KokkosView overlap_d("rp_overlap", G);
            rp_rows_scratch_sum(n, overlap_d, KOKKOS_LAMBDA(const PetscInt v, const RpAdder &add) {
               const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
               add(lab_d(v), w);
            });
            d2h_i64(overlap.data(), overlap_d, G);
         }
         for (int g = 0; g < G; g++)
         {
            if (overlap[g] > 0)
            {
               send.push_back(g);
               send.push_back(overlap[g]);
            }
         }
         gather_on_root(send);
         if (comm_rank == root)
         {
            struct Overlap {
               PetscInt64 w;
               int g, p;
            };
            std::vector<Overlap> pairs;
            for (int p = 0; p < n_active; p++)
            {
               for (int k = displs[active[p]]; k < displs[active[p] + 1]; k += 2) pairs.push_back({all[k + 1], static_cast<int>(all[k]), p});
            }
            std::sort(pairs.begin(), pairs.end(), [](const Overlap &a, const Overlap &b) {
               if (a.w != b.w) return a.w > b.w;
               if (a.g != b.g) return a.g < b.g;
               return a.p < b.p;
            });
            std::vector<bool> taken_rank(n_active, false);
            for (const auto &o : pairs)
            {
               if (target[o.g] < 0 && !taken_rank[o.p])
               {
                  target[o.g] = active[o.p];
                  taken_rank[o.p] = true;
               }
            }
            // Any group left over goes on the first active rank that is free
            int next_free = 0;
            for (int g = 0; g < G; g++)
            {
               if (target[g] >= 0) continue;
               while (taken_rank[next_free]) next_free++;
               target[g] = active[next_free];
               taken_rank[next_free] = true;
            }
         }
         PetscCallMPIAbort(comm, MPI_Bcast(target.data(), G, MPI_INT, root, comm));
      }

      // The target rank of every row
      if (n > 0)
      {
         intKokkosView target_d("rp_target", G);
         h2d_int(target_d, target.data(), G);
         Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
            newproc_d(v) = target_d(lab_d(v));
         });
         exec.fence();
      }
   }
   aij_device_access_restore(acc);

   *index = NULL;
   *targets_handle = NULL;
   if (keep_targets_int)
   {
      // The targets stay on the device for the device migration
      RepartitionTargets *targets = new RepartitionTargets();
      // Hold a reference, as the matrix the comm came from can be destroyed during the migration
      PetscCallAbort(comm, PetscCommDuplicate(comm, &targets->comm, NULL));
      targets->n = n;
      targets->newproc_d = newproc_d;
      targets->identity = identity;
      *targets_handle = targets;
   }
   else
   {
      // The index set that migrates the matrix, as the ParMETIS path makes it
      rp_index_from_targets(comm, n, newproc_d, index);
   }
   PetscCallAbort(comm, PetscInfo(NULL, "Device repartitioner: partitioning took %.4f s\n", MPI_Wtime() - time_start));
}

//------------------------------------------------------------------------------------------------------------------------

// For Fortran: the index set for MatCreateSubMatrix from a targets handle (see repartition_device_kokkos)
PETSC_INTERN void repartition_targets_index_kokkos(void **targets_handle, IS *index)
{
   RepartitionTargets &T = *static_cast<RepartitionTargets *>(*targets_handle);
   rp_index_from_targets(T.comm, T.n, T.newproc_d, index);
}

// Does every row stay where it is
PETSC_VISIBILITY_INTERNAL bool repartition_identity_kokkos(void *targets_handle)
{
   return static_cast<RepartitionTargets *>(targets_handle)->identity;
}

// For Fortran: frees a targets handle
PETSC_INTERN void repartition_targets_free_kokkos(void **targets_handle)
{
   RepartitionTargets *targets = static_cast<RepartitionTargets *>(*targets_handle);
   if (targets->comm != MPI_COMM_NULL) PetscCallAbort(PETSC_COMM_SELF, PetscCommDestroy(&targets->comm));
   delete targets;
   *targets_handle = NULL;
}

#else

// Without MPI there is never anything to repartition
PETSC_INTERN void repartition_device_kokkos(Mat *input_mat, const PetscInt new_size, PetscInt *proc_stride, const int debug_int, \
               const int keep_targets_int, IS *index, void **targets_handle)
{
   (void)new_size;
   (void)proc_stride;
   (void)debug_int;
   (void)keep_targets_int;
   (void)index;
   (void)targets_handle;
   SETERRABORT(PetscObjectComm((PetscObject)*input_mat), PETSC_ERR_SUP, "The device repartitioner needs MPI");
}

PETSC_INTERN void repartition_targets_index_kokkos(void **targets_handle, IS *index)
{
   (void)targets_handle;
   (void)index;
   SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_SUP, "The device repartitioner needs MPI");
}

PETSC_INTERN void repartition_targets_free_kokkos(void **targets_handle)
{
   *targets_handle = NULL;
}


PETSC_VISIBILITY_INTERNAL bool repartition_identity_kokkos(void *targets_handle)
{
   (void)targets_handle;
   return true;
}

#endif
