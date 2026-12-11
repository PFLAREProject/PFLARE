// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"
#include <Kokkos_Sort.hpp>
#include <KokkosSparse_SortCrs.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <vector>

// Defined in C_PETSc_Routines.c
PETSC_INTERN void RepartitionIndexFromRanks_c(MPI_Comm comm, IS *proc_is, IS *index);

//------------------------------------------------------------------------------------------------------------------------
// Device partitioner for PCAIR processor agglomeration (-pc_air_processor_agglom_type device)
//
// Input: a square parallel Kokkos AIJ matrix (or a raw shell) and new_size. Output: the IS that
// MatCreateSubMatrix uses to move every row to its new rank, as the ParMETIS path produces, or
// the target rank of every row left on the device (a targets handle) for the device migration
// at the end of this file, which moves the matrices to their new ranks without the host.
// Goal: new_size groups of rows, each holding at most 1.05x the average nonzeros, with few
// nonzeros whose row and column are in different groups (the "cut").
//
// Step 1 (host, small): each rank counts the nonzeros it has into every other rank, giving a
//   rank graph that is gathered on one rank. That rank splits the ranks into groups (every
//   split for <= 10 ranks, otherwise METIS plus single-rank moves and swaps). Every row
//   starts in its rank's group.
// Step 2 (device, up to 20 sweeps): rows near group boundaries move, in the style of Jet.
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
// ghosts and halo pairs, not nonzeros.
//
// Ranks without rows run exactly the same code as the ranks with rows, with empty arrays:
// the same PetscSF calls on the halo SF and its multi-SF, and the same reductions on the
// matrix's communicator, in the same order (they add zeros). Every decision that changes
// what is communicated is taken from reduced values, so all ranks follow the same branches.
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
//  SKIP        touches more other groups than the RP_MAX_SLOTS slots hold, so its counts are
//              incomplete: it does not move this sweep
// Every row is back to FREE, LOCKED or SKIP at the end of a sweep.
constexpr char RP_FREE = 0, RP_LOCKED = 1, RP_MOVER = 2, RP_LP_MARGINAL = 3, RP_RB_CAND = 4, RP_RB_MARGINAL = 5, RP_RB_TAKEN = 6;
constexpr char RP_SKIP = 7;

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

// The bucket of a loss: exact up to 3, then two buckets per power of two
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
   PetscInt64 bytes = 0;
};

// Shares out each group's allowance (allow_d, in nonzeros) among the rows this rank offers it.
// The rows with a key (group | priority | local row, key_of(row) != RP_NOKEY) are sorted, so
// each group's rows are in priority order. A running sum of their nonzeros then rejects
// (st_d = reject_state) every row past the allowance. before_rule: a row is kept if the rows
// before it are still under the allowance (lets the last row overshoot). Used for the full
// groups in the move step and both halves of the rebalance. max_selected is an upper bound on
// the number of rows with a key. Purely local: no communication
template <class KeyOf>
void rp_ordered_accept(const PetscInt n, const PetscInt max_selected, const KeyOf &key_of, const bool before_rule, \
               const Int64KokkosView &allow_d, const CharKokkosView &st_d, const char reject_state, \
               const PetscInt *li, const PetscInt *ni, RpOrderScratch &scratch)
{
   auto exec = PetscGetKokkosExecutionSpace();
   if (n == 0 || max_selected == 0) return;
   if (static_cast<PetscInt>(scratch.keys.extent(0)) < max_selected)
   {
      scratch.bytes += (max_selected - static_cast<PetscInt64>(scratch.keys.extent(0))) * 16;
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

// Sums the first of each pair and takes the max of the second
void MPIAPI rp_sum_max_op(void *in, void *inout, int *len, MPI_Datatype *)
{
   const PetscInt64 *a = static_cast<const PetscInt64 *>(in);
   PetscInt64 *b = static_cast<PetscInt64 *>(inout);
   for (int i = 0; i < *len; i++)
   {
      b[2 * i] += a[2 * i];
      if (a[2 * i + 1] > b[2 * i + 1]) b[2 * i + 1] = a[2 * i + 1];
   }
}

// The largest group weight over the average, and the number of edges between groups, of a
// grouping of the rank graph
void rp_score_grouping(const std::vector<int> &gp, const int n_groups, const std::vector<PetscInt64> &vw, \
               const std::vector<PetscInt> &xadj, const std::vector<PetscInt> &adjncy, const std::vector<PetscInt64> &ew, \
               std::vector<PetscInt64> &wg, double &imb, PetscInt64 &cut, bool &has_empty)
{
   const int n_ranks = static_cast<int>(vw.size());
   wg.assign(n_groups, 0);
   PetscInt64 total = 0, wmax = 0;
   for (int p = 0; p < n_ranks; p++)
   {
      wg[gp[p]] += vw[p];
      total += vw[p];
   }
   has_empty = false;
   for (int g = 0; g < n_groups; g++)
   {
      wmax = std::max(wmax, wg[g]);
      if (wg[g] == 0) has_empty = true;
   }
   imb = total > 0 ? static_cast<double>(wmax) * n_groups / static_cast<double>(total) : 1.0;
   cut = 0;
   for (int p = 0; p < n_ranks; p++)
   {
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (adjncy[k] > p && gp[adjncy[k]] != gp[p]) cut += ew[k];
      }
   }
}

// Is a grouping with this imbalance and cut better than another: once both are within the
// tolerance on the imbalance the lower cut wins, until then the lower imbalance does
bool rp_grouping_better(const double imb, const PetscInt64 cut, const double imb_other, const PetscInt64 cut_other, const double tol)
{
   const bool ok = imb <= tol, ok_other = imb_other <= tol;
   if (ok != ok_other) return ok;
   if (ok) return cut < cut_other;
   return imb < imb_other - 1e-12;
}

// Improves a grouping of the rank graph by moving one rank at a time to a neighbouring group,
// or swapping it with a rank of a neighbouring group, for as long as that helps (see
// rp_grouping_better). No group is ever emptied
void rp_refine_grouping(std::vector<int> &gp, const int n_groups, const double tol, const std::vector<PetscInt64> &vw, \
               const std::vector<PetscInt> &xadj, const std::vector<PetscInt> &adjncy, const std::vector<PetscInt64> &ew)
{
   const int n_ranks = static_cast<int>(vw.size());
   // Swaps are tried with every rank of a neighbouring group, unless the group is bigger than this
   const size_t max_swap_group = 64;
   std::vector<PetscInt64> wg(n_groups, 0);
   std::vector<std::vector<int>> members(n_groups);
   PetscInt64 total = 0, cut = 0;
   for (int p = 0; p < n_ranks; p++)
   {
      wg[gp[p]] += vw[p];
      members[gp[p]].push_back(p);
      total += vw[p];
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (adjncy[k] > p && gp[adjncy[k]] != gp[p]) cut += ew[k];
      }
   }
   if (total == 0) return;
   // The weight of the edges from rank p to the ranks of group g, and to rank r
   auto conn = [&](const int p, const int g) {
      PetscInt64 sum = 0;
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (gp[adjncy[k]] == g) sum += ew[k];
      }
      return sum;
   };
   auto edge = [&](const int p, const int r) {
      for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
      {
         if (adjncy[k] == r) return ew[k];
      }
      return PetscInt64(0);
   };
   // The heaviest group other than a and b, from the sorted weights of the groups
   std::multiset<PetscInt64> wg_sorted(wg.begin(), wg.end());
   auto max_other = [&](const int a, const int b) {
      bool skip_a = true, skip_b = true;
      for (auto it = wg_sorted.rbegin(); it != wg_sorted.rend(); ++it)
      {
         if (skip_a && *it == wg[a])
         {
            skip_a = false;
            continue;
         }
         if (skip_b && *it == wg[b])
         {
            skip_b = false;
            continue;
         }
         return *it;
      }
      return PetscInt64(0);
   };
   auto imbalance = [&](const PetscInt64 wmax) { return static_cast<double>(wmax) * n_groups / static_cast<double>(total); };
   double imb = imbalance(*std::max_element(wg.begin(), wg.end()));

   for (int pass = 0; pass < 100; pass++)
   {
      bool improved = false;
      for (int p = 0; p < n_ranks; p++)
      {
         const int a = gp[p];
         // The best change for this rank: r is the rank it swaps with, or -1 for a move
         int best_b = -1, best_r = -1;
         double best_imb = imb;
         PetscInt64 best_cut = cut;
         PetscInt64 conn_pa = -1;
         for (PetscInt k = xadj[p]; k < xadj[p + 1]; k++)
         {
            const int b = gp[adjncy[k]];
            if (b == a) continue;
            // Each neighbouring group once
            bool seen = false;
            for (PetscInt k2 = xadj[p]; k2 < k; k2++) seen = seen || gp[adjncy[k2]] == b;
            if (seen) continue;
            if (conn_pa < 0) conn_pa = conn(p, a);
            const PetscInt64 conn_pb = conn(p, b), others = max_other(a, b);
            // Move p to b
            if (members[a].size() > 1)
            {
               const PetscInt64 new_cut = cut + conn_pa - conn_pb;
               const double new_imb = imbalance(std::max(others, std::max(wg[a] - vw[p], wg[b] + vw[p])));
               if (rp_grouping_better(new_imb, new_cut, best_imb, best_cut, tol))
               {
                  best_imb = new_imb;
                  best_cut = new_cut;
                  best_b = b;
                  best_r = -1;
               }
            }
            // Swap p with a rank of b (only with p's neighbours if b is very big)
            const bool all_members = members[b].size() <= max_swap_group;
            const size_t n_try = all_members ? members[b].size() : static_cast<size_t>(xadj[p + 1] - xadj[p]);
            for (size_t i = 0; i < n_try; i++)
            {
               const int r = all_members ? members[b][i] : static_cast<int>(adjncy[xadj[p] + i]);
               if (gp[r] != b) continue;
               const PetscInt64 new_cut = cut + conn_pa - conn_pb + conn(r, b) - conn(r, a) + 2 * edge(p, r);
               const double new_imb = imbalance(std::max(others, std::max(wg[a] - vw[p] + vw[r], wg[b] + vw[p] - vw[r])));
               if (rp_grouping_better(new_imb, new_cut, best_imb, best_cut, tol))
               {
                  best_imb = new_imb;
                  best_cut = new_cut;
                  best_b = b;
                  best_r = r;
               }
            }
         }
         if (best_b < 0) continue;
         // Make the change
         auto change = [&](const int rank, const int from, const int to) {
            gp[rank] = to;
            wg_sorted.erase(wg_sorted.find(wg[from]));
            wg_sorted.erase(wg_sorted.find(wg[to]));
            wg[from] -= vw[rank];
            wg[to] += vw[rank];
            wg_sorted.insert(wg[from]);
            wg_sorted.insert(wg[to]);
            members[from].erase(std::find(members[from].begin(), members[from].end(), rank));
            members[to].push_back(rank);
         };
         change(p, a, best_b);
         if (best_r >= 0) change(best_r, best_b, a);
         imb = best_imb;
         cut = best_cut;
         improved = true;
      }
      if (!improved) break;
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
   std::vector<PetscInt64> wg;
   double imb;
   PetscInt64 cut;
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

   // A few ranks: try every way of splitting them into exactly n_groups groups (in the order of
   // the restricted growth strings) and keep the best balanced (to two decimals), then the lowest cut
   if (n_ranks <= exhaustive_max)
   {
      std::vector<int> a(n_ranks, 0);
      bool have_best = false;
      long long best_imb = 0;
      PetscInt64 best_cut = 0;
      std::function<void(int, int)> rec = [&](const int i, const int m) {
         if (i == n_ranks)
         {
            if (m != n_groups) return;
            rp_score_grouping(a, n_groups, vw, xadj, adjncy, ew, wg, imb, cut, has_empty);
            const long long imb_round = llround(imb * 100.0);
            if (!have_best || imb_round < best_imb || (imb_round == best_imb && cut < best_cut))
            {
               have_best = true;
               best_imb = imb_round;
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
         if (p > 0) g = std::min(g, t[p - 1] + 1);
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

   // METIS has few settings through PETSc and does poorly on a graph this small, so each
   // candidate is then improved by moving and swapping single ranks, minimising the cut
   // with the groups within 20% of the average (step 2 evens them out). Keep the lowest cut
   // among those that get within that, or else the best balanced
   const double tol = 1.2;
   int pick = -1;
   double pick_imb = 0.0;
   PetscInt64 pick_cut = 0;
   for (size_t i = 0; i < trials.size(); i++)
   {
      // A candidate that leaves a group empty cannot be used (the consecutive one never does)
      rp_score_grouping(trials[i], n_groups, vw, xadj, adjncy, ew, wg, imb, cut, has_empty);
      if (has_empty) continue;
      rp_refine_grouping(trials[i], n_groups, tol, vw, xadj, adjncy, ew);
      rp_score_grouping(trials[i], n_groups, vw, xadj, adjncy, ew, wg, imb, cut, has_empty);
      if (pick < 0 || rp_grouping_better(imb, cut, pick_imb, pick_cut, tol))
      {
         pick = static_cast<int>(i);
         pick_imb = imb;
         pick_cut = cut;
      }
   }
   gp = trials[pick];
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

   // Filled by rp_number_rows
   bool numbered = false;
   // The local rows ordered by the rank they go to, then by row: the rows for one rank are one
   // "segment" of this order
   PetscIntKokkosView perm_d;
   // The new global number of every local row
   PetscIntKokkosView newnum_d;
   // One entry per segment, in increasing rank: the rank, its first place in perm_d (with the
   // end of the last one) and on the device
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
void rp_index_from_targets(MPI_Comm comm, const PetscInt n, const PetscIntKokkosView &newproc_d, IS *index)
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
   const double time_start = MPI_Wtime();
   AIJDeviceAccess acc;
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
   // Temporary log of the sweeps for the GPU timing runs (not documented, to be removed)
   PetscBool log_it = PETSC_FALSE;
   PetscCallAbort(comm, PetscOptionsHasName(NULL, NULL, "-pc_air_repartition_device_log", &log_it));

   // The target rank of every local row
   PetscIntKokkosView newproc_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_newproc"), n);

   // The counts that come back along the halo are gathered with the halo's multi-SF, which
   // PETSc builds from the halo and keeps with it
   PetscSF msf;
   PetscCallAbort(comm, PetscSFGetMultiSF(sf, &msf));
   PetscCallAbort(comm, PetscSFSetUp(msf));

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

   if (n_active > 0)
   {
      // The first active rank groups the ranks and places the groups
      const PetscMPIInt root = active[0];
      const PetscInt64 my_nnz = static_cast<PetscInt64>(acc.nnz_local) + static_cast<PetscInt64>(acc.nnz_nonlocal);
      const double avg_nnz = n > 0 ? static_cast<double>(my_nnz) / n : 0.0;
      // Extra device memory we allocate (bytes), and the matrix's
      PetscInt64 mem_bytes = 0;
      const PetscInt64 mat_bytes = my_nnz * static_cast<PetscInt64>(sizeof(PetscInt) + sizeof(PetscScalar)) + \
               2 * static_cast<PetscInt64>(n + 1) * sizeof(PetscInt);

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

      // The global column of each ghost on the device
      PetscIntKokkosView garray_d("rp_garray", ng);
      mem_bytes += ng * sizeof(PetscInt);
      if (ng > 0)
      {
         Kokkos::deep_copy(garray_d, PetscIntConstKokkosViewHost(acc.colmap, ng));
         PetscCallAbort(comm, PetscLogCpuToGpu(ng * sizeof(PetscInt)));
      }

      // ~~~~~~~~~~~~
      // Step 1: the rank graph
      // The non-zeros that point at each ghost, then at each neighbouring rank
      // (the ghosts are sorted by global column, so each rank's ghosts are together)
      // ~~~~~~~~~~~~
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

      // Gather the rank graph on root, which groups the ranks
      // The answer comes back as the number of groups, the group of each active rank and the
      // non-zeros of each group
      std::vector<PetscInt64> grouping(1 + n_active + n_groups_max, 0);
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
         std::vector<int> gp;
         int n_groups_found;
         rp_group_ranks(n_groups_max, exhaustive_max, vw, xadj, adjncy, ew, gp, n_groups_found);
         // Number the groups that are used 0, 1, ... in the order of their labels
         std::vector<int> relabel(n_groups_max + n_active, -1);
         for (int p = 0; p < n_active; p++) relabel[gp[p]] = 0;
         int n_used = 0;
         for (size_t g = 0; g < relabel.size(); g++)
         {
            if (relabel[g] == 0) relabel[g] = n_used++;
         }
         grouping[0] = n_used;
         for (int p = 0; p < n_active; p++)
         {
            grouping[1 + p] = relabel[gp[p]];
            grouping[1 + n_active + relabel[gp[p]]] += vw[p];
         }
      }
      PetscCallMPIAbort(comm, MPI_Bcast(grouping.data(), static_cast<PetscMPIInt>(grouping.size()), MPIU_INT64, root, comm));
      const int G = static_cast<int>(grouping[0]);
      if (G >= (1 << 20)) SETERRABORT(comm, PETSC_ERR_SUP, "repartition_device_kokkos handles at most 2^20 groups");
      // Every group holds at least one rank
      if (G != n_groups_max) SETERRABORT(comm, PETSC_ERR_PLIB, "The device repartitioning left a group of ranks empty");
      // The non-zeros of each group and their total
      std::vector<PetscInt64> W(grouping.begin() + 1 + n_active, grouping.begin() + 1 + n_active + G);
      PetscInt64 total = 0;
      for (int g = 0; g < G; g++) total += W[g];
      // A group may hold up to limit non-zeros
      const PetscInt64 limit = static_cast<PetscInt64>(floor(imb_limit * static_cast<double>(total) / G));
      const PetscInt64 avg_floor = total / G;

      // ~~~~~~~~~~~~
      // The group of every row (the ghosts after the local rows)
      // ~~~~~~~~~~~~
      intKokkosView lab_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_lab"), ntot);
      mem_bytes += ntot * sizeof(int);
      Kokkos::deep_copy(exec, lab_d, me >= 0 ? static_cast<int>(grouping[1 + me]) : 0);

      // Sends the first n entries of data (in units of unit) to the ghosts after them
      auto halo_forward = [&](MPI_Datatype unit, int *data, const int ints_per_row) {
         PetscCallAbort(comm, sf_sync_before_begin_kokkos());
         PetscCallAbort(comm, PetscSFBcastWithMemTypeBegin(sf, unit, PETSC_MEMTYPE_KOKKOS, data, \
                  PETSC_MEMTYPE_KOKKOS, data + static_cast<PetscInt64>(n) * ints_per_row, MPI_REPLACE));
         PetscCallAbort(comm, PetscSFBcastEnd(sf, unit, data, data + static_cast<PetscInt64>(n) * ints_per_row, MPI_REPLACE));
         PetscCallAbort(comm, sf_sync_after_end_kokkos());
      };

      // The best partition seen and its score
      PetscInt64 best_cut = -1;
      double best_imb = 0.0;
      bool best_balanced = false;
      std::vector<PetscInt64> best_W = W;
      int n_slots_used = 0, sweeps_done = 0;
      PetscInt64 order_bytes = 0;

      if (G > 1)
      {
         halo_forward(MPI_INT, lab_d.data(), 1);

         // ~~~~~~~~~~~~
         // Step 2: boundary sweeps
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
         //     whether any slots overflowed. Score the current partition and keep the best
         //  6. a group offered more than its room takes the highest-gain rows first (buckets of gain;
         //     ranks take turns in the shared bucket)
         //  7. move, and lock the moved rows for the next sweep
         //  8. rebalance: groups over the limit shed their cheapest rows to lighter neighbours
         //  9. send the new groups to the ghosts
         // Stop after 20 sweeps, when nothing moved, or after 8 sweeps without improvement.
         // ~~~~~~~~~~~~
         MPI_Datatype pair_type, rec_type, pair64_type;
         MPI_Op sum_max_op;
         PetscCallMPIAbort(comm, MPI_Type_contiguous(2, MPI_INT, &pair_type));
         PetscCallMPIAbort(comm, MPI_Type_commit(&pair_type));
         PetscCallMPIAbort(comm, MPI_Type_contiguous(2, MPIU_INT64, &pair64_type));
         PetscCallMPIAbort(comm, MPI_Type_commit(&pair64_type));
         PetscCallMPIAbort(comm, MPI_Op_create(rp_sum_max_op, 1, &sum_max_op));

         // Why the multi-SF: a ghost's record is a list of (group, count) slots in whatever order the
         // sending rank filled them, so records from different senders cannot be added entry by entry
         // (MPI_SUM). The multi-SF gives every (owner row, sending rank) pair its own root slot, so the
         // owner receives each sender's record separately and merges them by group on the device
         // (moff_d gives where each row's received records start).
         const PetscInt *degree;
         PetscCallAbort(comm, PetscSFComputeDegreeBegin(sf, &degree));
         PetscCallAbort(comm, PetscSFComputeDegreeEnd(sf, &degree));
         PetscIntKokkosView moff_d("rp_moff", n + 1);
         mem_bytes += (n + 1) * sizeof(PetscInt);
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
         mem_bytes += n * sizeof(int) + 2 * static_cast<PetscInt64>(ntot) * sizeof(int) + ntot * sizeof(int) + n;
         // The per-sweep reduction: the change in each group's weight, then the weight offered
         // to and leaving each group, then the cut, the rows moved and whether a slot overflowed
         const int i_cut = 3 * G, i_moved = 3 * G + 1, i_ovf = 3 * G + 2, n_red = 3 * G + 3;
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
         mem_bytes += (n_red + 7 * static_cast<PetscInt64>(G)) * sizeof(PetscInt64);
         PetscInt64 hist_bytes = 0;

         // The slots of every row, and the records gathered for the local rows
         // One record per row to start with, more (up to RP_MAX_SLOTS slots) if a row touches
         // more groups than fit
         const int chunk = std::min(G, slots_per_record), rec = 1 + 2 * chunk;
         int n_slots = chunk;
         PetscCallMPIAbort(comm, MPI_Type_contiguous(rec, MPI_INT, &rec_type));
         PetscCallMPIAbort(comm, MPI_Type_commit(&rec_type));
         intKokkosView tab_d, mroot_d;
         PetscInt64 tab_bytes = 0;
         auto alloc_slots = [&]() {
            const size_t n_rec = static_cast<size_t>(n_slots / chunk) * rec;
            // Free the old ones first
            tab_d = intKokkosView();
            mroot_d = intKokkosView();
            tab_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_tab"), static_cast<size_t>(ntot) * n_rec);
            mroot_d = intKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_mroot"), static_cast<size_t>(n_multi) * n_rec);
            tab_bytes = (static_cast<PetscInt64>(ntot) + n_multi) * n_rec * sizeof(int);
         };
         alloc_slots();

         std::vector<PetscInt64> red_loc(n_red), red_glob(n_red);
         std::vector<PetscInt64> rb_loc(2 * static_cast<size_t>(G)), rb_glob(2 * static_cast<size_t>(G));
         std::vector<PetscInt64> hist_loc, hist_glob, dw_loc(G), dw_glob(G);

         // Turn taking: when more is offered than fits, the ranks are served in turn. Each rank
         // needs the amount offered by the ranks before it: an Exscan over the matrix's comm, to
         // which the ranks without rows add nothing. The order flips every sweep, so no rank
         // always gets the room first. mine holds what this rank offers and total the sum over
         // the ranks; on return mine holds what is offered ahead of this rank
         std::vector<PetscInt64> ahead;
         auto offered_ahead = [&](std::vector<PetscInt64> &mine, const std::vector<PetscInt64> &total_offered, const bool reverse) {
            const PetscMPIInt count = static_cast<PetscMPIInt>(mine.size());
            ahead.assign(mine.size(), 0);
            PetscCallMPIAbort(comm, MPI_Exscan(mine.data(), ahead.data(), count, MPIU_INT64, MPI_SUM, comm));
            // The result is not defined on the first rank
            if (comm_rank == 0) ahead.assign(mine.size(), 0);
            for (size_t i = 0; i < mine.size(); i++) mine[i] = reverse ? total_offered[i] - ahead[i] - mine[i] : ahead[i];
         };
         std::vector<PetscInt64> turn_mine, turn_total;
         std::vector<int> turn_group;

         int sweep = 0, since = 0;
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
            rp_rows_team_vector(n, avg_nnz, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt v) {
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
                  const PetscInt64 cut_v = packed >> 32;
                  if (cut_v != 0) Kokkos::atomic_add(&red_d(i_cut), cut_v);
               });
            });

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
                     Kokkos::atomic_store(&red_d(i_ovf), PetscInt64(1));
                     if (st_d(v) != RP_LOCKED) st_d(v) = RP_SKIP;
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
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  const int dv = gd_d(2 * v + 1);
                  if (dv >= 0 && g2_d(v) >= 0)
                  {
                     const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                     st_d(v) = RP_MOVER;
                     Kokkos::atomic_add(&red_d(G + dv), w);
                     Kokkos::atomic_add(&red_d(2 * G + lab_d(v)), w);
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
               bool better = best_cut < 0;
               if (!better)
               {
                  better = (balanced && !best_balanced) || (balanced == best_balanced && \
                           ((balanced && cut < best_cut) || (!balanced && imb < best_imb - 1e-9)));
               }
               if (log_it)
               {
                  PetscCallAbort(comm, PetscPrintf(comm, " REPART_DEVICE after sweep %d cut %lld imb %.4f moved %lld\n", \
                           sweep, static_cast<long long>(cut), imb, static_cast<long long>(moved)));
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
               if (sweep > 0 && (since >= patience || moved == 0)) break;
            }
            if (last) break;

            // If a row touched more other groups than it has slots, the counts are incomplete.
            // Double the slots (up to the cap) and redo this sweep without moving or scoring
            // anything. At the cap, those rows just do not move this sweep
            if (red_glob[i_ovf] != 0 && n_slots < RP_MAX_SLOTS)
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
                  hist_bytes = static_cast<PetscInt64>(n_hist) * sizeof(PetscInt64);
               }
               hist_loc.assign(n_hist, 0);
               hist_glob.assign(n_hist, 0);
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
               PetscCallMPIAbort(comm, MPI_Allreduce(hist_loc.data(), hist_glob.data(), static_cast<PetscMPIInt>(n_hist), MPIU_INT64, MPI_SUM, comm));
               turn_mine.clear();
               turn_total.clear();
               turn_group.clear();
               for (int g = 0; g < G; g++)
               {
                  // Every row offered to the other groups is taken
                  stage_h[s_thr + g] = -1;
                  stage_h[s_allow + g] = 0;
                  const PetscInt64 c = stage_h[s_over + g];
                  if (c < 0) continue;
                  const PetscInt64 room = limit - W[g] + out_glob[g];
                  PetscInt64 cum = 0;
                  int b = RP_BUCKETS - 1;
                  for (; b > 0; b--)
                  {
                     const PetscInt64 h = hist_glob[static_cast<size_t>(c) * RP_BUCKETS + b];
                     if (cum + h > room) break;
                     cum += h;
                  }
                  // The buckets above b are taken whole, b is shared out and those below get nothing
                  stage_h[s_thr + g] = b;
                  stage_h[s_allow + g] = room - cum;
                  turn_group.push_back(g);
                  turn_mine.push_back(hist_loc[static_cast<size_t>(c) * RP_BUCKETS + b]);
                  turn_total.push_back(hist_glob[static_cast<size_t>(c) * RP_BUCKETS + b]);
               }
               offered_ahead(turn_mine, turn_total, reverse);
               for (size_t i = 0; i < turn_group.size(); i++)
               {
                  const int g = turn_group[i];
                  stage_h[s_allow + g] = std::max<PetscInt64>(stage_h[s_allow + g] - turn_mine[i], 0);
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
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
               if (st_d(v) == RP_MOVER || st_d(v) == RP_LP_MARGINAL)
               {
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  const int dv = gd_d(2 * v + 1);
                  Kokkos::atomic_add(&red_d(dv), w);
                  Kokkos::atomic_add(&red_d(lab_d(v)), -w);
                  Kokkos::atomic_add(&red_d(i_moved), PetscInt64(1));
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
                  hist_bytes = static_cast<PetscInt64>(n_hist) * sizeof(PetscInt64);
               }
               hist_loc.assign(n_hist, 0);
               hist_glob.assign(n_hist, 0);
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

               // Another reduction: the weight of those rows by group and loss bucket
               d2h_i64(hist_loc.data(), hist, n_hist);
               PetscCallMPIAbort(comm, MPI_Allreduce(hist_loc.data(), hist_glob.data(), static_cast<PetscMPIInt>(hist_loc.size()), MPIU_INT64, MPI_SUM, comm));

               // Each heavy group sheds whole buckets, cheapest first, while they fit in its
               // excess over the average; the ranks then take turns to shed the rest from the
               // next bucket
               turn_mine.clear();
               turn_total.clear();
               turn_group.clear();
               for (int g = 0; g < G; g++)
               {
                  stage_h[s_thr + g] = 0;
                  stage_h[s_allow + g] = 0;
                  const PetscInt64 o = stage_h[s_over + g];
                  if (o < 0) continue;
                  const PetscInt64 excess = W[g] - avg_floor;
                  PetscInt64 cum = 0;
                  int b = 0;
                  for (; b < RP_BUCKETS; b++)
                  {
                     const PetscInt64 h = hist_glob[static_cast<size_t>(o) * RP_BUCKETS + b];
                     if (cum + h > excess) break;
                     cum += h;
                  }
                  stage_h[s_thr + g] = b;
                  if (b < RP_BUCKETS)
                  {
                     // What is still to shed
                     stage_h[s_allow + g] = excess - cum;
                     turn_group.push_back(g);
                     turn_mine.push_back(hist_loc[static_cast<size_t>(o) * RP_BUCKETS + b]);
                     turn_total.push_back(hist_glob[static_cast<size_t>(o) * RP_BUCKETS + b]);
                  }
               }
               // Every heavy group is in turn_group unless all its buckets fit, so every rank
               // agrees on whether this is needed
               if (!turn_group.empty())
               {
                  offered_ahead(turn_mine, turn_total, reverse);
                  for (size_t i = 0; i < turn_group.size(); i++) stage_h[s_allow + turn_group[i]] -= turn_mine[i];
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
               PetscCallMPIAbort(comm, MPI_Allreduce(rb_loc.data(), rb_glob.data(), G, pair64_type, sum_max_op, comm));

               // A receiving group takes rows up to the limit, or, if already full, up to
               // halfway between its weight and the heaviest group sending to it. That lets
               // weight flow along a chain of full groups instead of stalling. Again the ranks
               // take turns if there is more than fits
               bool constrained_loc = false;
               turn_mine.clear();
               turn_total.clear();
               turn_group.clear();
               for (int g = 0; g < G; g++)
               {
                  stage_h[s_allow + g] = RP_BIG;
                  if (rb_glob[2 * g] > std::max(limit, (W[g] + rb_glob[2 * g + 1]) / 2) - W[g])
                  {
                     turn_group.push_back(g);
                     turn_mine.push_back(rb_loc[2 * g]);
                     turn_total.push_back(rb_glob[2 * g]);
                     if (rb_loc[2 * g] > 0) constrained_loc = true;
                  }
               }
               if (!turn_group.empty())
               {
                  offered_ahead(turn_mine, turn_total, reverse);
                  for (size_t i = 0; i < turn_group.size(); i++)
                  {
                     const int g = turn_group[i];
                     stage_h[s_allow + g] = std::max<PetscInt64>(std::max(limit, (W[g] + rb_glob[2 * g + 1]) / 2) - W[g] - turn_mine[i], 0);
                  }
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
               Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
                  if (st_d(v) != RP_RB_TAKEN) return;
                  const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
                  const int dv = gd_d(2 * v + 1);
                  Kokkos::atomic_add(&red_d(dv), w);
                  Kokkos::atomic_add(&red_d(lab_d(v)), -w);
                  Kokkos::atomic_add(&red_d(i_moved), PetscInt64(1));
                  lab_d(v) = dv;
                  st_d(v) = RP_LOCKED;
               });
            }

            // The new groups go to the ghosts
            halo_forward(MPI_INT, lab_d.data(), 1);
            sweep++;
         }
         sweeps_done = sweep;
         n_slots_used = n_slots;
         order_bytes = scratch.bytes;
         mem_bytes += tab_bytes + hist_bytes + order_bytes;

         // Back to the best partition seen
         Kokkos::deep_copy(exec, Kokkos::subview(lab_d, std::make_pair(static_cast<size_t>(0), static_cast<size_t>(n))), best_d);

         PetscCallMPIAbort(comm, MPI_Type_free(&pair_type));
         PetscCallMPIAbort(comm, MPI_Type_free(&pair64_type));
         PetscCallMPIAbort(comm, MPI_Type_free(&rec_type));
         PetscCallMPIAbort(comm, MPI_Op_free(&sum_max_op));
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
            Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
               const PetscInt64 w = (li[v + 1] - li[v]) + (ni[v + 1] - ni[v]);
               Kokkos::atomic_add(&overlap_d(lab_d(v)), w);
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

      if (log_it)
      {
         // The ranks without rows count in the totals but not in the worst ratio
         PetscInt64 mem_loc[2] = {mem_bytes, mat_bytes}, mem_sum[2], mem_ratio_max;
         PetscInt64 mem_ratio_loc = n > 0 ? (1000 * mem_bytes) / mat_bytes : 0;
         PetscCallMPIAbort(comm, MPI_Allreduce(mem_loc, mem_sum, 2, MPIU_INT64, MPI_SUM, comm));
         PetscCallMPIAbort(comm, MPI_Allreduce(&mem_ratio_loc, &mem_ratio_max, 1, MPIU_INT64, MPI_MAX, comm));
         PetscCallAbort(comm, PetscPrintf(comm, " REPART_DEVICE active ranks %d groups %d sweeps %d slots %d cut %lld imb %.4f raw shell %d time %.6f\n", \
                  n_active, G, sweeps_done, n_slots_used, static_cast<long long>(best_cut), best_imb, acc.raw ? 1 : 0, MPI_Wtime() - time_start));
         PetscCallAbort(comm, PetscPrintf(comm, " REPART_DEVICE extra device bytes %lld matrix bytes %lld ratio %.4f worst rank %.4f\n", \
                  static_cast<long long>(mem_sum[0]), static_cast<long long>(mem_sum[1]), \
                  static_cast<double>(mem_sum[0]) / static_cast<double>(mem_sum[1]), static_cast<double>(mem_ratio_max) / 1000.0));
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
      *targets_handle = targets;
   }
   else
   {
      // The index set that migrates the matrix, as the ParMETIS path makes it
      rp_index_from_targets(comm, n, newproc_d, index);
   }
}

//------------------------------------------------------------------------------------------------------------------------
// Device migration for the processor agglomeration
//
// After the partitioner above has given every coarse row a target rank, the coarse matrix
// (rows and columns renumbered) and the restrictor (rows moved, columns unchanged) have to go
// to the new ranks. The routines below do that on the device from the targets handle, reading
// each matrix where it is (a raw shell or a Kokkos AIJ matrix) and making raw shells on the new
// layout, so no PETSc matrix and no host copy of the entries is made. The one point prolongator
// only has its columns renumbered (one_point_shell_repartition_kokkos in Grid_Transferk).
//
// The new numbering is the one MatCreateSubMatrix gets from the partitioner's index set: the
// ranks keep their order, and the rows a rank receives are ordered by the rank they came from,
// then by their old row. So the rows one rank sends to another are consecutive new rows there.
//
// 1. Numbering (rp_number_rows, once per handle): the local rows are sorted by target rank
//    (the rows for one target are a "segment"). Each rank tells its targets how many rows they
//    get, the targets lay out their new rows and send back the first new global number of
//    each sender's rows.
// 2. Columns: the new numbers of the ghost columns come along the matrix's own halo PetscSF.
// 3. Layout: three kinds of data are sent, each with its own PetscSF (an RpStream): the row
//    lengths of both matrices, then for each matrix its entries, whose columns and values have
//    the same layout. The roots and leaves of a PetscSF are chunks of a fixed number of entries
//    (about rp_rows_per_chunk average rows), so its graph on the host is a fraction of the
//    number of rows and never of the nonzeros; each target's part is padded to whole chunks.
//    The rows that stay on this rank never go through a PetscSF: they are packed straight into
//    a "self" buffer that the unpacking reads as if it had arrived.
// 4. Moving: the lengths go first. Then one matrix at a time, so only one matrix's buffers
//    exist at once: its columns are packed and sent, then its values, after which the old
//    matrix is no longer needed (and is freed with replace).
// 5. Unpacking: the lengths give the row pointers (the rows arrive in their new order), each
//    row is split into the local block and the off-rank block, the off-rank columns are sorted
//    and made unique to give garray, and the columns of every row are sorted as PETSc has them.
//
// Host memory: a few numbers per target and source rank of this rank, the chunk graphs of the
// PetscSFs, and what a raw shell keeps (garray and its halo PetscSF). If MPI isn't GPU-aware,
// PetscSF copies the device buffers through host buffers the size of the messages.
// Device memory on top of the matrices, for the matrix being moved: the send buffer (the
// entries going to other ranks), the self buffer (those staying) and the receive buffer (those
// arriving), for the columns and then the values (the column send buffer is freed before the
// values are packed), then the new blocks, one sorted copy of the off-rank columns and what the
// row sort uses.
//
// Every rank makes the same PetscSF and MPI calls in the same order, with or without rows
// before or after the move.
//------------------------------------------------------------------------------------------------------------------------

namespace {

// Chunks of the entry PetscSFs hold about this many average rows, and chunks of the row length
// PetscSF this many rows
constexpr PetscInt64 rp_rows_per_chunk = 8, rp_rows_per_len_chunk = 64;
// The largest chunk, so its size stays an int for MPI_Type_contiguous and a chunk stays a
// modest message unit even with very long rows
constexpr PetscInt64 rp_max_chunk = PetscInt64(1) << 24;

// The segment that place k is in: the last s in [0, n_seg) with first_d(s) <= k
template <class FirstView>
KOKKOS_INLINE_FUNCTION PetscInt rp_segment_of(const FirstView &first_d, const PetscInt n_seg, const PetscInt k)
{
   PetscInt lo = 0, hi = n_seg - 1;
   while (lo < hi)
   {
      const PetscInt mid = (lo + hi + 1) / 2;
      if (first_d(mid) <= k) lo = mid;
      else hi = mid - 1;
   }
   return lo;
}

// Small arrays (one entry per pair of ranks) to the device
template <class T>
Kokkos::View<T *, DefaultMemorySpace> rp_to_device(const std::vector<T> &host)
{
   Kokkos::View<T *, DefaultMemorySpace> dev(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_small"), host.size());
   if (host.empty()) return dev;
   Kokkos::deep_copy(dev, Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(host.data(), host.size()));
   PetscCallAbort(PETSC_COMM_SELF, PetscLogCpuToGpu(host.size() * sizeof(T)));
   return dev;
}

// and back
template <class T>
std::vector<T> rp_to_host(const Kokkos::View<T *, DefaultMemorySpace> &dev)
{
   std::vector<T> host(dev.extent(0));
   if (host.empty()) return host;
   Kokkos::deep_copy(Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(host.data(), host.size()), dev);
   PetscCallAbort(PETSC_COMM_SELF, PetscLogGpuToCpu(host.size() * sizeof(T)));
   return host;
}

// The small arrays of one migration, gathered on the host and copied to the device in one go
struct RpSmall {
   std::vector<PetscInt64> host;
   Int64KokkosView dev;
   // Appends v, returns where it starts
   size_t add(const std::vector<PetscInt64> &v)
   {
      const size_t off = host.size();
      host.insert(host.end(), v.begin(), v.end());
      return off;
   }
   void upload() { dev = rp_to_device(host); }
   auto get(const size_t off, const size_t len) const { return Kokkos::subview(dev, std::make_pair(off, off + len)); }
};

// Zeros buf_d in [begin_d(s), end_d(s)) for every s (the padding that is sent but never read)
template <class BufView, class RangeView>
void rp_zero_ranges(const BufView &buf_d, const RangeView &begin_d, const RangeView &end_d)
{
   const int n_ranges = static_cast<int>(begin_d.extent(0));
   if (n_ranges == 0) return;
   auto exec = PetscGetKokkosExecutionSpace();
   Kokkos::parallel_for(Kokkos::TeamPolicy<>(exec, n_ranges, Kokkos::AUTO), KOKKOS_LAMBDA(const KokkosTeamMemberType &t) {
      const int s = t.league_rank();
      const PetscInt64 begin = begin_d(s);
      Kokkos::parallel_for(Kokkos::TeamVectorRange(t, end_d(s) - begin), [&](const PetscInt64 p) { buf_d(begin + p) = 0; });
   });
}

// One kind of data the migration sends (the row lengths, or the entries of one matrix, whose
// columns and values have the same layout), counted in units (one length, or one entry).
// Each target's units go to it in whole chunks along the PetscSF; our own rows' units go into
// a self buffer instead and never through the PetscSF
struct RpStream {
   PetscInt64 chunk = 1;
   // Units for each segment (what we send) and from each source (what we get)
   std::vector<PetscInt64> seg_units, src_units;
   // The first unit of each segment in the send buffer and of each source in the receive
   // buffer (0 for our own rows, which are in the self buffer)
   std::vector<PetscInt64> seg_unit0, src_unit0;
   // The chunks of the send and receive buffers, and the units in the self buffer
   PetscInt64 n_roots = 0, n_leaves = 0, self_units = 0;
   PetscSF sf = NULL;
   MPI_Datatype int_chunk = MPI_DATATYPE_NULL, scalar_chunk = MPI_DATATYPE_NULL;
};

// Places each segment's units in the send buffer in increasing rank, each starting a chunk,
// and our own rows' units in the self buffer
void rp_stream_send_layout(RpStream &st, const PetscInt self_s)
{
   const PetscInt n_seg = static_cast<PetscInt>(st.seg_units.size());
   st.seg_unit0.assign(n_seg, 0);
   st.n_roots = 0;
   st.self_units = 0;
   for (PetscInt s = 0; s < n_seg; s++)
   {
      if (s == self_s)
      {
         st.self_units = st.seg_units[s];
         continue;
      }
      st.seg_unit0[s] = st.n_roots * st.chunk;
      st.n_roots += (st.seg_units[s] + st.chunk - 1) / st.chunk;
   }
}

// Places each source's units in the receive buffer the same way, and makes the PetscSF whose
// leaves are the chunks we receive, each pointing at the chunk it comes from (src_chunk0: the
// first chunk of our part of each source's send buffer). Collective
void rp_stream_recv_sf(RpStream &st, MPI_Comm comm, const std::vector<PetscMPIInt> &src_rank, const PetscInt self_q, \
         const std::vector<PetscInt64> &src_chunk0)
{
   const PetscInt n_src = static_cast<PetscInt>(src_rank.size());
   st.src_unit0.assign(n_src, 0);
   st.n_leaves = 0;
   std::vector<PetscInt64> src_leaf0(n_src, 0);
   for (PetscInt q = 0; q < n_src; q++)
   {
      if (q == self_q) continue;
      src_leaf0[q] = st.n_leaves;
      st.src_unit0[q] = st.n_leaves * st.chunk;
      st.n_leaves += (st.src_units[q] + st.chunk - 1) / st.chunk;
   }
   if (st.n_roots > static_cast<PetscInt64>(PETSC_INT_MAX) || st.n_leaves > static_cast<PetscInt64>(PETSC_INT_MAX)) {
      SETERRABORT(comm, PETSC_ERR_SUP, "Device migration: too many chunks for PetscInt");
   }
   PetscSFNode *remote;
   PetscCallAbort(comm, PetscMalloc1(st.n_leaves, &remote));
   for (PetscInt q = 0; q < n_src; q++)
   {
      if (q == self_q) continue;
      const PetscInt64 chunks = (st.src_units[q] + st.chunk - 1) / st.chunk;
      for (PetscInt64 c = 0; c < chunks; c++)
      {
         remote[src_leaf0[q] + c].rank = src_rank[q];
         remote[src_leaf0[q] + c].index = static_cast<PetscInt>(src_chunk0[q] + c);
      }
   }
   PetscCallAbort(comm, PetscSFCreate(comm, &st.sf));
   PetscCallAbort(comm, PetscSFSetGraph(st.sf, static_cast<PetscInt>(st.n_roots), static_cast<PetscInt>(st.n_leaves), NULL, PETSC_OWN_POINTER, \
            remote, PETSC_OWN_POINTER));
   PetscCallAbort(comm, PetscSFSetUp(st.sf));
   PetscCallMPIAbort(comm, MPI_Type_contiguous(static_cast<PetscMPIInt>(st.chunk), MPIU_INT, &st.int_chunk));
   PetscCallMPIAbort(comm, MPI_Type_commit(&st.int_chunk));
   PetscCallMPIAbort(comm, MPI_Type_contiguous(static_cast<PetscMPIInt>(st.chunk), MPIU_SCALAR, &st.scalar_chunk));
   PetscCallMPIAbort(comm, MPI_Type_commit(&st.scalar_chunk));
}

// Sends the chunks of send to recv along the stream's PetscSF (device memory). Collective
void rp_stream_send(const RpStream &st, MPI_Comm comm, MPI_Datatype chunk_type, const void *send, void *recv)
{
   PetscCallAbort(comm, sf_sync_before_begin_kokkos());
   PetscCallAbort(comm, PetscSFBcastWithMemTypeBegin(st.sf, chunk_type, PETSC_MEMTYPE_KOKKOS, send, PETSC_MEMTYPE_KOKKOS, recv, MPI_REPLACE));
   PetscCallAbort(comm, PetscSFBcastEnd(st.sf, chunk_type, send, recv, MPI_REPLACE));
   PetscCallAbort(comm, sf_sync_after_end_kokkos());
}

void rp_stream_destroy(RpStream &st, MPI_Comm comm)
{
   PetscCallAbort(comm, PetscSFDestroy(&st.sf));
   if (st.int_chunk != MPI_DATATYPE_NULL) PetscCallMPIAbort(comm, MPI_Type_free(&st.int_chunk));
   if (st.scalar_chunk != MPI_DATATYPE_NULL) PetscCallMPIAbort(comm, MPI_Type_free(&st.scalar_chunk));
}

// The padding of the send buffer (the end of each target's last chunk), for rp_zero_ranges
void rp_stream_pads(const RpStream &st, const PetscInt self_s, std::vector<PetscInt64> &begin, std::vector<PetscInt64> &end)
{
   const PetscInt n_seg = static_cast<PetscInt>(st.seg_units.size());
   begin.assign(n_seg, 0);
   end.assign(n_seg, 0);
   for (PetscInt s = 0; s < n_seg; s++)
   {
      if (s == self_s) continue;
      begin[s] = st.seg_unit0[s] + st.seg_units[s];
      end[s] = st.seg_unit0[s] + ((st.seg_units[s] + st.chunk - 1) / st.chunk) * st.chunk;
   }
}

// Works out where every local row goes in the new layout (step 1 above). Collective
void rp_number_rows(RepartitionTargets &T)
{
   if (T.numbered) return;
   MPI_Comm comm = T.comm;
   PetscMPIInt comm_rank;
   PetscCallMPIAbort(comm, MPI_Comm_rank(comm, &comm_rank));
   auto exec = PetscGetKokkosExecutionSpace();
   const PetscInt n = T.n;
   // The sort keys hold the local row in 32 bits
   if (static_cast<PetscInt64>(n) > static_cast<PetscInt64>(0xffffffffLL)) {
      SETERRABORT(comm, PETSC_ERR_SUP, "The device migration handles at most 2^32 - 1 local rows");
   }

   // ~~~~~~~~~~~~
   // Sort the local rows by target rank, then row, and find where each target's rows start
   // ~~~~~~~~~~~~
   PetscInt n_seg = 0;
   T.perm_d = PetscIntKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_perm"), n);
   PetscIntKokkosView seg_rank_d;
   {
      auto newproc_d = T.newproc_d;
      auto perm_d = T.perm_d;
      KeyKokkosView keys_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_move_keys"), n);
      Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt i) {
         keys_d(i) = (static_cast<uint64_t>(newproc_d(i)) << 32) | static_cast<uint64_t>(i);
      });
      if (n > 0) Kokkos::sort(exec, keys_d);
      Kokkos::parallel_reduce(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt k, PetscInt &count) {
         if (k == 0 || (keys_d(k) >> 32) != (keys_d(k - 1) >> 32)) count++;
      }, n_seg);
      T.seg_first_d = PetscIntKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_seg_first"), n_seg + 1);
      seg_rank_d = PetscIntKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_seg_rank"), n_seg);
      auto seg_first_d = T.seg_first_d;
      Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt k, PetscInt &upd, const bool final) {
         const uint64_t key = keys_d(k);
         if (final) perm_d(k) = static_cast<PetscInt>(key & 0xffffffffULL);
         if (k == 0 || (key >> 32) != (keys_d(k - 1) >> 32))
         {
            if (final)
            {
               seg_first_d(upd) = k;
               seg_rank_d(upd) = static_cast<PetscInt>(key >> 32);
            }
            upd++;
         }
      });
      Kokkos::deep_copy(exec, Kokkos::subview(seg_first_d, std::make_pair(n_seg, n_seg + 1)), n);
      exec.fence();
   }
   T.seg_first = rp_to_host(T.seg_first_d);
   {
      const std::vector<PetscInt> seg_rank = rp_to_host(seg_rank_d);
      T.seg_rank.assign(seg_rank.begin(), seg_rank.end());
   }

   // ~~~~~~~~~~~~
   // Tell every target rank how many rows it gets from us
   // ~~~~~~~~~~~~
   std::vector<PetscMPIInt> to_rank;
   std::vector<PetscInt> to_rows;
   PetscInt self_rows = 0;
   for (PetscInt s = 0; s < n_seg; s++)
   {
      const PetscInt rows = T.seg_first[s + 1] - T.seg_first[s];
      if (T.seg_rank[s] == comm_rank) self_rows = rows;
      else
      {
         to_rank.push_back(T.seg_rank[s]);
         to_rows.push_back(rows);
      }
   }
   PetscMPIInt n_from = 0, *from_rank = NULL;
   PetscInt *from_rows = NULL;
   PetscCallAbort(comm, PetscCommBuildTwoSided(comm, 1, MPIU_INT, static_cast<PetscMPIInt>(to_rank.size()), to_rank.data(), to_rows.data(), \
            &n_from, &from_rank, &from_rows));
   std::vector<std::pair<PetscMPIInt, PetscInt>> src;
   for (PetscMPIInt f = 0; f < n_from; f++) src.emplace_back(from_rank[f], from_rows[f]);
   if (self_rows > 0) src.emplace_back(comm_rank, self_rows);
   std::sort(src.begin(), src.end());
   PetscCallAbort(comm, PetscFree(from_rank));
   PetscCallAbort(comm, PetscFree(from_rows));

   // ~~~~~~~~~~~~
   // The new layout: our new rows are the rows of our sources in increasing rank
   // ~~~~~~~~~~~~
   T.new_n = 0;
   for (const auto &q : src)
   {
      T.src_rank.push_back(q.first);
      T.src_rows.push_back(q.second);
      T.new_n += q.second;
   }
   PetscInt new_end = 0;
   PetscCallMPIAbort(comm, MPI_Scan(&T.new_n, &new_end, 1, MPIU_INT, MPI_SUM, comm));
   T.new_start = new_end - T.new_n;

   // ~~~~~~~~~~~~
   // Send every source the new global number of its first row here
   // ~~~~~~~~~~~~
   std::vector<PetscMPIInt> back_rank;
   std::vector<PetscInt> back_base;
   std::vector<PetscInt> seg_base(n_seg, -1);
   {
      PetscInt base = T.new_start;
      for (size_t q = 0; q < src.size(); q++)
      {
         if (src[q].first == comm_rank)
         {
            const PetscInt s = static_cast<PetscInt>(std::lower_bound(T.seg_rank.begin(), T.seg_rank.end(), comm_rank) - T.seg_rank.begin());
            seg_base[s] = base;
         }
         else
         {
            back_rank.push_back(src[q].first);
            back_base.push_back(base);
         }
         base += src[q].second;
      }
   }
   PetscInt *from_base = NULL;
   PetscCallAbort(comm, PetscCommBuildTwoSided(comm, 1, MPIU_INT, static_cast<PetscMPIInt>(back_rank.size()), back_rank.data(), back_base.data(), \
            &n_from, &from_rank, &from_base));
   for (PetscMPIInt f = 0; f < n_from; f++)
   {
      const auto it = std::lower_bound(T.seg_rank.begin(), T.seg_rank.end(), from_rank[f]);
      if (it == T.seg_rank.end() || *it != from_rank[f]) SETERRABORT(comm, PETSC_ERR_PLIB, "Device migration: a rank answered that was sent no rows");
      seg_base[it - T.seg_rank.begin()] = from_base[f];
   }
   PetscCallAbort(comm, PetscFree(from_rank));
   PetscCallAbort(comm, PetscFree(from_base));
   for (PetscInt s = 0; s < n_seg; s++)
   {
      if (seg_base[s] < 0) SETERRABORT(comm, PETSC_ERR_PLIB, "Device migration: a target rank did not answer");
   }

   // ~~~~~~~~~~~~
   // The new global number of every local row
   // ~~~~~~~~~~~~
   T.newnum_d = PetscIntKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_newnum"), n);
   {
      auto newnum_d = T.newnum_d;
      auto perm_d = T.perm_d;
      auto seg_first_d = T.seg_first_d;
      auto seg_base_d = rp_to_device(seg_base);
      Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt k) {
         const PetscInt s = rp_segment_of(seg_first_d, n_seg, k);
         newnum_d(perm_d(k)) = seg_base_d(s) + (k - seg_first_d(s));
      });
      exec.fence();
   }
   T.numbered = true;
}

// One matrix being moved
struct RpMove {
   Mat *mat = nullptr;
   // Are the columns renumbered like the rows (the coarse matrix) or left alone (the restrictor)
   bool renumber = false;
   AIJDeviceAccess acc;
   // The columns this rank owns after the move, and the sizes of the new matrix
   PetscInt col_start = 0, col_end = 0, global_rows = 0, global_cols = 0;
   // The average local row, for the kernel shapes
   double avg_row = 0.0;
   // The global number (after the move) of every ghost column
   PetscIntKokkosView ghost_col_d;
   // The number of entries before each local row, in the order of perm_d, and that at the start
   // of each segment (with the total)
   Int64KokkosView ptr_d;
   std::vector<PetscInt64> seg_ptr;
};

} // namespace

//------------------------------------------------------------------------------------------------------------------------

// The new global number of every local row, and this rank's rows in the new layout
PETSC_VISIBILITY_INTERNAL void repartition_numbering_kokkos(void *targets_handle, PetscIntKokkosView &newnum_d, PetscInt &new_local, PetscInt &new_start)
{
   RepartitionTargets &T = *static_cast<RepartitionTargets *>(targets_handle);
   rp_number_rows(T);
   newnum_d = T.newnum_d;
   new_local = T.new_n;
   new_start = T.new_start;
}

// For Fortran: the index set for MatCreateSubMatrix from a targets handle (see repartition_device_kokkos)
PETSC_INTERN void repartition_targets_index_kokkos(void **targets_handle, IS *index)
{
   RepartitionTargets &T = *static_cast<RepartitionTargets *>(*targets_handle);
   rp_index_from_targets(T.comm, T.n, T.newproc_d, index);
}

// For Fortran: frees a targets handle
PETSC_INTERN void repartition_targets_free_kokkos(void **targets_handle)
{
   RepartitionTargets *targets = static_cast<RepartitionTargets *>(*targets_handle);
   if (targets->comm != MPI_COMM_NULL) PetscCallAbort(PETSC_COMM_SELF, PetscCommDestroy(&targets->comm));
   delete targets;
   *targets_handle = NULL;
}

//------------------------------------------------------------------------------------------------------------------------

// Moves A (if move_a_int; square, rows and columns both renumbered) and R (if move_r_int; rows
// laid out like A's, only the rows move) to the ranks in targets_handle on the device, see the
// top of this section. Collective. The inputs can be raw shells or parallel Kokkos AIJ matrices;
// the outputs are raw shells, returned in A and R. With replace_int each input is destroyed as
// soon as it is packed (before its new matrix is built); without, they are left alone and the
// caller keeps its own handles to them
PETSC_INTERN void repartition_migrate_kokkos(void **targets_handle, Mat *A, const int move_a_int, Mat *R, const int move_r_int, const int replace_int)
{
   RepartitionTargets &T = *static_cast<RepartitionTargets *>(*targets_handle);
   MPI_Comm comm = T.comm;
   PetscMPIInt comm_rank;
   PetscCallMPIAbort(comm, MPI_Comm_rank(comm, &comm_rank));
   auto exec = PetscGetKokkosExecutionSpace();

   std::vector<RpMove> moves;
   if (move_a_int)
   {
      moves.emplace_back();
      moves.back().mat = A;
      moves.back().renumber = true;
   }
   if (move_r_int)
   {
      moves.emplace_back();
      moves.back().mat = R;
   }
   const int nm = static_cast<int>(moves.size());
   if (nm == 0) return;

   // ~~~~~~~~~~~~
   // Step 1: the new numbering
   // ~~~~~~~~~~~~
   rp_number_rows(T);
   const PetscInt n = T.n, new_n = T.new_n, new_start = T.new_start;
   const PetscInt n_seg = static_cast<PetscInt>(T.seg_rank.size()), n_src = static_cast<PetscInt>(T.src_rank.size());
   auto perm_d = T.perm_d;
   auto seg_first_d = T.seg_first_d;
   auto newnum_d = T.newnum_d;
   // The segment and the source of the rows that stay here (-1 if none do)
   PetscInt self_s = -1, self_q = -1;
   {
      const auto it_s = std::lower_bound(T.seg_rank.begin(), T.seg_rank.end(), comm_rank);
      if (it_s != T.seg_rank.end() && *it_s == comm_rank) self_s = static_cast<PetscInt>(it_s - T.seg_rank.begin());
      const auto it_q = std::lower_bound(T.src_rank.begin(), T.src_rank.end(), comm_rank);
      if (it_q != T.src_rank.end() && *it_q == comm_rank) self_q = static_cast<PetscInt>(it_q - T.src_rank.begin());
   }

   // ~~~~~~~~~~~~
   // Step 2: the global number of every column after the move, and the number of entries in
   // the rows we send to each target rank
   // ~~~~~~~~~~~~
   for (auto &mv : moves)
   {
      aij_device_access_get(*mv.mat, mv.acc);
      const AIJDeviceAccess &acc = mv.acc;
      if (!acc.mpi) SETERRABORT(comm, PETSC_ERR_SUP, "The device migration needs parallel matrices");
      if (acc.local_rows != n) SETERRABORT(comm, PETSC_ERR_ARG_SIZ, "The device migration needs the rows laid out like the partitioned matrix");
      if (mv.renumber && (acc.row_start != acc.col_start || acc.local_rows != acc.local_cols)) {
         SETERRABORT(comm, PETSC_ERR_ARG_SIZ, "The device migration needs matching row and column layouts to renumber the columns");
      }
      mv.global_rows = acc.global_rows;
      mv.global_cols = acc.global_cols;
      mv.col_start = mv.renumber ? new_start : acc.col_start;
      mv.col_end = mv.renumber ? new_start + new_n : acc.col_end;
      mv.avg_row = n > 0 ? static_cast<double>(acc.nnz_local + acc.nnz_nonlocal) / n : 0.0;

      mv.ghost_col_d = PetscIntKokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_ghost_col"), acc.cols_ao);
      if (mv.renumber)
      {
         // The new numbers of the ghost columns come from their owners along the halo
         PetscCallAbort(comm, sf_sync_before_begin_kokkos());
         PetscCallAbort(comm, PetscSFBcastWithMemTypeBegin(acc.sf, MPIU_INT, PETSC_MEMTYPE_KOKKOS, newnum_d.data(), \
                  PETSC_MEMTYPE_KOKKOS, mv.ghost_col_d.data(), MPI_REPLACE));
         PetscCallAbort(comm, PetscSFBcastEnd(acc.sf, MPIU_INT, newnum_d.data(), mv.ghost_col_d.data(), MPI_REPLACE));
         PetscCallAbort(comm, sf_sync_after_end_kokkos());
      }
      else if (acc.cols_ao > 0)
      {
         // The columns keep their numbers: garray, which a raw shell has on the device
         if (acc.colmap_d) {
            Kokkos::deep_copy(exec, mv.ghost_col_d, Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>(acc.colmap_d, acc.cols_ao));
         }
         else
         {
            Kokkos::deep_copy(exec, mv.ghost_col_d, PetscIntConstKokkosViewHost(acc.colmap, acc.cols_ao));
            PetscCallAbort(comm, PetscLogCpuToGpu(acc.cols_ao * sizeof(PetscInt)));
         }
      }

      // The entries before each row in the order they are packed
      mv.ptr_d = Int64KokkosView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_ptr"), n + 1);
      {
         const PetscInt *li = acc.local_i, *ni = acc.nonlocal_i;
         auto ptr_d = mv.ptr_d;
         Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, n + 1), KOKKOS_LAMBDA(const PetscInt k, PetscInt64 &upd, const bool final) {
            if (final) ptr_d(k) = upd;
            if (k < n)
            {
               const PetscInt r = perm_d(k);
               upd += (li[r + 1] - li[r]) + (ni[r + 1] - ni[r]);
            }
         });
         Int64KokkosView seg_ptr_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_seg_ptr"), n_seg + 1);
         Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n_seg + 1), KOKKOS_LAMBDA(const PetscInt s) {
            seg_ptr_d(s) = ptr_d(seg_first_d(s));
         });
         exec.fence();
         mv.seg_ptr = rp_to_host(seg_ptr_d);
      }
   }

   // ~~~~~~~~~~~~
   // Step 3: the layout. Stream 0 is the row lengths of every matrix (for each target, the
   // lengths of the first matrix's rows, then the next's), stream 1 + m the entries of matrix m
   // ~~~~~~~~~~~~
   const int n_streams = 1 + nm;
   std::vector<RpStream> streams(n_streams);
   {
      // The chunk sizes come from the average row over all ranks, so every rank has the same
      std::vector<PetscInt64> ent_loc(nm), ent_glob(nm);
      for (int m = 0; m < nm; m++) ent_loc[m] = moves[m].seg_ptr[n_seg];
      PetscCallMPIAbort(comm, MPI_Allreduce(ent_loc.data(), ent_glob.data(), nm, MPIU_INT64, MPI_SUM, comm));
      const PetscInt64 rows_glob = std::max<PetscInt64>(1, moves[0].global_rows);
      streams[0].chunk = std::min<PetscInt64>(rp_max_chunk, nm * rp_rows_per_len_chunk);
      for (int m = 0; m < nm; m++)
      {
         streams[1 + m].chunk = std::min<PetscInt64>(rp_max_chunk, std::max<PetscInt64>(1, (rp_rows_per_chunk * ent_glob[m] + rows_glob - 1) / rows_glob));
      }
   }
   for (auto &st : streams) st.seg_units.resize(n_seg);
   for (PetscInt s = 0; s < n_seg; s++)
   {
      streams[0].seg_units[s] = static_cast<PetscInt64>(nm) * (T.seg_first[s + 1] - T.seg_first[s]);
      for (int m = 0; m < nm; m++) streams[1 + m].seg_units[s] = moves[m].seg_ptr[s + 1] - moves[m].seg_ptr[s];
   }
   for (auto &st : streams) rp_stream_send_layout(st, self_s);

   // Tell every target the units of each stream it gets and the first chunk they are in
   {
      const int n_info = 2 * n_streams;
      std::vector<PetscMPIInt> to_rank;
      std::vector<PetscInt64> to_info;
      for (PetscInt s = 0; s < n_seg; s++)
      {
         if (s == self_s) continue;
         to_rank.push_back(T.seg_rank[s]);
         for (const auto &st : streams)
         {
            to_info.push_back(st.seg_units[s]);
            to_info.push_back(st.seg_unit0[s] / st.chunk);
         }
      }
      std::vector<std::vector<PetscInt64>> src_chunk0(n_streams, std::vector<PetscInt64>(n_src, -1));
      for (auto &st : streams)
      {
         st.src_units.assign(n_src, 0);
         if (self_q >= 0) st.src_units[self_q] = st.seg_units[self_s];
      }
      PetscMPIInt n_from = 0, *from_rank = NULL;
      PetscInt64 *from_info = NULL;
      PetscCallAbort(comm, PetscCommBuildTwoSided(comm, n_info, MPIU_INT64, static_cast<PetscMPIInt>(to_rank.size()), to_rank.data(), to_info.data(), \
               &n_from, &from_rank, &from_info));
      for (PetscMPIInt f = 0; f < n_from; f++)
      {
         const auto it = std::lower_bound(T.src_rank.begin(), T.src_rank.end(), from_rank[f]);
         if (it == T.src_rank.end() || *it != from_rank[f]) SETERRABORT(comm, PETSC_ERR_PLIB, "Device migration: entries from a rank that sent no rows");
         const PetscInt q = static_cast<PetscInt>(it - T.src_rank.begin());
         for (int i = 0; i < n_streams; i++)
         {
            streams[i].src_units[q] = from_info[f * n_info + 2 * i];
            src_chunk0[i][q] = from_info[f * n_info + 2 * i + 1];
         }
      }
      PetscCallAbort(comm, PetscFree(from_rank));
      PetscCallAbort(comm, PetscFree(from_info));
      for (PetscInt q = 0; q < n_src; q++)
      {
         if (q != self_q && src_chunk0[0][q] < 0) SETERRABORT(comm, PETSC_ERR_PLIB, "Device migration: a source rank sent no entry counts");
      }
      for (int i = 0; i < n_streams; i++) rp_stream_recv_sf(streams[i], comm, T.src_rank, self_q, src_chunk0[i]);
   }

   // The small arrays the kernels need, in one copy to the device. "Pack" bases are per
   // segment and "unpack" bases per source; a row's data is at base + its place
   RpSmall small;
   std::vector<PetscInt64> src_row0(n_src + 1, 0);
   for (PetscInt q = 0; q < n_src; q++) src_row0[q + 1] = src_row0[q] + T.src_rows[q];
   const size_t off_src_row0 = small.add(src_row0);
   std::vector<size_t> off_len_pack(nm), off_len_unpack(nm), off_ent_pack(nm), off_ent_unpack(nm), off_pad_begin(n_streams), off_pad_end(n_streams);
   {
      std::vector<PetscInt64> base_s(n_seg), base_q(n_src), pad_begin, pad_end;
      for (int i = 0; i < n_streams; i++)
      {
         rp_stream_pads(streams[i], self_s, pad_begin, pad_end);
         off_pad_begin[i] = small.add(pad_begin);
         off_pad_end[i] = small.add(pad_end);
      }
      const RpStream &ls = streams[0];
      for (int m = 0; m < nm; m++)
      {
         // The length of the row at place k goes to len_pack(segment) + k
         for (PetscInt s = 0; s < n_seg; s++) base_s[s] = ls.seg_unit0[s] + static_cast<PetscInt64>(m) * (T.seg_first[s + 1] - T.seg_first[s]) - T.seg_first[s];
         off_len_pack[m] = small.add(base_s);
         // and the length of new row r is at len_unpack(source) + r
         for (PetscInt q = 0; q < n_src; q++) base_q[q] = ls.src_unit0[q] + static_cast<PetscInt64>(m) * T.src_rows[q] - src_row0[q];
         off_len_unpack[m] = small.add(base_q);
         // The entries of the row at place k go to ent_pack(segment) + ptr(k), and those of new
         // row r are at ent_unpack(source) + its new ptr(r)
         const RpStream &es = streams[1 + m];
         for (PetscInt s = 0; s < n_seg; s++) base_s[s] = es.seg_unit0[s] - moves[m].seg_ptr[s];
         off_ent_pack[m] = small.add(base_s);
         PetscInt64 ent_before = 0;
         for (PetscInt q = 0; q < n_src; q++)
         {
            base_q[q] = es.src_unit0[q] - ent_before;
            ent_before += es.src_units[q];
         }
         off_ent_unpack[m] = small.add(base_q);
      }
   }
   small.upload();
   auto src_row0_d = small.get(off_src_row0, n_src + 1);

   // ~~~~~~~~~~~~
   // Step 4: the row lengths of every matrix
   // ~~~~~~~~~~~~
   const RpStream &ls = streams[0];
   PetscIntKokkosView recv_len_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_recv_len"), ls.n_leaves * ls.chunk);
   PetscIntKokkosView self_len_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_self_len"), ls.self_units);
   {
      PetscIntKokkosView send_len_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_send_len"), ls.n_roots * ls.chunk);
      PetscInt *send = send_len_d.data(), *self = self_len_d.data();
      for (int m = 0; m < nm; m++)
      {
         const PetscInt *li = moves[m].acc.local_i, *ni = moves[m].acc.nonlocal_i;
         auto base_d = small.get(off_len_pack[m], n_seg);
         Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt k) {
            const PetscInt r = perm_d(k);
            const PetscInt s = rp_segment_of(seg_first_d, n_seg, k);
            PetscInt *buf = s == self_s ? self : send;
            buf[base_d(s) + k] = (li[r + 1] - li[r]) + (ni[r + 1] - ni[r]);
         });
      }
      rp_zero_ranges(send_len_d, small.get(off_pad_begin[0], n_seg), small.get(off_pad_end[0], n_seg));
      rp_stream_send(ls, comm, ls.int_chunk, send_len_d.data(), recv_len_d.data());
   }
   rp_stream_destroy(streams[0], comm);

   // ~~~~~~~~~~~~
   // Steps 4 and 5 for one matrix at a time: its columns, its values, then its new blocks
   // ~~~~~~~~~~~~
   for (int m = 0; m < nm; m++)
   {
      RpMove &mv = moves[m];
      RpStream &es = streams[1 + m];
      auto pack_d = small.get(off_ent_pack[m], n_seg);

      // The columns, global after the move
      PetscIntKokkosView recv_col_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_recv_col"), es.n_leaves * es.chunk);
      PetscIntKokkosView self_col_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_self_col"), es.self_units);
      {
         PetscIntKokkosView send_col_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_send_col"), es.n_roots * es.chunk);
         PetscInt *send = send_col_d.data(), *self = self_col_d.data();
         const PetscInt *li = mv.acc.local_i, *lj = mv.acc.local_j, *ni = mv.acc.nonlocal_i, *nj = mv.acc.nonlocal_j;
         const bool renumber = mv.renumber;
         const PetscInt col_start = mv.acc.col_start;
         auto ghost_col_d = mv.ghost_col_d;
         auto ptr_d = mv.ptr_d;
         rp_rows_team_vector(n, mv.avg_row, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt k) {
            const PetscInt r = perm_d(k);
            const PetscInt s = rp_segment_of(seg_first_d, n_seg, k);
            const PetscInt n_l = li[r + 1] - li[r], n_nl = ni[r + 1] - ni[r];
            PetscInt *buf = (s == self_s ? self : send) + pack_d(s) + ptr_d(k);
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(t, n_l + n_nl), [&](const PetscInt e) {
               if (e < n_l)
               {
                  const PetscInt c = lj[li[r] + e];
                  buf[e] = renumber ? newnum_d(c) : c + col_start;
               }
               else buf[e] = ghost_col_d(nj[ni[r] + e - n_l]);
            });
         });
         rp_zero_ranges(send_col_d, small.get(off_pad_begin[1 + m], n_seg), small.get(off_pad_end[1 + m], n_seg));
         rp_stream_send(es, comm, es.int_chunk, send_col_d.data(), recv_col_d.data());
      }

      // The values. Once they are packed the old matrix is not needed
      Kokkos::View<PetscScalar *> recv_val_d;
      Kokkos::View<PetscScalar *> self_val_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_self_val"), es.self_units);
      {
         Kokkos::View<PetscScalar *> send_val_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_send_val"), es.n_roots * es.chunk);
         PetscScalar *send = send_val_d.data(), *self = self_val_d.data();
         const PetscInt *li = mv.acc.local_i, *ni = mv.acc.nonlocal_i;
         auto la = mv.acc.local_vals, na = mv.acc.nonlocal_vals;
         auto ptr_d = mv.ptr_d;
         rp_rows_team_vector(n, mv.avg_row, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt k) {
            const PetscInt r = perm_d(k);
            const PetscInt s = rp_segment_of(seg_first_d, n_seg, k);
            const PetscInt n_l = li[r + 1] - li[r], n_nl = ni[r + 1] - ni[r];
            PetscScalar *buf = (s == self_s ? self : send) + pack_d(s) + ptr_d(k);
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(t, n_l + n_nl), [&](const PetscInt e) {
               buf[e] = e < n_l ? la(li[r] + e) : na(ni[r] + e - n_l);
            });
         });
         rp_zero_ranges(send_val_d, small.get(off_pad_begin[1 + m], n_seg), small.get(off_pad_end[1 + m], n_seg));
         exec.fence();

         // Let go of the old matrix (and free it if we are replacing it)
         aij_device_access_restore(mv.acc);
         mv.acc = AIJDeviceAccess();
         mv.ptr_d = Int64KokkosView();
         mv.ghost_col_d = PetscIntKokkosView();
         if (replace_int) PetscCallAbort(comm, MatDestroy(mv.mat));

         recv_val_d = Kokkos::View<PetscScalar *>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_recv_val"), es.n_leaves * es.chunk);
         rp_stream_send(es, comm, es.scalar_chunk, send_val_d.data(), recv_val_d.data());
      }
      rp_stream_destroy(es, comm);

      // The new row pointers, from the lengths that arrived
      const PetscInt *len_recv = recv_len_d.data(), *len_self = self_len_d.data();
      auto len_unpack_d = small.get(off_len_unpack[m], n_src);
      PetscInt64 ent_total = 0;
      for (PetscInt q = 0; q < n_src; q++) ent_total += es.src_units[q];
      Int64KokkosView ptr_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_new_ptr"), new_n + 1);
      PetscInt64 ent_got = 0;
      Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, new_n + 1), KOKKOS_LAMBDA(const PetscInt r, PetscInt64 &upd, const bool final) {
         if (final) ptr_d(r) = upd;
         if (r < new_n)
         {
            const PetscInt q = rp_segment_of(src_row0_d, n_src, r);
            upd += (q == self_q ? len_self : len_recv)[len_unpack_d(q) + r];
         }
      }, ent_got);
      if (ent_got != ent_total) SETERRABORT(comm, PETSC_ERR_PLIB, "Device migration: the row lengths that arrived do not match the entries sent");
      const double avg_recv = new_n > 0 ? static_cast<double>(ent_total) / new_n : 0.0;

      // Count the entries of each row in the columns we own and in the others
      const PetscInt col_start = mv.col_start, col_end = mv.col_end;
      const PetscInt *col_recv = recv_col_d.data(), *col_self = self_col_d.data();
      const PetscScalar *val_recv = recv_val_d.data(), *val_self = self_val_d.data();
      auto unpack_d = small.get(off_ent_unpack[m], n_src);
      Kokkos::View<PetscInt *> i_l_d(Kokkos::view_alloc(exec, "rp_i_l"), new_n + 1), i_nl_d(Kokkos::view_alloc(exec, "rp_i_nl"), new_n + 1);
      rp_rows_team_vector(new_n, avg_recv, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt r) {
         const PetscInt q = rp_segment_of(src_row0_d, n_src, r);
         const PetscInt *cols = (q == self_q ? col_self : col_recv) + unpack_d(q) + ptr_d(r);
         const PetscInt len = static_cast<PetscInt>(ptr_d(r + 1) - ptr_d(r));
         PetscInt n_l = 0;
         Kokkos::parallel_reduce(Kokkos::ThreadVectorRange(t, len), [&](const PetscInt e, PetscInt &count) {
            if (cols[e] >= col_start && cols[e] < col_end) count++;
         }, n_l);
         Kokkos::single(Kokkos::PerThread(t), [&]() {
            i_l_d(r + 1) = n_l;
            i_nl_d(r + 1) = len - n_l;
         });
      });
      PetscInt64 nnz_l = 0, nnz_nl = 0;
      Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, new_n), KOKKOS_LAMBDA(const PetscInt r, PetscInt64 &upd, const bool final) {
         upd += i_l_d(r + 1);
         if (final) i_l_d(r + 1) = static_cast<PetscInt>(upd);
      }, nnz_l);
      Kokkos::parallel_scan(Kokkos::RangePolicy<>(exec, 0, new_n), KOKKOS_LAMBDA(const PetscInt r, PetscInt64 &upd, const bool final) {
         upd += i_nl_d(r + 1);
         if (final) i_nl_d(r + 1) = static_cast<PetscInt>(upd);
      }, nnz_nl);
      if (nnz_l > static_cast<PetscInt64>(PETSC_INT_MAX) || nnz_nl > static_cast<PetscInt64>(PETSC_INT_MAX)) {
         SETERRABORT(comm, PETSC_ERR_SUP, "Device migration: too many entries on one rank for PetscInt");
      }

      // Split every row into the two blocks; the off-rank columns stay global for now
      Kokkos::View<PetscInt *> j_l_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_j_l"), nnz_l);
      Kokkos::View<PetscInt *> j_nl_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_j_nl"), nnz_nl);
      Kokkos::View<PetscScalar *> a_l_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_a_l"), nnz_l);
      Kokkos::View<PetscScalar *> a_nl_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_a_nl"), nnz_nl);
      rp_rows_team_vector(new_n, avg_recv, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt r) {
         const PetscInt q = rp_segment_of(src_row0_d, n_src, r);
         const PetscInt64 at = unpack_d(q) + ptr_d(r);
         const PetscInt *cols = (q == self_q ? col_self : col_recv) + at;
         const PetscScalar *vals = (q == self_q ? val_self : val_recv) + at;
         const PetscInt len = static_cast<PetscInt>(ptr_d(r + 1) - ptr_d(r));
         const PetscInt out_l = i_l_d(r), out_nl = i_nl_d(r);
         // The scan counts the entries in our columns before each entry, which places both kinds
         Kokkos::parallel_scan(Kokkos::ThreadVectorRange(t, len), [&](const PetscInt e, PetscInt &n_l, const bool final) {
            const PetscInt c = cols[e];
            const bool local = c >= col_start && c < col_end;
            if (final)
            {
               if (local)
               {
                  j_l_d(out_l + n_l) = c - col_start;
                  a_l_d(out_l + n_l) = vals[e];
               }
               else
               {
                  j_nl_d(out_nl + e - n_l) = c;
                  a_nl_d(out_nl + e - n_l) = vals[e];
               }
            }
            if (local) n_l++;
         });
      });
      exec.fence();
      // The buffers are done with
      recv_col_d = PetscIntKokkosView();
      self_col_d = PetscIntKokkosView();
      recv_val_d = Kokkos::View<PetscScalar *>();
      self_val_d = Kokkos::View<PetscScalar *>();

      RawAIJKokkos raw;
      raw.mpi = true;
      raw.comm = comm;
      raw.local_rows = new_n;
      raw.local_cols = col_end - col_start;
      raw.global_rows = mv.global_rows;
      raw.global_cols = mv.global_cols;
      raw.row_start = new_start;
      raw.col_start = col_start;
      raw.col_end = col_end;
      raw.i_l = i_l_d;
      raw.j_l = j_l_d;
      raw.a_l = a_l_d;
      raw.i_nl = i_nl_d;
      raw.j_nl = j_nl_d;
      raw.a_nl = a_nl_d;

      // garray is the sorted off-rank columns we have, and the off-rank block indexes into it
      {
         PetscIntKokkosView cols_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_cols"), raw.j_nl.extent(0));
         Kokkos::deep_copy(exec, cols_d, raw.j_nl);
         sorted_unique_kokkos(cols_d, raw.garray_d);
      }
      raw.col_ao = static_cast<PetscInt>(raw.garray_d.extent(0));
      {
         auto garray_d = raw.garray_d;
         const PetscInt col_ao = raw.col_ao;
         Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, j_nl_d.extent(0)), KOKKOS_LAMBDA(const PetscInt e) {
            j_nl_d(e) = binary_search_sorted(garray_d, col_ao, j_nl_d(e));
         });
      }
      // The columns of each row in increasing order in both blocks, as everywhere in PFLARE
      KokkosCsrMatrix csr_l("rp_csr_l", raw.local_rows, raw.local_cols, raw.a_l.extent(0), raw.a_l, raw.i_l, raw.j_l);
      KokkosSparse::sort_crs_matrix(exec, csr_l);
      KokkosCsrMatrix csr_nl("rp_csr_nl", raw.local_rows, raw.col_ao, raw.a_nl.extent(0), raw.a_nl, raw.i_nl, raw.j_nl);
      KokkosSparse::sort_crs_matrix(exec, csr_nl);
      exec.fence();

      raw_shell_create_kokkos(raw, mv.mat);
   }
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

PETSC_INTERN void repartition_migrate_kokkos(void **targets_handle, Mat *A, const int move_a_int, Mat *R, const int move_r_int, const int replace_int)
{
   (void)targets_handle;
   (void)A;
   (void)move_a_int;
   (void)R;
   (void)move_r_int;
   (void)replace_int;
   SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_SUP, "The device repartitioner needs MPI");
}

PETSC_VISIBILITY_INTERNAL void repartition_numbering_kokkos(void *targets_handle, PetscIntKokkosView &newnum_d, PetscInt &new_local, PetscInt &new_start)
{
   (void)targets_handle;
   (void)newnum_d;
   (void)new_local;
   (void)new_start;
   SETERRABORT(PETSC_COMM_SELF, PETSC_ERR_SUP, "The device repartitioner needs MPI");
}

#endif

//------------------------------------------------------------------------------------------------------------------------

// For the Kokkos debug: B is a raw shell holding a copy of A (a parallel Kokkos AIJ matrix), so
// the debug comparison can move the kind of matrix the device migration is given in a solve
PETSC_INTERN void raw_shell_copy_kokkos(Mat *A, Mat *B)
{
   AIJDeviceAccess acc;
   aij_device_access_get(*A, acc);
   if (!acc.mpi) SETERRABORT(acc.comm, PETSC_ERR_SUP, "raw_shell_copy_kokkos needs a parallel matrix");
   auto exec = PetscGetKokkosExecutionSpace();
   using ConstIntDev = Kokkos::View<const PetscInt *, DefaultMemorySpace, Kokkos::MemoryUnmanaged>;
   RawAIJKokkos raw;
   raw.mpi = true;
   raw.comm = acc.comm;
   raw.local_rows = acc.local_rows;
   raw.local_cols = acc.local_cols;
   raw.global_rows = acc.global_rows;
   raw.global_cols = acc.global_cols;
   raw.row_start = acc.row_start;
   raw.col_start = acc.col_start;
   raw.col_end = acc.col_end;
   raw.i_l = Kokkos::View<PetscInt *>("raw_copy_i_l", acc.local_rows + 1);
   raw.j_l = Kokkos::View<PetscInt *>("raw_copy_j_l", acc.nnz_local);
   raw.a_l = Kokkos::View<PetscScalar *>("raw_copy_a_l", acc.nnz_local);
   raw.i_nl = Kokkos::View<PetscInt *>("raw_copy_i_nl", acc.local_rows + 1);
   raw.j_nl = Kokkos::View<PetscInt *>("raw_copy_j_nl", acc.nnz_nonlocal);
   raw.a_nl = Kokkos::View<PetscScalar *>("raw_copy_a_nl", acc.nnz_nonlocal);
   raw.garray_d = PetscIntKokkosView("raw_copy_garray", acc.cols_ao);
   raw.col_ao = acc.cols_ao;
   Kokkos::deep_copy(exec, raw.i_l, ConstIntDev(acc.local_i, acc.local_rows + 1));
   Kokkos::deep_copy(exec, raw.j_l, ConstIntDev(acc.local_j, acc.nnz_local));
   Kokkos::deep_copy(exec, raw.a_l, acc.local_vals);
   Kokkos::deep_copy(exec, raw.i_nl, ConstIntDev(acc.nonlocal_i, acc.local_rows + 1));
   Kokkos::deep_copy(exec, raw.j_nl, ConstIntDev(acc.nonlocal_j, acc.nnz_nonlocal));
   Kokkos::deep_copy(exec, raw.a_nl, acc.nonlocal_vals);
   if (acc.cols_ao > 0) Kokkos::deep_copy(exec, raw.garray_d, PetscIntConstKokkosViewHost(acc.colmap, acc.cols_ao));
   exec.fence();
   aij_device_access_restore(acc);
   raw_shell_create_kokkos(raw, B);
}

