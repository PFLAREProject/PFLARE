// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"
#include <Kokkos_Sort.hpp>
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
// MatCreateSubMatrix uses to move every row to its new rank, as the ParMETIS path produces.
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

} // namespace

//------------------------------------------------------------------------------------------------------------------------

// Computes the index set that repartitions input_mat onto new_size groups of rows, each placed
// on one rank, as MatPartitioning_c does with ParMETIS
// Collective on the matrix's comm. proc_stride is not used: each group goes to the rank that
// holds most of it, so the active ranks after this are not every proc_stride-th rank.
PETSC_INTERN void repartition_device_kokkos(Mat *input_mat, const PetscInt new_size, PetscInt *proc_stride, const int debug_int, IS *index)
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
   PetscInt *newproc_idx;
   PetscCallAbort(comm, PetscMalloc1(n, &newproc_idx));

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

      // The target rank of every row, back on the host for the index set
      if (n > 0)
      {
         intKokkosView target_d("rp_target", G);
         h2d_int(target_d, target.data(), G);
         PetscIntKokkosView newproc_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, "rp_newproc"), n);
         Kokkos::parallel_for(Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(const PetscInt v) {
            newproc_d(v) = target_d(lab_d(v));
         });
         Kokkos::deep_copy(Kokkos::View<PetscInt *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(newproc_idx, n), newproc_d);
         PetscCallAbort(comm, PetscLogGpuToCpu(n * sizeof(PetscInt)));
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

   // The index set that migrates the matrix, as the ParMETIS path makes it
   IS proc_is;
   PetscCallAbort(comm, ISCreateGeneral(comm, n, newproc_idx, PETSC_OWN_POINTER, &proc_is));
   RepartitionIndexFromRanks_c(comm, &proc_is, index);
}

#else

// Without MPI there is never anything to repartition
PETSC_INTERN void repartition_device_kokkos(Mat *input_mat, const PetscInt new_size, PetscInt *proc_stride, const int debug_int, IS *index)
{
   (void)new_size;
   (void)proc_stride;
   (void)debug_int;
   (void)index;
   SETERRABORT(PetscObjectComm((PetscObject)*input_mat), PETSC_ERR_SUP, "The device repartitioner needs MPI");
}

#endif
