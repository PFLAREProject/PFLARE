// Our petsc kokkos definitions - has to go first
#include "repartition_kokkos.hpp"
#include <Kokkos_Sort.hpp>
#include <KokkosSparse_SortCrs.hpp>
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <vector>

// At the end of this file
PETSC_INTERN void raw_shell_copy_kokkos(Mat *A, Mat *B);

//------------------------------------------------------------------------------------------------------------------------
// Device migration for the processor agglomeration
//
// After the device partitioner (Repartitionk.kokkos.cxx) has given every coarse row a target
// rank, the coarse matrix (rows and columns renumbered) and the restrictor (rows moved, columns unchanged) have to go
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
//    If any two ranks would exchange more than rp_max_message_bytes, every rank sends its
//    chunks in that many rounds (one PetscSF per round). The rows that stay on this rank never go through a PetscSF: they are packed straight into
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
// values are packed). The columns that arrived are split into the new blocks and freed before
// the new values are made, so the arrived columns and values and both new arrays never all
// exist at once (plus a bit per entry). Then one sorted copy of the off-rank columns and the
// row sort.
//
// Every rank makes the same PetscSF and MPI calls in the same order, with or without rows
// before or after the move.

#if !defined(PETSC_HAVE_MPIUNI)


namespace {

// Chunks of the entry PetscSFs hold about this many average rows, and chunks of the row length
// PetscSF this many rows
constexpr PetscInt64 rp_rows_per_chunk = 64, rp_rows_per_len_chunk = 512;
// The most bytes one rank sends another in one message: more goes in several rounds (very
// large GPU-aware MPI messages are a known weak spot)
constexpr PetscInt64 rp_max_message_bytes = PetscInt64(1) << 30;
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
   // One PetscSF per round: each round sends at most rp_max_message_bytes between two ranks
   std::vector<PetscSF> sfs;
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
   // The rounds: every rank does the same number, set by the largest message anywhere
   const PetscInt64 unit_bytes = std::max<PetscInt64>(sizeof(PetscInt), sizeof(PetscScalar));
   const PetscInt64 chunks_per_round = std::max<PetscInt64>(1, rp_max_message_bytes / (st.chunk * unit_bytes));
   PetscInt64 most_chunks = 0, most_chunks_glob = 0;
   for (PetscInt q = 0; q < n_src; q++)
   {
      if (q != self_q) most_chunks = std::max(most_chunks, (st.src_units[q] + st.chunk - 1) / st.chunk);
   }
   PetscCallMPIAbort(comm, MPI_Allreduce(&most_chunks, &most_chunks_glob, 1, MPIU_INT64, MPI_MAX, comm));
   const PetscInt64 n_rounds = std::max<PetscInt64>(1, (most_chunks_glob + chunks_per_round - 1) / chunks_per_round);
   st.sfs.assign(n_rounds, NULL);
   for (PetscInt64 round = 0; round < n_rounds; round++)
   {
      // The chunks [c0, c1) of every source go in this round
      const PetscInt64 c0 = round * chunks_per_round, c1 = c0 + chunks_per_round;
      PetscInt64 n_round = 0;
      for (PetscInt q = 0; q < n_src; q++)
      {
         if (q == self_q) continue;
         const PetscInt64 chunks = (st.src_units[q] + st.chunk - 1) / st.chunk;
         n_round += std::max<PetscInt64>(0, std::min(chunks, c1) - c0);
      }
      PetscSFNode *remote;
      PetscInt *leaf = NULL;
      PetscCallAbort(comm, PetscMalloc1(n_round, &remote));
      if (n_rounds > 1) PetscCallAbort(comm, PetscMalloc1(n_round, &leaf));
      PetscInt64 i = 0;
      for (PetscInt q = 0; q < n_src; q++)
      {
         if (q == self_q) continue;
         const PetscInt64 chunks = (st.src_units[q] + st.chunk - 1) / st.chunk;
         for (PetscInt64 c = c0; c < std::min(chunks, c1); c++, i++)
         {
            remote[i].rank = src_rank[q];
            remote[i].index = static_cast<PetscInt>(src_chunk0[q] + c);
            if (leaf) leaf[i] = static_cast<PetscInt>(src_leaf0[q] + c);
         }
      }
      // With one round the leaves are all the chunks in order (no leaf indices needed)
      PetscCallAbort(comm, PetscSFCreate(comm, &st.sfs[round]));
      PetscCallAbort(comm, PetscSFSetGraph(st.sfs[round], static_cast<PetscInt>(st.n_roots), static_cast<PetscInt>(n_round), leaf, \
               PETSC_OWN_POINTER, remote, PETSC_OWN_POINTER));
      PetscCallAbort(comm, PetscSFSetUp(st.sfs[round]));
   }
   PetscCallMPIAbort(comm, MPI_Type_contiguous(static_cast<PetscMPIInt>(st.chunk), MPIU_INT, &st.int_chunk));
   PetscCallMPIAbort(comm, MPI_Type_commit(&st.int_chunk));
   PetscCallMPIAbort(comm, MPI_Type_contiguous(static_cast<PetscMPIInt>(st.chunk), MPIU_SCALAR, &st.scalar_chunk));
   PetscCallMPIAbort(comm, MPI_Type_commit(&st.scalar_chunk));
}

// Sends the chunks of send to recv along the stream's PetscSFs (device memory). Collective
void rp_stream_send(const RpStream &st, MPI_Comm comm, MPI_Datatype chunk_type, const void *send, void *recv)
{
   for (const PetscSF sf : st.sfs)
   {
      PetscCallAbort(comm, sf_sync_before_begin_kokkos());
      PetscCallAbort(comm, PetscSFBcastWithMemTypeBegin(sf, chunk_type, PETSC_MEMTYPE_KOKKOS, send, PETSC_MEMTYPE_KOKKOS, recv, MPI_REPLACE));
      PetscCallAbort(comm, PetscSFBcastEnd(sf, chunk_type, send, recv, MPI_REPLACE));
      PetscCallAbort(comm, sf_sync_after_end_kokkos());
   }
}

void rp_stream_destroy(RpStream &st, MPI_Comm comm)
{
   for (PetscSF &sf : st.sfs) PetscCallAbort(comm, PetscSFDestroy(&sf));
   st.sfs.clear();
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
   // Nothing moves: with replace the matrices are kept as they are, otherwise the caller gets
   // a copy of each, as it would of a moved matrix
   if (T.identity)
   {
      PetscCallAbort(comm, PetscInfo(NULL, "Device migration: every row stays where it is\n"));
      if (!replace_int)
      {
         for (auto &mv : moves)
         {
            Mat copy;
            raw_shell_copy_kokkos(mv.mat, &copy);
            *mv.mat = copy;
         }
      }
      return;
   }
   // Only shown with -info (the tests check the device path was taken)
   PetscCallAbort(comm, PetscInfo(NULL, "Device migration of %d agglomerated matrices\n", nm));
   const double time_start = MPI_Wtime();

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
         // In its own scope, so these copies of the old matrix's views go before it is freed
         {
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
         }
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

      // Split the columns of every row into the two blocks (the off-rank columns stay global for
      // now), keeping one bit per entry for whether it went to the local block. The columns
      // that arrived can then go before the values are split, which lowers the peak memory
      Kokkos::View<PetscInt *> j_l_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_j_l"), nnz_l);
      Kokkos::View<PetscInt *> j_nl_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_j_nl"), nnz_nl);
      Kokkos::View<uint32_t *> local_bit_d(Kokkos::view_alloc(exec, "rp_local_bit"), (ent_total + 31) / 32);
      rp_rows_team_vector(new_n, avg_recv, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt r) {
         const PetscInt q = rp_segment_of(src_row0_d, n_src, r);
         const PetscInt *cols = (q == self_q ? col_self : col_recv) + unpack_d(q) + ptr_d(r);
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
                  const PetscInt64 bit = ptr_d(r) + e;
                  Kokkos::atomic_or(&local_bit_d(bit >> 5), uint32_t(1) << (bit & 31));
               }
               else j_nl_d(out_nl + e - n_l) = c;
            }
            if (local) n_l++;
         });
      });
      exec.fence();
      recv_col_d = PetscIntKokkosView();
      self_col_d = PetscIntKokkosView();

      // Then the values the same way
      const PetscScalar *val_recv = recv_val_d.data(), *val_self = self_val_d.data();
      Kokkos::View<PetscScalar *> a_l_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_a_l"), nnz_l);
      Kokkos::View<PetscScalar *> a_nl_d(Kokkos::view_alloc(Kokkos::WithoutInitializing, exec, "rp_a_nl"), nnz_nl);
      rp_rows_team_vector(new_n, avg_recv, KOKKOS_LAMBDA(const KokkosTeamMemberType &t, const PetscInt r) {
         const PetscInt q = rp_segment_of(src_row0_d, n_src, r);
         const PetscScalar *vals = (q == self_q ? val_self : val_recv) + unpack_d(q) + ptr_d(r);
         const PetscInt len = static_cast<PetscInt>(ptr_d(r + 1) - ptr_d(r));
         const PetscInt out_l = i_l_d(r), out_nl = i_nl_d(r);
         Kokkos::parallel_scan(Kokkos::ThreadVectorRange(t, len), [&](const PetscInt e, PetscInt &n_l, const bool final) {
            const PetscInt64 bit = ptr_d(r) + e;
            const bool local = (local_bit_d(bit >> 5) >> (bit & 31)) & 1u;
            if (final)
            {
               if (local) a_l_d(out_l + n_l) = vals[e];
               else a_nl_d(out_nl + e - n_l) = vals[e];
            }
            if (local) n_l++;
         });
      });
      exec.fence();
      // The buffers are done with
      local_bit_d = Kokkos::View<uint32_t *>();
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
   PetscCallAbort(comm, PetscInfo(NULL, "Device migration: took %.4f s\n", MPI_Wtime() - time_start));
}

#else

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
