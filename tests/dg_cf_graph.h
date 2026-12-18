/* CF splittings for upwind DG built from the cell graph of the matrix, given to PCAIR with
   PCAIRSetCFSplittingIS. They only use the matrix, so work on any mesh (structured or not)
   and any velocity field.

   The matrix is assumed to be block diagonally scaled (each cell's diagonal block is the
   identity, as with -diag_scale in adv_dg_upwind) and each cell owns Nb consecutive rows,
   starting at a multiple of Nb. A cell's rows then only couple to the DOFs on the outflow
   faces of its upwind neighbours, so every cell can be one of
      full    - all its DOFs are F points; none of its neighbours can be full and the
                cells downwind of it must be empty
      partial - the DOFs no other cell couples to are F points (those not on an outflow face)
      empty   - no F points
   and Aff is then exactly the identity.

   Splittings (dg_cf_type):
      face        - every cell partial (the face pattern)
      cells       - full cells from a greedy independent set of the cell graph taken in breadth
                    first order (on a bipartite cell graph, e.g. a structured mesh, this is the
                    red-black splitting of the cells), cells downwind of them empty and every
                    other cell partial. Whichever of this and face has more F points is used
      cells_random - as cells, but the independent set is taken in a random order, as a parallel
                    PMIS style algorithm with a random measure would
      face_traces - face on the top grid and then, on the second level (whose rows are the outflow
                    face DOFs, the "traces", of each cell and which is exactly A_cc as A_cf = 0),
                    the traces of the full cells of the breadth first independent set as F points,
                    which again gives an identity Aff. The second level must not be repartitioned
                    by processor agglomeration

   In parallel cells with a neighbour on another rank are never full, so only local
   information is needed.
*/
#ifndef PFLARE_TESTS_DG_CF_GRAPH_H
#define PFLARE_TESTS_DG_CF_GRAPH_H

#include <petscksp.h>
#include "pflare.h"

typedef struct {
  PetscInt   Nb, rstart, rend, ncells;
  PetscBool *referenced; /* per local row: another cell couples to this DOF */
  PetscInt  *xadj, *adj; /* undirected local cell neighbours (CSR) */
  PetscInt  *xup, *up;   /* local upwind neighbours, the cells this cell couples to (CSR) */
  PetscBool *rank_bdry;  /* the cell has a neighbour on another rank */
} DGCellGraph;

/* Unique sorted keys c * ncells + u into a CSR */
static PetscErrorCode DGPairsToCSR(PetscInt ncells, PetscInt64 *keys, PetscInt nkeys, PetscInt **xadj, PetscInt **adj)
{
  PetscInt n = 0;

  PetscFunctionBeginUser;
  /* Remove the duplicates from the sorted keys */
  for (PetscInt k = 0; k < nkeys; k++) {
    if (n == 0 || keys[k] != keys[n - 1]) keys[n++] = keys[k];
  }
  PetscCall(PetscCalloc1(ncells + 1, xadj));
  PetscCall(PetscMalloc1(n + 1, adj));
  for (PetscInt k = 0; k < n; k++) {
    (*xadj)[keys[k] / ncells + 1]++;
    (*adj)[k] = (PetscInt)(keys[k] % ncells);
  }
  for (PetscInt c = 0; c < ncells; c++) (*xadj)[c + 1] += (*xadj)[c];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DGCellGraphCreate(Mat A, PetscInt Nb, DGCellGraph *g)
{
  Vec                ref_any, ref_remote;
  const PetscScalar *ra, *rr;
  PetscInt64        *up_keys, *adj_keys;
  PetscInt           n_up = 0, nnz = 0;

  PetscFunctionBeginUser;
  g->Nb = Nb;
  PetscCall(MatGetOwnershipRange(A, &g->rstart, &g->rend));
  PetscCheck(g->rstart % Nb == 0 && (g->rend - g->rstart) % Nb == 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Each rank must own whole cells of %" PetscInt_FMT " rows", Nb);
  g->ncells = (g->rend - g->rstart) / Nb;

  for (PetscInt row = g->rstart; row < g->rend; row++) {
    PetscInt ncols;
    PetscCall(MatGetRow(A, row, &ncols, NULL, NULL));
    nnz += ncols;
    PetscCall(MatRestoreRow(A, row, &ncols, NULL, NULL));
  }
  PetscCall(PetscMalloc1(nnz + 1, &up_keys));
  PetscCall(PetscCalloc1(g->ncells, &g->rank_bdry));
  PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)A), g->rend - g->rstart, PETSC_DETERMINE, &ref_any));
  PetscCall(VecDuplicate(ref_any, &ref_remote));
  PetscCall(VecSet(ref_any, 0.0));
  PetscCall(VecSet(ref_remote, 0.0));

  for (PetscInt row = g->rstart; row < g->rend; row++) {
    PetscInt           ncols, c = (row - g->rstart) / Nb;
    const PetscInt    *cols;
    const PetscScalar *vals;
    PetscCall(MatGetRow(A, row, &ncols, &cols, &vals));
    for (PetscInt k = 0; k < ncols; k++) {
      if (cols[k] / Nb == row / Nb || vals[k] == 0.0) continue;
      PetscCall(VecSetValue(ref_any, cols[k], 1.0, INSERT_VALUES));
      if (cols[k] >= g->rstart && cols[k] < g->rend) {
        up_keys[n_up++] = (PetscInt64)c * g->ncells + (cols[k] - g->rstart) / Nb;
      } else {
        g->rank_bdry[c] = PETSC_TRUE;
        PetscCall(VecSetValue(ref_remote, cols[k], 1.0, INSERT_VALUES));
      }
    }
    PetscCall(MatRestoreRow(A, row, &ncols, &cols, &vals));
  }
  PetscCall(VecAssemblyBegin(ref_any));
  PetscCall(VecAssemblyEnd(ref_any));
  PetscCall(VecAssemblyBegin(ref_remote));
  PetscCall(VecAssemblyEnd(ref_remote));

  PetscCall(PetscMalloc1(g->rend - g->rstart, &g->referenced));
  PetscCall(VecGetArrayRead(ref_any, &ra));
  PetscCall(VecGetArrayRead(ref_remote, &rr));
  for (PetscInt r = 0; r < g->rend - g->rstart; r++) {
    g->referenced[r] = PetscRealPart(ra[r]) != 0.0 ? PETSC_TRUE : PETSC_FALSE;
    /* A cell on another rank couples to this cell */
    if (PetscRealPart(rr[r]) != 0.0) g->rank_bdry[r / Nb] = PETSC_TRUE;
  }
  PetscCall(VecRestoreArrayRead(ref_any, &ra));
  PetscCall(VecRestoreArrayRead(ref_remote, &rr));
  PetscCall(VecDestroy(&ref_any));
  PetscCall(VecDestroy(&ref_remote));

  /* The undirected graph has both directions of every upwind pair */
  PetscCall(PetscMalloc1(2 * n_up + 1, &adj_keys));
  for (PetscInt k = 0; k < n_up; k++) {
    adj_keys[2 * k]     = up_keys[k];
    adj_keys[2 * k + 1] = (up_keys[k] % g->ncells) * g->ncells + up_keys[k] / g->ncells;
  }
  PetscCall(PetscSortInt64(n_up, up_keys));
  PetscCall(PetscSortInt64(2 * n_up, adj_keys));
  PetscCall(DGPairsToCSR(g->ncells, up_keys, n_up, &g->xup, &g->up));
  PetscCall(DGPairsToCSR(g->ncells, adj_keys, 2 * n_up, &g->xadj, &g->adj));
  PetscCall(PetscFree(up_keys));
  PetscCall(PetscFree(adj_keys));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DGCellGraphDestroy(DGCellGraph *g)
{
  PetscFunctionBeginUser;
  PetscCall(PetscFree(g->referenced));
  PetscCall(PetscFree(g->rank_bdry));
  PetscCall(PetscFree(g->xadj));
  PetscCall(PetscFree(g->adj));
  PetscCall(PetscFree(g->xup));
  PetscCall(PetscFree(g->up));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Greedy independent set of full cells, visiting the cells in breadth first order or in a
   random order. Cells with a neighbour on another rank are never full */
static PetscErrorCode DGFullCells(const DGCellGraph *g, PetscBool random_order, PetscBool *full)
{
  PetscInt *order, *queue, head = 0, tail = 0;
  PetscBool *visited;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc1(g->ncells, &order));
  PetscCall(PetscCalloc1(g->ncells, &visited));
  for (PetscInt c = 0; c < g->ncells; c++) full[c] = PETSC_FALSE;

  if (random_order) {
    PetscRandom rnd;
    PetscReal  *keys;
    PetscCall(PetscMalloc1(g->ncells, &keys));
    PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &rnd));
    PetscCall(PetscRandomSetSeed(rnd, 1234));
    PetscCall(PetscRandomSeed(rnd));
    for (PetscInt c = 0; c < g->ncells; c++) {
      order[c] = c;
      PetscCall(PetscRandomGetValueReal(rnd, &keys[c]));
    }
    PetscCall(PetscSortRealWithArrayInt(g->ncells, keys, order));
    PetscCall(PetscRandomDestroy(&rnd));
    PetscCall(PetscFree(keys));
  } else {
    /* Breadth first from each unvisited cell */
    PetscCall(PetscMalloc1(g->ncells, &queue));
    PetscInt n_order = 0;
    for (PetscInt s = 0; s < g->ncells; s++) {
      if (visited[s]) continue;
      visited[s]    = PETSC_TRUE;
      queue[tail++] = s;
      while (head < tail) {
        PetscInt c       = queue[head++];
        order[n_order++] = c;
        for (PetscInt k = g->xadj[c]; k < g->xadj[c + 1]; k++) {
          if (!visited[g->adj[k]]) {
            visited[g->adj[k]] = PETSC_TRUE;
            queue[tail++]      = g->adj[k];
          }
        }
      }
    }
    PetscCall(PetscFree(queue));
  }

  for (PetscInt i = 0; i < g->ncells; i++) {
    PetscInt  c  = order[i];
    PetscBool ok = (PetscBool)!g->rank_bdry[c];
    for (PetscInt k = g->xadj[c]; k < g->xadj[c + 1] && ok; k++) {
      if (full[g->adj[k]]) ok = PETSC_FALSE;
    }
    full[c] = ok;
  }
  PetscCall(PetscFree(order));
  PetscCall(PetscFree(visited));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Level 0 F points for every cell partial (full == NULL) or with the given full cells */
static PetscErrorCode DGLevelZeroFine(const DGCellGraph *g, const PetscBool *full, PetscInt *n_fine, PetscInt *fine)
{
  PetscFunctionBeginUser;
  *n_fine = 0;
  for (PetscInt c = 0; c < g->ncells; c++) {
    PetscBool is_full = full ? full[c] : PETSC_FALSE, empty = PETSC_FALSE;
    if (full && !is_full) {
      for (PetscInt k = g->xup[c]; k < g->xup[c + 1]; k++) {
        if (full[g->up[k]]) empty = PETSC_TRUE;
      }
    }
    if (empty) continue;
    for (PetscInt b = 0; b < g->Nb; b++) {
      PetscInt r = c * g->Nb + b;
      if (is_full || !g->referenced[r]) fine[(*n_fine)++] = g->rstart + r;
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode DGSetLevelFine(PC pc, PetscInt level, PetscInt n_fine, const PetscInt *fine)
{
  IS is_fine;

  PetscFunctionBeginUser;
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)pc), n_fine, fine, PETSC_COPY_VALUES, &is_fine));
  PetscCall(PCAIRSetCFSplittingIS(pc, level, is_fine));
  PetscCall(ISDestroy(&is_fine));
  PetscFunctionReturn(PETSC_SUCCESS);
}


/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
   Exact splittings on several levels (serial prototype)

   With Aff = I on a level, the next level's operator is exactly the Schur complement
   A_cc - A_cf A_fc, whatever P is (PCAIR's own coarse operator only drops entries from it, so a
   splitting that is an independent set for it is one for PCAIR's too). Its rows are still grouped
   by the cell they came from, and with no cycles in the flow each cell's diagonal block stays the
   identity, so the full / partial / empty rule applies again, with the cell of each row carried
   down. The coupling reaches further each level (through the eliminated full cells), so fewer
   points can be F points the deeper we go.
     face_exact  - the face pattern on the top grid, then on each of the next levels whichever of
                   "full cells (breadth first) + partial" and "all partial" has more F points
     cells_exact - the same, with that choice on the top grid as well
   -cf_split_dg_levels N sets how many levels get an exact splitting (default 3)
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ */

/* The cell graph of a serial matrix whose rows belong to the given cells */
static PetscErrorCode DGCellGraphCreateRows(Mat A, const PetscInt *cell, PetscInt ncells, DGCellGraph *g)
{
  PetscInt64 *up_keys, *adj_keys;
  PetscInt    n, n_up = 0, nnz = 0;

  PetscFunctionBeginUser;
  PetscCall(MatGetSize(A, &n, NULL));
  g->Nb = 0; g->rstart = 0; g->rend = n; g->ncells = ncells;
  for (PetscInt row = 0; row < n; row++) {
    PetscInt ncols;
    PetscCall(MatGetRow(A, row, &ncols, NULL, NULL));
    nnz += ncols;
    PetscCall(MatRestoreRow(A, row, &ncols, NULL, NULL));
  }
  PetscCall(PetscMalloc1(nnz + 1, &up_keys));
  PetscCall(PetscCalloc1(ncells, &g->rank_bdry));
  PetscCall(PetscCalloc1(n + 1, &g->referenced));
  for (PetscInt row = 0; row < n; row++) {
    PetscInt           ncols;
    const PetscInt    *cols;
    const PetscScalar *vals;
    PetscCall(MatGetRow(A, row, &ncols, &cols, &vals));
    for (PetscInt k = 0; k < ncols; k++) {
      if (cell[cols[k]] == cell[row] || vals[k] == 0.0) continue;
      g->referenced[cols[k]] = PETSC_TRUE;
      up_keys[n_up++]        = (PetscInt64)cell[row] * ncells + cell[cols[k]];
    }
    PetscCall(MatRestoreRow(A, row, &ncols, &cols, &vals));
  }
  PetscCall(PetscMalloc1(2 * n_up + 1, &adj_keys));
  for (PetscInt k = 0; k < n_up; k++) {
    adj_keys[2 * k]     = up_keys[k];
    adj_keys[2 * k + 1] = (up_keys[k] % ncells) * ncells + up_keys[k] / ncells;
  }
  PetscCall(PetscSortInt64(n_up, up_keys));
  PetscCall(PetscSortInt64(2 * n_up, adj_keys));
  PetscCall(DGPairsToCSR(ncells, up_keys, n_up, &g->xup, &g->up));
  PetscCall(DGPairsToCSR(ncells, adj_keys, 2 * n_up, &g->xadj, &g->adj));
  PetscCall(PetscFree(up_keys));
  PetscCall(PetscFree(adj_keys));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The F rows given full cells (or all partial with full == NULL) */
static void DGRowsFine(const DGCellGraph *g, const PetscInt *cell, const PetscBool *full, PetscInt *n_fine, PetscInt *fine)
{
  *n_fine = 0;
  for (PetscInt r = 0; r < g->rend; r++) {
    PetscInt  c       = cell[r];
    PetscBool is_full = full ? full[c] : PETSC_FALSE, empty = PETSC_FALSE;
    if (full && !is_full) {
      for (PetscInt k = g->xup[c]; k < g->xup[c + 1]; k++) {
        if (full[g->up[k]]) empty = PETSC_TRUE;
      }
    }
    if (!empty && (is_full || !g->referenced[r])) fine[(*n_fine)++] = r;
  }
}

static PetscErrorCode SetDGExactCFSplitting(Mat A, PC pc, PetscInt Nb, PetscBool face_top, PetscInt n_levels, PetscBool view)
{
  PetscMPIInt size;
  Mat         A_level;
  PetscInt    n, ncells, *cell, *fine, *fine_full;
  PetscBool  *full;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
  PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "The exact multi-level DG splittings are a serial prototype");
  PetscCall(MatGetSize(A, &n, NULL));
  ncells = n / Nb;
  PetscCall(PetscMalloc1(n, &cell));
  for (PetscInt r = 0; r < n; r++) cell[r] = r / Nb;
  PetscCall(PetscMalloc1(ncells, &full));
  PetscCall(PetscObjectReference((PetscObject)A));
  A_level = A;

  for (PetscInt level = 0; level < n_levels; level++) {
    DGCellGraph g;
    PetscInt    n_fine, n_fine_full;
    IS          is_fine, is_coarse;
    PetscReal   err;
    Mat         A_ff, A_cc, A_cf, A_fc, A_cffc;

    PetscCall(MatGetSize(A_level, &n, NULL));
    PetscCall(DGCellGraphCreateRows(A_level, cell, ncells, &g));
    PetscCall(PetscMalloc1(n + 1, &fine));
    PetscCall(PetscMalloc1(n + 1, &fine_full));
    DGRowsFine(&g, cell, NULL, &n_fine, fine);
    PetscCall(DGFullCells(&g, PETSC_FALSE, full));
    DGRowsFine(&g, cell, full, &n_fine_full, fine_full);
    if (view) PetscCall(PetscPrintf(PETSC_COMM_SELF, "Exact DG splitting level %" PetscInt_FMT ": %" PetscInt_FMT " rows, %" PetscInt_FMT " F all partial, %" PetscInt_FMT " F with full cells\n", level, n, n_fine, n_fine_full));
    if (!(level == 0 && face_top) && n_fine_full > n_fine) {
      PetscInt *tmp = fine;
      fine          = fine_full;
      fine_full     = tmp;
      n_fine        = n_fine_full;
    }
    PetscCall(ISCreateGeneral(PETSC_COMM_SELF, n_fine, fine, PETSC_COPY_VALUES, &is_fine));
    PetscCall(PCAIRSetCFSplittingIS(pc, level, is_fine));
    PetscCall(DGCellGraphDestroy(&g));

    if (level < n_levels - 1 && n_fine > 0 && n_fine < n) {
      /* Next level: A_cc - A_cf A_fc, which needs Aff = I */
      PetscCall(ISComplement(is_fine, 0, n, &is_coarse));
      PetscCall(MatCreateSubMatrix(A_level, is_fine, is_fine, MAT_INITIAL_MATRIX, &A_ff));
      PetscCall(MatShift(A_ff, -1.0));
      PetscCall(MatNorm(A_ff, NORM_INFINITY, &err));
      PetscCall(MatDestroy(&A_ff));
      PetscCheck(err < 1e-10, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Aff on level %" PetscInt_FMT " is not the identity (%g)", level, (double)err);
      PetscCall(MatCreateSubMatrix(A_level, is_coarse, is_coarse, MAT_INITIAL_MATRIX, &A_cc));
      PetscCall(MatCreateSubMatrix(A_level, is_coarse, is_fine, MAT_INITIAL_MATRIX, &A_cf));
      PetscCall(MatCreateSubMatrix(A_level, is_fine, is_coarse, MAT_INITIAL_MATRIX, &A_fc));
      PetscCall(MatMatMult(A_cf, A_fc, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &A_cffc));
      PetscCall(MatAXPY(A_cc, -1.0, A_cffc, DIFFERENT_NONZERO_PATTERN));
      PetscCall(MatDestroy(&A_cf));
      PetscCall(MatDestroy(&A_fc));
      PetscCall(MatDestroy(&A_cffc));
      PetscCall(MatDestroy(&A_level));
      A_level = A_cc;
      /* The cell of each row of the next level */
      {
        const PetscInt *ci;
        PetscInt        nc;
        PetscCall(ISGetLocalSize(is_coarse, &nc));
        PetscCall(ISGetIndices(is_coarse, &ci));
        for (PetscInt k = 0; k < nc; k++) cell[k] = cell[ci[k]];
        PetscCall(ISRestoreIndices(is_coarse, &ci));
      }
      PetscCall(ISDestroy(&is_coarse));
    } else {
      level = n_levels;
    }
    PetscCall(ISDestroy(&is_fine));
    PetscCall(PetscFree(fine));
    PetscCall(PetscFree(fine_full));
  }
  PetscCall(MatDestroy(&A_level));
  PetscCall(PetscFree(cell));
  PetscCall(PetscFree(full));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Give PCAIR one of the DG cell graph splittings above, A is the block scaled matrix */
static PetscErrorCode SetDGGraphCFSplitting(Mat A, KSP ksp, PetscInt Nb, const char *dg_cf_type, PetscBool view)
{
  PC          pc;
  PetscBool   is_air, face, cells, cells_random, face_traces;
  DGCellGraph g;
  PetscInt   *fine, n_fine, n_face, sums[2], local[2];
  PetscBool  *full;
  MPI_Comm    comm;

  PetscFunctionBeginUser;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PetscObjectGetComm((PetscObject)A, &comm));
  PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCAIR, &is_air));
  PetscCheck(is_air, comm, PETSC_ERR_ARG_WRONGSTATE, "-cf_split_dg needs -pc_type air");
  PetscCall(PetscStrcmp(dg_cf_type, "face", &face));
  PetscCall(PetscStrcmp(dg_cf_type, "cells", &cells));
  PetscCall(PetscStrcmp(dg_cf_type, "cells_random", &cells_random));
  PetscCall(PetscStrcmp(dg_cf_type, "face_traces", &face_traces));
  {
    PetscBool face_exact, cells_exact;
    PetscInt  n_levels = 3;
    PetscCall(PetscStrcmp(dg_cf_type, "face_exact", &face_exact));
    PetscCall(PetscStrcmp(dg_cf_type, "cells_exact", &cells_exact));
    if (face_exact || cells_exact) {
      PetscCall(PetscOptionsGetInt(NULL, NULL, "-cf_split_dg_levels", &n_levels, NULL));
      PetscCall(SetDGExactCFSplitting(A, pc, Nb, face_exact, n_levels, view));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
  }
  PetscCheck(face || cells || cells_random || face_traces, comm, PETSC_ERR_ARG_OUTOFRANGE, "-cf_split_dg must be face, cells, cells_random, face_traces, face_exact or cells_exact");

  PetscCall(DGCellGraphCreate(A, Nb, &g));
  PetscCall(PetscMalloc1(g.rend - g.rstart + 1, &fine));
  PetscCall(PetscMalloc1(g.ncells + 1, &full));

  /* The face pattern on the top grid */
  PetscCall(DGLevelZeroFine(&g, NULL, &n_face, fine));

  if (cells || cells_random) {
    /* Use whichever of the full cell splitting and the face pattern has more F points */
    PetscCall(DGFullCells(&g, cells_random, full));
    PetscCall(DGLevelZeroFine(&g, full, &n_fine, fine));
    local[0] = n_fine;
    local[1] = n_face;
    PetscCallMPI(MPIU_Allreduce(local, sums, 2, MPIU_INT, MPI_SUM, comm));
    if (view) PetscCall(PetscPrintf(comm, "DG cell graph splitting: %" PetscInt_FMT " F points with full cells, %" PetscInt_FMT " with the face pattern\n", sums[0], sums[1]));
    if (sums[1] > sums[0]) PetscCall(DGLevelZeroFine(&g, NULL, &n_fine, fine));
    PetscCall(DGSetLevelFine(pc, 0, n_fine, fine));

  } else {
    PetscCall(DGSetLevelFine(pc, 0, n_face, fine));

    if (face_traces) {
      /* The second level rows are the level 0 C points (the traces) in order */
      PetscInt    n_coarse = (g.rend - g.rstart) - n_face, coarse_rstart = 0, idx = 0;
      PetscMPIInt rank;
      PetscCallMPI(MPI_Exscan(&n_coarse, &coarse_rstart, 1, MPIU_INT, MPI_SUM, comm));
      PetscCallMPI(MPI_Comm_rank(comm, &rank));
      if (rank == 0) coarse_rstart = 0;

      PetscCall(DGFullCells(&g, PETSC_FALSE, full));
      n_fine = 0;
      for (PetscInt r = 0; r < g.rend - g.rstart; r++) {
        if (!g.referenced[r]) continue;
        if (full[r / Nb]) fine[n_fine++] = coarse_rstart + idx;
        idx++;
      }
      PetscCall(DGSetLevelFine(pc, 1, n_fine, fine));
    }
  }

  PetscCall(PetscFree(fine));
  PetscCall(PetscFree(full));
  PetscCall(DGCellGraphDestroy(&g));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#endif
