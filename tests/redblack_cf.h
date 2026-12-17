/* Red-black CF splittings on structured grids, given to PCAIR with PCAIRSetCFSplittingIS

   Every local row of the top grid has integer lattice coordinates (ix, iy, iz) of the point
   its unknown lives at (a grid point for FD, a cell for DG, a node for CG), with iz = 0 in 2D.
   Rows at the same lattice point (e.g., the DOFs of a DG cell) get the same colour.

   Level 0: the F points are the rows with ix + iy + iz odd. For a stencil that only couples
            a point to its face neighbours on the lattice (e.g., 5/7 point FD, upwind DG with
            face coupling) the F points are then only coupled to C points, so Aff is
            (block) diagonal.
   Level 1: (2D only) the rows of the level 1 matrix are the level 0 C points (ix + iy even),
            in the same order on each rank. They live on a lattice rotated by 45 degrees,
            which is red-black split again: the F points are those with ix odd (so iy is
            odd as well, the centres of the 2h cells) and the C points (ix and iy even) are
            the standard 2h grid. This is only correct if processor agglomeration hasn't
            repartitioned the level 1 matrix.
*/
#ifndef PFLARE_TESTS_REDBLACK_CF_H
#define PFLARE_TESTS_REDBLACK_CF_H

#include <petscksp.h>
#include "pflare.h"

/* Gives PCAIR the red-black F points on the first n_levels levels (1 or 2)
   coords holds 3 lattice coordinates per local row of the top grid, in local row order */
static PetscErrorCode SetRedBlackCFSplitting(PC pc, PetscInt n_levels, PetscInt dim, PetscInt nlocal, PetscInt rstart, const PetscInt *coords)
{
  PetscInt *fine, n_fine, n_coarse, coarse_rstart;
  IS        is_fine;
  MPI_Comm  comm;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)pc, &comm));
  PetscCheck(n_levels == 1 || n_levels == 2, comm, PETSC_ERR_ARG_OUTOFRANGE, "Red-black splitting can be given on 1 or 2 levels");
  PetscCheck(n_levels == 1 || dim == 2, comm, PETSC_ERR_SUP, "Red-black splitting on 2 levels is only for 2D");

  PetscCall(PetscMalloc1(nlocal, &fine));

  /* Level 0 */
  n_fine = 0;
  for (PetscInt r = 0; r < nlocal; r++) {
    if ((coords[3 * r] + coords[3 * r + 1] + coords[3 * r + 2]) % 2 != 0) fine[n_fine++] = rstart + r;
  }
  PetscCall(ISCreateGeneral(comm, n_fine, fine, PETSC_COPY_VALUES, &is_fine));
  PetscCall(PCAIRSetCFSplittingIS(pc, 0, is_fine));
  PetscCall(ISDestroy(&is_fine));

  if (n_levels == 2) {
    /* The level 1 rows are the level 0 C points in order, numbered after those on lower ranks */
    n_coarse = nlocal - n_fine;
    PetscCallMPI(MPI_Exscan(&n_coarse, &coarse_rstart, 1, MPIU_INT, MPI_SUM, comm));
    PetscMPIInt rank;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0) coarse_rstart = 0;

    PetscInt c = 0;
    n_fine     = 0;
    for (PetscInt r = 0; r < nlocal; r++) {
      if ((coords[3 * r] + coords[3 * r + 1]) % 2 != 0) continue;
      if (coords[3 * r] % 2 != 0) fine[n_fine++] = coarse_rstart + c;
      c++;
    }
    PetscCall(ISCreateGeneral(comm, n_fine, fine, PETSC_COPY_VALUES, &is_fine));
    PetscCall(PCAIRSetCFSplittingIS(pc, 1, is_fine));
    PetscCall(ISDestroy(&is_fine));
  }

  PetscCall(PetscFree(fine));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The lattice coordinate of x on a lattice with spacing h starting at x0 */
static inline PetscInt RedBlackLatticeIndex(PetscReal x, PetscReal x0, PetscReal h)
{
  return (PetscInt)PetscFloorReal((x - x0) / h + 0.5);
}

#endif
