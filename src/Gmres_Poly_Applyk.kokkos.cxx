// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"

//------------------------------------------------------------------------------------------------------------------------

// The per column diagonal shift of a multi-shift block apply (see AIR_MultiShift.F90), done
// in one pass over the dense blocks:
//    y(i,j) = y(i,j) + s(i,j) * x(i,j)          if X is not null
//    y(i,j) = y(i,j) / (d(i) + s(i,j))          if D is not null
// ie after y = A x this gives (A + diag(s_j)) x_j, and then the diagonal scaling by the
// reciprocal of the diagonal of A + diag(s_j), without storing that reciprocal
// done is set to 1 if this was done, or to 0 if the caller has to do it on the host
// instead (if a block lives in host memory the default kokkos execution space can't access)
PETSC_INTERN void mat_dense_shift_scale_kokkos(Mat *Y, Mat *X, Mat *S, Vec *D, int *done)
{
   *done = 0;
   const bool add = (*X != NULL);
   const bool scale = (*D != NULL);

   // See mat_iscopy_local_kokkos, a host block can turn up even with a device backend
   if constexpr (!Kokkos::SpaceAccessibility<DefaultExecutionSpace, Kokkos::HostSpace>::accessible)
   {
      const PetscScalar *probe_ptr;
      PetscMemType mtype_y, mtype_s, mtype_x = PETSC_MEMTYPE_DEVICE;
      PetscCallVoid(MatDenseGetArrayReadAndMemType(*Y, &probe_ptr, &mtype_y));
      PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*Y, &probe_ptr));
      PetscCallVoid(MatDenseGetArrayReadAndMemType(*S, &probe_ptr, &mtype_s));
      PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*S, &probe_ptr));
      if (add)
      {
         PetscCallVoid(MatDenseGetArrayReadAndMemType(*X, &probe_ptr, &mtype_x));
         PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*X, &probe_ptr));
      }
      if (PetscMemTypeHost(mtype_y) || PetscMemTypeHost(mtype_s) || PetscMemTypeHost(mtype_x)) return;
   }

   auto exec = PetscGetKokkosExecutionSpace();
   PetscInt local_rows, global_cols, lda_y, lda_s, lda_x = 0;
   PetscCallVoid(MatGetLocalSize(*Y, &local_rows, NULL));
   PetscCallVoid(MatGetSize(*Y, NULL, &global_cols));
   PetscCallVoid(MatDenseGetLDA(*Y, &lda_y));
   PetscCallVoid(MatDenseGetLDA(*S, &lda_s));
   if (add) PetscCallVoid(MatDenseGetLDA(*X, &lda_x));

   PetscMemType mtype;
   PetscScalar *y_ptr;
   const PetscScalar *s_ptr, *x_ptr = NULL;
   PetscCallVoid(MatDenseGetArrayAndMemType(*Y, &y_ptr, &mtype));
   PetscCallVoid(MatDenseGetArrayReadAndMemType(*S, &s_ptr, &mtype));
   if (add) PetscCallVoid(MatDenseGetArrayReadAndMemType(*X, &x_ptr, &mtype));
   ConstPetscScalarKokkosView d_d;
   if (scale) PetscCallVoid(VecGetKokkosView(*D, &d_d));
   // The dense matrices may have been produced on the device context stream
   PetscCallVoid(sync_device_context_if_streams_differ_kokkos());

   Kokkos::View<PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> y_d(y_ptr, lda_y * global_cols);
   Kokkos::View<const PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> s_d(s_ptr, lda_s * global_cols);
   Kokkos::View<const PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> x_d(x_ptr, add ? lda_x * global_cols : 0);

   if (local_rows > 0 && global_cols > 0)
   {
      Kokkos::parallel_for(
         Kokkos::MDRangePolicy<Kokkos::Rank<2>, Kokkos::IndexType<PetscInt>>(exec, {0, 0}, {local_rows, global_cols}),
         KOKKOS_LAMBDA(const PetscInt i, const PetscInt j) {
            const PetscScalar s_ij = s_d(j * lda_s + i);
            PetscScalar val = y_d(j * lda_y + i);
            if (add) val += s_ij * x_d(j * lda_x + i);
            if (scale) val /= (d_d(i) + s_ij);
            y_d(j * lda_y + i) = val;
      });
   }

   if (scale) PetscCallVoid(VecRestoreKokkosView(*D, &d_d));
   if (add) PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*X, &x_ptr));
   PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*S, &s_ptr));
   PetscCallVoid(MatDenseRestoreArrayAndMemType(*Y, &y_ptr));
   // As in mat_iscopy_local_kokkos, the blocks may next be used on the stream of the
   // PETSc device context rather than the execution space
   Kokkos::fence();
   *done = 1;

   return;
}
