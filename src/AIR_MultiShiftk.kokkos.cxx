// Our petsc kokkos definitions - has to go first
#include "kokkos_helper.hpp"

//------------------------------------------------------------------------------------------------------------------------

// The per column scaling of the F point columns of R in a multi-shift (see AIR_MultiShift.F90),
// applied to a dense block of F point values
//    y(i,j) = x(i,j) * min(1, base(i) / (diag(i) + s(i,j))) / min(1, base(i) / diag(i))
// where base is the diagonal of A_ff the hierarchy was built with, diag the current one and
// s the shifts relative to the current A_ff, ie the scaling column j wants relative to the
// one already in R
// done is set to 1 if this was done, or to 0 if the caller has to do it on the host
// instead (if a block lives in host memory the default kokkos execution space can't access)
PETSC_INTERN void mat_dense_ms_rscale_kokkos(Mat *Y, Mat *X, Mat *S, Vec *base, Vec *diag, int *done)
{
   *done = 0;

   // See mat_iscopy_local_kokkos, a host block can turn up even with a device backend
   if constexpr (!Kokkos::SpaceAccessibility<DefaultExecutionSpace, Kokkos::HostSpace>::accessible)
   {
      const PetscScalar *probe_ptr;
      PetscMemType mtype_y, mtype_x, mtype_s;
      PetscCallVoid(MatDenseGetArrayReadAndMemType(*Y, &probe_ptr, &mtype_y));
      PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*Y, &probe_ptr));
      PetscCallVoid(MatDenseGetArrayReadAndMemType(*X, &probe_ptr, &mtype_x));
      PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*X, &probe_ptr));
      PetscCallVoid(MatDenseGetArrayReadAndMemType(*S, &probe_ptr, &mtype_s));
      PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*S, &probe_ptr));
      if (PetscMemTypeHost(mtype_y) || PetscMemTypeHost(mtype_x) || PetscMemTypeHost(mtype_s)) return;
   }

   auto exec = PetscGetKokkosExecutionSpace();
   PetscInt local_rows, global_cols, lda_y, lda_x, lda_s;
   PetscCallVoid(MatGetLocalSize(*Y, &local_rows, NULL));
   PetscCallVoid(MatGetSize(*Y, NULL, &global_cols));
   PetscCallVoid(MatDenseGetLDA(*Y, &lda_y));
   PetscCallVoid(MatDenseGetLDA(*X, &lda_x));
   PetscCallVoid(MatDenseGetLDA(*S, &lda_s));

   PetscMemType mtype;
   PetscScalar *y_ptr;
   const PetscScalar *x_ptr, *s_ptr;
   // Every entry of y is overwritten
   PetscCallVoid(MatDenseGetArrayWriteAndMemType(*Y, &y_ptr, &mtype));
   PetscCallVoid(MatDenseGetArrayReadAndMemType(*X, &x_ptr, &mtype));
   PetscCallVoid(MatDenseGetArrayReadAndMemType(*S, &s_ptr, &mtype));
   ConstPetscScalarKokkosView base_d, diag_d;
   PetscCallVoid(VecGetKokkosView(*base, &base_d));
   PetscCallVoid(VecGetKokkosView(*diag, &diag_d));
   // The dense matrices may have been produced on the device context stream
   PetscCallVoid(sync_device_context_if_streams_differ_kokkos());

   Kokkos::View<PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> y_d(y_ptr, lda_y * global_cols);
   Kokkos::View<const PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> x_d(x_ptr, lda_x * global_cols);
   Kokkos::View<const PetscScalar *, DefaultMemorySpace, Kokkos::MemoryUnmanaged> s_d(s_ptr, lda_s * global_cols);

   if (local_rows > 0 && global_cols > 0)
   {
      Kokkos::parallel_for(
         Kokkos::MDRangePolicy<Kokkos::Rank<2>, Kokkos::IndexType<PetscInt>>(exec, {0, 0}, {local_rows, global_cols}),
         KOKKOS_LAMBDA(const PetscInt i, const PetscInt j) {
            const PetscScalar ratio_cur = base_d(i) / diag_d(i);
            const PetscScalar ratio_j = base_d(i) / (diag_d(i) + s_d(j * lda_s + i));
            const PetscScalar c_cur = ratio_cur < 1 ? ratio_cur : 1;
            const PetscScalar c_j = ratio_j < 1 ? ratio_j : 1;
            y_d(j * lda_y + i) = x_d(j * lda_x + i) * c_j / c_cur;
      });
   }

   PetscCallVoid(VecRestoreKokkosView(*diag, &diag_d));
   PetscCallVoid(VecRestoreKokkosView(*base, &base_d));
   PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*S, &s_ptr));
   PetscCallVoid(MatDenseRestoreArrayReadAndMemType(*X, &x_ptr));
   PetscCallVoid(MatDenseRestoreArrayWriteAndMemType(*Y, &y_ptr));
   // As in mat_iscopy_local_kokkos, the blocks may next be used on the stream of the
   // PETSc device context rather than the execution space
   Kokkos::fence();
   *done = 1;

   return;
}
