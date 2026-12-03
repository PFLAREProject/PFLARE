static char help[] = "Tests changing the PCAIR smooth type after the setup, in a loop that alternates\n\
between a matrix L with F point smoothing and L + D with F and C point smoothing, with the\n\
diagonal of the pmat changed in place and -pc_air_diag_update.\n\
\n\
  -m       : the matrix has m * m rows (default 20)\n\
  -c_shift : D is c_shift times the diagonal of L (default 1, ie the diagonal is doubled)\n\
  -nloops  : number of times round the outer loop (default 2)\n\
  -store_coeffs : in the loop, store the F, C and coarse polynomial coefficients the first time\n\
                  each of L and L + D is solved, and restore and keep them every time after\n\
  -smooth_f, -smooth_fc, -smooth_c : the smooth types with only F, with F and C, and with only\n\
                  C smooths (default f, fc and c)\n\
  -transpose : also compare transposed solves after every change of the smooth type\n\n";

/*
   A hierarchy built with C smooths can drop either F or C smooths, and add them back, without
   a reset. One built without C smooths needs a reset to add them. Changing the smooth type
   doesn't change the hierarchy, so after every change the iterations and the solution must match
   a reference PCAIR built with that smooth type from L and updated to the same pmat. A reset is detected with
   PCAIRGetNumLevels, which is -1 straight after a reset. Any other PCAIR options can be given on
   the command line, they apply to every PCAIR

   With -store_coeffs the loop is what we'd do in practice: the first time round, the diagonal
   update computes the coefficients for L and for L + D, and every coefficient PCAIR stores (the
   F and C point inverses on every level and the coarse grid solver) is copied out for each. Every
   time after that they are copied back in with PCAIRSetPolyCoeffs and kept by the update with
   PCAIRSetReusePolyCoeffs, so no coefficients are computed. The C point coefficients for L are
   computed and kept even though L is solved with F point smoothing only. This checks the restored
   coefficients are the ones used, and that the iterations still match the references, which
   recompute their coefficients on every update

   The test also checks:
   - block solves (KSPMatSolve with preonly, which applies PCAIR to the whole block at once) after
     every change of the smooth type, against references with that smooth type
   - a PCAIR built with only C smooths switching to only F smooths
   - that a full rebuild after switching to a smooth type without C smooths drops the C point data,
     so switching back resets, unless -pc_air_reuse_sparsity is set, which keeps it
*/

#include <petscksp.h>
#include "pflare.h"
// Stores coefficients per "band", here one band for L and one for L + D
#include "dt_bands.h"

// The band values for L and L + D, which fall in different bands with a factor of 10
#define BAND_L       1.0
#define BAND_SHIFTED 100.0

// Do we also compare transposed solves
static PetscBool check_transpose = PETSC_FALSE;

// The relative difference allowed from a reference: the same preconditioner reached through a
// diagonal update and a switch can differ from a reference by rounding, which is large in single
#define COMPARE_TOL PetscMax((PetscReal)1e-8, 1000 * PETSC_MACHINE_EPSILON)

// Fills a nonsymmetric 2D advection-diffusion like five point stencil
static PetscErrorCode FillMat(Mat A, PetscInt m)
{
  PetscInt Istart, Iend, II, i, j, J;

  PetscFunctionBegin;
  PetscCall(MatGetOwnershipRange(A, &Istart, &Iend));
  for (II = Istart; II < Iend; II++) {
    // A deterministic row dependent perturbation
    PetscReal   r = (PetscReal)((II * 7919) % 1000) / 1000.0;
    PetscReal   a = 1.0 + 0.5 * r, eps = 0.01, d = 0.0;
    PetscScalar v;

    i = II / m;
    j = II - i * m;
    if (i > 0)     { J = II - m; v = -(eps + a);       d += eps + a;       PetscCall(MatSetValues(A, 1, &II, 1, &J, &v, INSERT_VALUES)); }
    if (i < m - 1) { J = II + m; v = -eps;             d += eps;           PetscCall(MatSetValues(A, 1, &II, 1, &J, &v, INSERT_VALUES)); }
    if (j > 0)     { J = II - 1; v = -(eps + 0.5 * a); d += eps + 0.5 * a; PetscCall(MatSetValues(A, 1, &II, 1, &J, &v, INSERT_VALUES)); }
    if (j < m - 1) { J = II + 1; v = -eps;             d += eps;           PetscCall(MatSetValues(A, 1, &II, 1, &J, &v, INSERT_VALUES)); }
    v = d + 0.1 + 0.5 * r;
    PetscCall(MatSetValues(A, 1, &II, 1, &II, &v, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// A KSP with PCAIR on A with the given smooth type and diagonal updates
// A NULL ksp_type gives right preconditioned GMRES unless changed on the command line
static PetscErrorCode CreateKSP(Mat A, const char *smooth_type, KSPType ksp_type, KSP *ksp)
{
  PC pc;

  PetscFunctionBegin;
  PetscCall(KSPCreate(PETSC_COMM_WORLD, ksp));
  PetscCall(KSPSetOperators(*ksp, A, A));
  PetscCall(KSPGetPC(*ksp, &pc));
  PetscCall(PCSetType(pc, PCAIR));
  PetscCall(PCAIRSetDiagUpdate(pc, PETSC_TRUE));
  // Right preconditioning, so the residual norm is the true one
  PetscCall(KSPSetPCSide(*ksp, PC_RIGHT));
  PetscCall(KSPSetFromOptions(*ksp));
  if (ksp_type) PetscCall(KSPSetType(*ksp, ksp_type));
  // After KSPSetFromOptions so every PCAIR here has the smooth type it is meant to have
  PetscCall(PCAIRSetSmoothType(pc, smooth_type));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Solves (or solves the transpose) and returns the iteration count, erroring if it doesn't converge
static PetscErrorCode Solve(KSP ksp, Vec b, Vec x, PetscBool transpose, const char *label, PetscInt *its)
{
  KSPConvergedReason reason;

  PetscFunctionBegin;
  PetscCall(VecSet(x, 0.0));
  if (transpose) PetscCall(KSPSolveTranspose(ksp, b, x));
  else PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetIterationNumber(ksp, its));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCheck(reason > 0, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED, "%s did not converge, reason %d", label, (int)reason);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Errors if the iterations differ from a reference
static PetscErrorCode CheckIts(const char *label, PetscInt its, PetscInt its_ref)
{
  PetscFunctionBegin;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%-36s iterations %3" PetscInt_FMT ", reference %3" PetscInt_FMT "\n", label, its, its_ref));
  PetscCheck(its == its_ref, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%s took %" PetscInt_FMT " iterations, a PCAIR built with that smooth type took %" PetscInt_FMT, label, its, its_ref);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Solves with ksp and with a reference, once or for both directions
// They must take the same iterations and give the same solution, as the preconditioners should
// be the same
static PetscErrorCode CompareOne(KSP ksp, KSP ref, Vec b, Vec x, PetscBool transpose, const char *label, PetscInt *its)
{
  PetscInt  its_ref;
  PetscReal norm_diff, norm_ref;
  Vec       x_ref;

  PetscFunctionBegin;
  PetscCall(VecDuplicate(x, &x_ref));
  PetscCall(Solve(ksp, b, x, transpose, label, its));
  PetscCall(Solve(ref, b, x_ref, transpose, label, &its_ref));
  PetscCall(CheckIts(label, *its, its_ref));
  PetscCall(VecNorm(x_ref, NORM_2, &norm_ref));
  PetscCall(VecAXPY(x_ref, -1.0, x));
  PetscCall(VecNorm(x_ref, NORM_2, &norm_diff));
  PetscCheck(norm_diff <= COMPARE_TOL * norm_ref, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%s gave a solution %.2e (relative) away from a PCAIR built with that smooth type", label, (double)(norm_diff / norm_ref));
  PetscCall(VecDestroy(&x_ref));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Compares the solve, and the transposed solve with -transpose. Returns the iterations of the
// (forward) solve
static PetscErrorCode Compare(KSP ksp, KSP ref, Vec b, Vec x, const char *label, PetscInt *its_out)
{
  PetscInt its;
  char     label_t[128];

  PetscFunctionBegin;
  PetscCall(CompareOne(ksp, ref, b, x, PETSC_FALSE, label, &its));
  if (its_out) *its_out = its;
  if (check_transpose) {
    PetscCall(PetscSNPrintf(label_t, sizeof(label_t), "%s, transposed", label));
    PetscCall(CompareOne(ksp, ref, b, x, PETSC_TRUE, label_t, &its));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Runs a fixed number of iterations and returns the residual norm, for smooth types that
// aren't expected to converge (C smooths alone)
static PetscErrorCode SolveFixed(KSP ksp, Vec b, Vec x, PetscInt nits, PetscReal *rnorm)
{
  PetscReal rtol, abstol, dtol;
  PetscInt  maxits;

  PetscFunctionBegin;
  PetscCall(KSPGetTolerances(ksp, &rtol, &abstol, &dtol, &maxits));
  PetscCall(KSPSetTolerances(ksp, 0.0, 0.0, PETSC_DETERMINE, nits));
  PetscCall(VecSet(x, 0.0));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetResidualNorm(ksp, rnorm));
  PetscCall(KSPSetTolerances(ksp, rtol, abstol, dtol, maxits));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Compares a few iterations with only C smooths against a reference
static PetscErrorCode CompareFixed(KSP ksp, KSP ref, Vec b, Vec x, const char *label)
{
  PetscReal rnorm, rnorm_ref;

  PetscFunctionBegin;
  PetscCall(SolveFixed(ksp, b, x, 3, &rnorm));
  PetscCall(SolveFixed(ref, b, x, 3, &rnorm_ref));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%-36s residual %.6e, reference %.6e\n", label, (double)rnorm, (double)rnorm_ref));
  PetscCheck(PetscAbsReal(rnorm - rnorm_ref) <= COMPARE_TOL * rnorm_ref, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "%s gave a different residual to a PCAIR built with that smooth type", label);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Changes the smooth type and checks whether that reset the hierarchy
static PetscErrorCode SetSmoothType(KSP ksp, const char *smooth_type, PetscBool expect_reset)
{
  PC       pc;
  PetscInt levels_before, levels_after;

  PetscFunctionBegin;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCAIRGetNumLevels(pc, &levels_before));
  PetscCall(PCAIRSetSmoothType(pc, smooth_type));
  PetscCall(PCAIRGetNumLevels(pc, &levels_after));
  if (expect_reset) {
    PetscCheck(levels_after == -1, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Changing the smooth type to %s should have reset PCAIR", smooth_type);
  } else {
    PetscCheck(levels_after == levels_before && levels_after > 1, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Changing the smooth type to %s reset PCAIR (%" PetscInt_FMT " levels, then %" PetscInt_FMT ")", smooth_type, levels_before, levels_after);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Block solves: a preonly KSP built with F and C smooths applies PCAIR to a block of right hand
// sides at once with KSPMatSolve. Switch it through every smooth type, including across a change
// of the diagonal, and compare against preonly references built with each smooth type
// The block scratch PCAIR uses is built by the first block solve, so start_with_c picks whether
// that happens with only F smooths (and later solves need the C point data) or only C smooths
static PetscErrorCode CheckBlockSolves(Mat A, Vec diag_L, Vec diag_shifted, const char *smooth_f, const char *smooth_fc, const char *smooth_c, PetscBool start_with_c)
{
  KSP         ksp, ref_f, ref_fc, ref_c;
  Mat         B, X, X_ref;
  Vec         v;
  VecType     vtype;
  PetscInt    n, n_local, k;
  PetscRandom rand;
  // The sequence of smooth types and whether L + D is the pmat
  const char *types_f[] = {smooth_f, smooth_fc, smooth_c, smooth_f, smooth_fc, smooth_f, smooth_c};
  const char *types_c[] = {smooth_c, smooth_f, smooth_fc, smooth_c, smooth_f, smooth_fc, smooth_c};
  const char **types    = start_with_c ? types_c : types_f;
  PetscBool   shifted[] = {PETSC_FALSE, PETSC_FALSE, PETSC_FALSE, PETSC_TRUE, PETSC_TRUE, PETSC_TRUE, PETSC_FALSE};

  PetscFunctionBegin;
  PetscCall(MatDiagonalSet(A, diag_L, INSERT_VALUES));
  PetscCall(CreateKSP(A, smooth_fc, KSPPREONLY, &ksp));
  PetscCall(CreateKSP(A, smooth_f, KSPPREONLY, &ref_f));
  PetscCall(CreateKSP(A, smooth_fc, KSPPREONLY, &ref_fc));
  PetscCall(CreateKSP(A, smooth_c, KSPPREONLY, &ref_c));
  // Build the hierarchy with F and C smooths before any block solve
  PetscCall(KSPSetUp(ksp));

  // Dense blocks of the same type as the vectors of A
  PetscCall(MatCreateVecs(A, &v, NULL));
  PetscCall(VecGetType(v, &vtype));
  PetscCall(MatGetSize(A, &n, NULL));
  PetscCall(MatGetLocalSize(A, &n_local, NULL));
  PetscCall(MatCreateDenseFromVecType(PETSC_COMM_WORLD, vtype, n_local, PETSC_DECIDE, n, 3, PETSC_DECIDE, NULL, &B));
  PetscCall(MatCreateDenseFromVecType(PETSC_COMM_WORLD, vtype, n_local, PETSC_DECIDE, n, 3, PETSC_DECIDE, NULL, &X));
  PetscCall(MatCreateDenseFromVecType(PETSC_COMM_WORLD, vtype, n_local, PETSC_DECIDE, n, 3, PETSC_DECIDE, NULL, &X_ref));
  PetscCall(PetscRandomCreate(PETSC_COMM_WORLD, &rand));
  PetscCall(PetscRandomSetSeed(rand, 42));
  PetscCall(PetscRandomSeed(rand));
  PetscCall(MatSetRandom(B, rand));
  PetscCall(PetscRandomDestroy(&rand));

  for (k = 0; k < (PetscInt)PETSC_STATIC_ARRAY_LENGTH(shifted); k++) {
    KSP       ref;
    PetscReal norm_diff, norm_ref;

    PetscCall(MatDiagonalSet(A, shifted[k] ? diag_shifted : diag_L, INSERT_VALUES));
    PetscCall(SetSmoothType(ksp, types[k], PETSC_FALSE));
    ref = (types[k] == smooth_f) ? ref_f : ((types[k] == smooth_fc) ? ref_fc : ref_c);
    PetscCall(KSPMatSolve(ksp, B, X));
    PetscCall(KSPMatSolve(ref, B, X_ref));
    PetscCall(MatNorm(X_ref, NORM_FROBENIUS, &norm_ref));
    PetscCall(MatAXPY(X_ref, -1.0, X, SAME_NONZERO_PATTERN));
    PetscCall(MatNorm(X_ref, NORM_FROBENIUS, &norm_diff));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Block solve %-5s on %-6s relative difference to reference %.2e\n", types[k], shifted[k] ? "L + D" : "L", (double)(norm_diff / norm_ref)));
    PetscCheck(norm_diff <= COMPARE_TOL * norm_ref, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Block solve with smooth type %s differs from a PCAIR built with it", types[k]);
  }

  PetscCall(MatDiagonalSet(A, diag_L, INSERT_VALUES));
  PetscCall(MatDestroy(&B));
  PetscCall(MatDestroy(&X));
  PetscCall(MatDestroy(&X_ref));
  PetscCall(VecDestroy(&v));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(KSPDestroy(&ref_f));
  PetscCall(KSPDestroy(&ref_fc));
  PetscCall(KSPDestroy(&ref_c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// A full rebuild (a change of the pmat without a diagonal update) after switching to only F smooths
// builds no C point data, so switching back to C smooths resets. With -pc_air_reuse_sparsity the
// rebuild reuses the C point data and keeps building it, so switching back doesn't reset
static PetscErrorCode CheckRebuild(Mat A, Vec b, Vec x, const char *smooth_f, const char *smooth_fc)
{
  Mat       A2;
  KSP       ksp, ref;
  PC        pc;
  PetscBool reuse;
  PetscInt  its;

  PetscFunctionBegin;
  PetscCall(MatDuplicate(A, MAT_COPY_VALUES, &A2));
  PetscCall(CreateKSP(A2, smooth_fc, NULL, &ksp));
  PetscCall(CreateKSP(A2, smooth_fc, NULL, &ref));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCAIRSetDiagUpdate(pc, PETSC_FALSE));
  PetscCall(PCAIRGetReuseSparsity(pc, &reuse));
  PetscCall(KSPGetPC(ref, &pc));
  PetscCall(PCAIRSetDiagUpdate(pc, PETSC_FALSE));

  PetscCall(Solve(ksp, b, x, PETSC_FALSE, "built with C smooths", &its));
  PetscCall(Solve(ref, b, x, PETSC_FALSE, "built with C smooths", &its));
  PetscCall(SetSmoothType(ksp, smooth_f, PETSC_FALSE));
  // Rebuilds with only F smooths
  PetscCall(MatScale(A2, 2.0));
  PetscCall(Solve(ksp, b, x, PETSC_FALSE, "rebuilt with only F smooths", &its));
  PetscCall(SetSmoothType(ksp, smooth_fc, (PetscBool)!reuse));
  PetscCall(Compare(ksp, ref, b, x, reuse ? "fc after a reuse rebuild" : "fc after a rebuild and a reset", NULL));

  PetscCall(KSPDestroy(&ksp));
  PetscCall(KSPDestroy(&ref));
  PetscCall(MatDestroy(&A2));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  Mat       A;
  Vec       x, b, diag_L, diag_shifted;
  KSP       ksp, ref_f, ref_fc, ref_c, ksp_c_built, ksp_f_built;
  PC        pc;
  PetscInt  m = 20, nloops = 2, loop, its;
  PetscInt  its_L_f[2] = {-1, -1}, its_shifted_fc[2] = {-1, -1};
  PetscReal c_shift = 1.0;
  PetscBool store_coeffs = PETSC_FALSE;
  DtBands   bands;
  char      smooth_f[16] = "f", smooth_fc[16] = "fc", smooth_c[16] = "c";
  char      label[128];

  PetscCall(PetscInitialize(&argc, &args, (char *)0, help));
  PCRegister_PFLARE();

  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &m, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-c_shift", &c_shift, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-nloops", &nloops, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-store_coeffs", &store_coeffs, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-transpose", &check_transpose, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-smooth_f", smooth_f, sizeof(smooth_f), NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-smooth_fc", smooth_fc, sizeof(smooth_fc), NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-smooth_c", smooth_c, sizeof(smooth_c), NULL));
  PetscCall(DtBandsCreate(&bands, store_coeffs ? 10.0 : 0.0));
  bands.check = PETSC_TRUE;

  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, m * m, m * m));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatSeqAIJSetPreallocation(A, 5, NULL));
  PetscCall(MatMPIAIJSetPreallocation(A, 5, NULL, 4, NULL));
  PetscCall(FillMat(A, m));

  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecSet(b, 1.0));
  PetscCall(MatCreateVecs(A, &diag_L, NULL));
  PetscCall(MatGetDiagonal(A, diag_L));
  PetscCall(VecDuplicate(diag_L, &diag_shifted));
  PetscCall(VecCopy(diag_L, diag_shifted));
  PetscCall(VecScale(diag_shifted, 1.0 + c_shift));

  // The PCAIR under test is built with C smooths, the references with each smooth type
  // All are built from L
  PetscCall(CreateKSP(A, smooth_fc, NULL, &ksp));
  PetscCall(CreateKSP(A, smooth_f, NULL, &ref_f));
  PetscCall(CreateKSP(A, smooth_fc, NULL, &ref_fc));
  PetscCall(CreateKSP(A, smooth_c, NULL, &ref_c));
  PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L", smooth_fc));
  PetscCall(Compare(ksp, ref_fc, b, x, label, NULL));

  // Drop the C smooths
  PetscCall(SetSmoothType(ksp, smooth_f, PETSC_FALSE));
  PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L", smooth_f));
  PetscCall(Compare(ksp, ref_f, b, x, label, NULL));

  // Drop the F smooths, which adds the C smooths back
  // C smooths alone don't converge, so compare the residual after a few iterations
  PetscCall(SetSmoothType(ksp, smooth_c, PETSC_FALSE));
  PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L", smooth_c));
  PetscCall(CompareFixed(ksp, ref_c, b, x, label));

  // A PCAIR built with only C smooths can switch to only F smooths
  PetscCall(CreateKSP(A, smooth_c, NULL, &ksp_c_built));
  PetscCall(CompareFixed(ksp_c_built, ref_c, b, x, "built with only C smooths"));
  PetscCall(SetSmoothType(ksp_c_built, smooth_f, PETSC_FALSE));
  PetscCall(Compare(ksp_c_built, ref_f, b, x, "only C smooths switched to only F", NULL));
  PetscCall(KSPDestroy(&ksp_c_built));

  // The outer loop: L with F smoothing, then L + D with F and C smoothing
  // Each change of the pmat is a diagonal update relative to L
  // With -store_coeffs, the coefficients are stored after the setup in the KSP presolve
  PetscCall(DtBandsSetKSP(&bands, ksp));
  for (loop = 0; loop < nloops; loop++) {

    PetscCall(MatDiagonalSet(A, diag_L, INSERT_VALUES));
    PetscCall(SetSmoothType(ksp, smooth_f, PETSC_FALSE));
    PetscCall(DtBandsPrepare(&bands, BAND_L));
    PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L in the loop", smooth_f));
    PetscCall(Compare(ksp, ref_f, b, x, label, &its));
    if (loop < 2) its_L_f[loop] = its;

    PetscCall(MatDiagonalSet(A, diag_shifted, INSERT_VALUES));
    PetscCall(SetSmoothType(ksp, smooth_fc, PETSC_FALSE));
    PetscCall(DtBandsPrepare(&bands, BAND_SHIFTED));
    PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L + D in the loop", smooth_fc));
    PetscCall(Compare(ksp, ref_fc, b, x, label, &its));
    if (loop < 2) its_shifted_fc[loop] = its;
  }
  // Every time round the loop gives the same iterations
  if (nloops > 1) {
    PetscCheck(its_L_f[0] == its_L_f[1] && its_shifted_fc[0] == its_shifted_fc[1], PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The second time round the loop took different iterations");
  }

  // Check both states were stored once and restored every time after
  if (store_coeffs) {
    PetscCheck(bands.n_stored == 2 && bands.n_restored == 2 * (nloops - 1), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Coefficients were stored %" PetscInt_FMT " times and restored %" PetscInt_FMT " times", bands.n_stored, bands.n_restored);
    // Both states stored F, C and coarse coefficients, including C for L, which is solved with F smoothing
    for (PetscInt k = 0; k < 2; k++) {
      PetscInt bi = DtBandIndex(&bands, k == 0 ? BAND_L : BAND_SHIFTED), n_aff = 0, n_acc = 0, n_coarse = 0;
      for (PetscInt i = 0; i < bands.n_entries[bi]; i++) {
        if (bands.entries[bi][i].which_inverse == COEFFS_INV_AFF) n_aff++;
        if (bands.entries[bi][i].which_inverse == COEFFS_INV_ACC) n_acc++;
        if (bands.entries[bi][i].which_inverse == COEFFS_INV_COARSE) n_coarse++;
      }
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Stored for %-6s %" PetscInt_FMT " F, %" PetscInt_FMT " C and %" PetscInt_FMT " coarse sets of coefficients\n", k == 0 ? "L" : "L + D", n_aff, n_acc, n_coarse));
      PetscCheck(n_aff > 0 && n_acc > 0 && n_coarse == 1, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Not every inverse had its coefficients stored");
    }
    // Stop storing, and go back to computing the coefficients on each update
    PetscCall(KSPSetPreSolve(ksp, NULL, NULL));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCAIRSetReusePolyCoeffs(pc, PETSC_FALSE));
  }

  // F smoothing on L + D, against the reference built with F smoothing and updated
  PetscCall(SetSmoothType(ksp, smooth_f, PETSC_FALSE));
  PetscCall(PetscSNPrintf(label, sizeof(label), "%s on L + D", smooth_f));
  PetscCall(Compare(ksp, ref_f, b, x, label, NULL));

  // A PCAIR built without C smooths has to reset to add them, and then rebuilds from the
  // current pmat, so compare against a reference built with C smooths from L + D
  PetscCall(CreateKSP(A, smooth_f, NULL, &ksp_f_built));
  PetscCall(Solve(ksp_f_built, b, x, PETSC_FALSE, "built with only F smooths on L + D", &its));
  PetscCall(SetSmoothType(ksp_f_built, smooth_fc, PETSC_TRUE));
  PetscCall(KSPDestroy(&ref_fc));
  PetscCall(CreateKSP(A, smooth_fc, NULL, &ref_fc));
  PetscCall(Compare(ksp_f_built, ref_fc, b, x, "only F smooths switched to C after a reset", NULL));
  PetscCall(KSPDestroy(&ksp_f_built));

  // Block solves after every change of the smooth type, with the block scratch built by a solve
  // with only F smooths and then by one with only C smooths
  PetscCall(CheckBlockSolves(A, diag_L, diag_shifted, smooth_f, smooth_fc, smooth_c, PETSC_FALSE));
  PetscCall(CheckBlockSolves(A, diag_L, diag_shifted, smooth_f, smooth_fc, smooth_c, PETSC_TRUE));

  // A full rebuild after dropping the C smooths
  PetscCall(CheckRebuild(A, b, x, smooth_f, smooth_fc));

  PetscCall(KSPDestroy(&ksp));
  PetscCall(KSPDestroy(&ref_f));
  PetscCall(KSPDestroy(&ref_fc));
  PetscCall(KSPDestroy(&ref_c));
  PetscCall(DtBandsDestroy(&bands));
  PetscCall(VecDestroy(&diag_L));
  PetscCall(VecDestroy(&diag_shifted));
  PetscCall(MatDestroy(&A));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(PetscFinalize());
  return 0;
}
