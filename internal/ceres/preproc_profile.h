// Temporary instrumentation: attributes TrustRegionPreprocessor time to its
// stages, and the DENSE_SCHUR linear solver to eliminate / reduced solve /
// back-substitute. Ceres reports both only as lump sums, and on our VIO
// workload each lump is one of the two largest items in the back-end thread,
// so we need to know which stage owns it. Enabled with
// CERES_PREPROC_PROFILE=1; zero cost otherwise beyond one relaxed load.
#ifndef CERES_INTERNAL_PREPROC_PROFILE_H_
#define CERES_INTERNAL_PREPROC_PROFILE_H_

#include <chrono>

namespace ceres::internal {

enum PreprocStage {
  kStageProgramValid = 0,
  kStageCreateReducedProgram,
  kStageSchurOrdering,
  kStageReorderRest,
  kStageLinearSolverRest,
  kStageEvaluator,
  kStageInnerIteration,
  kStageMinimizerOptions,
  // Linear solver stages. These run per minimizer iteration rather than per
  // Preprocess(), so they are reported as their own section with their own
  // call counts instead of being folded into the preprocessor total.
  kStageSchurEliminate,
  kStageSchurReducedSolve,
  kStageSchurBackSubstitute,
  kNumPreprocStages
};

// First stage belonging to the linear solver section.
constexpr int kFirstSolverStage = kStageSchurEliminate;

bool PreprocProfileEnabled();
void PreprocProfileAdd(PreprocStage stage, double ms);
// Size of the Schur complement (reduced system) actually solved, so the
// measured time can be compared against the arithmetic cost of a dense
// Cholesky at that dimension.
void PreprocProfileNoteReducedDim(int rows);

class PreprocScope {
 public:
  explicit PreprocScope(PreprocStage stage)
      : stage_(stage), on_(PreprocProfileEnabled()) {
    if (on_) start_ = std::chrono::steady_clock::now();
  }
  ~PreprocScope() { Stop(); }
  void Stop() {
    if (!on_) return;
    on_ = false;
    PreprocProfileAdd(
        stage_,
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_)
            .count());
  }

 private:
  PreprocStage stage_;
  bool on_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace ceres::internal

#endif  // CERES_INTERNAL_PREPROC_PROFILE_H_
