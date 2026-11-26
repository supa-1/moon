#ifndef NAVI_LIO_SAMPLING_HPP
#define NAVI_LIO_SAMPLING_HPP

// Choose at most one finer voxel pass for a spatially sparse current scan.
// This policy does not create points or lower any registration quality gate.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace navi_lio_sampling {
constexpr std::size_t max_refined_points = 2000;
constexpr std::size_t max_refinement_input_points = 50000;
constexpr int minimum_trigger_points = 80;
constexpr int maximum_trigger_points = 500;
constexpr double minimum_refined_leaf_m = 0.05;
inline double absent() { return std::numeric_limits<double>::quiet_NaN(); }

struct Selection {
    double configured_leaf_m = absent();
    double proposed_leaf_m = absent();
    double used_leaf_m = absent();
    std::size_t coarse_points = 0;
    std::size_t input_points = 0;
    std::size_t fine_points = 0;
    std::size_t selected_points = 0;
    int trigger_points = 0;
    bool requested = false;
    bool attempted = false;
    bool refined = false;
    const char* reason = "not_downsampled";

    Selection() = default;
    Selection(double configured, std::size_t coarse, int minimum_effective_points,
              std::size_t deskewed_points = 0)
        : configured_leaf_m(configured), used_leaf_m(configured),
          coarse_points(coarse), input_points(deskewed_points), selected_points(coarse) {
        if (!std::isfinite(configured) || configured <= 0.0 || minimum_effective_points < 1) {
            reason = "invalid_sampling_configuration";
            return;
        }
        // Avoid integer overflow for an unreasonably large runtime threshold.
        trigger_points = minimum_effective_points > maximum_trigger_points / 4 ?
            maximum_trigger_points : std::max(minimum_trigger_points, 4 * minimum_effective_points);
        if (coarse >= static_cast<std::size_t>(trigger_points)) {
            reason = "coarse_count_sufficient";
            return;
        }
        if (input_points > max_refinement_input_points) {
            reason = "refinement_input_point_budget_keep_coarse";
            return;
        }
        proposed_leaf_m = std::max(minimum_refined_leaf_m, configured * 0.5);
        if (!(proposed_leaf_m < configured)) {
            reason = "configured_leaf_at_or_below_refinement_floor";
            return;
        }
        requested = true;
        reason = "refinement_requested";
    }

    // Caller supplies an actual distinct-voxel result, not duplicated/resampled
    // points. Over-cap results are rejected as a whole, never prefix-truncated.
    bool consider(std::size_t fine) {
        if (!requested || attempted) return false;
        attempted = true;
        fine_points = fine;
        if (fine > max_refined_points) {
            reason = "refined_count_exceeds_cap_keep_coarse";
            return false;
        }
        if (fine <= coarse_points) {
            reason = "refinement_has_no_count_gain_keep_coarse";
            return false;
        }
        selected_points = fine;
        used_leaf_m = proposed_leaf_m;
        refined = true;
        reason = "sparse_current_scan_refined";
        return true;
    }
};
}  // namespace navi_lio_sampling
#endif
