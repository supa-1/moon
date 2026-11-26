#ifndef NAVI_LIO_QUALITY_HPP
#define NAVI_LIO_QUALITY_HPP

// Frame quality heuristics, not a guarantee that a pose is drift-free.
// This small policy deliberately has no ROS, PCL or Eigen dependency.
#include <cmath>
#include <limits>
#include <stdexcept>

namespace navi_lio_quality {
inline double unavailable() { return std::numeric_limits<double>::quiet_NaN(); }

// Used before IMU prediction so missing/old samples cannot become zero input.
struct ImuIntervalCoverage {
    double previous_end;
    double frame_end;
    bool valid;
    bool advancing = false;
    ImuIntervalCoverage(double previous, double end, double first_imu, double last_imu)
        : previous_end(previous), frame_end(end),
          valid(std::isfinite(previous) && previous >= 0.0 &&
                std::isfinite(end) && end > previous &&
                std::isfinite(first_imu) && first_imu <= previous &&
                std::isfinite(last_imu) && last_imu <= end && last_imu >= first_imu) {}
    void observe(double head, double tail) {
        if (!std::isfinite(head) || !std::isfinite(tail) || tail < head || tail > frame_end)
            valid = false;
        if (tail > head && tail > previous_end) advancing = true;
    }
    bool covered() const { return valid && advancing; }
};

struct Thresholds {
    int min_effective_points = 20;
    double min_match_ratio = 0.05;
    double max_mean_residual_m = 0.15;
    double min_pose_information_ratio = 1e-4;

    void validate() const {
        if (min_effective_points < 1 || !std::isfinite(min_match_ratio) ||
            min_match_ratio <= 0.0 || min_match_ratio > 1.0 ||
            !std::isfinite(max_mean_residual_m) || max_mean_residual_m <= 0.0 ||
            !std::isfinite(min_pose_information_ratio) ||
            min_pose_information_ratio <= 0.0 || min_pose_information_ratio > 1.0)
            throw std::invalid_argument("invalid quality thresholds");
    }
};

struct Metrics {
    int effective_points = -1;   // -1 means not evaluated for this frame.
    int downsampled_points = -1;
    double match_ratio = unavailable();
    double mean_residual_m = unavailable();
    double pose_information_ratio = unavailable();
};

inline const char* rejection(const Metrics& m, const Thresholds& t) {
    if (m.downsampled_points < 1) return "insufficient_downsampled_points";
    if (m.effective_points < t.min_effective_points) return "insufficient_effective_points";
    if (m.effective_points > m.downsampled_points || !std::isfinite(m.match_ratio) ||
        !std::isfinite(m.mean_residual_m) || !std::isfinite(m.pose_information_ratio) ||
        m.match_ratio < 0.0 || m.match_ratio > 1.0 || m.mean_residual_m < 0.0 ||
        m.pose_information_ratio < 0.0 || m.pose_information_ratio > 1.0)
        return "invalid_match_metrics";
    if (m.match_ratio < t.min_match_ratio) return "low_match_ratio";
    if (m.mean_residual_m > t.max_mean_residual_m) return "high_mean_residual";
    if (m.pose_information_ratio < t.min_pose_information_ratio)
        return "pose_geometry_degenerate";
    return nullptr;
}
} // namespace navi_lio_quality
#endif
