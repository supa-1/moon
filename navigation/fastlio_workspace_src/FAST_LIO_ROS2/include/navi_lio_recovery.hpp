#ifndef NAVI_LIO_RECOVERY_HPP
#define NAVI_LIO_RECOVERY_HPP

// Bounded same-map reacquisition policy. It has no ROS/PCL/Eigen dependencies.
// This policy never claims a pose is observed: callers must first complete the
// original LiDAR correction and quality checks, then supply measured pose deltas.
#include <algorithm>
#include <cmath>
#include <limits>

namespace navi_lio_recovery {
inline double absent() { return std::numeric_limits<double>::quiet_NaN(); }
constexpr double radians(double deg) { return deg * 0.017453292519943295; }

struct Distance {
    double translation_m;
    double rotation_rad;
    bool within(double translation, double rotation) const {
        return std::isfinite(translation_m) && std::isfinite(rotation_rad) &&
            translation_m >= 0.0 && rotation_rad >= 0.0 &&
            translation_m <= translation && rotation_rad <= rotation;
    }
};

enum class Result { rejected, warming, confirmed };

class Policy {
public:
    static constexpr double max_loss_s = 1.0;
    static constexpr double max_frame_age_s = 0.5;
    static constexpr double max_anchor_translation_m = 0.30;
    static constexpr double max_anchor_rotation_rad = radians(20.0);
    static constexpr double retry_position_variance = 0.05 * 0.05;
    static constexpr double retry_rotation_variance = radians(5.0) * radians(5.0);
    static constexpr unsigned required_frames = 3;

    bool anchored() const { return std::isfinite(anchor_stamp_); }
    bool active() const { return active_; }
    bool exhausted() const { return exhausted_; }
    unsigned good_frames() const { return good_frames_; }
    unsigned retry_count() const { return retry_count_; }
    double anchor_stamp() const { return anchor_stamp_; }
    double previous_supported_stamp() const {
        return std::isfinite(last_supported_stamp_) ? last_supported_stamp_ : anchor_stamp_;
    }
    const char* phase() const {
        if (exhausted_) return "restart_required";
        if (active_) return good_frames_ ? "confirming" : "reacquiring";
        if (confirmed_) return "confirmed";
        return anchored() ? "tracking" : "initializing";
    }
    double loss_s(double now) const {
        return anchored() && std::isfinite(now) ? std::max(0.0, now - anchor_stamp_) : absent();
    }

    // Call only after a corrected frame really passed the output publication gate.
    void accepted(double stamp) {
        anchor_stamp_ = stamp;
        active_ = exhausted_ = confirmed_ = false;
        good_frames_ = retry_count_ = 0;
        started_steady_ = last_supported_stamp_ = absent();
    }

    // A new failure never extends the original recovery horizon.
    void failed(double now_ros, double steady) {
        if (!anchored() || exhausted_) return;
        if (!active_) {
            active_ = true;
            confirmed_ = false;
            started_steady_ = steady;
            last_supported_stamp_ = absent();
        }
        good_frames_ = 0;
        last_supported_stamp_ = absent();
        expired(now_ros, steady);
    }

    bool expired(double now_ros, double steady) {
        if (!active_ && !exhausted_) return false;
        if (!std::isfinite(now_ros) || !std::isfinite(steady) ||
            now_ros < anchor_stamp_ - 0.02 || steady < started_steady_ ||
            now_ros - anchor_stamp_ > max_loss_s ||
            steady - started_steady_ > max_loss_s)
            exhausted_ = true;
        return exhausted_;
    }

    bool fresh(double stamp, double now_ros) const {
        return anchored() && std::isfinite(stamp) && std::isfinite(now_ros) &&
            stamp > anchor_stamp_ && stamp - anchor_stamp_ <= max_loss_s &&
            now_ros - stamp >= -0.02 && now_ros - stamp <= max_frame_age_s;
    }

    bool may_retry(double stamp, double now_ros, double steady,
                   const Distance& prediction_to_anchor) {
        return active_ && !expired(now_ros, steady) && fresh(stamp, now_ros) &&
            prediction_to_anchor.within(max_anchor_translation_m, max_anchor_rotation_rad);
    }
    void note_retry() { ++retry_count_; }

    Result supported(double stamp, double now_ros, double steady,
                     const Distance& anchor_delta, const Distance& step_delta,
                     const Distance& correction_delta) {
        if (!active_ || expired(now_ros, steady)) return Result::rejected;
        const double previous = previous_supported_stamp();
        const double dt = stamp - previous;
        // A three-frame confirmation must consist of different advancing sources.
        // A duplicate cannot count twice, and a rejected candidate breaks the run.
        if (!fresh(stamp, now_ros) || !std::isfinite(dt) || dt <= 0.0 ||
            !anchor_delta.within(max_anchor_translation_m, max_anchor_rotation_rad) ||
            !step_delta.within(std::min(0.10, 0.03 + 0.30 * dt),
                               std::min(radians(10.0), radians(3.0) + radians(20.0) * dt)) ||
            !correction_delta.within(0.20, radians(15.0))) {
            failed(now_ros, steady);
            return Result::rejected;
        }
        last_supported_stamp_ = stamp;
        ++good_frames_;
        if (good_frames_ < required_frames) return Result::warming;
        active_ = false;
        confirmed_ = true;
        return Result::confirmed;
    }

private:
    double anchor_stamp_ = absent();
    double started_steady_ = absent();
    double last_supported_stamp_ = absent();
    bool active_ = false;
    bool exhausted_ = false;
    bool confirmed_ = false;
    unsigned good_frames_ = 0;
    unsigned retry_count_ = 0;
};

// Shared by production and dependency-free tests. Copy the current state first;
// no old velocity, biases, extrinsics, gravity, or IMU history is imported.
template<class State>
State anchor_pose_seed(const State& prediction, const State& anchor) {
    State seed(prediction);
    seed.pos = anchor.pos;
    seed.rot = anchor.rot;
    return seed;
}

template<class Covariance>
Covariance retry_covariance(const Covariance& prediction) {
    Covariance retry(prediction);
    for (int axis = 0; axis < 3; ++axis) {
        retry(axis, axis) += Policy::retry_position_variance;
        retry(axis + 3, axis + 3) += Policy::retry_rotation_variance;
    }
    return retry;
}
}  // namespace navi_lio_recovery
#endif
