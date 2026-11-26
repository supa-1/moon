#include "navi_lio_quality.hpp"
#include <iostream>
#include <string>
#include <limits>
#include <cstdlib>

using namespace navi_lio_quality;
int checks = 0;
void expect(bool condition, const char* message) {
    ++checks;
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
bool reason(const Metrics& m, const Thresholds& t, const char* wanted) {
    const char* r = rejection(m, t);
    return r && std::string(r) == wanted;
}
Metrics good() {
    Metrics m;
    m.effective_points = 100;
    m.downsampled_points = 200;
    m.match_ratio = 0.5;
    m.mean_residual_m = 0.02;
    m.pose_information_ratio = 0.1;
    return m;
}
void expect_bad_config(const Thresholds& t) {
    bool raised = false;
    try { t.validate(); } catch (const std::invalid_argument&) { raised = true; }
    expect(raised, "invalid threshold must be rejected");
}
int main() {
    ImuIntervalCoverage coverage(1.0, 1.1, 0.995, 1.095);
    expect(!coverage.covered(), "no intervals is not coverage");
    coverage.observe(0.995, 1.005);
    coverage.observe(1.005, 1.095);
    expect(coverage.covered(), "valid advancing IMU intervals accepted");
    coverage = ImuIntervalCoverage(1.0, 1.1, 0.98, 0.99);
    coverage.observe(0.98, 0.99);
    expect(!coverage.covered(), "all old intervals must not predict zero acceleration");
    coverage = ImuIntervalCoverage(1.0, 1.1, 1.01, 1.09);
    coverage.observe(1.01, 1.09);
    expect(!coverage.covered(), "gap before the first available interval rejected");
    coverage = ImuIntervalCoverage(1.0, 1.1, 0.99, 1.11);
    coverage.observe(0.99, 1.11);
    expect(!coverage.covered(), "future IMU cannot be turned into positive extrapolation");
    coverage = ImuIntervalCoverage(1.0, 1.1, 0.99, 1.1);
    coverage.observe(0.99, 1.1);
    expect(coverage.covered(), "exact end timestamp accepted");
    coverage.observe(1.1, 1.09);
    expect(!coverage.covered(), "one reversed interval rejects the whole window");
    coverage = ImuIntervalCoverage(1.0, 1.1, 0.99, 1.09);
    coverage.observe(0.99, 0.99);
    coverage.observe(0.99, 1.09);
    expect(coverage.covered(), "duplicate before an advancing interval is harmless");
    coverage = ImuIntervalCoverage(1.0, 1.0, 0.99, 1.0);
    coverage.observe(0.99, 1.0);
    expect(!coverage.covered(), "frame time must advance");
    coverage = ImuIntervalCoverage(unavailable(), 1.1, 0.99, 1.09);
    coverage.observe(0.99, 1.09);
    expect(!coverage.covered(), "uninitialized previous frame time rejected");
    coverage = ImuIntervalCoverage(1.0, 1.1, 0.99, 1.09);
    coverage.observe(unavailable(), 1.09);
    expect(!coverage.covered(), "nonfinite interval rejected");
    Thresholds t;
    t.validate();
    expect(rejection(good(), t) == nullptr, "well supported frame accepted");
    Metrics m;
    expect(reason(m, t, "insufficient_downsampled_points"), "initialization is not valid");
    expect(m.effective_points == -1 && m.downsampled_points == -1,
           "unevaluated counts remain distinguishable from zero");
    m = good(); m.effective_points = 0; m.match_ratio = 0;
    expect(reason(m, t, "insufficient_effective_points"), "zero matches rejected");
    m.effective_points = 19;
    expect(reason(m, t, "insufficient_effective_points"), "few matches rejected");
    m = good(); m.match_ratio = 0.049;
    expect(reason(m, t, "low_match_ratio"), "low match ratio rejected");
    m = good(); m.mean_residual_m = 0.151;
    expect(reason(m, t, "high_mean_residual"), "large residual rejected");
    m = good(); m.pose_information_ratio = 0;
    expect(reason(m, t, "pose_geometry_degenerate"), "unobservable geometry rejected");
    m.pose_information_ratio = 0.000099;
    expect(reason(m, t, "pose_geometry_degenerate"), "weak geometry rejected");
    m = good(); m.effective_points = 20; m.downsampled_points = 400;
    m.match_ratio = 0.05; m.mean_residual_m = 0.15; m.pose_information_ratio = 1e-4;
    expect(rejection(m, t) == nullptr, "documented inclusive thresholds");
    for (double bad : {unavailable(), std::numeric_limits<double>::infinity(), -1.0}) {
        m = good(); m.match_ratio = bad;
        expect(reason(m, t, "invalid_match_metrics"), "invalid ratio rejected");
        m = good(); m.mean_residual_m = bad;
        expect(reason(m, t, "invalid_match_metrics"), "invalid residual rejected");
        m = good(); m.pose_information_ratio = bad;
        expect(reason(m, t, "invalid_match_metrics"), "invalid spectrum ratio rejected");
    }
    m = good(); m.effective_points = 201;
    expect(reason(m, t, "invalid_match_metrics"), "impossible count rejected");
    m = good(); m.match_ratio = 1.01;
    expect(reason(m, t, "invalid_match_metrics"), "impossible ratio rejected");
    m = good(); m.pose_information_ratio = 1.01;
    expect(reason(m, t, "invalid_match_metrics"), "invalid eigen ratio rejected");
    Thresholds bad = t; bad.min_effective_points = 0; expect_bad_config(bad);
    for (double value : {0.0, -1.0, 1.01, unavailable(),
                         std::numeric_limits<double>::infinity()}) {
        bad = t; bad.min_match_ratio = value; expect_bad_config(bad);
        bad = t; bad.min_pose_information_ratio = value; expect_bad_config(bad);
    }
    for (double value : {0.0, -1.0, unavailable(),
                         std::numeric_limits<double>::infinity()}) {
        bad = t; bad.max_mean_residual_m = value; expect_bad_config(bad);
    }
    std::cout << checks << " quality policy checks passed (no ROS/Eigen integration).\n";
}
