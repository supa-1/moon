// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include <omp.h>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <chrono>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <std_msgs/msg/string.hpp>
#include <iomanip>
#include <sstream>
#include <locale>
#include <algorithm>
#include <cstdint>
#include <random>
#include <atomic>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include "navi_imu_ingress.hpp"
#include "navi_lio_quality.hpp"
#include "navi_lio_recovery.hpp"
#include "navi_lio_sampling.hpp"
#include "IMU_Processing.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
bool    is_first_lidar = true;

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<double>                     lidar_queue_enter_wall_buffer;
deque<uint64_t>                   lidar_raw_count_buffer;
uint64_t matched_raw_input_points = 0;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::msg::Path path;
nav_msgs::msg::Odometry odomAftMapped;
geometry_msgs::msg::Quaternion geoQuat;
geometry_msgs::msg::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

// Estimator state, preprocessing and timers remain single-thread owned. The
// dedicated IMU receiver writes only a protected inbox, never these globals.
rclcpp::Clock::SharedPtr quality_clock;
navi_lio_quality::Thresholds quality_thresholds;
navi_lio_quality::Metrics quality_metrics;
struct MatchDiagnostics {
    int evaluated = 0;
    int nearest_searched = 0;
    int nearest_rejected = 0;
    int cached_rejected = 0;
    int plane_rejected = 0;
    int residual_rejected = 0;
};
MatchDiagnostics match_diagnostics;
navi_lio_sampling::Selection sampling_selection;
double refinement_processing_s = 0.0;
bool quality_numerical_failure = false;
string quality_restart_reason;
double latest_lidar_callback_age_s = navi_lio_quality::unavailable();
double latest_imu_processing_age_s = navi_lio_quality::unavailable();
double latest_corrected_imu_stamp_s = navi_lio_quality::unavailable();
double matched_lidar_queue_wait_s = navi_lio_quality::unavailable();

// The previous completed scope is published on the next quality message.
// Destruction covers normal completion and every early return.
struct ScopedWallDuration
{
    double& elapsed;
    const double started = omp_get_wtime();
    explicit ScopedWallDuration(double& value) : elapsed(value) {}
    ~ScopedWallDuration() { elapsed = omp_get_wtime() - started; }
};

void require_quality_restart(const char* reason)
{
    if (quality_restart_reason.empty()) quality_restart_reason = reason;
}

double quality_now()
{
    return quality_clock ? quality_clock->now().seconds() : navi_lio_quality::unavailable();
}

bool finite_lio_state(const state_ikfom& s)
{
    return s.pos.allFinite() && s.vel.allFinite() && s.bg.allFinite() &&
        s.ba.allFinite() && s.rot.coeffs().allFinite() &&
        s.offset_R_L_I.coeffs().allFinite() && s.offset_T_L_I.allFinite() &&
        s.grav.get_vect().allFinite();
}

navi_lio_recovery::Distance recovery_distance(const state_ikfom& a,
                                              const state_ikfom& b)
{
    const M3D relative = a.rot.toRotationMatrix().transpose() * b.rot.toRotationMatrix();
    const double cosine = std::max(-1.0, std::min(1.0, 0.5 * (relative.trace() - 1.0)));
    return {(a.pos - b.pos).norm(), std::acos(cosine)};
}

string json_number(double value)
{
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << value;
    return out.str();
}


void SigHandle(int sig)
{
    flg_exit = true;
    std::cout << "catch sig %d" << sig << std::endl;
    sig_buffer.notify_all();
    rclcpp::shutdown();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::UniquePtr msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double cur_time = get_time_sec(msg->header.stamp);
    latest_lidar_callback_age_s = quality_now() - cur_time;
    if (!quality_restart_reason.empty()) { mtx_buffer.unlock(); return; }
    if (!std::isfinite(cur_time) || cur_time <= 0.0)
    {
        require_quality_restart("invalid_lidar_timestamp_restart_required");
        mtx_buffer.unlock();
        return;
    }
    double preprocess_start_time = omp_get_wtime();
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
        time_buffer.clear();
        lidar_queue_enter_wall_buffer.clear();
        lidar_raw_count_buffer.clear();
        lidar_pushed = false;
        require_quality_restart("lidar_clock_rollback_restart_required");
        mtx_buffer.unlock();
        return;
    }
    if (is_first_lidar)
    {
        is_first_lidar = false;
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(cur_time);
    lidar_queue_enter_wall_buffer.push_back(omp_get_wtime());
    lidar_raw_count_buffer.push_back(uint64_t(msg->width) * msg->height);
    last_timestamp_lidar = cur_time;
    if (scan_count < MAXN) s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::UniquePtr msg) 
{
    mtx_buffer.lock();
    double cur_time = get_time_sec(msg->header.stamp);
    latest_lidar_callback_age_s = quality_now() - cur_time;
    if (!quality_restart_reason.empty()) { mtx_buffer.unlock(); return; }
    if (!std::isfinite(cur_time) || cur_time <= 0.0)
    {
        require_quality_restart("invalid_lidar_timestamp_restart_required");
        mtx_buffer.unlock();
        return;
    }
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (!is_first_lidar && cur_time < last_timestamp_lidar)
    {
        std::cerr << "lidar loop back, clear buffer" << std::endl;
        lidar_buffer.clear();
        time_buffer.clear();
        lidar_queue_enter_wall_buffer.clear();
        lidar_raw_count_buffer.clear();
        lidar_pushed = false;
        require_quality_restart("lidar_clock_rollback_restart_required");
        mtx_buffer.unlock();
        return;
    }
    if(is_first_lidar)
    {
        is_first_lidar = false;
    }
    last_timestamp_lidar = cur_time;
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    if (msg->point_num != msg->points.size())
    {
        require_quality_restart("invalid_lidar_point_count_restart_required");
        mtx_buffer.unlock();
        return;
    }
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    lidar_queue_enter_wall_buffer.push_back(omp_get_wtime());
    lidar_raw_count_buffer.push_back(msg->point_num);
    
    if (scan_count < MAXN) s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

// Called only by the mapping executor when draining the receiver inbox.
void process_imu_message(const sensor_msgs::msg::Imu::ConstSharedPtr& msg_in)
{
    publish_count ++;
    latest_imu_processing_age_s = quality_now() - get_time_sec(msg_in->header.stamp);
    if (!quality_restart_reason.empty()) return;
    const auto& a = msg_in->linear_acceleration;
    const auto& w = msg_in->angular_velocity;
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite(w.x) || !std::isfinite(w.y) || !std::isfinite(w.z))
    {
        require_quality_restart("nonfinite_imu_restart_required");
        return;
    }
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
    

    msg->header.stamp = get_ros_time(get_time_sec(msg_in->header.stamp) - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        get_ros_time(timediff_lidar_wrt_imu + get_time_sec(msg_in->header.stamp));
    }

    double timestamp = get_time_sec(msg->header.stamp);
    latest_corrected_imu_stamp_s = timestamp;

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        std::cerr << "imu loop back, restart required" << std::endl;
        imu_buffer.clear();
        lidar_buffer.clear();
        time_buffer.clear();
        lidar_queue_enter_wall_buffer.clear();
        lidar_raw_count_buffer.clear();
        lidar_pushed = false;
        require_quality_restart("imu_clock_rollback_restart_required");
        mtx_buffer.unlock();
        return;
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.size() != time_buffer.size() ||
        lidar_buffer.size() != lidar_queue_enter_wall_buffer.size() ||
        lidar_buffer.size() != lidar_raw_count_buffer.size())
    {
        lidar_buffer.clear();
        time_buffer.clear();
        lidar_queue_enter_wall_buffer.clear();
        lidar_raw_count_buffer.clear();
        lidar_pushed = false;
        require_quality_restart("lidar_queue_mismatch_restart_required");
        return false;
    }
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();
        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            std::cerr << "Too few input point cloud!\n";
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    meas.imu.clear();
    while (!imu_buffer.empty())
    {
        const double imu_time = get_time_sec(imu_buffer.front()->header.stamp);
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    matched_lidar_queue_wait_s = omp_get_wtime() - lidar_queue_enter_wall_buffer.front();
    lidar_queue_enter_wall_buffer.pop_front();
    matched_raw_input_points = lidar_raw_count_buffer.front();
    lidar_raw_count_buffer.pop_front();
    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI());
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::msg::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        // laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull->publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    /*
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
    */
}

void publish_frame_body(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = get_ros_time(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body->publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = get_ros_time(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect->publish(laserCloudFullRes3);
}

void publish_map(rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap,
                 double accepted_frame_stamp)
{
    PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
    int size = laserCloudFullRes->points.size();
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                            &laserCloudWorld->points[i]);
    }
    *pcl_wait_pub += *laserCloudWorld;

    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*pcl_wait_pub, laserCloudmsg);
    // The global lidar_end_time may already refer to a pending, unprocessed scan.
    laserCloudmsg.header.stamp = get_ros_time(accepted_frame_stamp);
    laserCloudmsg.header.frame_id = "camera_init";
    pubLaserCloudMap->publish(laserCloudmsg);

    // sensor_msgs::msg::PointCloud2 laserCloudMap;
    // pcl::toROSMsg(*featsFromMap, laserCloudMap);
    // laserCloudMap.header.stamp = get_ros_time(lidar_end_time);
    // laserCloudMap.header.frame_id = "camera_init";
    // pubLaserCloudMap->publish(laserCloudMap);
}

void save_to_pcd()
{
    pcl::PCDWriter pcd_writer;
    pcd_writer.writeBinary(map_file_path, *pcl_wait_pub);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped, std::unique_ptr<tf2_ros::TransformBroadcaster> & tf_br)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = get_ros_time(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        for (int j = 0; j < 6; ++j)
            odomAftMapped.pose.covariance[i*6 + j] = P(i, j);
    }

    pubOdomAftMapped->publish(odomAftMapped);
    geometry_msgs::msg::TransformStamped trans;
    trans.header.frame_id = "camera_init";
    trans.header.stamp = odomAftMapped.header.stamp;
    trans.child_frame_id = "body";
    trans.transform.translation.x = odomAftMapped.pose.pose.position.x;
    trans.transform.translation.y = odomAftMapped.pose.pose.position.y;
    trans.transform.translation.z = odomAftMapped.pose.pose.position.z;
    trans.transform.rotation.w = odomAftMapped.pose.pose.orientation.w;
    trans.transform.rotation.x = odomAftMapped.pose.pose.orientation.x;
    trans.transform.rotation.y = odomAftMapped.pose.pose.orientation.y;
    trans.transform.rotation.z = odomAftMapped.pose.pose.orientation.z;
    tf_br->sendTransform(trans);
}

void publish_path(rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = get_ros_time(lidar_end_time); // ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath->publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0;
    quality_metrics = navi_lio_quality::Metrics();
    quality_metrics.downsampled_points = feats_down_size;
    match_diagnostics = MatchDiagnostics();
    int nearest_searched = 0, nearest_rejected = 0, cached_rejected = 0;
    int plane_rejected = 0, residual_rejected = 0;

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for reduction(+:nearest_searched,nearest_rejected,cached_rejected,plane_rejected,residual_rejected)
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ++nearest_searched;
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) {
            if (ekfom_data.converge) ++nearest_rejected;
            else ++cached_rejected;
            continue;
        }

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
            else ++residual_rejected;
        }
        else ++plane_rejected;
    }

    match_diagnostics.evaluated = feats_down_size;
    match_diagnostics.nearest_searched = nearest_searched;
    match_diagnostics.nearest_rejected = nearest_rejected;
    match_diagnostics.cached_rejected = cached_rejected;
    match_diagnostics.plane_rejected = plane_rejected;
    match_diagnostics.residual_rejected = residual_rejected;
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->push_back(feats_down_body->points[i]);
            corr_normvect->push_back(normvec->points[i]);
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    quality_metrics.effective_points = effct_feat_num;
    quality_metrics.match_ratio = feats_down_size > 0 ?
        double(effct_feat_num) / feats_down_size : navi_lio_quality::unavailable();
    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        // Report once from the node after the bounded correction attempts, not
        // once for every failed EKF iteration. Per-frame details are in quality.
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    quality_metrics.mean_residual_m = res_mean_last;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);

    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
    }
    if (!ekfom_data.h_x.allFinite() || !ekfom_data.h.allFinite() ||
        !std::isfinite(res_mean_last))
    {
        quality_numerical_failure = true;
        ekfom_data.valid = false;
        return;
    }
    // Column-normalized 6DoF pose information. This is a geometry heuristic:
    // a straight, featureless tunnel can lack genuine longitudinal constraints.
    Eigen::Matrix<double, 6, 6> information =
        ekfom_data.h_x.leftCols(6).transpose() * ekfom_data.h_x.leftCols(6);
    if (!information.allFinite())
    {
        quality_numerical_failure = true;
        ekfom_data.valid = false;
        return;
    }
    Eigen::Matrix<double, 6, 1> scales;
    bool zero_column = false;
    for (int i = 0; i < 6; ++i)
    {
        scales(i) = std::sqrt(std::max(0.0, information(i, i)));
        if (scales(i) < 1e-12) zero_column = true;
    }
    quality_metrics.pose_information_ratio = 0.0;
    if (!zero_column)
    {
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                information(i, j) /= scales(i) * scales(j);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
        if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
        {
            quality_numerical_failure = true;
            ekfom_data.valid = false;
            return;
        }
        const double largest = solver.eigenvalues().maxCoeff();
        if (largest > 0.0)
            quality_metrics.pose_information_ratio = std::max(0.0,
                solver.eigenvalues().minCoeff()) / largest;
    }
    if (navi_lio_quality::rejection(quality_metrics, quality_thresholds))
        ekfom_data.valid = false;
    solve_time += omp_get_wtime() - solve_start_;
}

class LaserMappingNode : public rclcpp::Node
{
public:
    // Explicit start after construction avoids a callback seeing a partial node.
    void start_imu_receiver()
    {
        if (imu_receiver_thread_.joinable()) return;
        imu_receiver_stop_.store(false);
        imu_receiver_thread_ = std::thread([this]() {
            try
            {
                while (!imu_receiver_stop_.load() &&
                       rclcpp::ok(this->get_node_base_interface()->get_context()))
                {
                    // Finite wait also covers cancellation just before spin_once.
                    imu_executor_->spin_once(std::chrono::milliseconds(20));
                }
            }
            catch (...)
            {
                imu_ingress_.mark_receiver_failed();
            }
        });
    }

    void stop_imu_receiver()
    {
        imu_receiver_stop_.store(true);
        // A bounded spin_once ensures join even if cancellation races its start.
        if (imu_executor_) {
            try { imu_executor_->cancel(); } catch (...) {}
        }
        if (imu_receiver_thread_.joinable()) imu_receiver_thread_.join();
    }

    LaserMappingNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("laser_mapping", options)
    {
        quality_clock = this->get_clock();
        session_started_s_ = quality_clock->now().seconds();
        quality_thresholds.min_effective_points = this->declare_parameter<int>(
            "quality.min_effective_points", 20);
        quality_thresholds.min_match_ratio = this->declare_parameter<double>(
            "quality.min_match_ratio", 0.05);
        quality_thresholds.max_mean_residual_m = this->declare_parameter<double>(
            "quality.max_mean_residual_m", 0.15);
        quality_thresholds.min_pose_information_ratio = this->declare_parameter<double>(
            "quality.min_pose_information_ratio", 1e-4);
        quality_thresholds.validate();
        this->declare_parameter<bool>("publish.path_en", true);
        this->declare_parameter<bool>("publish.effect_map_en", false);
        this->declare_parameter<bool>("publish.map_en", false);
        this->declare_parameter<bool>("publish.scan_publish_en", true);
        this->declare_parameter<bool>("publish.dense_publish_en", true);
        this->declare_parameter<bool>("publish.scan_bodyframe_pub_en", true);
        this->declare_parameter<int>("max_iteration", 4);
        this->declare_parameter<string>("map_file_path", "");
        this->declare_parameter<string>("common.lid_topic", "/livox/lidar");
        this->declare_parameter<string>("common.imu_topic", "/livox/imu");
        this->declare_parameter<bool>("common.time_sync_en", false);
        this->declare_parameter<double>("common.time_offset_lidar_to_imu", 0.0);
        this->declare_parameter<double>("filter_size_corner", 0.5);
        this->declare_parameter<double>("filter_size_surf", 0.5);
        this->declare_parameter<double>("filter_size_map", 0.5);
        this->declare_parameter<double>("cube_side_length", 200.);
        this->declare_parameter<float>("mapping.det_range", 300.);
        this->declare_parameter<double>("mapping.fov_degree", 180.);
        this->declare_parameter<double>("mapping.gyr_cov", 0.1);
        this->declare_parameter<double>("mapping.acc_cov", 0.1);
        this->declare_parameter<double>("mapping.b_gyr_cov", 0.0001);
        this->declare_parameter<double>("mapping.b_acc_cov", 0.0001);
        this->declare_parameter<double>("preprocess.blind", 0.01);
        this->declare_parameter<int>("preprocess.lidar_type", AVIA);
        this->declare_parameter<int>("preprocess.scan_line", 16);
        this->declare_parameter<int>("preprocess.timestamp_unit", US);
        this->declare_parameter<int>("preprocess.scan_rate", 10);
        this->declare_parameter<int>("point_filter_num", 2);
        this->declare_parameter<bool>("feature_extract_enable", false);
        this->declare_parameter<bool>("runtime_pos_log_enable", false);
        this->declare_parameter<bool>("mapping.extrinsic_est_en", true);
        this->declare_parameter<bool>("pcd_save.pcd_save_en", false);
        this->declare_parameter<int>("pcd_save.interval", -1);
        this->declare_parameter<vector<double>>("mapping.extrinsic_T", vector<double>());
        this->declare_parameter<vector<double>>("mapping.extrinsic_R", vector<double>());

        this->get_parameter_or<bool>("publish.path_en", path_en, true);
        this->get_parameter_or<bool>("publish.effect_map_en", effect_pub_en, false);
        this->get_parameter_or<bool>("publish.map_en", map_pub_en, false);
        this->get_parameter_or<bool>("publish.scan_publish_en", scan_pub_en, true);
        this->get_parameter_or<bool>("publish.dense_publish_en", dense_pub_en, true);
        this->get_parameter_or<bool>("publish.scan_bodyframe_pub_en", scan_body_pub_en, true);
        this->get_parameter_or<int>("max_iteration", NUM_MAX_ITERATIONS, 4);
        this->get_parameter_or<string>("map_file_path", map_file_path, "");
        this->get_parameter_or<string>("common.lid_topic", lid_topic, "/livox/lidar");
        this->get_parameter_or<string>("common.imu_topic", imu_topic,"/livox/imu");
        this->get_parameter_or<bool>("common.time_sync_en", time_sync_en, false);
        this->get_parameter_or<double>("common.time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
        this->get_parameter_or<double>("filter_size_corner",filter_size_corner_min,0.5);
        this->get_parameter_or<double>("filter_size_surf",filter_size_surf_min,0.5);
        this->get_parameter_or<double>("filter_size_map",filter_size_map_min,0.5);
        this->get_parameter_or<double>("cube_side_length",cube_len,200.f);
        this->get_parameter_or<float>("mapping.det_range",DET_RANGE,300.f);
        this->get_parameter_or<double>("mapping.fov_degree",fov_deg,180.f);
        this->get_parameter_or<double>("mapping.gyr_cov",gyr_cov,0.1);
        this->get_parameter_or<double>("mapping.acc_cov",acc_cov,0.1);
        this->get_parameter_or<double>("mapping.b_gyr_cov",b_gyr_cov,0.0001);
        this->get_parameter_or<double>("mapping.b_acc_cov",b_acc_cov,0.0001);
        this->get_parameter_or<double>("preprocess.blind", p_pre->blind, 0.01);
        this->get_parameter_or<int>("preprocess.lidar_type", p_pre->lidar_type, AVIA);
        this->get_parameter_or<int>("preprocess.scan_line", p_pre->N_SCANS, 16);
        this->get_parameter_or<int>("preprocess.timestamp_unit", p_pre->time_unit, US);
        this->get_parameter_or<int>("preprocess.scan_rate", p_pre->SCAN_RATE, 10);
        this->get_parameter_or<int>("point_filter_num", p_pre->point_filter_num, 2);
        this->get_parameter_or<bool>("feature_extract_enable", p_pre->feature_enabled, false);
        this->get_parameter_or<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
        this->get_parameter_or<bool>("mapping.extrinsic_est_en", extrinsic_est_en, true);
        this->get_parameter_or<bool>("pcd_save.pcd_save_en", pcd_save_en, false);
        this->get_parameter_or<int>("pcd_save.interval", pcd_save_interval, -1);
        this->get_parameter_or<vector<double>>("mapping.extrinsic_T", extrinT, vector<double>());
        this->get_parameter_or<vector<double>>("mapping.extrinsic_R", extrinR, vector<double>());

        RCLCPP_INFO(this->get_logger(), "p_pre->lidar_type %d", p_pre->lidar_type);

        path.header.stamp = this->get_clock()->now();
        path.header.frame_id ="camera_init";

        // /*** variables definition ***/
        // int effect_feat_num = 0, frame_num = 0;
        // double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
        // bool flg_EKF_converged, EKF_stop_flg = 0;

        FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
        HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

        _featsArray.reset(new PointCloudXYZI());

        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));
        downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
        downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
        memset(point_selected_surf, true, sizeof(point_selected_surf));
        memset(res_last, -1000.0f, sizeof(res_last));

        Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
        Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
        p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
        p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
        p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
        p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
        p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));

        fill(epsi, epsi+23, 0.001);
        kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

        /*** debug record ***/
        // FILE *fp;
        string pos_log_dir = root_dir + "/Log/pos_log.txt";
        fp = fopen(pos_log_dir.c_str(),"w");

        // ofstream fout_pre, fout_out, fout_dbg;
        fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
        fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
        fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
        if (fout_pre && fout_out)
            cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
        else
            cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

        /*** ROS subscribe initialization ***/
        if (p_pre->lidar_type == AVIA)
        {
            sub_pcl_livox_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(
                lid_topic, 20, [this](livox_ros_driver2::msg::CustomMsg::UniquePtr msg) {
                    drain_imu_ingress();
                    livox_pcl_cbk(std::move(msg));
                });
        }
        else
        {
            sub_pcl_pc_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                lid_topic, rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::PointCloud2::UniquePtr msg) {
                    drain_imu_ingress();
                    standard_pcl_cbk(std::move(msg));
                });
        }
        imu_callback_group_ = this->create_callback_group(
            rclcpp::CallbackGroupType::MutuallyExclusive, false);
        rclcpp::SubscriptionOptions imu_options;
        imu_options.callback_group = imu_callback_group_;
        sub_imu_ = this->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile(),
            [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) {
                const double receipt_steady = imu_steady_now();
                const double receipt_ros = this->get_clock()->now().seconds();
                const double source = get_time_sec(msg->header.stamp);
                imu_ingress_.push(std::move(msg), source, receipt_ros, receipt_steady);
            }, imu_options);
        rclcpp::ExecutorOptions imu_executor_options;
        imu_executor_options.context = this->get_node_base_interface()->get_context();
        imu_executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>(imu_executor_options);
        imu_executor_->add_callback_group(imu_callback_group_, this->get_node_base_interface());
        pubLaserCloudFull_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 20);
        pubLaserCloudFull_body_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", 20);
        pubLaserCloudEffect_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 20);
        pubLaserCloudMap_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 20);
        pubOdomAftMapped_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", 20);
        pubPath_ = this->create_publisher<nav_msgs::msg::Path>("/path", 20);
        pubQuality_ = this->create_publisher<std_msgs::msg::String>(
            "/fast_lio/localization_status", rclcpp::QoS(1).reliable());
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        //------------------------------------------------------------------------------------------------------
        auto period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0 / 100.0));
        timer_ = rclcpp::create_timer(this, this->get_clock(), period_ms, std::bind(&LaserMappingNode::timer_callback, this));

        auto map_period_ms = std::chrono::milliseconds(static_cast<int64_t>(1000.0));
        map_pub_timer_ = rclcpp::create_timer(this, this->get_clock(), map_period_ms, std::bind(&LaserMappingNode::map_publish_callback, this));

        map_save_srv_ = this->create_service<std_srvs::srv::Trigger>("map_save", std::bind(&LaserMappingNode::map_save_callback, this, std::placeholders::_1, std::placeholders::_2));

        RCLCPP_INFO(this->get_logger(), "Node init finished.");
    }

    ~LaserMappingNode()
    {
        stop_imu_receiver();
        fout_out.close();
        fout_pre.close();
        if (fp) fclose(fp);
    }

private:
    static double imu_steady_now()
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void drain_imu_ingress()
    {
        // Swap under a short inbox lock; original timestamp/IMU validation and
        // buffer changes execute only here, on the existing mapping executor.
        auto batch = imu_ingress_.take_all();
        const auto state = imu_ingress_.snapshot();
        if (state.overflow) require_quality_restart("imu_ingress_overflow_restart_required");
        if (state.receiver_failed) require_quality_restart("imu_receiver_failed_restart_required");
        if (!quality_restart_reason.empty()) return;
        for (const auto& item : batch)
        {
            last_imu_ingress_wait_s_ = imu_steady_now() - item.receipt_steady_s;
            last_drained_imu_sequence_ = item.sequence;
            process_imu_message(item.message);
            if (!quality_restart_reason.empty()) break;
        }
    }

    static const string& process_session_id()
    {
        // Process identity is independent of ROS/sensor time and sequence.
        // A restarted estimator cannot masquerade as the previous map epoch.
        static const string id = []() {
            std::random_device random;
            std::ostringstream value;
            value << "fastlio-" << std::hex << std::setfill('0');
            for (int i = 0; i < 4; ++i)
                value << std::setw(8) << static_cast<uint32_t>(random());
            value << '-' << static_cast<uint64_t>(getpid()) << '-'
                  << std::chrono::steady_clock::now().time_since_epoch().count();
            return value.str();
        }();
        return id;
    }

    void publish_quality(bool valid, bool corrected, string reason, double processing_s)
    {
        const auto ingress = imu_ingress_.snapshot();
        if (ingress.overflow) require_quality_restart("imu_ingress_overflow_restart_required");
        if (ingress.receiver_failed) require_quality_restart("imu_receiver_failed_restart_required");
        if (!quality_restart_reason.empty())
        {
            valid = corrected = false;
            reason = quality_restart_reason;
        }
        last_quality_valid_ = valid;
        const double now = this->get_clock()->now().seconds();
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << "{\"schema\":\"fastlio-quality-v1\",\"sequence\":" << ++quality_sequence_
            << ",\"localization_session_id\":\"" << process_session_id() << "\""
            << ",\"session_started_s\":" << json_number(session_started_s_)
            << ",\"stamp_s\":" << json_number(now)
            << ",\"source_stamp_s\":" << json_number(frame_source_stamp_)
            << ",\"valid\":" << (valid ? "true" : "false")
            << ",\"corrected\":" << (corrected ? "true" : "false")
            << ",\"reason\":\"" << reason << "\""
            << ",\"global_frame\":\"camera_init\",\"body_frame\":\"body\""
            << ",\"effective_points\":" << (quality_metrics.effective_points < 0 ?
                "null" : std::to_string(quality_metrics.effective_points))
            << ",\"downsampled_points\":" << (quality_metrics.downsampled_points < 0 ?
                "null" : std::to_string(quality_metrics.downsampled_points))
            << ",\"match_ratio\":" << json_number(quality_metrics.match_ratio)
            << ",\"mean_residual_m\":" << json_number(quality_metrics.mean_residual_m)
            << ",\"pose_information_ratio\":" << json_number(quality_metrics.pose_information_ratio)
            << ",\"sampling_policy\":\"bounded-sparse-voxel-v1\""
            << ",\"sampling_reason\":\"" << sampling_selection.reason << "\""
            << ",\"configured_surf_leaf_m\":" << json_number(filter_size_surf_min)
            << ",\"used_surf_leaf_m\":" << json_number(sampling_selection.used_leaf_m)
            << ",\"proposed_surf_leaf_m\":" << json_number(sampling_selection.proposed_leaf_m)
            << ",\"coarse_downsampled_points\":" << sampling_selection.coarse_points
            << ",\"fine_downsampled_points\":" << sampling_selection.fine_points
            << ",\"selected_downsampled_points\":" << sampling_selection.selected_points
            << ",\"refinement_trigger_points\":" << sampling_selection.trigger_points
            << ",\"refinement_input_points\":" << sampling_selection.input_points
            << ",\"refinement_input_point_limit\":" << navi_lio_sampling::max_refinement_input_points
            << ",\"refinement_output_point_limit\":" << navi_lio_sampling::max_refined_points
            << ",\"refinement_attempted\":" << (sampling_selection.attempted ? "true" : "false")
            << ",\"refinement_selected\":" << (sampling_selection.refined ? "true" : "false")
            << ",\"refinement_processing_s\":" << json_number(refinement_processing_s)
            << ",\"configured_map_leaf_m\":" << json_number(filter_size_map_min)
            << ",\"configured_point_filter_num\":" << p_pre->point_filter_num
            << ",\"configured_blind_m\":" << json_number(p_pre->blind)
            << ",\"quality_min_effective_points\":" << quality_thresholds.min_effective_points
            << ",\"quality_min_match_ratio\":" << json_number(quality_thresholds.min_match_ratio)
            << ",\"quality_max_mean_residual_m\":" << json_number(quality_thresholds.max_mean_residual_m)
            << ",\"quality_min_pose_information_ratio\":" << json_number(quality_thresholds.min_pose_information_ratio)
            << ",\"estimate_frame\":\"camera_init\""
            << ",\"estimate_source_stamp_s\":" << json_number(state_estimate_source_stamp_s_)
            << ",\"estimate_accepted_for_output\":" << (valid ? "true" : "false")
            << ",\"estimated_position_xyz_m\":[" << json_number(state_point.pos(0)) << ","
                << json_number(state_point.pos(1)) << "," << json_number(state_point.pos(2)) << "]"
            << ",\"estimated_velocity_xyz_mps\":[" << json_number(state_point.vel(0)) << ","
                << json_number(state_point.vel(1)) << "," << json_number(state_point.vel(2)) << "]"
            << ",\"recovery_policy\":\"bounded-anchor-reacquisition-v1\""
            << ",\"recovery_phase\":\"" << recovery_.phase() << "\""
            << ",\"recovery_good_frames\":" << recovery_.good_frames()
            << ",\"recovery_retry_count\":" << recovery_.retry_count()
            << ",\"recovery_trigger_reason\":\"" << recovery_trigger_reason_ << "\""
            << ",\"recovery_trigger_effective_points\":" << recovery_trigger_effective_points_
            << ",\"recovery_trigger_nearest_rejected_points\":" << recovery_trigger_diagnostics_.nearest_rejected
            << ",\"recovery_trigger_plane_rejected_points\":" << recovery_trigger_diagnostics_.plane_rejected
            << ",\"recovery_trigger_residual_rejected_points\":" << recovery_trigger_diagnostics_.residual_rejected
            << ",\"correction_loss_s\":" << json_number(recovery_.loss_s(now))
            << ",\"last_published_good_source_stamp_s\":" << json_number(last_accepted_frame_stamp_)
            << ",\"match_diagnostics_basis\":\"last_attempt_last_iteration\""
            << ",\"raw_input_points\":" << matched_raw_input_points
            << ",\"preprocessed_points\":" << (Measures.lidar ? Measures.lidar->size() : 0)
            << ",\"deskewed_points\":" << (feats_undistort ? feats_undistort->size() : 0)
            << ",\"match_evaluated_points\":" << match_diagnostics.evaluated
            << ",\"nearest_searched_points\":" << match_diagnostics.nearest_searched
            << ",\"nearest_rejected_points\":" << match_diagnostics.nearest_rejected
            << ",\"cached_rejected_points\":" << match_diagnostics.cached_rejected
            << ",\"plane_rejected_points\":" << match_diagnostics.plane_rejected
            << ",\"residual_rejected_points\":" << match_diagnostics.residual_rejected
            << ",\"lidar_callback_age_s\":" << json_number(latest_lidar_callback_age_s)
            << ",\"imu_callback_age_s\":" << json_number(ingress.last_receipt_ros_s - ingress.last_source_stamp_s)
            << ",\"imu_receive_policy\":\"dedicated-executor-inbox-v1\""
            << ",\"imu_receive_count\":" << ingress.received
            << ",\"imu_raw_source_stamp_s\":" << json_number(ingress.last_source_stamp_s)
            << ",\"imu_receive_stamp_s\":" << json_number(ingress.last_receipt_ros_s)
            << ",\"imu_receive_silence_s\":" << json_number(imu_steady_now() - ingress.last_receipt_steady_s)
            << ",\"imu_ingress_pending\":" << ingress.pending
            << ",\"imu_ingress_wait_s\":" << json_number(last_imu_ingress_wait_s_)
            << ",\"imu_drained_sequence\":" << last_drained_imu_sequence_
            << ",\"imu_processing_age_s\":" << json_number(latest_imu_processing_age_s)
            << ",\"imu_corrected_source_stamp_s\":" << json_number(latest_corrected_imu_stamp_s)
            << ",\"imu_ingress_overflow\":" << (ingress.overflow ? "true" : "false")
            << ",\"imu_receiver_failed\":" << (ingress.receiver_failed ? "true" : "false")
            << ",\"callback_age_is_latest\":true"
            << ",\"frame_age_s\":" << json_number(now - frame_source_stamp_)
            << ",\"processing_s\":" << json_number(processing_s)
            << ",\"processing_stage\":\"before_quality_publication\""
            << ",\"current_frame_before_quality_s\":" << json_number(processing_s)
            << ",\"matched_lidar_queue_wait_s\":" << json_number(matched_lidar_queue_wait_s)
            << ",\"previous_timer_total_s\":" << json_number(previous_timer_total_s_)
            << ",\"previous_frame_total_s\":" << json_number(previous_frame_total_s_)
            << ",\"previous_frame_source_stamp_s\":" << json_number(previous_frame_source_stamp_s_)
            << ",\"previous_map_publish_total_s\":" << json_number(previous_map_publish_total_s_)
            << ",\"previous_map_publish_source_stamp_s\":" << json_number(last_map_frame_stamp_)
            << ",\"lidar_queue_depth\":" << lidar_buffer.size()
            << ",\"imu_queue_depth\":" << imu_buffer.size()
            << ",\"restart_required\":" << (quality_restart_reason.empty() ? "false" : "true")
            << "}";
        std_msgs::msg::String msg;
        msg.data = out.str();
        pubQuality_->publish(msg);
    }

    void timer_callback()
    {
        ScopedWallDuration timer_duration(previous_timer_total_s_);
        drain_imu_ingress();
        const double clock_now = this->get_clock()->now().seconds();
        if (std::isfinite(last_clock_s_) && clock_now < last_clock_s_)
            require_quality_restart("ros_clock_rollback_restart_required");
        last_clock_s_ = clock_now;
        // Check even when no new LiDAR/IMU group arrives. An unsupported state
        // must not be propagated indefinitely while the robot is waiting.
        if (recovery_.expired(clock_now, omp_get_wtime()))
            require_quality_restart("lidar_reacquisition_failed_restart_required");
        if (!quality_restart_reason.empty())
        {
            if (omp_get_wtime() - last_restart_log_wall_ >= 2.0) {
                last_restart_log_wall_ = omp_get_wtime();
                RCLCPP_ERROR(this->get_logger(),
                    "Localization stopped: %s; recovery=%s. No odometry/map update; a new localization session is required.",
                    quality_restart_reason.c_str(), recovery_.phase());
            }
            // Invalid heartbeat retains the failed frame stamp; never retimestamp a pose.
            if (omp_get_wtime() - last_restart_report_wall_ >= 0.2)
            {
                last_restart_report_wall_ = omp_get_wtime();
                publish_quality(false, false, quality_restart_reason, 0.0);
            }
            return;
        }
        if(sync_packages(Measures))
        {
            ScopedWallDuration frame_duration(previous_frame_total_s_);
            // Update identity at scope exit, alongside the completed duration.
            struct CompletedFrameStamp {
                double& previous;
                const double current;
                ~CompletedFrameStamp() { previous = current; }
            } completed_frame{previous_frame_source_stamp_s_, Measures.lidar_end_time};
            const double frame_start_wall = omp_get_wtime();
            quality_metrics = navi_lio_quality::Metrics();
            match_diagnostics = MatchDiagnostics();
            sampling_selection = navi_lio_sampling::Selection();
            refinement_processing_s = 0.0;
            quality_numerical_failure = false;
            frame_source_stamp_ = Measures.lidar_end_time;
            auto begin_recovery = [&](const string& reason, bool break_confirmation) {
                if (!recovery_.active() && !recovery_.exhausted() && recovery_.anchored()) {
                    recovery_trigger_reason_ = reason;
                    recovery_trigger_effective_points_ = quality_metrics.effective_points;
                    recovery_trigger_diagnostics_ = match_diagnostics;
                }
                // A failed first attempt followed by a supported alternate seed
                // is still one good frame; only FINAL frame failure breaks the
                // consecutive confirmation run.
                if (break_confirmation || !recovery_.active())
                    recovery_.failed(quality_now(), omp_get_wtime());
            };
            auto reject_frame = [&](const string& reason, bool corrected = false) {
                if (quality_restart_reason.empty()) {
                    begin_recovery(reason, true);
                    if (recovery_.exhausted())
                        require_quality_restart("lidar_reacquisition_failed_restart_required");
                }
                if (quality_metrics.effective_points == 0 &&
                    omp_get_wtime() - last_no_effective_report_wall_ >= 1.0) {
                    last_no_effective_report_wall_ = omp_get_wtime();
                    RCLCPP_WARN(this->get_logger(),
                        "No Effective Points! recovery=%s; raw=%llu downsampled=%d nearest_rejected=%d plane_rejected=%d residual_rejected=%d",
                        recovery_.phase(), static_cast<unsigned long long>(matched_raw_input_points),
                        quality_metrics.downsampled_points, match_diagnostics.nearest_rejected,
                        match_diagnostics.plane_rejected, match_diagnostics.residual_rejected);
                }
                publish_quality(false, corrected, reason, omp_get_wtime() - frame_start_wall);
            };
            if (!std::isfinite(frame_source_stamp_) || frame_source_stamp_ <= 0.0 ||
                frame_source_stamp_ < Measures.lidar_beg_time ||
                (std::isfinite(last_frame_end_s_) && frame_source_stamp_ <= last_frame_end_s_))
            {
                require_quality_restart("frame_timestamp_invalid_restart_required");
                reject_frame(quality_restart_reason);
                return;
            }
            last_frame_end_s_ = frame_source_stamp_;
            if (recovery_.active() &&
                (!recovery_.fresh(frame_source_stamp_, clock_now) ||
                 recovery_.expired(clock_now, omp_get_wtime()))) {
                if (recovery_.exhausted())
                    require_quality_restart("lidar_reacquisition_failed_restart_required");
                reject_frame("reacquisition_frame_stale_or_future");
                return;
            }
            if (Measures.imu.empty())
            {
                feats_undistort->clear();
                reject_frame("missing_imu_group");
                return;
            }
            for (const auto& point : Measures.lidar->points)
            {
                if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                    !std::isfinite(point.z) || !std::isfinite(point.curvature) || point.curvature < 0.0)
                {
                    require_quality_restart("nonfinite_lidar_input_restart_required");
                    reject_frame(quality_restart_reason);
                    return;
                }
            }
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                reject_frame("initializing_first_frame");
                return;
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            const bool imu_was_initializing = p_imu->initializing();
            feats_undistort->clear();
            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            if (!p_imu->interval_rejected())
                state_estimate_source_stamp_s_ = frame_source_stamp_;
            if (!finite_lio_state(state_point) || !kf.get_P().allFinite())
            {
                require_quality_restart("nonfinite_prediction_restart_required");
                reject_frame(quality_restart_reason);
                return;
            }
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (!feats_undistort || feats_undistort->empty())
            {
                reject_frame(imu_was_initializing ? "initializing_imu" :
                    (p_imu->interval_rejected() ? "imu_interval_not_covered" : "empty_processed_cloud"));
                return;
            }
            for (const auto& point : feats_undistort->points)
            {
                if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
                {
                    require_quality_restart("nonfinite_deskew_restart_required");
                    reject_frame(quality_restart_reason);
                    return;
                }
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            // Delay map trimming until this frame passes localization quality.

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            sampling_selection = navi_lio_sampling::Selection(filter_size_surf_min,
                feats_down_body->size(), quality_thresholds.min_effective_points,
                feats_undistort->size());
            if (sampling_selection.requested)
            {
                // One optional spatial refinement of THIS SAME deskewed scan.
                // The configured global voxel filter and the map filter remain
                // unchanged, so the next scan always starts with normal coarse
                // sampling. Never duplicate points or truncate the field of view.
                const double refinement_started = omp_get_wtime();
                pcl::VoxelGrid<PointType> finer_filter;
                const float leaf = static_cast<float>(sampling_selection.proposed_leaf_m);
                finer_filter.setLeafSize(leaf, leaf, leaf);
                finer_filter.setInputCloud(feats_undistort);
                PointCloudXYZI::Ptr finer_cloud(new PointCloudXYZI());
                finer_filter.filter(*finer_cloud);
                refinement_processing_s = omp_get_wtime() - refinement_started;
                if (sampling_selection.consider(finer_cloud->size()))
                    feats_down_body.swap(finer_cloud);
            }
            t1 = omp_get_wtime();
            if (feats_down_body->points.size() > sizeof(point_selected_surf) / sizeof(point_selected_surf[0]))
            {
                require_quality_restart("point_capacity_exceeded_restart_required");
                reject_frame(quality_restart_reason);
                return;
            }
            feats_down_size = static_cast<int>(feats_down_body->points.size());
            quality_metrics.downsampled_points = feats_down_size;
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                RCLCPP_INFO(this->get_logger(), "Initialize the map kdtree");
                if(feats_down_size >= quality_thresholds.min_effective_points && feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                    reject_frame("initializing_map_seed");
                }
                else reject_frame("initializing_insufficient_seed_points");
                return;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                reject_frame("insufficient_downsampled_points");
                return;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            if (runtime_pos_log) fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            bool filter_numerical_failure = false;
            // Snapshot the CURRENT prediction, after this frame's normal IMU
            // propagation/deskew. A failed alternate seed restores this pair;
            // IMU history and source timestamps are never rewound.
            const state_ikfom predicted_state = kf.get_x();
            const auto predicted_covariance = kf.get_P();
            auto restore_prediction = [&]() {
                // IKFoM setters use non-const reference parameters. Pass copies
                // so the immutable transaction snapshot cannot be modified.
                auto restored_state = predicted_state;
                auto restored_covariance = predicted_covariance;
                kf.change_x(restored_state);
                kf.change_P(restored_covariance);
                state_point = predicted_state;
                pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            };
            bool corrected = kf.update_iterated_dyn_share_modified(
                LASER_POINT_COV, solve_H_time, &filter_numerical_failure);
            state_point = kf.get_x();
            if (filter_numerical_failure || quality_numerical_failure ||
                !finite_lio_state(state_point) || !kf.get_P().allFinite())
            {
                restore_prediction();
                require_quality_restart("nonfinite_correction_restart_required");
                reject_frame(quality_restart_reason);
                return;
            }
            const char* quality_rejection = navi_lio_quality::rejection(quality_metrics, quality_thresholds);
            if ((!corrected || quality_rejection) && recovery_.anchored())
            {
                begin_recovery(quality_rejection ? quality_rejection : "correction_not_completed", false);
                restore_prediction();
                if (recovery_.may_retry(frame_source_stamp_, quality_now(), omp_get_wtime(),
                                        recovery_distance(predicted_state, last_good_state_)))
                {
                    // Only the position/orientation INITIAL GUESS comes from
                    // the last published good frame. Velocity, biases, gravity,
                    // extrinsics and IMU time history remain this frame's state.
                    state_ikfom trial = navi_lio_recovery::anchor_pose_seed(
                        predicted_state, last_good_state_);
                    // state_ikfom tangent layout: pos[0:3], rot[3:6]. Adding
                    // positive diagonal uncertainty preserves PSD; do not shrink
                    // P or reset cross-covariances to manufacture confidence.
                    auto trial_covariance = navi_lio_recovery::retry_covariance(predicted_covariance);
                    kf.change_x(trial);
                    kf.change_P(trial_covariance);
                    recovery_.note_retry();
                    quality_numerical_failure = false;
                    filter_numerical_failure = false;
                    corrected = kf.update_iterated_dyn_share_modified(
                        LASER_POINT_COV, solve_H_time, &filter_numerical_failure);
                    state_point = kf.get_x();
                    if (filter_numerical_failure || quality_numerical_failure ||
                        !finite_lio_state(state_point) || !kf.get_P().allFinite()) {
                        restore_prediction();
                        require_quality_restart("nonfinite_reacquisition_restart_required");
                        reject_frame(quality_restart_reason);
                        return;
                    }
                    quality_rejection = navi_lio_quality::rejection(quality_metrics, quality_thresholds);
                }
            }
            if (!corrected || quality_rejection)
            {
                restore_prediction();
                reject_frame(quality_rejection ? quality_rejection : "correction_not_completed", corrected);
                return;
            }
            if (recovery_.active())
            {
                const state_ikfom& previous = recovery_.good_frames() ?
                    previous_supported_state_ : last_good_state_;
                const auto result = recovery_.supported(frame_source_stamp_, quality_now(),
                    omp_get_wtime(), recovery_distance(state_point, last_good_state_),
                    recovery_distance(state_point, previous),
                    recovery_distance(state_point, predicted_state));
                if (result == navi_lio_recovery::Result::rejected) {
                    restore_prediction();
                    reject_frame("reacquisition_candidate_not_continuous");
                    return;
                }
                previous_supported_state_ = state_point;
                if (result == navi_lio_recovery::Result::warming) {
                    // Keep the supported current candidate for the next normal
                    // IMU interval, but withhold odometry/TF/cloud/map mutation
                    // until three consecutive fresh frames agree in this session.
                    publish_quality(false, true, "reacquisition_confirming",
                                    omp_get_wtime() - frame_start_wall);
                    return;
                }
            }
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            // Only a fully corrected, finite, geometrically supported frame leaves
            // this node as odometry/TF/cloud, or modifies the accumulated map.
            publish_quality(true, true, "tracking", omp_get_wtime() - frame_start_wall);
            if (!last_quality_valid_ || !quality_restart_reason.empty()) return;
            last_accepted_frame_stamp_ = frame_source_stamp_;
            last_good_state_ = state_point;
            recovery_.accepted(frame_source_stamp_);
            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped_, tf_broadcaster_);

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            lasermap_fov_segment();
            map_incremental();
            t5 = omp_get_wtime();
            
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath_);
            if (scan_pub_en)      publish_frame_world(pubLaserCloudFull_);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body_);
            if (effect_pub_en) publish_effect_world(pubLaserCloudEffect_);

            /*** Debug variables ***/
            if (runtime_pos_log && time_log_counter < MAXN)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                if (fp) dump_lio_state_to_log(fp);
            }
        }
    }

    void map_publish_callback()
    {
        if (map_pub_en && last_quality_valid_ && quality_restart_reason.empty() &&
            std::isfinite(last_accepted_frame_stamp_) &&
            (!std::isfinite(last_map_frame_stamp_) || last_map_frame_stamp_ < last_accepted_frame_stamp_))
        {
            // Append/publish each accepted snapshot at most once. Do not reuse the
            // latest global end time or append the same cloud while input stalls.
            ScopedWallDuration map_duration(previous_map_publish_total_s_);
            publish_map(pubLaserCloudMap_, last_accepted_frame_stamp_);
            last_map_frame_stamp_ = last_accepted_frame_stamp_;
        }
    }

    void map_save_callback(std_srvs::srv::Trigger::Request::ConstSharedPtr req, std_srvs::srv::Trigger::Response::SharedPtr res)
    {
        RCLCPP_INFO(this->get_logger(), "Saving map to %s...", map_file_path.c_str());
        if (pcd_save_en)
        {
            save_to_pcd();
            res->success = true;
            res->message = "Map saved.";
        }
        else
        {
            res->success = false;
            res->message = "Map save disabled.";
        }
    }

private:
    navi_lio_recovery::Policy recovery_;
    state_ikfom last_good_state_;
    state_ikfom previous_supported_state_;
    double last_no_effective_report_wall_ = -1.0;
    double state_estimate_source_stamp_s_ = navi_lio_quality::unavailable();
    double last_restart_log_wall_ = -1.0;
    string recovery_trigger_reason_;
    int recovery_trigger_effective_points_ = -1;
    MatchDiagnostics recovery_trigger_diagnostics_;
    navi_imu_ingress::Buffer<sensor_msgs::msg::Imu::ConstSharedPtr> imu_ingress_{2000};
    rclcpp::CallbackGroup::SharedPtr imu_callback_group_;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> imu_executor_;
    std::atomic<bool> imu_receiver_stop_{false};
    std::thread imu_receiver_thread_;
    double last_imu_ingress_wait_s_ = navi_lio_quality::unavailable();
    uint64_t last_drained_imu_sequence_ = 0;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFull_body_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pubQuality_;
    uint64_t quality_sequence_ = 0;
    double session_started_s_ = 0.0;
    double previous_timer_total_s_ = navi_lio_quality::unavailable();
    double previous_frame_total_s_ = navi_lio_quality::unavailable();
    double previous_frame_source_stamp_s_ = navi_lio_quality::unavailable();
    double previous_map_publish_total_s_ = navi_lio_quality::unavailable();
    double frame_source_stamp_ = navi_lio_quality::unavailable();
    double last_frame_end_s_ = navi_lio_quality::unavailable();
    double last_accepted_frame_stamp_ = navi_lio_quality::unavailable();
    double last_map_frame_stamp_ = navi_lio_quality::unavailable();
    double last_clock_s_ = navi_lio_quality::unavailable();
    double last_restart_report_wall_ = -1.0;
    bool last_quality_valid_ = false;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_pc_;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_pcl_livox_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr map_pub_timer_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr map_save_srv_;

    bool effect_pub_en = false, map_pub_en = false;
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    double epsi[23] = {0.001};

    FILE *fp;
    ofstream fout_pre, fout_out, fout_dbg;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    signal(SIGINT, SigHandle);

    auto mapping_node = std::make_shared<LaserMappingNode>();
    mapping_node->start_imu_receiver();
    rclcpp::spin(mapping_node);
    mapping_node->stop_imu_receiver();
    mapping_node.reset();

    if (rclcpp::ok())
        rclcpp::shutdown();
    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
