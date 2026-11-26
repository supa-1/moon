#include "smc_control.h"
#include <math.h>

// 轮式倒立摆系统参数
#define M_W 6  // 轮子质量 (kg)
#define M_P 18  // 摆杆质量 (kg)
#define R 0.09   // 轮子半径 (m)
#define G 9.81   // 重力加速度 (m/s^2)

// 计算惯性矩
#define I_W (0.5 * M_W * R * R)

// 饱和函数
double sat(double s, double epsilon) {
    return fmax(fmin(s / epsilon, 1.0), -1.0);
}
// ??????
double sign(double x) {
    if (x > 0.0) return 1.0;
    else if (x < 0.0) return -1.0;
    else return 0.0;
}
// 滑模控制函数
void SMC(double q[2], double dq[2], double q_d[2], double dq_d[2], double l, Dynamics dyn, double* u) {
    // 状态变量
    double theta = q[0];
    double phi = q[1];
    double dtheta = dq[0];
    double dphi = dq[1];

    // 期望状态
    double theta_d = q_d[0];
    double phi_d = q_d[1];
    double dtheta_d = dq_d[0];
    double dphi_d = dq_d[1];

    // 计算误差
    double e1 = theta - theta_d;
    double e2 = dtheta - dtheta_d;
    double e3 = phi - phi_d;
    double e4 = dphi - dphi_d;
    //printf("e1:%f e2:%f e3:%f e4:%f", e1,e2,e3,e4);
    
    // 滑模面
    double s1 = C1 * e1 + e2;
    double s2 = C2 * e3 + e4;
    //printf("s1:%f s2:%f", s1,s2);
    
    // 计算动力学项
    double f1_val = dyn.f1(theta, dtheta, phi, dphi, l);
    double f2_val = dyn.f2(theta, dtheta, phi, dphi, l);
    double g1_val = dyn.g1(theta, dtheta, phi, dphi, l);
    double g2_val = dyn.g2(theta, dtheta, phi, dphi, l);
    //printf("f1_val:%f f2_val:%f g1_val:%f g2_val:%f", f1_val, f2_val, g1_val, g2_val);
    
    // 计算控制输入
    *u = -((f1_val / g1_val) + (f2_val / g2_val)) - K1 * sat(s1, EPSILON) - K2 * sat(s2, EPSILON);
}
void STSMC(double q[2], double dq[2], double q_d[2], double dq_d[2], double l,Dynamics dyn,double* u)
{

    // ??????
    const double c1[2] = {5.0, 1.0};       // ?????:???? s1 = 5*e1+e2, s2 = 10*e3+e4
    const double alpha[2] = {400.0, 1};    // alpha ??
    double beta[2] = {2.0 * sqrt(alpha[0]), 2.0 * sqrt(alpha[1])};  // beta = 2*sqrt(alpha)

    // persistent ??,?? u_I ?????
    static double u_I[2] = {0.0, 0.0};

    // ????
    double theta  = q[0];
    double phi    = q[1];
    double dtheta = dq[0];
    double dphi   = dq[1];

    // ????
    double theta_d  = q_d[0];
    double phi_d    = q_d[1];
    double dtheta_d = dq_d[0];
    double dphi_d   = dq_d[1];

    // ????
    double e1 = theta  - theta_d;
    double e2 = dtheta - dtheta_d;
    double e3 = phi    - phi_d;
    double e4 = dphi   - dphi_d;

    // ???(????:s1 = 5*e1+e2, s2 = 10*e3+e4)
    double s[2];
    s[0] = c1[0] * e1 + e2;
    s[1] = c1[1] * e3 + e4;

    // ??????
    double f1_val = f1(theta, dtheta, phi, dphi, l);
    double f2_val = f2(theta, dtheta, phi, dphi, l);
    double g1_val = g1(theta, dtheta, phi, dphi, l);
    double g2_val = g2(theta, dtheta, phi, dphi, l);

    // ?? u_I ???:dot_u = -beta .* sign(s)
    double dot_u[2];
    dot_u[0] = - beta[0] * sign(s[0]);
    dot_u[1] = - beta[1] * sign(s[1]);

    // ???? u_I,????? 0.032
    u_I[0] += dot_u[0] * 0.032;
    u_I[1] += dot_u[1] * 0.032;

    // ?????????? X
    // X(1) = -alpha(1)*sqrt(|s1|)*sign(s1) + u_I(1) - f1_val - c1(1)*e2
    // X(2) = -alpha(2)*sqrt(|s2|)*sign(s2) + u_I(2) - f2_val - c1(2)*e4
    double X[2];
    X[0] = - alpha[0] * sqrt(fabs(s[0])) * sign(s[0]) + u_I[0] - f1_val - c1[0] * e2;
    X[1] = - alpha[1] * sqrt(fabs(s[1])) * sign(s[1]) + u_I[1] - f2_val - c1[1] * e4;

    // ??????:
    // u = pinv([g1_val; g2_val]) * [X(1); X(2)]
    // ?? 2x1 ?? g = [g1; g2],???? g'/(g1^2+g2^2)
    double denom = g1_val * g1_val + g2_val * g2_val;
    if (fabs(denom) < 1e-6) {
        denom = 1e-6;  // ??? 0
    }
    *u = (g1_val * X[0] + g2_val * X[1]) / denom;
}
// 观测器（HODOB）
void hodob(double x[2], double x_d[2], double Ts, double* d1_hat, double* d1_dot_hat, double* d2_hat, double* d2_dot_hat) {
    static double x1_prev = 0, x2_prev = 0, x1_d_prev = 0, x2_d_prev = 0;
    static double d1_hat_prev = 0, d1_dot_hat_prev = 0, d2_hat_prev = 0, d2_dot_hat_prev = 0;

    // 观测器增益
    double L1 = 10, L2 = 5, L3 = 10, L4 = 5;

    // 计算一阶导数（近似 dx1 和 dx2）
    double dx1 = (x[0] - x1_prev) / Ts;
    double dx2 = (x[1] - x2_prev) / Ts;
    double dx1_d = (x_d[0] - x1_d_prev) / Ts;
    double dx2_d = (x_d[1] - x2_d_prev) / Ts;

    // 计算误差
    double e1 = x[0] - x_d[0];
    double e2 = dx1 - dx1_d;
    double e3 = x[1] - x_d[1];
    double e4 = dx2 - dx2_d;

    // 计算扰动估计值
    *d1_hat = (1 - Ts * L1) * d1_hat_prev - L1 * e1 * Ts;
    *d1_dot_hat = (1 - Ts * L2) * d1_dot_hat_prev - L2 * e2 * Ts;
    *d2_hat = (1 - Ts * L3) * d2_hat_prev - L3 * e3 * Ts;
    *d2_dot_hat = (1 - Ts * L4) * d2_dot_hat_prev - L4 * e4 * Ts;

    // 更新存储值
    x1_prev = x[0];
    x2_prev = x[1];
    x1_d_prev = x_d[0];
    x2_d_prev = x_d[1];
    d1_hat_prev = *d1_hat;
    d1_dot_hat_prev = *d1_dot_hat;
    d2_hat_prev = *d2_hat;
    d2_dot_hat_prev = *d2_dot_hat;

}

// 计算动力学方程
double f1(double theta, double dtheta, double phi, double dphi, double l) {
    double f1_val;
    f1_val = M_P * (4 * (dtheta*dtheta)*l*sin(theta)-2 * G * cos(theta) * sin(theta))/(2 * R * (-M_P * cos(theta) * cos(theta) + 2 * M_P + 3 * M_W));
    return f1_val;
}

double f2(double theta, double dtheta, double phi, double dphi, double l) {
    double f2_val;
    f2_val = (-2 * l * M_P * cos(theta) * sin(theta) * dtheta * dtheta
        + 2 * G * M_P * sin(theta) + 3 * G * M_W * sin(theta))
        / (2 * l * (-M_P * cos(theta) * cos(theta) + 2 * M_P + 3 * M_W));
    return f2_val;
}

double g1(double theta, double dtheta, double phi, double dphi, double l) {
    double g1_val;
    g1_val = 2 / (R * R * R * (M_P * sin(theta) * sin(theta) + M_P + 3 * M_W));
    return g1_val;
}

double g2(double theta, double dtheta, double phi, double dphi, double l) {
    double g2_val;
    g2_val = (-cos(theta)) / (l * R * R * (-M_P * cos(theta) * cos(theta) + 2 * M_P + 3 * M_W));
    return g2_val;
}

