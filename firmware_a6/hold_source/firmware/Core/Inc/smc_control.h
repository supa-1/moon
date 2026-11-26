#ifndef SMC_CONTROL_H
#define SMC_CONTROL_H

#include <stdio.h>
#include <math.h>
#include <stdlib.h>

// 轮式倒立摆系统参数
#define G 9.81  // 重力加速度
#define EPSILON 0.1  // 饱和函数参数

// 滑模控制参数
#define C1 7
#define C2 0.5
#define K1 7
#define K2 0.5

// 结构体定义动力学函数
typedef struct {
    double (*f1)(double, double, double, double, double);
    double (*f2)(double, double, double, double, double);
    double (*g1)(double, double, double, double, double);
    double (*g2)(double, double, double, double, double);
} Dynamics;

// 函数声明
double sat(double s, double epsilon);
double sign(double x);
void STSMC(double q[2], double dq[2], double q_d[2], double dq_d[2], double l,Dynamics dyn,double* u);
void SMC(double q[2], double dq[2], double q_d[2], double dq_d[2], double l, Dynamics dyn, double* u);
void hodob(double x[2], double x_d[2], double Ts, double* d1_hat, double* d1_dot_hat, double* d2_hat, double* d2_dot_hat);

// 示例：动力学函数（用户应填充实际动力学计算）
double f1(double theta, double dtheta, double phi, double dphi, double l);
double f2(double theta, double dtheta, double phi, double dphi, double l);
double g1(double theta, double dtheta, double phi, double dphi, double l);
double g2(double theta, double dtheta, double phi, double dphi, double l);

#endif // SMC_CONTROL_H
