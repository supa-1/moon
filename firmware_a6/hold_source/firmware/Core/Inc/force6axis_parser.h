/*------------------------------------------------------------------------------------
 * 六轴力传感器CAN2驱动 - ID: 0x1
 * 文件: force6axis_parser.h (修正版)
 *------------------------------------------------------------------------------------*/
#ifndef __FORCE6AXIS_PARSER_H
#define __FORCE6AXIS_PARSER_H

#include "main.h"  // HAL库主头文件

// 传感器配置
#define FORCE_SENSOR_CAN       &hcan2           // 使用CAN2句柄
#define FORCE_SENSOR_ID        0x001           // 传感器CAN ID



// 数据结构
typedef struct {
    // 原始12位数据
    uint16_t rawFx;
    uint16_t rawFy;
    uint16_t rawFz;
    uint16_t rawTx;
    uint16_t rawTy;
    uint16_t rawTz;
    
    // 转换后的物理量
    float Fx;   // 力 X (N)
    float Fy;   // 力 Y (N)
    float Fz;   // 力 Z (N)
    float Tx;   // 扭矩 X (Nm)
    float Ty;   // 扭矩 Y (Nm)
    float Tz;   // 扭矩 Z (Nm)
} Force6AxisData;

// 函数声明 - 修改为带参数的版本
void ForceSensor_Init(CAN_HandleTypeDef* hcan);                    // ← 添加参数
uint8_t ForceSensor_ProcessRxMessage(CAN_HandleTypeDef* hcan, 
                                      CAN_RxHeaderTypeDef* rxHeader, 
                                      uint8_t* rxData);
uint8_t ForceSensor_GetData(Force6AxisData* data);
uint8_t ForceSensor_GetDataBlocking(Force6AxisData* data, uint32_t timeout);
void ForceSensor_RequestData(CAN_HandleTypeDef* hcan);             // ← 添加参数
float ForceSensor_GetForceMagnitude(Force6AxisData* data);
float ForceSensor_GetTorqueMagnitude(Force6AxisData* data);

#endif