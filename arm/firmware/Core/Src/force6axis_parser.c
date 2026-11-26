/*------------------------------------------------------------------------------------
 * 六轴力传感器CAN2驱动 - ID: 0x1
 * 文件: force6axis_parser.c (HAL库版本)
 *------------------------------------------------------------------------------------*/

#include "force6axis_parser.h"
#include "can.h"
#include <string.h>
#include <math.h>
#include "usbd_cdc_if.h"


#define FORCE_SENSOR_ID 0x001

extern int IMU_data[3];
extern int wheel_data[3];
extern int force_dot_data[3];
extern int alpha_data[3];
extern int storage_data[3];

// 接收缓冲区
static Force6AxisData g_latestForceData;
float g_dataReady = 0;
float receiveState = 0;  // 0:等待头帧, 1:等待数据帧
static uint8_t g_headerBuffer[7];
static uint8_t g_dataBuffer[7];

char usbBuffer[32];    // USB发送缓冲区

float  FFLAG=0;
// 超时时间(ms)
#define HEADER_TIMEOUT_MS   5
float g_lastHeaderTime = 0;

/*------------------------------------------------------------------------------------
 * 12位有符号数转换
 *------------------------------------------------------------------------------------*/
static int16_t Signed12(uint16_t unsignedVal)
{
    if (unsignedVal >= 2048)
        return (int16_t)(unsignedVal - 4096);
    else
        return (int16_t)unsignedVal;
}

/*------------------------------------------------------------------------------------
 * 解析CAN数据字节数组
 *------------------------------------------------------------------------------------*/
static uint8_t ParseForceData(const uint8_t* headerBytes, const uint8_t* dataBytes, Force6AxisData* data)
{

		uint16_t rawValues[6] = {0};
    if (headerBytes == NULL || dataBytes == NULL || data == NULL)
        return 0;
    
    // 验证头帧 (字节0:0x4C, 字节1:0xAA)
    if (headerBytes[1] != 0xAA)
        return 0;
    
    // 验证数据帧 (字节0:0x4C, 字节6:0xFF)
    if (dataBytes[6] != 0xFF)
        return 0;
    
    // 提取有效数据 - 头帧部分 (Fx, Fy, Fz)
    rawValues[0] = (headerBytes[2] << 4) | ((headerBytes[3] >> 4) & 0x0F);
    rawValues[1] = ((headerBytes[3] & 0x0F) << 8) | headerBytes[4];
    rawValues[2] = (headerBytes[5] << 4) | ((headerBytes[6] >> 4) & 0x0F);
    
    // 数据帧部分 (Tx, Ty, Tz)
    rawValues[3] = (dataBytes[1] << 4) | ((dataBytes[2] >> 4) & 0x0F);
    rawValues[4] = ((dataBytes[2] & 0x0F) << 8) | dataBytes[3];
    rawValues[5] = (dataBytes[4] << 4) | ((dataBytes[5] >> 4) & 0x0F);
    
    // 保存原始值
		FFLAG=1;
    data->rawFx = rawValues[0];
    data->rawFy = rawValues[1];
    data->rawFz = rawValues[2];
    data->rawTx = rawValues[3];
    data->rawTy = rawValues[4];
    data->rawTz = rawValues[5];
    
    // 转换为有符号值并应用系数
    data->Fx = (float)Signed12(rawValues[0]) * 0.1962f;
    data->Fy = (float)Signed12(rawValues[1]) * 0.1962f;
    data->Fz = (float)Signed12(rawValues[2]) * 0.1962f;
    data->Tx = (float)Signed12(rawValues[3]) * 0.006f;
    data->Ty = (float)Signed12(rawValues[4]) * 0.006f;
    data->Tz = (float)Signed12(rawValues[5]) * 0.006f;
		
		//USB_SEND_CSV
    int len = snprintf(usbBuffer, sizeof(usbBuffer),
        "%d,%d,%d,%d,%d,%d,%d,AAA\r\n",
        Signed12(rawValues[0]), Signed12(rawValues[1]), Signed12(rawValues[2]),
				IMU_data[0],wheel_data[0],alpha_data[0],storage_data[0]);
    CDC_Transmit_FS((uint8_t*)usbBuffer, len);

    
    return 1;
}

/*------------------------------------------------------------------------------------
 * 获取当前系统滴答计数 (需要systick中断)
 *------------------------------------------------------------------------------------*/
static uint32_t GetTickCount(void)
{
    return HAL_GetTick();  // HAL库提供的毫秒计数器
}

/*------------------------------------------------------------------------------------
 * CAN2初始化 (使用HAL库)
 *------------------------------------------------------------------------------------*/
void ForceSensor_Init(CAN_HandleTypeDef* hcan)
{
    CAN_FilterTypeDef filterConfig = {0};

    if (hcan == NULL) return;
    
     // 配置过滤器 - 只接收ID 0x1
    filterConfig.FilterActivation = ENABLE;
    filterConfig.FilterMode = CAN_FILTERMODE_IDMASK;
    filterConfig.FilterScale = CAN_FILTERSCALE_32BIT;
    filterConfig.FilterBank = 14;
    filterConfig.FilterFIFOAssignment = CAN_FILTER_FIFO0;
    
    // 设置ID为0x1
    uint32_t std_id = FORCE_SENSOR_ID;  // 0x1
    filterConfig.FilterIdHigh = (0x001 << 5);
    filterConfig.FilterIdLow = 0x0000;
    
    // 掩码：完全匹配ID（标准ID共11位）
    filterConfig.FilterMaskIdHigh = (0x7FF << 5); 
    filterConfig.FilterMaskIdLow = 0x0000;    // 低16位只检查ID部分
    
    if (HAL_CAN_ConfigFilter(hcan, &filterConfig) != HAL_OK)
    {
        // 过滤器配置失败处理
        Error_Handler();
    }
    
    // 启动CAN外设
    if (HAL_CAN_Start(hcan) != HAL_OK)
    {
        Error_Handler();
    }
    
    // 激活CAN接收通知中断
    if (HAL_CAN_ActivateNotification(hcan, CAN_IT_RX_FIFO0_MSG_PENDING) != HAL_OK)
    {
        Error_Handler();
    }
    
    // 重置接收状态
    receiveState = 0;
    g_dataReady = 0;
    g_lastHeaderTime = 0;
    memset(&g_latestForceData, 0, sizeof(Force6AxisData));
    memset(g_headerBuffer, 0, 7);
    memset(g_dataBuffer, 0, 7);
}

/*------------------------------------------------------------------------------------
 * 处理CAN接收消息 (在CAN回调函数中调用)
 * 返回值: 1=成功解析完整数据, 0=未完成或失败
 *------------------------------------------------------------------------------------*/
/*------------------------------------------------------------------------------------
 * 处理CAN接收消息 (单ID模式 - 只使用0x1)
 * 通过数据内容区分头帧和数据帧
 * 返回值: 1=成功解析完整数据, 0=未完成或失败
 *------------------------------------------------------------------------------------*/
uint8_t ForceSensor_ProcessRxMessage(CAN_HandleTypeDef* hcan, CAN_RxHeaderTypeDef* rxHeader, uint8_t* rxData)
{
		
		uint32_t currentTick;
				FFLAG++;
    if (hcan == NULL || rxHeader == NULL || rxData == NULL)
        return 0;
    
    // 检查是否是传感器的帧 (单ID模式: 只接收0x1)
    if (rxHeader->StdId == FORCE_SENSOR_ID)
    {
        currentTick = GetTickCount();
        
        // 通过数据内容判断是头帧还是数据帧
        // 头帧特征:  字节1=0xAA
        // 数据帧特征:  字节6=0xFF
        if (rxData[1] == 0xAA && receiveState == 0)  // 头帧
        {
            memcpy(g_headerBuffer, rxData, 7);
            receiveState = 1;
            g_lastHeaderTime = currentTick;
        }
        else if (rxData[6] == 0xFF && receiveState == 1)  // 数据帧
        {
            // 检查是否超时
            if ((currentTick - g_lastHeaderTime) < HEADER_TIMEOUT_MS)
            {
                memcpy(g_dataBuffer, rxData, 7);
                receiveState = 0;
                
                // 解析数据
                if (ParseForceData(g_headerBuffer, g_dataBuffer, &g_latestForceData))
                {
                    g_dataReady = 1;
                    return 1;  // 成功获取完整数据
                }
            }
            else
            {
                receiveState = 0;  // 超时，重置状态
            }
        }
        else
        {
            // 状态错误或数据格式错误，重置状态
            receiveState = 0;
        }
    }
    
    return 0;
}

/*------------------------------------------------------------------------------------
 * 获取最新力数据
 * 返回值: 1=有新数据, 0=无新数据
 *------------------------------------------------------------------------------------*/
uint8_t ForceSensor_GetData(Force6AxisData* data)
{
    if (data == NULL)
        return 0;
    
    if (g_dataReady)
    {
        // 临界区保护
        __disable_irq();
        memcpy(data, &g_latestForceData, sizeof(Force6AxisData));
        g_dataReady = 0;
        __enable_irq();
        return 1;
    }
    
    return 0;
}

/*------------------------------------------------------------------------------------
 * 主动发送请求帧 (如果需要传感器主动发送数据)
 *------------------------------------------------------------------------------------*/
//void ForceSensor_RequestData(CAN_HandleTypeDef* hcan)
//{
//    CAN_TxHeaderTypeDef txHeader;
//    uint8_t txData[8];
//    uint32_t txMailbox;
//    
//    if (hcan == NULL) return;
//    
//    txHeader.StdId = FORCE_SENSOR_ID;
//    txHeader.ExtId = 0;
//    txHeader.IDE = CAN_ID_STD;
//    txHeader.RTR = CAN_RTR_DATA;
//    txHeader.DLC = 1;
//    txHeader.TransmitGlobalTime = DISABLE;
//    
//    txData[0] = 0x1;  // 请求数据命令
//    
//    if (HAL_CAN_AddTxMessage(hcan, &txHeader, txData, &txMailbox) != HAL_OK)
//    {
//        // 发送失败处理
//    }
//}

/*------------------------------------------------------------------------------------
 * 获取力的模值 (合力)
 *------------------------------------------------------------------------------------*/
float ForceSensor_GetForceMagnitude(Force6AxisData* data)
{
    if (data == NULL)
        return 0.0f;
    
    return sqrtf(data->Fx * data->Fx + 
                 data->Fy * data->Fy + 
                 data->Fz * data->Fz);
}

/*------------------------------------------------------------------------------------
 * 获取扭矩的模值
 *------------------------------------------------------------------------------------*/
float ForceSensor_GetTorqueMagnitude(Force6AxisData* data)
{
    if (data == NULL)
        return 0.0f;
    
    return sqrtf(data->Tx * data->Tx + 
                 data->Ty * data->Ty + 
                 data->Tz * data->Tz);
}