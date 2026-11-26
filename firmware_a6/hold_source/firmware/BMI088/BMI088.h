/*!***************************************************
 * @file: BMI088.c
 * @brief: ????BMI088??? ??????????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
#include "stdint.h"
#ifndef __BMI088_H__
#define __BMI088_H__

#define ACC_CHIP_ID 0X1E

#define	ACC_PWR_CTRL  0X7D
#define	ACC_OFF  0X00
#define	ACC_ON  0X04

#define	ACC_PWR_CONF  0X7C
#define	ACC_ACTIVE  0X00
#define	ACC_SUSPEND  0X03

/* ????????? */
#define	ACC_RANG  0X41
#define	Plus_Minus_3G  0X00
#define	Plus_Minus_6G  0X01
#define	Plus_Minus_12G  0X02
#define	Plus_Minus_24G  0X03

/* ??????????? */
#define BMI088_ACC_ODR_SHFITS 0x0
#define BMI088_ACC_12_5_HZ (0x5 << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_25_HZ (0x6 << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_50_HZ (0x7 << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_100_HZ (0x8 << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_200_HZ (0x9 << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_400_HZ (0xA << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_800_HZ (0xB << BMI088_ACC_ODR_SHFITS)
#define BMI088_ACC_1600_HZ (0xC << BMI088_ACC_ODR_SHFITS)


#define GYRO_CHIP_ID 0X0F

#define	GYRO_RANG  0X0F
#define	Plus_Minus_2000  0X00
#define	Plus_Minus_1000  0X01
#define	Plus_Minus_500   0X02
#define	Plus_Minus_250   0X03
#define	Plus_Minus_125   0X04


#define	GYRO_BANDWIDTH  0X10
/* 2000??????,532?????? */
#define	ODR_2000_FD_532  0X00
#define	ODR_2000_FD_230  0X01
#define	ODR_1000_FD_116  0X02
#define	ODR_400_FD_47  0X03
#define	ODR_200_FD_23  0X04
#define	ODR_100_FD_12 0X05
#define	ODR_200_FD_64 0X06
#define	ODR_100_FD_32 0X07

/* ???? */
#define BMI088_TEMP_M 0x22

#define BMI088_TEMP_L 0x23
#define BMI088_TEMP_FACTOR 0.125f
#define BMI088_TEMP_OFFSET 23.0f

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??BMI088?????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
static void BMI088_Delay(int times);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??SPI??????????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
static uint8_t BMI088_SPIReadSend(uint8_t data);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ???????????
 * @author:   
 * @date: 2022/05/31
 * @note:	???????????????,???????,???????????
 ****************************************************/
static uint8_t BMI088_Read_ACC(uint8_t Addr, int BOARD_OR_FLOAT);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??????????
 * @author:   
 * @date: 2022/05/31
 * @note:	??????????????,???????,???????????
 ****************************************************/
static uint8_t BMI088_Read_GYRO(uint8_t Addr, int BOARD_OR_FLOAT);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????????,????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
static void BMI088_Write_Reg(uint8_t Addr, uint8_t Val, uint8_t ACC_OR_GYRO);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static uint8_t BMI088_ACC_Congfig(int BOARD_OR_FLOAT);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ???????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static uint8_t BMI088_GYRO_Congfig(int BOARD_OR_FLOAT);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static void BMI088_ACCEL_NS_H(void);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static void BMI088_ACCEL_NS_L(void);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????????,????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static uint8_t BMI088_read_write_byte(uint8_t txdata);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????BMI088????????????
 * @author:   
 * @date: 2022/05/31
 * @note:
 ****************************************************/
static void BMI088_read_muli_reg(uint8_t reg, uint8_t *buf, uint8_t len);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
uint8_t BMI088_FLOAT_ACC_GYRO_Init(void);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ????????????????????
 * @author:   
 * @date: 2022/05/31
 * @note:	
 ****************************************************/
uint8_t BMI088_FLOAT_ACC_GYRO_Init(void);

/*!***************************************************
 * @file: BMI088.c
 * @brief: ??????????
 * @author:   
 * @date: 2021/10/18
 * @note:	????????????
 ****************************************************/
void BMI088_Read_TMP(float *temperate);
#endif
