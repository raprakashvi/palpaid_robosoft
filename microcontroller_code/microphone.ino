#include "ESP_I2S.h"
#include <Wire.h>

#define I2S_WS 4
#define I2S_SD 2
#define I2S_SCK 1
#define BUFFER_LEN 512

// Pressure sensor
#include "SparkFunBME280.h"
BME280 mySensorA; //Uses default I2C address 0x77
BME280 mySensorB; //Uses I2C address 0x76 (jumper closed)

static I2SClass i2s;
int16_t i2sBuffer[BUFFER_LEN]; // 16-bit buffer for transformed data

void setup() {
  // Using high baud rate for faster data transfer
  Serial.begin(921600);
  
  Wire.begin();

  mySensorA.setI2CAddress(0x76); //The default for the SparkFun Environmental Combo board is 0x77 (jumper open).
  //If you close the jumper it is 0x76
  //The I2C address must be set before .begin() otherwise the cal values will fail to load.

  if(mySensorA.beginI2C() == false) Serial.println("Sensor A connect failed");

  mySensorB.setI2CAddress(0x76); //Connect to a second sensor
  if(mySensorB.beginI2C() == false) Serial.println("Sensor B connect failed");


  // Set up the pins
  i2s.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);
  
  // Initialize the I2S bus
  if (!i2s.begin(I2S_MODE_STD, 8000, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.println("ERROR: Failed to initialize I2S bus!");
    while(1); // Stop here if initialization fails
  }
  
  // Configure RX transformation from 32-bit to 16-bit
  if (!i2s.configureRX(8000, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_RX_TRANSFORM_32_TO_16)) {
    Serial.println("ERROR: Failed to configure I2S RX transformation!");
    while(1); // Stop here if configuration fails
  }
  
  // Short delay to ensure everything is ready
  delay(500);
}

void loop() {
  //pressure sensor data
  Serial.print((mySensorB.readFloatPressure()), 0);
  Serial.println();

  // Read audio data from I2S
  size_t bytes_read = i2s.readBytes((char *)i2sBuffer, sizeof(i2sBuffer));
  
  if (bytes_read > 0) {
    // Stream the raw data directly to serial without any markers
    Serial.write((const uint8_t *)i2sBuffer, bytes_read);
  }
}