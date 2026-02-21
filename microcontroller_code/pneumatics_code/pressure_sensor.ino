#include "ESP_I2S.h";
#include <Wire.h>;
#include "SparkFunBME280.h";

//PIN CONFIG
#define I2S_WS 4;
#define I2S_SD 2;
#define I2S_SCK 1;
#define BUFFER_LEN 512;
#define SDA_PIN 8;
#define SCL_PIN 9;

I2SClass i2s;
int16_t i2sBuffer[BUFFER_LEN];
BME280 bme;
bool bme_ok = false;

void setup() {
  Serial.begin(921600);
  delay(200);

  //I²C 
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  //BME280 
  bme.setI2CAddress(0x76);
  bme_ok = bme.beginI2C(Wire);
  if (bme_ok) {
    bme.setMode(MODE_NORMAL);
    bme.setTempOverSample(1);
    bme.setPressureOverSample(1);
    Serial.println("BME280 connected (0x76)");
  } else {
    Serial.println("BME280 not detected");
  }

  //make 12000 for max sampling rate
  //I²S 
  i2s.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);
  if (!i2s.begin(I2S_MODE_STD, 8000, I2S_DATA_BIT_WIDTH_32BIT, 
                 I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
    Serial.println("I²S init failed!");
    while (1);
  }

  if (!i2s.configureRX(8000, I2S_DATA_BIT_WIDTH_32BIT,
                       I2S_SLOT_MODE_MONO, I2S_RX_TRANSFORM_32_TO_16)) {
    Serial.println("I²S RX transform failed!");
    while (1);
  }

  delay(500);
  Serial.println("STREAM_START");
}

void sendFrame(const int16_t *audio, size_t bytes_read) {
  const uint16_t HEADER = 0xAA55;
  const uint16_t FOOTER = 0x55AA;

  float t = 0, p = 0;
  if (bme_ok) {
    t = bme.readTempC();
    p = bme.readFloatPressure() / 100.0; // convert Pa to hPa
  }

  Serial.write((uint8_t*)&HEADER, 2);
  Serial.write((uint8_t*)&t, 4);
  Serial.write((uint8_t*)&p, 4);
  Serial.write((uint8_t*)audio, bytes_read);
  Serial.write((uint8_t*)&FOOTER, 2);
}

void loop() {
  size_t bytes_read = i2s.readBytes((char*)i2sBuffer, sizeof(i2sBuffer));
  if (bytes_read > 0) {
    sendFrame(i2sBuffer, bytes_read);
  }
}
