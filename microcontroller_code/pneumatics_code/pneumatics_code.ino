#include <Keyboard.h>
#include <Wire.h>

char input;

// Solenoid Connections
int enA = 9; // pwm
int in1 = 8;
int in2 = 7;

// Pressure sensor
#include "SparkFunBME280.h"
BME280 mySensorA; //Uses default I2C address 0x77
BME280 mySensorB; //Uses I2C address 0x76 (jumper closed)

void setup() {
  Serial.begin(115200);

  Wire.begin();

  mySensorA.setI2CAddress(0x76); //The default for the SparkFun Environmental Combo board is 0x77 (jumper open).
  //If you close the jumper it is 0x76
  //The I2C address must be set before .begin() otherwise the cal values will fail to load.

  if(mySensorA.beginI2C() == false) Serial.println("Sensor A connect failed");

  mySensorB.setI2CAddress(0x76); //Connect to a second sensor
  if(mySensorB.beginI2C() == false) Serial.println("Sensor B connect failed");

  pinMode(enA, OUTPUT);
  pinMode(in1, OUTPUT);
  pinMode(in2, OUTPUT);
  // solenoid  initial state
  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  analogWrite(enA, 0);

}


void loop() {
  // reading from pressure sensor bmp280

  Serial.print(" Pressure (Pa): ");
  Serial.print((mySensorB.readFloatPressure()), 0); 

  Serial.print(" Gauge Pressure (Pa): ");
  Serial.print((mySensorB.readFloatPressure() - 101325), 0);

  Serial.print(" Gauge Pressure (psig): ");
  Serial.print((mySensorB.readFloatPressure() - 101325)/6895, 0);

  Serial.println();

  delay(500);

 if (Serial.available() > 0) {
    input = Serial.read();
    //Serial.print("You typed: ");
    Serial.println(input);

    // Turn on valve (connecting outlets 1 & 2)
    if (input == 'a') {
      analogWrite(enA, 255); // send pwm signal to L298N enable pin
      digitalWrite(in1, HIGH);
      digitalWrite(in2, LOW);
      Serial.println("valve on");
      delay(45); //ms
      digitalWrite(in1, LOW);
      digitalWrite(in2, LOW);
      Serial.println("valve off");
    }

    // Turn off valve (connecting outlets (2 & 3)
    if (input == 'b') {
      analogWrite(enA, 0);
      digitalWrite(in1, LOW);
      digitalWrite(in2, LOW);
      Serial.println("Turn off valve - connecting outlets 2 & 3");
    }
  }
}
