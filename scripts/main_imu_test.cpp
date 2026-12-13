
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <math.h>

#define SDA_PIN 8
#define SCL_PIN 9

Adafruit_MPU6050 mpu;

void setup() {
    Serial.begin(921600);
    delay(2000);

    Serial.println("\n=== MPU6050 Standalone Test ===");

    Wire.begin(SDA_PIN, SCL_PIN);
    Wire.setClock(100000);

    if (!mpu.begin(0x68, &Wire)) {
        Serial.println("ERROR: MPU6050 initialization failed");

        while (true) {
            delay(1000);
        }
    }

    mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

    Wire.setClock(100000);

    Serial.println("MPU6050 initialized successfully");
    Serial.println("I2C clock: 100 kHz");
    Serial.println("Accelerometer range: +/- 2g");
    Serial.println("DLPF bandwidth: 21 Hz");
    Serial.println("ax,ay,az,magnitude");
}

void loop() {
    sensors_event_t a, g, temp;

    if (!mpu.getEvent(&a, &g, &temp)) {
        Serial.println("ERROR: MPU6050 read failed");
        delay(100);
        return;
    }

    float ax = a.acceleration.x;
    float ay = a.acceleration.y;
    float az = a.acceleration.z;

    float magnitude = sqrtf(
        ax * ax + ay * ay + az * az
    );

    Serial.printf(
        "%.4f,%.4f,%.4f,%.4f\n",
        ax, ay, az, magnitude
    );

    delay(100);
}
