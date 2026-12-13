// =============================================================================
// ECG + IMU SIMULTANEOUS DATA ACQUISITION (250 Hz Unified Time Base)
// Board: ESP32-S3-DevKitC-1
//
// ECG: AD8232
//   OUTPUT -> GPIO1 (ADC1)
//   LO+    -> GPIO2
//   LO-    -> GPIO4
//
// IMU: MPU6050 / GY-521
//   SDA -> GPIO8
//   SCL -> GPIO9
//   AD0 -> open (I2C address 0x68), I2C Clock: 400 kHz
//   Range: +/- 2 g, On-chip DLPF: 21 Hz
//
// Sampling: 250 Hz (4000 us period) | Serial: 921600 baud
// =============================================================================

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "esp_timer.h"

// Set to 1 for live Teleplot visualization, 0 for clean CSV logging
#define USE_TELEPLOT 0

// -------------------- PIN & TIMING CONFIGURATION --------------------
constexpr int PIN_ECG      = 1;
constexpr int PIN_LO_PLUS  = 2;
constexpr int PIN_LO_MINUS = 4;

constexpr int SDA_PIN = 8;
constexpr int SCL_PIN = 9;

constexpr uint64_t SAMPLE_PERIOD_US = 4000ULL; // 250 Hz

// -------------------- GLOBAL OBJECTS & STATE --------------------
Adafruit_MPU6050 mpu;
bool imuOK = false;

uint64_t nextSampleUs = 0;
uint32_t sampleCounter = 0;

void handleSyncCommand() {
    while (Serial.available() > 0) {

        char command = Serial.read();

        if (command == 'S') {

            uint64_t syncTimeUs =
                esp_timer_get_time();

            Serial.printf(
                "#SYNC,%llu\n",
                (unsigned long long)syncTimeUs
            );
        }
    }
}

// -------------------- SETUP --------------------
void setup() {
    Serial.setTxBufferSize(4096);
    Serial.begin(921600);
    while (!Serial && millis() < 2000) { ; }

    // ECG pins & 12-bit calibrated ADC initialization
    pinMode(PIN_LO_PLUS, INPUT);
    pinMode(PIN_LO_MINUS, INPUT);
    analogReadResolution(12);
    analogSetPinAttenuation(PIN_ECG, ADC_11db); // Full ~0 - 3.1V range
    (void)analogReadMilliVolts(PIN_ECG);        // Dummy read to initialize ADC calibration

    // I2C & MPU6050 initialization
    Wire.begin(SDA_PIN, SCL_PIN);
    Wire.setClock(100000);

    if (mpu.begin(0x68, &Wire)) {
        imuOK = true;

        mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
        mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

        Wire.setClock(100000);

        Serial.println("# INFO: MPU6050 initialized successfully");
    } else {
        imuOK = false;
        Serial.println("# ERROR: MPU6050 not found at 0x68");
    }


#if USE_TELEPLOT
    Serial.println("# MODE: TELEPLOT");
#else
    Serial.println("sample_idx,timestamp_us,ecg_mv,ax,ay,az,lead_off");
#endif

    nextSampleUs = esp_timer_get_time() + SAMPLE_PERIOD_US;
}

// -------------------- MAIN LOOP --------------------
void loop() {

    handleSyncCommand();

    uint64_t nowUs = esp_timer_get_time();

    if (nowUs >= nextSampleUs) {
        // Schedule next tick; prevent burst catch-up if a cycle ever overruns
        nextSampleUs += SAMPLE_PERIOD_US;
        if (nextSampleUs <= nowUs) {
            nextSampleUs = nowUs + SAMPLE_PERIOD_US;
        }

        // 1. Read Calibrated ECG voltage (mV) & Lead-Off status
        int ecgMv   = analogReadMilliVolts(PIN_ECG);
        int leadOff = (digitalRead(PIN_LO_PLUS) == HIGH || digitalRead(PIN_LO_MINUS) == HIGH) ? 1 : 0;

        // 2. Read Tri-Axial Acceleration (m/s^2)
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        if (imuOK) {
            sensors_event_t a, g, temp;
            mpu.getEvent(&a, &g, &temp);
            ax = a.acceleration.x;
            ay = a.acceleration.y;
            az = a.acceleration.z;
        }

        // 3. Stream Data Frame
#if USE_TELEPLOT
        Serial.printf(">ecg_mv:%d\n>lead_off:%d\n>ax:%.3f\n>ay:%.3f\n>az:%.3f\n",
                      ecgMv, leadOff, ax, ay, az);
#else
        Serial.printf("%lu,%llu,%d,%.4f,%.4f,%.4f,%d\n",
                      (unsigned long)sampleCounter,
                      (unsigned long long)nowUs,
                      ecgMv, ax, ay, az, leadOff);
#endif
        sampleCounter++;
    }
}