
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_INA219.h>

// ======================================
// WIFI CONFIGURATION
// ======================================

const char* WIFI_SSID = "Nihar2";
const char* WIFI_PASSWORD = "jiopass1";

// Laptop IPv4 address
const char* SERVER_URL = "http://192.168.29.2:5000/data";

// ======================================
// INA219 CONFIGURATION
// ======================================

#define SDA_PIN 21
#define SCL_PIN 22

Adafruit_INA219 ina219;

// Send readings every second
const float NOMINAL_FAN_VOLTAGE = 12.0;

const int SAMPLE_COUNT = 5;
const unsigned long INTERVAL = 1000;

unsigned long previousMillis = 0;

// ======================================
// WIFI CONNECTION
// ======================================

void connectWiFi() {

  if (WiFi.status() == WL_CONNECTED)
    return;

  Serial.println("Connecting to WiFi...");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED &&
         millis() - start < 20000) {

    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {

    Serial.println("\nWiFi Connected!");

    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());

  } else {

    Serial.println("\nWiFi connection failed.");
  }
}

// ======================================
// SETUP
// ======================================

void setup() {

  Serial.begin(115200);

  Wire.begin(SDA_PIN, SCL_PIN);

  Serial.println("Initializing INA219...");

  if (!ina219.begin()) {

    Serial.println("ERROR: INA219 not detected!");

    while (true) {
      delay(1000);
    }
  }
  ina219.setCalibration_32V_2A();
  Serial.println("INA219 initialized.");

  connectWiFi();
}

// ======================================
// SEND DATA THROUGH WIFI
// ======================================

void sendSensorData(float voltage,
                    float currentMA,
                    float powerMW) {

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("WiFi disconnected. Reading not sent.");
    return;
  }

  WiFiClient client;
  HTTPClient http;

  http.setTimeout(3000);

  if (!http.begin(client, SERVER_URL)) {

    Serial.println("HTTP initialization failed.");
    return;
  }

  http.addHeader("Content-Type", "application/json");

  String payload = "{";

  payload += "\"voltage\":" + String(voltage, 3) + ",";
  payload += "\"current_mA\":" + String(currentMA, 2) + ",";
  payload += "\"power_mW\":" + String(powerMW, 2) + ",";
  payload += "\"esp_millis\":" + String(millis()) + ",";
  payload += "\"measurement_mode\":\"estimated_nominal_12v\",";
  payload += "\"voltage_is_assumed\":true,";
  payload += "\"sensor_ok\":false";

  payload += "}";
  
  int responseCode = http.POST(payload);

  Serial.print("HTTP Response: ");
  Serial.println(responseCode);

  if (responseCode > 0) {

    Serial.println("Data successfully transferred over WiFi.");

    Serial.println(payload);

  } else {

    Serial.print("Transmission error: ");
    Serial.println(http.errorToString(responseCode));
  }

  http.end();
}

// ======================================
// MAIN LOOP
// ======================================

void loop() {

  connectWiFi();

  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= INTERVAL) {

    previousMillis = currentMillis;

    float totalCurrent = 0;
    int validSamples = 0;

    // Collect 5 current readings
    for (int i = 0; i < SAMPLE_COUNT; i++) {

      float current = ina219.getCurrent_mA();

      if (isfinite(current) && current >= 0 && current < 3200) {
        totalCurrent += current;
        validSamples++;
      }

      delay(20);
    }

    if (validSamples == 0) {
      Serial.println("Invalid current readings.");
      return;
    }

    // Average measured current
    float currentMA = totalCurrent / validSamples;

    // Nominal voltage assumption, NOT a sensor measurement
    float voltage = NOMINAL_FAN_VOLTAGE;

    // Calculate estimated power
    float powerMW = voltage * currentMA;

    Serial.println("\n------------------------");

    Serial.printf("Assumed Voltage: %.2f V\n", voltage);
    Serial.printf("Measured Average Current: %.2f mA\n", currentMA);
    Serial.printf("Estimated Power: %.3f W\n", powerMW / 1000.0);

    Serial.println("Measurement Mode: ESTIMATED");
    Serial.println("------------------------");

    sendSensorData(voltage, currentMA, powerMW);
  }

  delay(10);
}
