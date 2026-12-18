
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <math.h>

// ==========================================
// WIFI CONFIGURATION
// ==========================================

const char* WIFI_SSID = "motorola edge 70 fusion";
const char* WIFI_PASSWORD = "pass@google";

// Laptop IPv4 address + Flask port
const char* SERVER_URL = "http://10.212.246.247:5000/data";

// ==========================================
// INA219 CONFIGURATION
// ==========================================

#define SDA_PIN 21
#define SCL_PIN 22

Adafruit_INA219 ina219;

// Standard INA219 R100 (0.1 ohm) calibration
const float SHUNT_RESISTANCE_OHM = 0.1f;

// Sampling interval
const unsigned long INTERVAL = 1000;
unsigned long previousMillis = 0;

// ==========================================
// WIFI CONNECTION
// ==========================================

void connectWiFi() {

  if (WiFi.status() == WL_CONNECTED) {
    return;
  }

  Serial.println("\nConnecting to WiFi...");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED &&
         millis() - start < 20000) {

    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {

    Serial.println("\nWiFi connected!");

    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());

    Serial.print("Server URL: ");
    Serial.println(SERVER_URL);

  } else {

    Serial.println("\nWiFi connection failed.");
  }
}

// ==========================================
// INA219 INITIALIZATION
// ==========================================

void initializeINA219() {

  Serial.println("\nInitializing INA219...");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  if (!ina219.begin()) {

    Serial.println("ERROR: INA219 not detected!");
    Serial.println("Check SDA, SCL, VCC and GND.");

    while (true) {
      delay(1000);
    }
  }

  // Explicit calibration for standard R100 shunt
  ina219.setCalibration_32V_2A();

  Serial.println("INA219 detected successfully.");
  Serial.println("Calibration: 32V / 2A");
  Serial.println("Shunt: 0.1 ohm (R100)");
}

// ==========================================
// SENSOR VALIDATION
// ==========================================

bool validReading(float voltage,
                  float shuntVoltage,
                  float currentMA,
                  float powerMW) {

  if (!isfinite(voltage) ||
      !isfinite(shuntVoltage) ||
      !isfinite(currentMA) ||
      !isfinite(powerMW)) {

    return false;
  }

  if (voltage < 0 || voltage > 26) {
    return false;
  }

  if (fabs(currentMA) > 3200) {
    return false;
  }

  if (powerMW < 0) {
    return false;
  }

  return true;
}

// ==========================================
// SEND SENSOR DATA THROUGH WIFI
// ==========================================

void sendSensorData(float voltage,
                    float currentMA,
                    float powerMW) {

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("WiFi disconnected. Data not sent.");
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
  payload += "\"sensor_ok\":true";

  payload += "}";

  int responseCode = http.POST(payload);

  Serial.print("HTTP Response: ");
  Serial.println(responseCode);

  if (responseCode == 201) {

    Serial.println("Sensor data successfully saved.");

  } else if (responseCode > 0) {

    Serial.print("Server response: ");
    Serial.println(responseCode);

  } else {

    Serial.print("Transmission error: ");
    Serial.println(http.errorToString(responseCode));
  }

  http.end();
}

// ==========================================
// READ INA219 SENSOR
// ==========================================

void readSensor() {

  float voltage = ina219.getBusVoltage_V();

  float shuntVoltage = ina219.getShuntVoltage_mV();

  float currentMA = ina219.getCurrent_mA();

  float powerMW = ina219.getPower_mW();

  Serial.println("\n========== INA219 DIAGNOSTICS ==========");

  Serial.printf("Bus Voltage:   %.3f V\n", voltage);

  Serial.printf("Shunt Voltage: %.3f mV\n", shuntVoltage);

  Serial.printf("Current:       %.3f mA\n", currentMA);

  Serial.printf("INA219 Power:  %.3f mW\n", powerMW);

  // Cross-check power from bus voltage and current.
  float calculatedPowerMW = voltage * currentMA;

  Serial.printf("V x I Power:   %.3f mW\n",
                calculatedPowerMW);

  Serial.println("========================================");

  if (!validReading(voltage,
                    shuntVoltage,
                    currentMA,
                    powerMW)) {

    Serial.println("Invalid sensor reading. Skipping transmission.");
    return;
  }

  // Send only the actual INA219 readings.
  sendSensorData(voltage, currentMA, powerMW);
}

// ==========================================
// SETUP
// ==========================================

void setup() {

  Serial.begin(115200);

  delay(1000);

  Serial.println("\n");
  Serial.println("=================================");
  Serial.println("ESP32 FAN ENERGY MONITOR");
  Serial.println("INA219 + WiFi + Flask");
  Serial.println("=================================");

  initializeINA219();

  connectWiFi();
}

// ==========================================
// MAIN LOOP
// ==========================================

void loop() {

  connectWiFi();

  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= INTERVAL) {

    previousMillis = currentMillis;

    readSensor();
  }

  delay(10);
}
