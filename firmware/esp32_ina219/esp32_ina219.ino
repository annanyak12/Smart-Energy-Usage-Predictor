
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <math.h>

// ======================================
// WIFI CONFIGURATION
// ======================================

const char* WIFI_SSID = "Nihar2";
const char* WIFI_PASSWORD = "jiopass1";

const char* SERVER_URL = "http://192.168.29.2:5000/data";

// ======================================
// INA219 CONFIGURATION
// ======================================

#define SDA_PIN 21
#define SCL_PIN 22

Adafruit_INA219 ina219;

const unsigned long INTERVAL = 1000;
unsigned long previousMillis = 0;

// ======================================
// WIFI CONNECTION
// ======================================

void connectWiFi() {

  if (WiFi.status() == WL_CONNECTED)
    return;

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

    Serial.println("\nWiFi Connected!");

    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());

    Serial.print("Server URL: ");
    Serial.println(SERVER_URL);

  } else {

    Serial.println("\nWiFi connection failed.");
  }
}

// ======================================
// INA219 INITIALIZATION
// ======================================

void initializeINA219() {

  Serial.println("\nInitializing INA219...");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  if (!ina219.begin()) {

    Serial.println("ERROR: INA219 not detected!");

    while (true) {
      delay(1000);
    }
  }

  ina219.setCalibration_32V_2A();

  Serial.println("INA219 initialized successfully.");
  Serial.println("Calibration: 32V / 2A");
}

// ======================================
// SEND SENSOR DATA TO FLASK
// ======================================

void sendSensorData(float voltage,
                    float currentMA,
                    float powerMW) {

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Data not sent.");
    return;
  }

  WiFiClient client;
  HTTPClient http;

  http.setTimeout(5000);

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

  Serial.print("JSON Payload: ");
  Serial.println(payload);

  int responseCode = http.POST(payload);

  Serial.print("HTTP Response: ");
  Serial.println(responseCode);

  if (responseCode == 200 || responseCode == 201) {

    Serial.println("Data successfully saved.");

  } else {

    Serial.print("Server response: ");
    Serial.println(responseCode);

    if (responseCode > 0) {
      Serial.println(http.getString());
    } else {
      Serial.println(http.errorToString(responseCode));
    }
  }

  http.end();
}

// ======================================
// SETUP
// ======================================

void setup() {

  Serial.begin(115200);
  delay(1000);

  Serial.println("\n=================================");
  Serial.println("ESP32 FAN ENERGY MONITOR");
  Serial.println("INA219 + WiFi + Flask");
  Serial.println("=================================");

  initializeINA219();

  connectWiFi();
}

// ======================================
// MAIN LOOP
// ======================================

void loop() {

  connectWiFi();

  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= INTERVAL) {

    previousMillis = currentMillis;

    // Read actual INA219 sensor values
    float voltage = ina219.getBusVoltage_V();
    float currentMA = ina219.getCurrent_mA();
    float powerMW = ina219.getPower_mW();

    // Display actual readings
    Serial.println("\n------------------------");

    Serial.printf("Voltage: %.3f V\n", voltage);
    Serial.printf("Current: %.2f mA\n", currentMA);
    Serial.printf("Power: %.3f W\n", powerMW / 1000.0);

    Serial.println("------------------------");

    // Send original sensor readings
    if (isfinite(voltage) &&
        isfinite(currentMA) &&
        isfinite(powerMW)) {

      sendSensorData(voltage, currentMA, powerMW);

    } else {

      Serial.println("Invalid sensor response. Data not sent.");
    }
  }

  delay(10);
}
