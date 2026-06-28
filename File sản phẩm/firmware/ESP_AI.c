/**
 * @note   CMake Project
 * @name   ECG signal measure (AD8232) + HTTP notification
 * @brief  Đọc tín hiệu ECG ở 150 Hz, gom 200 mẫu và gọi AI theo cửa sổ trượt
 *         Khi phát hiện "rising" kéo dài -> bật cảnh báo (LED + Buzzer) và gửi HTTP POST lên server (app)
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include "esp_err.h"
#include "esp_log.h"
#include "esp_adc/adc_oneshot.h"
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_timer.h"
#include "lib_AI.h"

// WiFi + HTTP
#include "nvs_flash.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_wifi.h"
#include "esp_system.h"
#include "esp_http_client.h"
#include "esp_sleep.h"

//====================== CẤU HÌNH ======================//
#define WIFI_SSID      "."
#define WIFI_PASSWORD  "buiquyenne"
#define SERVER_URL     "http://helpass.io.vn/notify"

//AD8232
#define ADC_CHANNEL     ADC_CHANNEL_6    // GPIO34 (ADC1_CH6)
#define ADC_UNIT        ADC_UNIT_1
#define ADC_ATTEN       ADC_ATTEN_DB_12
#define ADC_WIDTH       ADC_WIDTH_BIT_12
#define ADC_SAMPLE_RATE 150              // Hz
#define WINDOW_SIZE     200              // Số mẫu cho 1 lần AI

#define LED_PIN         2
#define BUZZER_PIN      25
#define ALERT_ON_MS     10000           // 10s (tắt cảnh báo sau 10s)
#define ALERT_DELAY_MS  500            // 500ms (rising kéo dài bao lâu để báo)
#define LO_MINUS_PIN    23
#define LO_PLUS_PIN     35

// Queue sizes
#define ECG_QUEUE_SIZE      300
#define NOTIFY_QUEUE_SIZE   8
#define NOTIFY_MSG_LEN      128

//BQ24075
#define BQ_SYSOFF_PIN  18  // Output: High = Shipping Mode
#define BQ_CHG_PIN     19  // Input: Low = Charging, High = Done/Idle
#define BQ_CE_PIN      21  // Output: Low = Enable Charge, High = Disable
//=====================================================//

static const char *TAG = "ECG_AI_HTTP";

static QueueHandle_t xQueueECG = NULL;
static QueueHandle_t xQueueNotify = NULL;

// --------------------- Prototypes -------------------- //
static void wifi_init_sta(void);
static void send_notification_task(void *pvParameters);
static void gpio_init(void);
static void adc_init(void);
static void adc_task(void *pvParameters);
static void ai_task(void *pvParameters);
void send_http_notification_blocking(const char *message); // used by notify task

// ----------------------------------------------------- //
// WiFi event handler and init (station mode)
// ----------------------------------------------------- //
static void wifi_event_handler(void* arg, esp_event_base_t event_base,
                                int32_t event_id, void* event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        //ESP_LOGI(TAG, "WiFi disconnected, retrying...");
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
//ESP_LOGI(TAG, "Got IP:" IPSTR, IP2STR(&event->ip_info.ip));
    }
}

static void wifi_init_sta(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT,
                                                        ESP_EVENT_ANY_ID,
                                                        &wifi_event_handler,
                                                        NULL,
                                                        &instance_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT,
                                                        IP_EVENT_STA_GOT_IP,
                                                        &wifi_event_handler,
                                                        NULL,
                                                        &instance_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASSWORD,
            .threshold.authmode = WIFI_AUTH_WPA2_PSK,
            .pmf_cfg = {
                .capable = true,
                .required = false
            },
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    //ESP_LOGI(TAG, "WiFi init finished.");
}

// ----------------------------------------------------- //
// HTTP POST (blocking) - used only inside notification task
// ----------------------------------------------------- //
void send_http_notification_blocking(const char *message)
{
    if (message == NULL) return;

    esp_http_client_config_t config = {
        .url = SERVER_URL,
        .method = HTTP_METHOD_POST,
        .timeout_ms = 5000,
    };

    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) {
        //ESP_LOGE(TAG, "Failed to init HTTP client");
        return;
    }

    esp_err_t err;
    esp_http_client_set_header(client, "Content-Type", "text/plain; charset=utf-8");

    esp_http_client_set_post_field(client, message, strlen(message));

    err = esp_http_client_perform(client);
    if (err == ESP_OK) {
        int status = esp_http_client_get_status_code(client);
        //ESP_LOGI(TAG, "HTTP POST OK, Status = %d, Sent: %s", status, message);
    } else {
        //ESP_LOGE(TAG, "HTTP POST request failed: %s", esp_err_to_name(err));
    }

    esp_http_client_cleanup(client);
}

// ----------------------------------------------------- //
// Notification task: nhận message từ queue và gửi HTTP
// ----------------------------------------------------- //
static void send_notification_task(void *pvParameters)
{
    typedef struct {
        char payload[NOTIFY_MSG_LEN];
    } notify_msg_t;

    notify_msg_t msg;

    // Small delay to let WiFi connect
    vTaskDelay(pdMS_TO_TICKS(3000));

    while (1) {
        if (xQueueReceive(xQueueNotify, &msg, portMAX_DELAY) == pdTRUE) {
            //ESP_LOGI(TAG, "Notify task: sending message -> %s", msg.payload);
            send_http_notification_blocking(msg.payload);
            // throttle a bit in case of many messages
            vTaskDelay(pdMS_TO_TICKS(200));
        }
    }
}

// ----------------------------------------------------- //
// GPIO + ADC init
// ----------------------------------------------------- //
static void gpio_init(void)
{
    gpio_config_t io_conf = {
        .mode = GPIO_MODE_INPUT,
        .pin_bit_mask = (1ULL << LO_MINUS_PIN) | (1ULL << LO_PLUS_PIN),
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&io_conf));
    gpio_config_t io_conf_out = {
        .mode = GPIO_MODE_OUTPUT,
        .pin_bit_mask = (1ULL << LED_PIN) | (1ULL << BUZZER_PIN),
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&io_conf_out));

    gpio_set_level(LED_PIN, 0);
    gpio_set_level(BUZZER_PIN, 1); // buzzer active-low in original code
}

static adc_oneshot_unit_handle_t adc1_handle = NULL;

static void adc_init(void)
{
    adc_oneshot_unit_init_cfg_t init_cfg = {
        .unit_id = ADC_UNIT_1,
    };
    ESP_ERROR_CHECK(adc_oneshot_new_unit(&init_cfg, &adc1_handle));

    adc_oneshot_chan_cfg_t chan_cfg = {
        .bitwidth = ADC_BITWIDTH_DEFAULT,
        .atten = ADC_ATTEN_DB_12,
    };
    ESP_ERROR_CHECK(adc_oneshot_config_channel(adc1_handle, ADC_CHANNEL, &chan_cfg));

    //ESP_LOGI(TAG, "ADC oneshot init (channel=%d, atten=%d)", ADC_CHANNEL, ADC_ATTEN);
}

// ----------------------------------------------------- //
// Task đọc ADC và gửi vào hàng đợi
// ----------------------------------------------------- //
static void adc_task(void *pvParameters)
{
    const float sample_ms = 1000.0f / ADC_SAMPLE_RATE;      // ~6.666 ms
    TickType_t sample_interval = pdMS_TO_TICKS((int)(sample_ms + 0.5f));
    if (sample_interval < 1) sample_interval = 1;

    int raw = 0;
    esp_err_t ret;
    TickType_t last_wake = xTaskGetTickCount();

    while (1)
    {
        ret = adc_oneshot_read(adc1_handle, ADC_CHANNEL, &raw);
        if (ret == ESP_OK)
        {
            xQueueSend(xQueueECG, &raw, 0);
            // Optional: debug print, comment out if too verbose
            printf("%d\n", raw);
        }
        // Duy trì sampling chính xác
vTaskDelayUntil(&last_wake, sample_interval);
    }
}

// ----------------------------------------------------- //
// Task xử lý AI với cửa sổ trượt
// ----------------------------------------------------- //
static void ai_task(void *pvParameters)
{
    float buffer[WINDOW_SIZE] = {0};
    int index = 0;
    int received_value = 0;
    bool buffer_full = false;

    int ktt = 0;
    int k = 0;
    int64_t rising_start_time = 0;
    int64_t alert_start_time = 0;
    bool alert_active = false;

    // For state-change notifications (so we only notify once on change)
    bool last_alert_state = false;

    typedef struct {
        char payload[NOTIFY_MSG_LEN];
    } notify_msg_t;

    while (1)
    {
        if (xQueueReceive(xQueueECG, &received_value, portMAX_DELAY))
        {
            
            // Nếu buffer chưa đủ 200 mẫu → lưu vào và tăng index
            if (!buffer_full)
            {
                buffer[index++] = (float)received_value;
                //printf("%f\r", buffer[index-1]);
                if (index >= WINDOW_SIZE)
                {
                    buffer_full = true;
                    //ESP_LOGI(TAG, "Đủ 200 mẫu, bắt đầu chạy AI.");
                }
            }
            else
            {
                // Cửa sổ trượt: dịch trái 1 phần tử, thêm phần tử mới cuối cùng
                memmove(&buffer[0], &buffer[1], (WINDOW_SIZE - 1) * sizeof(float));
                buffer[WINDOW_SIZE - 1] = (float)received_value;

                if (k == 0)
                {
                    // === GỌI AI ===
                    int pred = forward(buffer);
                    // In kết quả phân loại
                    const char *labels[] = {"flat", "falling", "rising"};
                    //ESP_LOGI(TAG, "Kết quả phân loại: %s", labels[pred]);

                    if (pred == 2) // rising
                    {
                        if (rising_start_time == 0 || ktt == 2)
                        {
                            rising_start_time = esp_timer_get_time();
                            ktt = 1;
                        }
                    }
                    else if (pred == 1) // falling
                    {
                        rising_start_time = 0;
                        // reset alert and outputs
                        if (alert_active) {
                            alert_active = false;
                            gpio_set_level(LED_PIN, 0);
                            gpio_set_level(BUZZER_PIN, 1);
                        }
                    }
                    else if (pred == 0 && ktt == 1) // flat
                    {
                        ktt = 2;
                    }

                    // Nếu rising quá ALERT_DELAY_MS → bật cảnh báo
                    if (rising_start_time > 0 && !alert_active)
                    {
                    int64_t elapsed_ms = (esp_timer_get_time() - rising_start_time) / 1000;
                        if (elapsed_ms >= ALERT_DELAY_MS)
                        {
                            //ESP_LOGW(TAG, "⚠️ Phát hiện nhắm mắt → bật cảnh báo!");
                            alert_active = true;
                            alert_start_time = esp_timer_get_time();
                            gpio_set_level(LED_PIN, 1);
                            gpio_set_level(BUZZER_PIN, 0);
                        }
                    }

                    // Nếu đang cảnh báo → tắt sau ALERT_ON_MS
                    if (alert_active)
                    {
                        int64_t alert_elapsed = (esp_timer_get_time() - alert_start_time) / 1000;
                        if (alert_elapsed >= ALERT_ON_MS)
                        {
                            gpio_set_level(LED_PIN, 0);
                            gpio_set_level(BUZZER_PIN, 1);
                            alert_active = false;
                            rising_start_time = 0;
                            //ESP_LOGI(TAG, "Tắt cảnh báo sau %d ms.", ALERT_ON_MS);
                        }
                    }

                    // Nếu trạng thái cảnh báo thay đổi -> gửi message vào queue notify
                    if (alert_active != last_alert_state)
                    {
                        notify_msg_t nmsg;
                        memset(&nmsg, 0, sizeof(nmsg));
                        if (alert_active)
                        {
                           // snprintf(nmsg.payload, sizeof(nmsg.payload),
                               //      "⚠️ CẢNH BÁO BUỒN NGỦ! Phát hiện nhắm mắt/ buồn ngủ.");
                        }
                        else
                        {
                            //snprintf(nmsg.payload, sizeof(nmsg.payload),
                            //         "👍 Trạng thái an toàn: Người lái đã tỉnh táo trở lại.");
                        }

                        // Try to enqueue (non-blocking). If full, drop the oldest by receiving one then send.
                        if (xQueueSend(xQueueNotify, &nmsg, 0) != pdTRUE)
                        {
                            // Queue full, remove one and try again
                            notify_msg_t tmp;
                            if (xQueueReceive(xQueueNotify, &tmp, 0) == pdTRUE) {
                                xQueueSend(xQueueNotify, &nmsg, 0);
                            }
                        }

                        last_alert_state = alert_active;
                    }

                    // Reset k để chờ lần gọi AI tiếp theo
                    k = 1;
                }
                else
                {
                    k++;
                    if (k >= 9)
                    {
                        k = 0;
                    }
                }
            }
            if (received_value == 0 ) 
            {
                // Xóa buffer về 0
                memset(buffer, 0, sizeof(buffer));
                index = 0;
                buffer_full = false;
                k = 0; // Reset cả bộ đếm nhịp chạy AI
                gpio_set_level(BUZZER_PIN, 1);
                // ESP_LOGW(TAG, "Signal lost (0), buffer reset.");
                continue; // Bỏ qua việc xử lý AI cho đến khi có tín hiệu lại
            }
        }
    }
}

// Biến trạng thái để theo dõi
static bool is_shipping_mode_requested = false;

// Hàm để kích hoạt Shipping Mode (gọi hàm này khi muốn tắt nguồn sâu)
void enter_shipping_mode(void) {
    ESP_LOGW(TAG, "Entering Shipping Mode... Goodbye!");
    // Đợi 1 chút để các task khác kịp log hoặc đẩy dữ liệu
    vTaskDelay(pdMS_TO_TICKS(500));
    gpio_set_level(BQ_SYSOFF_PIN, 1); 
}

static void power_management_task(void *pvParameters)
{
    // Cấu hình GPIO cho BQ24075
    gpio_config_t io_conf = {
        .pin_bit_mask = (1ULL << BQ_SYSOFF_PIN) | (1ULL << BQ_CE_PIN),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_ENABLE, // Giữ thấp mặc định
    };
    gpio_config(&io_conf);

    gpio_config_t in_conf = {
        .pin_bit_mask = (1ULL << BQ_CHG_PIN),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE, // Vì chân CHG là open-drain
    };
    gpio_config(&in_conf);

    // Mặc định ban đầu: Cho phép sạc, chưa vào Shipping mode
    gpio_set_level(BQ_SYSOFF_PIN, 0);
    gpio_set_level(BQ_CE_PIN, 0); 

    bool last_chg_state = true; 

    while (1) {
        int chg_val = gpio_get_level(BQ_CHG_PIN);

        // Logic tự động ngắt sạc khi đầy
        if (chg_val == 1 && last_chg_state == 0) {
            // Trạng thái chuyển từ 0 (đang sạc) lên 1 (đầy)
            ESP_LOGI(TAG, "Pin sạc đầy! Đang ngắt dòng sạc (CE = HIGH)...");
            gpio_set_level(BQ_CE_PIN, 1); // Ngắt sạc
            
            // Gửi thông báo lên App nếu cần thông qua Queue có sẵn của bạn
            /*
            notify_msg_t nmsg;
            snprintf(nmsg.payload, sizeof(nmsg.payload), "Battery Full - Charging Disabled");
            xQueueSend(xQueueNotify, &nmsg, 0);
            */
        } 
        else if (chg_val == 0 && last_chg_state == 1) {
            ESP_LOGI(TAG, "Đang sạc pin...");
            gpio_set_level(BQ_CE_PIN, 0); // Đảm bảo CE thấp để cho phép sạc
        }

        last_chg_state = chg_val;

        // Kiểm tra điều kiện Shipping Mode (ví dụ: nhấn giữ nút hoặc nhận lệnh từ server)
        // if (trigger_condition) enter_shipping_mode();

        vTaskDelay(pdMS_TO_TICKS(1000)); // Kiểm tra mỗi giây 1 lần
    }
}

// ----------------------------------------------------- //
// app_main
// ----------------------------------------------------- //
void app_main(void)
{
    //ESP_LOGI(TAG, "Khởi động chương trình đo ECG (FreeRTOS + AI Sliding Window + HTTP Notify)...");

    // NVS (yêu cầu cho WiFi)
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    // GPIO + ADC init
    gpio_init();
    adc_init();

    // Tạo queue chứa tối đa ECG_QUEUE_SIZE mẫu ADC
    xQueueECG = xQueueCreate(ECG_QUEUE_SIZE, sizeof(int));
    if (xQueueECG == NULL)
    {
       // ESP_LOGE(TAG, "Không thể tạo hàng đợi ECG!");
        return;
    }

    // Tạo queue thông báo
    xQueueNotify = xQueueCreate(NOTIFY_QUEUE_SIZE, sizeof(char[NOTIFY_MSG_LEN]));
    if (xQueueNotify == NULL)
    {
        //ESP_LOGE(TAG, "Không thể tạo hàng đợi Notify!");
        return;
    }

    // Khởi tạo WiFi
    wifi_init_sta();

    // Tạo task gửi thông báo (thực hiện HTTP POST)
   // xTaskCreatePinnedToCore(send_notification_task, "send_notify", 8192, NULL, 5, NULL,1);

    // Tạo task đọc ADC và AI
    xTaskCreatePinnedToCore(adc_task, "ADC Task", 4096, NULL, 6, NULL, 0);
    xTaskCreatePinnedToCore(ai_task,  "AI Task",  12288, NULL, 5, NULL, 1);
    xTaskCreatePinnedToCore(power_management_task, "Power_Task", 2048, NULL, 4, NULL, 1);
    ESP_LOGI(TAG, "Tất cả task đã tạo xong.");
}