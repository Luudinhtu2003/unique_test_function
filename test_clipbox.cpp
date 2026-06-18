/*
 * test_clipbox.cpp
 *
 * Unit test cho hàm clipBox — hàm đảm bảo Bounding Box không vượt quá
 * giới hạn của bức ảnh (tránh lỗi out-of-bounds).
 *
 * Biên dịch (vì có hàm visualize nên cần OpenCV):
 *   g++ -std=c++17 -O2 -o test_clipbox test_clipbox.cpp $(pkg-config --cflags --libs opencv4)
 *
 * Chạy:
 *   ./test_clipbox
 */

#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <cassert>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>

struct BBox {
    float x, y, w, h;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Hàm clipBox — copy từ main.cpp của Sgla_tensorrt_cpp
//
//  Mục đích: Cắt gọt BBox sao cho nó nằm trọn trong ảnh (kích thước W x H),
//            với một khoảng cách an toàn tối thiểu (margin).
// ─────────────────────────────────────────────────────────────────────────────
BBox clipBox(const BBox& box, int H, int W, int margin = 10) {
    float x1 = box.x;
    float y1 = box.y;
    float x2 = x1 + box.w;
    float y2 = y1 + box.h;

    // Giới hạn x1, y1, x2, y2 không được vượt quá viền ảnh
    x1 = std::min(std::max(0.0f, x1), static_cast<float>(W - margin));
    x2 = std::min(std::max(static_cast<float>(margin), x2), static_cast<float>(W));
    y1 = std::min(std::max(0.0f, y1), static_cast<float>(H - margin));
    y2 = std::min(std::max(static_cast<float>(margin), y2), static_cast<float>(H));

    // Tính lại chiều dài, rộng mới. Đảm bảo ít nhất bằng margin.
    float nw = std::max(static_cast<float>(margin), x2 - x1);
    float nh = std::max(static_cast<float>(margin), y2 - y1);

    return {x1, y1, nw, nh};
}

// ═══════════════════════════════════════════════════════════════════════════════
//  TEST FRAMEWORK
// ═══════════════════════════════════════════════════════════════════════════════
static int g_passed = 0;
static int g_failed = 0;

void runTest(const std::string& name, std::function<void()> testFn) {
    std::cout << "  [RUN ] " << name << std::endl;
    try {
        testFn();
        g_passed++;
        std::cout << "  [PASS] " << name << std::endl;
    } catch (const std::exception& e) {
        g_failed++;
        std::cout << "  [FAIL] " << name << " — " << e.what() << std::endl;
    } catch (...) {
        g_failed++;
        std::cout << "  [FAIL] " << name << " — unknown error" << std::endl;
    }
}

#define TEST_ASSERT(cond, msg) \
    if (!(cond)) { \
        throw std::runtime_error( \
            std::string(msg) + " [" + __FILE__ + ":" + std::to_string(__LINE__) + "]"); \
    }

// ═══════════════════════════════════════════════════════════════════════════════
//  CÁC TEST CASES
// ═══════════════════════════════════════════════════════════════════════════════

void test_normal_box() {
    // BBox nằm an toàn ở giữa ảnh
    BBox box = {100, 100, 50, 50};
    BBox res = clipBox(box, 480, 640);
    
    TEST_ASSERT(res.x == 100 && res.y == 100 && res.w == 50 && res.h == 50,
                "BBox bình thường không được bị thay đổi");
}

void test_out_left() {
    // BBox bị lẹm sang trái (x âm)
    BBox box = {-20, 100, 50, 50};
    BBox res = clipBox(box, 480, 640);
    
    // x1 sẽ bị ép về 0. x2 = 30. Vậy width mới = 30.
    TEST_ASSERT(res.x == 0 && res.w == 30,
                "BBox lẹm trái: x phải bị ép về 0, w giảm đi");
}

void test_out_top() {
    // BBox bị lẹm lên trên (y âm)
    BBox box = {100, -50, 50, 100};
    BBox res = clipBox(box, 480, 640);
    
    // y1 ép về 0, y2 = 50. Height = 50.
    TEST_ASSERT(res.y == 0 && res.h == 50,
                "BBox lẹm trên: y phải bị ép về 0, h giảm đi");
}

void test_out_right() {
    // BBox lẹm sang phải (x + w > W)
    BBox box = {600, 100, 100, 50};
    BBox res = clipBox(box, 480, 640); // W = 640
    
    // x1 = 600, x2 = 700 -> ép về 640. Width = 40.
    TEST_ASSERT(res.x == 600 && res.w == 40,
                "BBox lẹm phải: x giữ nguyên, w bị ép cho vừa ảnh");
}

void test_out_bottom() {
    // BBox lẹm xuống dưới
    BBox box = {100, 450, 50, 100};
    BBox res = clipBox(box, 480, 640); // H = 480
    
    // y1 = 450, y2 = 550 -> ép về 480. Height = 30.
    TEST_ASSERT(res.y == 450 && res.h == 30,
                "BBox lẹm dưới: y giữ nguyên, h bị ép cho vừa ảnh");
}

void test_completely_outside_image() {
    // BBox nằm hoàn toàn ở ngoài ảnh (x rất lớn)
    BBox box = {1000, 100, 50, 50};
    BBox res = clipBox(box, 480, 640, 10); // margin = 10
    
    // x1 = 1000 -> ép về W - margin = 630.
    // x2 = 1050 -> ép về W = 640.
    // Width = 640 - 630 = 10 (bằng margin).
    TEST_ASSERT(res.x == 630 && res.w == 10,
                "BBox nằm ngoài ảnh hoàn toàn: phải ép sát mép và giữ kích thước bằng margin");
}

void test_too_small_box() {
    // BBox có kích thước nhỏ hơn margin
    BBox box = {100, 100, 2, 2};
    BBox res = clipBox(box, 480, 640, 10);
    
    // Width và height phải bị ép tối thiểu bằng margin
    TEST_ASSERT(res.w == 10 && res.h == 10,
                "BBox quá nhỏ: w, h phải được nâng lên tối thiểu bằng margin (10)");
}

void test_custom_margin() {
    // Thử margin khác mặc định
    BBox box = {1000, 100, 50, 50};
    int custom_margin = 25;
    BBox res = clipBox(box, 480, 640, custom_margin); 
    
    TEST_ASSERT(res.w == 25,
                "Nếu truyền margin=25, w tối thiểu phải bằng 25");
}

// ─── Test 09: Visualize (Trực quan hóa cách clipBox cắt gọt) ──────────────────
void test_visualization() {
    int W = 640;
    int H = 480;
    int margin = 10;
    
    // Tạo một canvas lớn hơn ảnh thật để có thể nhìn thấy phần "văng ra ngoài"
    int canvas_W = 800;
    int canvas_H = 600;
    int offset_x = (canvas_W - W) / 2;
    int offset_y = (canvas_H - H) / 2;

    cv::Mat canvas(canvas_H, canvas_W, CV_8UC3, cv::Scalar(40, 40, 40));
    
    // Vẽ viền Camera frame 640x480 (Màu trắng)
    cv::rectangle(canvas, cv::Rect(offset_x, offset_y, W, H), cv::Scalar(255, 255, 255), 2);
    cv::putText(canvas, "Camera Frame (640x480)", cv::Point(offset_x + 10, offset_y + 30), 
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
                
    // Vẽ đường viền an toàn margin = 10 (Màu xám)
    cv::rectangle(canvas, cv::Rect(offset_x + margin, offset_y + margin, W - 2*margin, H - 2*margin), 
                  cv::Scalar(100, 100, 100), 1);

    // Tạo BBox bị lẹm ra góc dưới bên phải
    BBox bad_box = {550, 400, 200, 150};
    BBox good_box = clipBox(bad_box, H, W, margin);

    // Vẽ bad_box (Màu Đỏ)
    cv::rectangle(canvas, cv::Rect(offset_x + bad_box.x, offset_y + bad_box.y, bad_box.w, bad_box.h), 
                  cv::Scalar(0, 0, 255), 2);
    char textBuf[256];
    snprintf(textBuf, sizeof(textBuf), "Bad Box: %.0fx%.0f", bad_box.w, bad_box.h);
    cv::putText(canvas, textBuf, cv::Point(offset_x + bad_box.x, offset_y + bad_box.y - 10), 
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);

    // Vẽ good_box (Màu Xanh lá)
    cv::rectangle(canvas, cv::Rect(offset_x + good_box.x, offset_y + good_box.y, good_box.w, good_box.h), 
                  cv::Scalar(0, 255, 0), 2);
    snprintf(textBuf, sizeof(textBuf), "Clipped: %.0fx%.0f", good_box.w, good_box.h);
    cv::putText(canvas, textBuf, cv::Point(offset_x + good_box.x - 120, offset_y + good_box.y + 30), 
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);

    cv::imwrite("visualize_clipbox.jpg", canvas);
    std::cout << "  -> Đã lưu ảnh: visualize_clipbox.jpg" << std::endl;
}

int main() {
    std::cout << "═══════════════════════════════════════════════════════════════\n";
    std::cout << "  TEST SUITE: clipBox — Unit Tests\n";
    std::cout << "═══════════════════════════════════════════════════════════════\n\n";

    std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"01. Box bình thường ở giữa ảnh",         test_normal_box},
        {"02. Box lẹm ra lề trái (x < 0)",         test_out_left},
        {"03. Box lẹm ra lề trên (y < 0)",         test_out_top},
        {"04. Box lẹm ra lề phải (x+w > W)",       test_out_right},
        {"05. Box lẹm ra lề dưới (y+h > H)",       test_out_bottom},
        {"06. Box nằm văng hoàn toàn ra ngoài",    test_completely_outside_image},
        {"07. Box có kích thước < margin",         test_too_small_box},
        {"08. Thử tham số margin tùy chọn",        test_custom_margin},
        {"09. Visualize (Trực quan hóa cắt gọt)",  test_visualization},
    };

    for (auto& [name, fn] : tests) {
        runTest(name, fn);
    }

    std::cout << "\n═══════════════════════════════════════════════════════════════\n";
    std::cout << "  KẾT QUẢ: " << g_passed << " PASSED, " << g_failed << " FAILED"
              << " / " << (g_passed + g_failed) << " total\n";
    std::cout << "═══════════════════════════════════════════════════════════════\n";

    return (g_failed > 0) ? 1 : 0;
}
