/*
 * test_sample_target.cpp
 *
 * Unit test cho hàm sampleTarget — hàm crop & resize ảnh để tạo
 * template/search patch trong object tracking (SGLATrack).
 *
 * File này KHÔNG cần TensorRT hay CUDA. Chỉ cần OpenCV.
 *
 * Biên dịch (g++ trên WSL/Linux):
 *   g++ -std=c++17 -O2 -o test_sample_target test_sample_target.cpp \
 *       $(pkg-config --cflags --libs opencv4)
 *
 * Chạy:
 *   ./test_sample_target
 *
 * ═══════════════════════════════════════════════════════════════════
 *  KIẾN THỨC C++ TRONG FILE NÀY:
 *  - struct (kiểu dữ liệu tự định nghĩa)
 *  - const reference (const cv::Mat&)
 *  - static_cast (chuyển đổi kiểu an toàn)
 *  - std::vector, std::string
 *  - assert() (kiểm tra điều kiện)
 *  - Lambda function (hàm ẩn danh)
 *  - Function pointer / callback pattern
 * ═══════════════════════════════════════════════════════════════════
 */

#include <iostream>
#include <cmath>
#include <cassert>
#include <string>
#include <vector>
#include <functional>   // std::function — cho phép lưu lambda vào biến

#include <opencv2/opencv.hpp>

// ─────────────────────────────────────────────────────────────────────────────
//  Struct BBox — copy từ project SGLATrack
//  Giải thích: struct giống class nhưng mặc định mọi thứ là public.
//  Dùng struct khi bạn chỉ cần lưu dữ liệu đơn giản (POD — Plain Old Data).
// ─────────────────────────────────────────────────────────────────────────────
struct BBox {
    float x, y, w, h;
    // x, y = tọa độ góc trên-trái (top-left)
    // w, h = chiều rộng, chiều cao
};

// ─────────────────────────────────────────────────────────────────────────────
//  Hàm sampleTarget — copy y hệt từ main.cpp của Sgla_tensorrt_cpp
//
//  Mục đích: Cắt (crop) một vùng xung quanh target bbox rồi resize
//            về kích thước cố định (outputSz × outputSz).
//
//  KIẾN THỨC C++:
//  - "const cv::Mat& im"  → nhận bằng REFERENCE (không copy ảnh)
//                           + CONST (hàm hứa không thay đổi im)
//  - "float& resizeFactor" → OUTPUT parameter qua reference
//                            (hàm sẽ ghi giá trị vào biến gọi)
//  - static_cast<int>(...)  → chuyển float → int một cách AN TOÀN
//                             (thay vì (int)x kiểu C, dễ gây bug)
// ─────────────────────────────────────────────────────────────────────────────
cv::Mat sampleTarget(const cv::Mat& im, const BBox& targetBB, float searchAreaFactor,
                     int outputSz, float& resizeFactor) {
    // Bước 1: Tính kích thước vùng crop dựa trên diện tích bbox
    float w = targetBB.w;
    float h = targetBB.h;
    // sqrt(w*h) = cạnh hình vuông có cùng diện tích với bbox
    // nhân với searchAreaFactor để mở rộng vùng nhìn
    float cropSz = std::ceil(std::sqrt(w * h) * searchAreaFactor);

    // Bước 2: Tính tâm bbox
    float cx = targetBB.x + 0.5f * w;   // center x
    float cy = targetBB.y + 0.5f * h;   // center y

    // Bước 3: Tính tọa độ vùng crop (có thể ra ngoài ảnh!)
    int x1 = static_cast<int>(std::round(cx - cropSz * 0.5f));
    int y1 = static_cast<int>(std::round(cy - cropSz * 0.5f));
    int x2 = x1 + static_cast<int>(cropSz);
    int y2 = y1 + static_cast<int>(cropSz);

    // Bước 4: Tính padding nếu crop vượt ra ngoài biên ảnh
    // std::max(0, -x1) → nếu x1 < 0, cần pad bên trái
    int x1_pad = std::max(0, -x1);
    int x2_pad = std::max(0, x2 - im.cols + 1);
    int y1_pad = std::max(0, -y1);
    int y2_pad = std::max(0, y2 - im.rows + 1);

    // Bước 5: Tọa độ crop hợp lệ (nằm trong ảnh)
    int crop_x1 = x1 + x1_pad;
    int crop_y1 = y1 + y1_pad;
    int crop_x2 = x2 - x2_pad;
    int crop_y2 = y2 - y2_pad;

    // Bước 6: Cắt vùng hợp lệ từ ảnh gốc
    // cv::Rect(x, y, width, height) — tạo hình chữ nhật
    cv::Mat imCrop = im(cv::Rect(crop_x1, crop_y1, crop_x2 - crop_x1, crop_y2 - crop_y1));

    // Bước 7: Thêm padding (viền đen) cho phần bị cắt ngoài biên
    cv::Mat imCropPadded;
    cv::copyMakeBorder(imCrop, imCropPadded, y1_pad, y2_pad, x1_pad, x2_pad,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    // Bước 8: Tính resize factor (tỉ lệ thu phóng)
    resizeFactor = static_cast<float>(outputSz) / cropSz;

    // Bước 9: Resize về kích thước cố định
    cv::Mat resized;
    cv::resize(imCropPadded, resized, cv::Size(outputSz, outputSz));
    return resized;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  TEST FRAMEWORK ĐƠN GIẢN
//  KIẾN THỨC C++:
//  - std::function<void()> : kiểu "con trỏ hàm" hiện đại, chứa lambda
//  - Lambda [&]() { ... }  : hàm ẩn danh, capture biến bên ngoài bằng reference
//  - try-catch             : bắt exception (lỗi runtime)
// ═══════════════════════════════════════════════════════════════════════════════

// Biến đếm toàn cục (global) — theo dõi kết quả test
static int g_passed = 0;
static int g_failed = 0;

// Hàm chạy 1 test case
//   name: tên test
//   testFn: lambda/function chứa code test
void runTest(const std::string& name, std::function<void()> testFn) {
    std::cout << "  [RUN ] " << name << std::endl;
    try {
        testFn();     // Gọi lambda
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

// Macro kiểm tra điều kiện — throw exception nếu sai
// __FILE__ và __LINE__ là macro đặc biệt: tên file & dòng hiện tại
#define TEST_ASSERT(cond, msg) \
    if (!(cond)) { \
        throw std::runtime_error( \
            std::string(msg) + " [" + __FILE__ + ":" + std::to_string(__LINE__) + "]"); \
    }

// ═══════════════════════════════════════════════════════════════════════════════
//  HELPER: Tạo ảnh giả để test
//  cv::Mat(rows, cols, type, Scalar) — tạo ảnh với giá trị cố định
//  CV_8UC3 = 8-bit unsigned, 3 channels (BGR)
// ═══════════════════════════════════════════════════════════════════════════════
cv::Mat createTestImage(int height, int width, cv::Scalar color = cv::Scalar(128, 64, 32)) {
    return cv::Mat(height, width, CV_8UC3, color);
}

// Tạo ảnh gradient (mỗi pixel khác nhau) — để kiểm tra crop đúng vùng
cv::Mat createGradientImage(int height, int width) {
    cv::Mat img(height, width, CV_8UC3);
    for (int r = 0; r < height; r++) {
        for (int c = 0; c < width; c++) {
            // Vec3b = vector 3 phần tử kiểu unsigned char (byte)
            img.at<cv::Vec3b>(r, c) = cv::Vec3b(
                static_cast<unsigned char>(c % 256),       // B channel
                static_cast<unsigned char>(r % 256),       // G channel
                static_cast<unsigned char>((r + c) % 256)  // R channel
            );
        }
    }
    return img;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  CÁC TEST CASES
// ═══════════════════════════════════════════════════════════════════════════════

// ─── Test 1: Output size luôn đúng ──────────────────────────────────────────
void test_output_size() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {200, 150, 80, 60};  // bbox nằm hoàn toàn trong ảnh
    float resizeFactor;

    // Test với nhiều outputSz khác nhau
    for (int outSz : {128, 256, 384}) {
        cv::Mat result = sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

        TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                    "Output size phải là " + std::to_string(outSz) + "x" + std::to_string(outSz));

        TEST_ASSERT(result.channels() == 3,
                    "Output phải có 3 channels (BGR)");
    }
}

// ─── Test 2: Resize factor tính đúng ────────────────────────────────────────
void test_resize_factor() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {100, 100, 50, 50};  // bbox vuông 50×50
    float resizeFactor;
    int outSz = 256;

    sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

    // cropSz = ceil(sqrt(50*50) * 2.0) = ceil(100) = 100
    // resizeFactor = 256 / 100 = 2.56
    float expectedCropSz = std::ceil(std::sqrt(50.0f * 50.0f) * 2.0f);
    float expectedFactor = static_cast<float>(outSz) / expectedCropSz;

    float diff = std::abs(resizeFactor - expectedFactor);
    TEST_ASSERT(diff < 1e-4f,
                "resizeFactor sai: got " + std::to_string(resizeFactor) +
                ", expected " + std::to_string(expectedFactor));
}

// ─── Test 3: Edge padding — bbox ở góc trên-trái ───────────────────────────
void test_edge_padding_top_left() {
    cv::Mat img = createTestImage(200, 200, cv::Scalar(100, 100, 100));
    // bbox ở gần góc trên-trái → crop sẽ vượt ra ngoài biên
    BBox bbox = {0, 0, 30, 30};
    float resizeFactor;
    int outSz = 128;

    cv::Mat result = sampleTarget(img, bbox, 4.0f, outSz, resizeFactor);

    // Không được crash! Đây là test quan trọng nhất
    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "Edge padding top-left: output size phải đúng");

    // Kiểm tra góc trên-trái phải là pixel đen (padding)
    cv::Vec3b topLeftPixel = result.at<cv::Vec3b>(0, 0);
    TEST_ASSERT(topLeftPixel[0] == 0 && topLeftPixel[1] == 0 && topLeftPixel[2] == 0,
                "Góc trên-trái phải là đen (padding)");
}

// ─── Test 4: Edge padding — bbox ở góc dưới-phải ───────────────────────────
void test_edge_padding_bottom_right() {
    cv::Mat img = createTestImage(200, 200, cv::Scalar(150, 150, 150));
    // bbox ở gần góc dưới-phải
    BBox bbox = {170, 170, 30, 30};
    float resizeFactor;
    int outSz = 128;

    cv::Mat result = sampleTarget(img, bbox, 4.0f, outSz, resizeFactor);

    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "Edge padding bottom-right: output size phải đúng");

    // Kiểm tra góc dưới-phải phải là pixel đen (padding)
    cv::Vec3b bottomRightPixel = result.at<cv::Vec3b>(outSz - 1, outSz - 1);
    TEST_ASSERT(bottomRightPixel[0] == 0 && bottomRightPixel[1] == 0 && bottomRightPixel[2] == 0,
                "Góc dưới-phải phải là đen (padding)");
}

// ─── Test 5: BBox rất nhỏ (1×1 pixel) ──────────────────────────────────────
void test_tiny_bbox() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {320, 240, 1, 1};  // bbox 1×1 ở giữa ảnh
    float resizeFactor;
    int outSz = 128;

    cv::Mat result = sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "BBox 1×1: output size phải đúng");

    // cropSz = ceil(sqrt(1) * 2) = 2 → resizeFactor = 128/2 = 64
    TEST_ASSERT(resizeFactor > 1.0f,
                "BBox nhỏ → resizeFactor phải lớn (zoom in)");
}

// ─── Test 6: BBox rất lớn (gần full ảnh) ───────────────────────────────────
void test_large_bbox() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {10, 10, 620, 460};  // gần full ảnh
    float resizeFactor;
    int outSz = 256;

    cv::Mat result = sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "BBox lớn: output size phải đúng");

    // cropSz sẽ rất lớn → resizeFactor < 1 (zoom out)
    TEST_ASSERT(resizeFactor < 1.0f,
                "BBox lớn → resizeFactor phải nhỏ (zoom out)");
}

// ─── Test 7: So sánh template factor vs search factor ───────────────────────
void test_template_vs_search_factor() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {200, 150, 80, 60};
    float rf_template, rf_search;
    int outSz = 128;

    // Template: factor = 2.0 (vùng crop nhỏ hơn)
    cv::Mat tmpl = sampleTarget(img, bbox, 2.0f, outSz, rf_template);

    // Search: factor = 4.0 (vùng crop lớn hơn)
    cv::Mat search = sampleTarget(img, bbox, 4.0f, outSz, rf_search);

    // factor lớn hơn → cropSz lớn hơn → resizeFactor nhỏ hơn
    TEST_ASSERT(rf_search < rf_template,
                "Search factor lớn hơn → resizeFactor phải nhỏ hơn template");

    // Cả hai output cùng kích thước
    TEST_ASSERT(tmpl.rows == outSz && search.rows == outSz,
                "Cả template và search đều phải có cùng output size");
}

// ─── Test 8: Content consistency — cùng input → cùng output ─────────────────
void test_deterministic() {
    cv::Mat img = createGradientImage(480, 640);
    BBox bbox = {150, 100, 100, 80};
    float rf1, rf2;
    int outSz = 256;

    cv::Mat result1 = sampleTarget(img, bbox, 2.0f, outSz, rf1);
    cv::Mat result2 = sampleTarget(img, bbox, 2.0f, outSz, rf2);

    // Phải cho ra kết quả giống hệt nhau
    TEST_ASSERT(std::abs(rf1 - rf2) < 1e-6f,
                "Resize factor phải giống nhau khi cùng input");

    // So sánh pixel-by-pixel
    cv::Mat diff;
    cv::absdiff(result1, result2, diff);
    double maxDiff = 0;
    cv::minMaxLoc(diff.reshape(1), nullptr, &maxDiff);  // reshape(1) → single channel

    TEST_ASSERT(maxDiff == 0,
                "Cùng input phải cho ra cùng output (deterministic)");
}

// ─── Test 9: BBox hình chữ nhật dọc (tall) ─────────────────────────────────
void test_tall_bbox() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {300, 100, 20, 200};  // rất cao, rất hẹp
    float resizeFactor;
    int outSz = 128;

    cv::Mat result = sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "BBox dọc: output phải vuông " + std::to_string(outSz) + "×" + std::to_string(outSz));

    // cropSz dựa trên sqrt(w*h) = sqrt(20*200) ≈ 63.2
    float expectedCropSz = std::ceil(std::sqrt(20.0f * 200.0f) * 2.0f);
    float expectedFactor = static_cast<float>(outSz) / expectedCropSz;
    float diff = std::abs(resizeFactor - expectedFactor);
    TEST_ASSERT(diff < 1e-4f,
                "resizeFactor cho BBox dọc phải đúng");
}

// ─── Test 10: BBox hình chữ nhật ngang (wide) ──────────────────────────────
void test_wide_bbox() {
    cv::Mat img = createTestImage(480, 640);
    BBox bbox = {100, 200, 200, 20};  // rất rộng, rất thấp
    float resizeFactor;
    int outSz = 128;

    cv::Mat result = sampleTarget(img, bbox, 2.0f, outSz, resizeFactor);

    TEST_ASSERT(result.rows == outSz && result.cols == outSz,
                "BBox ngang: output phải vuông");
}

// ─── Test 11: Visualize (Xuất ảnh để xem bằng mắt) ─────────────────────────
void test_visualization() {
    // Tạo ảnh gradient màu mè để dễ nhìn
    cv::Mat img = createGradientImage(480, 640);
    
    // Khởi tạo BBox giả lập
    BBox bbox = {150, 100, 200, 150};
    cv::Mat img_drawn = img.clone();
    
    // Vẽ BBox lên ảnh gốc
    cv::rectangle(img_drawn, cv::Rect(bbox.x, bbox.y, bbox.w, bbox.h), cv::Scalar(0, 255, 0), 2);
    
    // Ghi kích thước ảnh và BBox lên ảnh gốc
    char textBuf[256];
    snprintf(textBuf, sizeof(textBuf), "Img: %dx%d | BBox: %.0fx%.0f", img.cols, img.rows, bbox.w, bbox.h);
    cv::putText(img_drawn, textBuf, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);

    // Lưu ảnh gốc
    cv::imwrite("visualize_original.jpg", img_drawn);

    // Gọi hàm crop & resize
    float resizeFactor;
    int outSz = 256;
    float searchAreaFactor = 2.0f;
    cv::Mat result = sampleTarget(img, bbox, searchAreaFactor, outSz, resizeFactor);

    // Vẽ BBox lên ảnh kết quả
    // Để vẽ chuẩn xác, ta tính lại tọa độ góc trái trên cùng (x1, y1) của vùng crop
    float cropSz = std::ceil(std::sqrt(bbox.w * bbox.h) * searchAreaFactor);
    int x1 = static_cast<int>(std::round((bbox.x + 0.5f * bbox.w) - cropSz * 0.5f));
    int y1 = static_cast<int>(std::round((bbox.y + 0.5f * bbox.h) - cropSz * 0.5f));
    
    // Bất kỳ tọa độ x nào trên ảnh gốc đều thành (x - x1) trên ảnh crop, sau đó nhân với resizeFactor
    float new_x = (bbox.x - x1) * resizeFactor;
    float new_y = (bbox.y - y1) * resizeFactor;
    float new_w = bbox.w * resizeFactor;
    float new_h = bbox.h * resizeFactor;

    cv::rectangle(result, cv::Rect(new_x, new_y, new_w, new_h), cv::Scalar(0, 255, 0), 2);

    // Ghi kích thước ảnh và BBox lên ảnh kết quả
    snprintf(textBuf, sizeof(textBuf), "Out: %dx%d | BBox: %.0fx%.0f", outSz, outSz, new_w, new_h);
    cv::putText(result, textBuf, cv::Point(5, 20), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);

    // Lưu ảnh kết quả
    cv::imwrite("visualize_crop_resized.jpg", result);
    
    std::cout << "  -> Đã lưu ảnh: visualize_original.jpg và visualize_crop_resized.jpg" << std::endl;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  MAIN — chạy tất cả test cases
// ═══════════════════════════════════════════════════════════════════════════════
int main() {
    std::cout << "═══════════════════════════════════════════════════════════════\n";
    std::cout << "  TEST SUITE: sampleTarget — Unit Tests\n";
    std::cout << "  Nguồn gốc: SGLATrack TensorRT C++ (Sgla_tensorrt_cpp)\n";
    std::cout << "═══════════════════════════════════════════════════════════════\n\n";

    // Mỗi cặp {tên, hàm} được đưa vào vector
    // KIẾN THỨC C++:
    //   std::pair<A, B> — cặp 2 giá trị
    //   Dùng {} (initializer list) để tạo pair ngắn gọn
    std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"01. Output size đúng (128, 256, 384)",   test_output_size},
        {"02. Resize factor tính đúng",            test_resize_factor},
        {"03. Edge padding — góc trên-trái",       test_edge_padding_top_left},
        {"04. Edge padding — góc dưới-phải",       test_edge_padding_bottom_right},
        {"05. BBox rất nhỏ (1×1 pixel)",           test_tiny_bbox},
        {"06. BBox rất lớn (gần full ảnh)",        test_large_bbox},
        {"07. Template factor vs Search factor",   test_template_vs_search_factor},
        {"08. Deterministic (cùng input → output)",test_deterministic},
        {"09. BBox hình dọc (tall)",               test_tall_bbox},
        {"10. BBox hình ngang (wide)",             test_wide_bbox},
        {"11. Visualize Crop & Resize",            test_visualization},
    };

    for (auto& [name, fn] : tests) {   // structured binding (C++17)
        runTest(name, fn);
    }

    // ── Kết quả tổng hợp ─────────────────────────────────────────────────────
    std::cout << "\n═══════════════════════════════════════════════════════════════\n";
    std::cout << "  KẾT QUẢ: " << g_passed << " PASSED, " << g_failed << " FAILED"
              << " / " << (g_passed + g_failed) << " total\n";
    std::cout << "═══════════════════════════════════════════════════════════════\n";

    return (g_failed > 0) ? 1 : 0;
}
