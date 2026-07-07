// OpenCVtest.cpp : 此檔案包含 'main' 函式。程式會於該處開始執行及結束執行。
//

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <queue>

using namespace cv;
using namespace std;

//分段線性
Mat piecewiseLinearTransform(const Mat& grayImage, int r1, int s1, int r2, int s2)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);
            double newValue;

            if (oldValue <= r1) {
                // 第一段: 0 ~ r1 對應到 0 ~ s1
                newValue = (double)s1 / r1 * oldValue;
            }
            else if (oldValue <= r2) {
                // 第二段: r1 ~ r2 對應到 s1 ~ s2
                newValue = (double)(s2 - s1) / (r2 - r1) * (oldValue - r1) + s1;
            }
            else {
                // 第三段: r2 ~ 255 對應到 s2 ~ 255
                newValue = (double)(255 - s2) / (255 - r2) * (oldValue - r2) + s2;
            }

            result.at<uchar>(y, x) = saturate_cast<uchar>(newValue);
        }
    }

    return result;
}

//gray scale threshold
Mat thresholdTransform(const Mat& grayImage, int thresholdValue)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);

            uchar newValue;

            if (oldValue >= thresholdValue) {
                newValue = 255;
            }
            else {
                newValue = 0;
            }

            result.at<uchar>(y, x) = newValue;
        }
    }

    return result;
}

//線性變換
Mat linearTransform(const Mat& grayImage, double alpha, int beta)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);

            uchar newValue = saturate_cast<uchar>(
                alpha * oldValue + beta
            );

            result.at<uchar>(y, x) = newValue;
        }
    }
    return result;
}

//對數變換
Mat logTransform(const Mat& grayImage)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    double c = 255.0 / log(1.0 + 255.0);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);

            uchar newValue = saturate_cast<uchar>(
                c * log(1.0 + oldValue)
            );

            result.at<uchar>(y, x) = newValue;
        }
    }

    return result;
}

//gamma變換
Mat gammaTransform(const Mat& grayImage, double gamma, double esp)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);

            double normalized = oldValue / 255.0;

            double transformed = pow(normalized + esp, gamma);

            // 再轉回 0~255
            uchar newValue = saturate_cast<uchar>(
                transformed * 255.0
            );

            result.at<uchar>(y, x) = newValue;
        }
    }

    return result;
}

//畫成直方圖
Mat createGrayHistogram(const Mat& grayImage)
{
    vector<int> hist(256, 0);

    // 1. 統計灰階值出現次數
    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar value = grayImage.at<uchar>(y, x);
            hist[value]++;
        }
    }

    // 2. 找最大值
    int maxCount = 0;
    for (int i = 0; i < 256; i++) {
        if (hist[i] > maxCount) {
            maxCount = hist[i];
        }
    }

    // 3. 建立直方圖影像
    int histWidth = 512;
    int histHeight = 400;
    int binWidth = histWidth / 256;

    Mat histImage(histHeight, histWidth, CV_8UC1, Scalar(255));

    // 4. 畫柱狀圖
    for (int i = 0; i < 256; i++) {
        int barHeight = cvRound((double)hist[i] / maxCount * histHeight);

        rectangle(
            histImage,
            Point(i * binWidth, histHeight - barHeight),
            Point((i + 1) * binWidth - 1, histHeight),
            Scalar(0),
            FILLED
        );
    }

    return histImage;
}

//直方圖均衡化
Mat histogramEqualization(const Mat& grayImage)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    // 1. 統計 histogram
    vector<int> hist(256, 0);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar value = grayImage.at<uchar>(y, x);
            hist[value]++;
        }
    }

    // 2. 計算 CDF，也就是累積直方圖
    vector<int> cdf(256, 0);

    cdf[0] = hist[0];

    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + hist[i];
    }

    // 3. 找到第一個不是 0 的 CDF 值
    int cdfMin = 0;

    for (int i = 0; i < 256; i++) {
        if (cdf[i] != 0) {
            cdfMin = cdf[i];
            break;
        }
    }

    // 4. 總像素數
    int totalPixels = grayImage.rows * grayImage.cols;

    // 5. 建立灰階映射表
    vector<uchar> mapping(256, 0);

    for (int i = 0; i < 256; i++) {
        double newValue = (double)(cdf[i] - cdfMin) / (totalPixels - cdfMin) * 255.0;

        mapping[i] = saturate_cast<uchar>(newValue);
    }

    // 6. 根據 mapping 轉換每個 pixel
    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            uchar oldValue = grayImage.at<uchar>(y, x);
            result.at<uchar>(y, x) = mapping[oldValue];
        }
    }

    return result;
}

// 直方圖規定化
Mat histogramSpecification(const Mat& sourceGray, const Mat& targetGray)
{
    // 1. 統計 source histogram
    vector<int> sourceHist(256, 0);
    for (int y = 0; y < sourceGray.rows; y++) {
        for (int x = 0; x < sourceGray.cols; x++) {
            uchar value = sourceGray.at<uchar>(y, x);
            sourceHist[value]++;
        }
    }

    // 2. 統計 target histogram
    vector<int> targetHist(256, 0);
    for (int y = 0; y < targetGray.rows; y++) {
        for (int x = 0; x < targetGray.cols; x++) {
            uchar value = targetGray.at<uchar>(y, x);
            targetHist[value]++;
        }
    }

    // 3. 計算 source CDF
    vector<double> sourceCDF(256, 0.0);
    int sourceTotal = sourceGray.rows * sourceGray.cols;

    sourceCDF[0] = (double)sourceHist[0] / sourceTotal;

    for (int i = 1; i < 256; i++) {
        sourceCDF[i] = sourceCDF[i - 1] + (double)sourceHist[i] / sourceTotal;
    }

    // 4. 計算 target CDF
    vector<double> targetCDF(256, 0.0);
    int targetTotal = targetGray.rows * targetGray.cols;

    targetCDF[0] = (double)targetHist[0] / targetTotal;

    for (int i = 1; i < 256; i++) {
        targetCDF[i] = targetCDF[i - 1] + (double)targetHist[i] / targetTotal;
    }

    // 5. 建立 mapping
    vector<uchar> mapping(256, 0);

    for (int i = 0; i < 256; i++) {
        double sourceValue = sourceCDF[i];

        double minDiff = 1.0;
        int matchedGray = 0;

        for (int j = 0; j < 256; j++) {
            double diff = abs(sourceValue - targetCDF[j]);

            if (diff < minDiff) {
                minDiff = diff;
                matchedGray = j;
            }
        }

        mapping[i] = saturate_cast<uchar>(matchedGray);
    }

    // 6. 根據 mapping 轉換 source image
    Mat result(sourceGray.rows, sourceGray.cols, CV_8UC1);

    for (int y = 0; y < sourceGray.rows; y++) {
        for (int x = 0; x < sourceGray.cols; x++) {
            uchar oldValue = sourceGray.at<uchar>(y, x);
            result.at<uchar>(y, x) = mapping[oldValue];
        }
    }

    return result;
}

//轉灰階
Mat convertToGray(const Mat& colorImage)
{
    Mat gray(colorImage.rows, colorImage.cols, CV_8UC1);

    for (int y = 0; y < colorImage.rows; y++) {
        for (int x = 0; x < colorImage.cols; x++) {
            Vec3b pixel = colorImage.at<Vec3b>(y, x);

            uchar B = pixel[0];
            uchar G = pixel[1];
            uchar R = pixel[2];

            uchar grayValue = static_cast<uchar>(
                0.114 * B + 0.587 * G + 0.299 * R
                );

            gray.at<uchar>(y, x) = grayValue;
        }
    }

    return gray;
}

//平移
Mat translateImage(const Mat& grayImage, int dx, int dy)
{
    //Mat result;

    //Mat translationMatrix = (Mat_<double>(2, 3) <<
    //    1, 0, dx,
    //    0, 1, dy
    //    );

    //warpAffine(
    //    image, // 來源
    //    result, // 輸出
    //    translationMatrix, // 變換矩陣
    //    image.size() // 大小
    //);
    Mat result(grayImage.rows, grayImage.cols, grayImage.type(), Scalar(0));

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            int newX = x + dx;
            int newY = y + dy;

            if (newX >= 0 && newX < grayImage.cols &&
                newY >= 0 && newY < grayImage.rows) {
                result.at<uchar>(newY, newX) = grayImage.at<uchar>(y, x);
            }
        }
    }
    return result;
}

// 鏡像
Mat mirrorGrayHorizontalManual(const Mat& grayImage)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1);

    for (int y = 0; y < grayImage.rows; y++) {
        for (int x = 0; x < grayImage.cols; x++) {
            int newX = grayImage.cols - 1 - x;
            result.at<uchar>(y, newX) = grayImage.at<uchar>(y, x);
            //int newY = image.rows - 1 - y;
            //result.at<Vec3b>(newY, x) = image.at<Vec3b>(y, x);
        }
    }

    return result;
}

// 轉置
Mat transposeImageManual(const Mat& image)
{
    Mat result(image.cols, image.rows, image.type());

    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {

            if (image.channels() == 1) {
                result.at<uchar>(x, y) = image.at<uchar>(y, x);
            }
            else if (image.channels() == 3) {
                result.at<Vec3b>(x, y) = image.at<Vec3b>(y, x);
            }
        }
    }

    return result;
}

// 縮放
Mat scaleGrayImage(const Mat& grayImage, double scaleX, double scaleY)
{
    int newRows = static_cast<int>(grayImage.rows * scaleY);
    int newCols = static_cast<int>(grayImage.cols * scaleX);

    Mat result(newRows, newCols, CV_8UC1);

    for (int y = 0; y < newRows; y++) {
        for (int x = 0; x < newCols; x++) {

            int oldX = static_cast<int>(x / scaleX);
            int oldY = static_cast<int>(y / scaleY);

            result.at<uchar>(y, x) = grayImage.at<uchar>(oldY, oldX);
        }
    }

    return result;
}

//旋轉
Mat rotateGrayImage(const Mat& grayImage, double angle)
{
    int rows = grayImage.rows;
    int cols = grayImage.cols;

    Mat result(rows, cols, CV_8UC1, Scalar(0));

    // 角度轉弧度
    double rad = angle * CV_PI / 180.0;

    double cosx= cos(rad);
    double cosy = sin(rad);

    // 圖片中心
    int centerX = cols / 2;
    int centerY = rows / 2;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            // 先把新圖座標平移到以中心為原點
            int newX = x - centerX;
            int newY = y - centerY;

            int oldX = newX * cosx + newY * cosy + centerX + 0.5;
            int oldY = newY * cosx - newX * cosy + centerY + 0.5;

            // 如果原圖座標在範圍內，就取值
            if (oldX >= 0 && oldX < cols &&
                oldY >= 0 && oldY < rows) {
                result.at<uchar>(y, x) = grayImage.at<uchar>(oldY, oldX);
            }
        }
    }

    return result;
}

//均值濾波
Mat meanFilter3x3(const Mat& grayImage)
{
    Mat result(grayImage.rows, grayImage.cols, CV_8UC1, Scalar(0));

    for (int y = 1; y < grayImage.rows -1; y++) {
        for (int x = 1; x < grayImage.cols -1; x++) {

            int sum = 0;
            int count = 0;

            // 掃描 3x3 鄰域
            for (int fy = -1; fy < 2; fy++) {
                for (int fx = -1; fx < 2; fx++) {
                    int ny = y + fy;
                    int nx = x + fx;
                    sum += grayImage.at<uchar>(ny, nx);
                    count++;
                }
            }

            result.at<uchar>(y, x) = static_cast<uchar>(sum / count);
        }
    }

    return result;
}

//高斯平滑
Mat gaussianSmooth3x3(const Mat& grayImage)
{
    Mat result = grayImage.clone();

    int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int kernelSum = 16;

    for (int y = 1; y < grayImage.rows - 1; y++) {
        for (int x = 1; x < grayImage.cols - 1; x++) {

            int sum = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {

                    int pixelValue = grayImage.at<uchar>(y + ky, x + kx);

                    int weight = kernel[ky + 1][kx + 1];

                    sum += pixelValue * weight;
                }
            }

            result.at<uchar>(y, x) = static_cast<uchar>(sum / kernelSum);
        }
    }

    return result;
}

// 中值濾波
Mat medianFilter3x3(const Mat& grayImage)
{
    Mat result = grayImage.clone();

    for (int y = 1; y < grayImage.rows - 1; y++) {
        for (int x = 1; x < grayImage.cols - 1; x++) {

            vector<uchar> values;

            // 取出 3x3 鄰域
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    values.push_back(grayImage.at<uchar>(y + dy, x + dx));
                }
            }

            // 排序
            sort(values.begin(), values.end());

            // 取中間值，3x3 總共 9 個，第 5 小，也就是 index 4
            result.at<uchar>(y, x) = values[4];
        }
    }

    return result;
}

// sobel梯度銳話
Mat sobelSharpen(const Mat& grayImage, double k)
{
    Mat result = grayImage.clone();

    int Gx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    int Gy[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    for (int y = 1; y < grayImage.rows - 1; y++) {
        for (int x = 1; x < grayImage.cols - 1; x++) {

            int sumX = 0;
            int sumY = 0;

            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {

                    int pixelValue = grayImage.at<uchar>(y + dy, x + dx);

                    sumX += pixelValue * Gx[dy + 1][dx + 1];
                    sumY += pixelValue * Gy[dy + 1][dx + 1];
                }
            }

            // 梯度大小，簡化版可用 abs(sumX) + abs(sumY)
            int gradient = abs(sumX) + abs(sumY);

            uchar oldValue = grayImage.at<uchar>(y, x);

            // 銳化：原圖 + k * 梯度
            uchar newValue = saturate_cast<uchar>(
                oldValue + k * gradient
            );

            result.at<uchar>(y, x) = newValue;
        }
    }

    return result;
}

// 拉普拉斯
Mat laplacianSharpenGray(const Mat& image, double alpha)
{
    Mat result = image.clone();

    int kernel[3][3] = {
        { -1, -1,  -1 },
        {-1,  8, -1 },
        { -1, -1,  -1 }
    };

    for (int y = 1; y < image.rows - 1; y++) {
        for (int x = 1; x < image.cols - 1; x++) {

            int lap = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int pixel = image.at<uchar>(y + ky, x + kx);
                    int weight = kernel[ky + 1][kx + 1];

                    lap += pixel * weight;
                }
            }

            int original = image.at<uchar>(y, x);

            int value = original + alpha * lap;

            result.at<uchar>(y, x) = saturate_cast<uchar>(value);
        }
    }

    return result;
}

// LoG
Mat laplacianOfGaussian(const Mat& image)
{
    Mat blurred = gaussianSmooth3x3(image);
    Mat result = laplacianSharpenGray(blurred, 1.0);

    return result;
}

// FFT 1D
const double PI = acos(-1.0);
void FFT1D(vector<complex<double>>& data, bool inverse)
{
    int n = data.size();

    // 1. Bit-reversal reorder
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;

        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if (i < j) {
            swap(data[i], data[j]);
        }
    }

    // 2. Butterfly operation
    for (int len = 2; len <= n; len <<= 1) {
        double angle = 2.0 * PI / len;

        if (!inverse) {
            angle = -angle;   // FFT 用負號
        }

        complex<double> wLen(cos(angle), sin(angle));

        for (int i = 0; i < n; i += len) {
            complex<double> w(1.0, 0.0);

            for (int j = 0; j < len / 2; j++) {
                complex<double> even = data[i + j];
                complex<double> odd = data[i + j + len / 2] * w;

                data[i + j] = even + odd;
                data[i + j + len / 2] = even - odd;

                w *= wLen;
            }
        }
    }

    // 3. IFFT 要除以 n
    if (inverse) {
        for (int i = 0; i < n; i++) {
            data[i] /= n;
        }
    }
}

//FFT 2D
void FFT2D(vector<vector<complex<double>>>& data, bool inverse)
{
    int rows = data.size();
    int cols = data[0].size();

    // 對每一列做 1D FFT
    for (int y = 0; y < rows; y++) {
        FFT1D(data[y], inverse);
    }

    // 對每一行做 1D FFT
    for (int x = 0; x < cols; x++) {
        vector<complex<double>> col(rows);

        for (int y = 0; y < rows; y++) {
            col[y] = data[y][x];
        }

        FFT1D(col, inverse);

        for (int y = 0; y < rows; y++) {
            data[y][x] = col[y];
        }
    }
}

// FFT shift
void fftShift(vector<vector<complex<double>>>& data)
{
    int rows = data.size();
    int cols = data[0].size();

    int halfRows = rows / 2;
    int halfCols = cols / 2;

    for (int y = 0; y < halfRows; y++) {
        for (int x = 0; x < halfCols; x++) {

            // 左上 <-> 右下
            swap(data[y][x],
                data[y + halfRows][x + halfCols]);

            // 右上 <-> 左下
            swap(data[y][x + halfCols],
                data[y + halfRows][x]);
        }
    }
}

// 理想低通
void applyIdealLowPass(vector<vector<complex<double>>>& data, double D0)
{
    int rows = data.size();
    int cols = data[0].size();

    int centerY = rows / 2;
    int centerX = cols / 2;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            double distance = sqrt(
                (x - centerX) * (x - centerX) +
                (y - centerY) * (y - centerY)
            );

            if (distance > D0) {
                data[y][x] = complex<double>(0.0, 0.0);
            }
        }
    }
}

//高斯低通
void applyGaussianLowPass(vector<vector<complex<double>>>& data, double D0)
{
    int rows = data.size();
    int cols = data[0].size();

    int centerY = rows / 2;
    int centerX = cols / 2;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            double distance2 =
                (x - centerX) * (x - centerX) +
                (y - centerY) * (y - centerY);

            double H = exp(-distance2 / (2.0 * D0 * D0));

            data[y][x] *= H;
        }
    }
}

// 高斯高通
void applyGaussianHighPass(vector<vector<complex<double>>>& data, double D0)
{
    int rows = data.size();
    int cols = data[0].size();

    int centerY = rows / 2;
    int centerX = cols / 2;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            double distance2 =
                (x - centerX) * (x - centerX) +
                (y - centerY) * (y - centerY);

            double lowPass = exp(-distance2 / (2.0 * D0 * D0));

            double highPass = 1.0 - lowPass;

            data[y][x] *= highPass;
        }
    }
}

//拉普拉斯
void applyFrequencyLaplacian(vector<vector<complex<double>>>& data)
{
    int rows = data.size();
    int cols = data[0].size();

    int centerY = rows / 2;
    int centerX = cols / 2;

    const double PI = acos(-1.0);

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            // 正規化頻率座標，避免數值太大
            double u = (x - centerX) / static_cast<double>(cols);
            double v = (y - centerY) / static_cast<double>(rows);

            double D2 = u * u + v * v;

            double H = -1.0 * D2;

            data[y][x] *= H;
        }
    }
}

//高斯帶阻
void applyGaussianBandReject(vector<vector<complex<double>>>& data, double D0, double W)
{
    int rows = data.size();
    int cols = data[0].size();

    int centerY = rows / 2;
    int centerX = cols / 2;

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            double u = x - centerX;
            double v = y - centerY;

            double D = sqrt(u * u + v * v);

            double H;

            // 避免 D = 0 時除以 0
            if (D == 0) {
                H = 1.0;
            }
            else {
                double numerator = D * D - D0 * D0;
                double denominator = D * W;

                double ratio = numerator / denominator;

                H = 1.0 - exp(-0.5 * ratio * ratio);
            }

            data[y][x] *= H;
        }
    }
}

// 2次方
int nextPowerOfTwo(int n)
{
    int p = 1;

    while (p < n) {
        p <<= 1;
    }

    return p;
}

//理想低通全部
Mat idealLowPassFilterGray(const Mat& gray, double D0)
{
    int originalRows = gray.rows;
    int originalCols = gray.cols;

    int rows = nextPowerOfTwo(originalRows);
    int cols = nextPowerOfTwo(originalCols);

    vector<vector<complex<double>>> data(
        rows,
        vector<complex<double>>(cols, complex<double>(0.0, 0.0))
    );

    // 1. 把灰階圖放進 complex array
    // real = pixel value, imaginary = 0
    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            data[y][x] = complex<double>(
                static_cast<double>(gray.at<uchar>(y, x)),
                0.0
            );
        }
    }

    // 2. 轉到頻率域
    FFT2D(data, false);

    // 3. 把低頻移到中心
    fftShift(data);

    // 4. 套用理想低通濾波器
    applyIdealLowPass(data, D0);

    // 5. 移回原本 FFT 排列
    fftShift(data);

    // 6. 反傅立葉轉回空間域
    FFT2D(data, true);

    // 7. 取 real part，轉回 Mat
    Mat result(originalRows, originalCols, CV_8UC1);

    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {

            double value = data[y][x].real();

            result.at<uchar>(y, x) = saturate_cast<uchar>(value);
        }
    }

    return result;
}

//高斯低通全部
Mat gaussianLowPassFilterGray(const Mat& gray, double D0)
{
    int originalRows = gray.rows;
    int originalCols = gray.cols;

    int rows = nextPowerOfTwo(originalRows);
    int cols = nextPowerOfTwo(originalCols);

    vector<vector<complex<double>>> data(
        rows,
        vector<complex<double>>(cols, complex<double>(0.0, 0.0))
    );

    // 1. 灰階圖轉成 complex array
    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            data[y][x] = complex<double>(
                static_cast<double>(gray.at<uchar>(y, x)),
                0.0
            );
        }
    }

    // 2. 轉到頻率域
    FFT2D(data, false);

    // 3. 把低頻移到中心
    fftShift(data);

    // 4. 套用高斯低通濾波器
    applyGaussianLowPass(data, D0);

    // 5. 移回原本頻譜排列
    fftShift(data);

    // 6. 反傅立葉轉回空間域
    FFT2D(data, true);

    // 7. 取 real part 轉回 Mat
    Mat result(originalRows, originalCols, CV_8UC1);

    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {

            double value = data[y][x].real();

            result.at<uchar>(y, x) = saturate_cast<uchar>(value);
        }
    }

    return result;
}

//高斯高通全部
Mat gaussianHighPassFilterGray(const Mat& gray, double D0)
{
    int originalRows = gray.rows;
    int originalCols = gray.cols;

    int rows = nextPowerOfTwo(originalRows);
    int cols = nextPowerOfTwo(originalCols);

    vector<vector<complex<double>>> data(
        rows,
        vector<complex<double>>(cols, complex<double>(0.0, 0.0))
    );

    // 1. 灰階圖轉成 complex array
    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            data[y][x] = complex<double>(
                static_cast<double>(gray.at<uchar>(y, x)),
                0.0
            );
        }
    }

    // 2. FFT：轉到頻率域
    FFT2D(data, false);

    // 3. shift：把低頻移到中心
    fftShift(data);

    // 4. 套用高斯高通濾波器
    applyGaussianHighPass(data, D0);

    // 5. shift 回原本頻譜排列
    fftShift(data);

    // 6. IFFT：轉回空間域
    FFT2D(data, true);

    // 7. 取 real part，轉回 Mat
    Mat result(originalRows, originalCols, CV_8UC1);

    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {

            double value = data[y][x].real();

            result.at<uchar>(y, x) = saturate_cast<uchar>(value);
        }
    }

    return result;
}

//拉普拉斯全部
Mat frequencyLaplacianFilterGray(const Mat& gray)
{
    int originalRows = gray.rows;
    int originalCols = gray.cols;

    int rows = nextPowerOfTwo(originalRows);
    int cols = nextPowerOfTwo(originalCols);

    vector<vector<complex<double>>> data(
        rows,
        vector<complex<double>>(cols, complex<double>(0.0, 0.0))
    );

    // 1. 灰階圖轉 complex array
    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            data[y][x] = complex<double>(
                static_cast<double>(gray.at<uchar>(y, x)),
                0.0
            );
        }
    }

    // 2. FFT
    FFT2D(data, false);

    // 3. 低頻移到中心
    fftShift(data);

    // 4. 套用頻率域 Laplacian
    applyFrequencyLaplacian(data);

    // 5. 移回原本頻譜排列
    fftShift(data);

    // 6. IFFT
    FFT2D(data, true);

    // 7. Laplacian 結果可能有負值，所以先存 float
    Mat resultFloat(originalRows, originalCols, CV_32F);

    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            double value = data[y][x].real();

            resultFloat.at<float>(y, x) =
                static_cast<float>(abs(value));
        }
    }

    // 8. 為了顯示，把結果 normalize 到 0~255
    Mat result;
    normalize(resultFloat, result, 0, 255, NORM_MINMAX);
    result.convertTo(result, CV_8UC1);

    return result;
}

//高斯帶阻全部
Mat gaussianBandRejectFilterGray(const Mat& gray, double D0, double W)
{
    int originalRows = gray.rows;
    int originalCols = gray.cols;

    int rows = nextPowerOfTwo(originalRows);
    int cols = nextPowerOfTwo(originalCols);

    vector<vector<complex<double>>> data(
        rows,
        vector<complex<double>>(cols, complex<double>(0.0, 0.0))
    );

    // 1. 灰階圖轉成 complex array
    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {
            data[y][x] = complex<double>(
                static_cast<double>(gray.at<uchar>(y, x)),
                0.0
            );
        }
    }

    // 2. FFT：轉到頻率域
    FFT2D(data, false);

    // 3. shift：把低頻移到中心
    fftShift(data);

    // 4. 套用高斯帶阻濾波器
    applyGaussianBandReject(data, D0, W);

    // 5. shift 回原本頻譜排列
    fftShift(data);

    // 6. IFFT：轉回空間域
    FFT2D(data, true);

    // 7. 取 real part，轉回 Mat
    Mat result(originalRows, originalCols, CV_8UC1);

    for (int y = 0; y < originalRows; y++) {
        for (int x = 0; x < originalCols; x++) {

            double value = data[y][x].real();

            result.at<uchar>(y, x) = saturate_cast<uchar>(value);
        }
    }

    return result;
}

//BGR2CMY
Mat BGRtoCMY(const Mat& img)
{
    Mat cmy(img.rows, img.cols, CV_8UC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3b bgr = img.at<Vec3b>(y, x);

            uchar B = bgr[0];
            uchar G = bgr[1];
            uchar R = bgr[2];

            uchar C = 255 - R;
            uchar M = 255 - G;
            uchar Y = 255 - B;

            cmy.at<Vec3b>(y, x) = Vec3b(C, M, Y);
        }
    }

    return cmy;
}

//BGR2HSI
Mat BGRtoHSI(const Mat& img)
{
    Mat hsi(img.rows, img.cols, CV_32FC3);

    const float PI = 3.14159265f;

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3b bgr = img.at<Vec3b>(y, x);

            // OpenCV 是 BGR
            float B = bgr[0] / 255.0f;
            float G = bgr[1] / 255.0f;
            float R = bgr[2] / 255.0f;

            float H = 0.0f;
            float S = 0.0f;
            float I = 0.0f;

            // Intensity
            I = (R + G + B) / 3.0f;

            // Saturation
            float sum = R + G + B;
            float minRGB = min(R, min(G, B));

            if (sum == 0.0f) {
                S = 0.0f;
            }
            else {
                S = 1.0f - 3.0f * minRGB / sum;
            }

            // Hue
            float numerator = 0.5f * ((R - G) + (R - B));
            float denominator = sqrt((R - G) * (R - G) + (R - B) * (G - B));

            if (denominator == 0.0f) {
                H = 0.0f;
            }
            else {
                float theta = acos(numerator / denominator);

                if (B <= G) {
                    H = theta;
                }
                else {
                    H = 2.0f * PI - theta;
                }

                H = H * 180.0f / PI; // 弧度轉角度
            }

            hsi.at<Vec3f>(y, x) = Vec3f(H, S, I);
        }
    }

    return hsi;
}

//showHSI
void saveHSIChannels(const Mat& hsi)
{
    vector<Mat> channels;
    split(hsi, channels);

    Mat H = channels[0]; // 0 ~ 360
    Mat S = channels[1]; // 0 ~ 1
    Mat I = channels[2]; // 0 ~ 1

    Mat H8, S8, I8;

    H.convertTo(H8, CV_8UC1, 255.0 / 360.0);
    S.convertTo(S8, CV_8UC1, 255.0);
    I.convertTo(I8, CV_8UC1, 255.0);

    //imwrite("H_channel.png", H8);
    //imwrite("S_channel.png", S8);
    //imwrite("I_channel.png", I8);

    imshow("H Channel", H8);
    imshow("S Channel", S8);
    imshow("I Channel", I8);
}

//HSI2BGR
Mat HSItoBGR(const Mat& hsi)
{
    Mat bgr(hsi.rows, hsi.cols, CV_8UC3);

    const float PI = 3.14159265f;

    for (int y = 0; y < hsi.rows; y++) {
        for (int x = 0; x < hsi.cols; x++) {

            Vec3f hsiPixel = hsi.at<Vec3f>(y, x);

            float H = hsiPixel[0]; // 0 ~ 360
            float S = hsiPixel[1]; // 0 ~ 1
            float I = hsiPixel[2]; // 0 ~ 1

            float R = 0.0f;
            float G = 0.0f;
            float B = 0.0f;

            // 避免 H 剛好等於 360
            if (H >= 360.0f) H -= 360.0f;
            if (H < 0.0f) H += 360.0f;

            // 轉成弧度
            float Hrad = H * PI / 180.0f;

            if (H >= 0.0f && H < 120.0f) {
                // RG sector
                B = I * (1.0f - S);
                R = I * (1.0f + (S * cos(Hrad)) / cos(PI / 3.0f - Hrad));
                G = 3.0f * I - (R + B);
            }
            else if (H >= 120.0f && H < 240.0f) {
                // GB sector
                Hrad = (H - 120.0f) * PI / 180.0f;

                R = I * (1.0f - S);
                G = I * (1.0f + (S * cos(Hrad)) / cos(PI / 3.0f - Hrad));
                B = 3.0f * I - (R + G);
            }
            else {
                // BR sector
                Hrad = (H - 240.0f) * PI / 180.0f;

                G = I * (1.0f - S);
                B = I * (1.0f + (S * cos(Hrad)) / cos(PI / 3.0f - Hrad));
                R = 3.0f * I - (G + B);
            }

            // 限制範圍，避免浮點誤差變成 -0.0001 或 1.0001
            R = min(max(R, 0.0f), 1.0f);
            G = min(max(G, 0.0f), 1.0f);
            B = min(max(B, 0.0f), 1.0f);

            uchar r = static_cast<uchar>(R * 255.0f);
            uchar g = static_cast<uchar>(G * 255.0f);
            uchar b = static_cast<uchar>(B * 255.0f);

            // OpenCV 要存成 BGR
            bgr.at<Vec3b>(y, x) = Vec3b(b, g, r);
        }
    }

    return bgr;
}

//RGB2HSV
Mat BGRtoHSV(const Mat& img)
{
    Mat hsv(img.rows, img.cols, CV_32FC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3b bgr = img.at<Vec3b>(y, x);

            // OpenCV 讀進來是 BGR
            float B = bgr[0] / 255.0f;
            float G = bgr[1] / 255.0f;
            float R = bgr[2] / 255.0f;

            float maxVal = max(R, max(G, B));
            float minVal = min(R, min(G, B));
            float delta = maxVal - minVal;

            float H = 0.0f;
            float S = 0.0f;
            float V = maxVal;

            // Saturation
            if (maxVal == 0.0f) {
                S = 0.0f;
            }
            else {
                S = delta / maxVal;
            }

            // Hue
            if (delta == 0.0f) {
                H = 0.0f; // 灰階，Hue 沒有意義，習慣設 0
            }
            else if (maxVal == R) {
                H = 60.0f * ((G - B) / delta);

                if (H < 0.0f) {
                    H += 360.0f;
                }
            }
            else if (maxVal == G) {
                H = 60.0f * ((B - R) / delta + 2.0f);
            }
            else {
                // maxVal == B
                H = 60.0f * ((R - G) / delta + 4.0f);
            }

            hsv.at<Vec3f>(y, x) = Vec3f(H, S, V);
        }
    }

    return hsv;
}

// showHSV
void saveHSVChannels(const Mat& hsv)
{
    vector<Mat> channels;
    split(hsv, channels);

    Mat H = channels[0]; // 0 ~ 360
    Mat S = channels[1]; // 0 ~ 1
    Mat V = channels[2]; // 0 ~ 1

    Mat H8, S8, V8;

    H.convertTo(H8, CV_8UC1, 255.0 / 360.0);
    S.convertTo(S8, CV_8UC1, 255.0);
    V.convertTo(V8, CV_8UC1, 255.0);

    imshow("H Channel", H8);
    imshow("S Channel", S8);
    imshow("V Channel", V8);

    //imwrite("HSV_H_channel.png", H8);
    //imwrite("HSV_S_channel.png", S8);
    //imwrite("HSV_V_channel.png", V8);
}

//HSV2BGR
Mat HSVtoBGR(const Mat& hsv)
{
    Mat bgr(hsv.rows, hsv.cols, CV_8UC3);

    for (int y = 0; y < hsv.rows; y++) {
        for (int x = 0; x < hsv.cols; x++) {

            Vec3f hsvPixel = hsv.at<Vec3f>(y, x);

            float H = hsvPixel[0]; // 0 ~ 360
            float S = hsvPixel[1]; // 0 ~ 1
            float V = hsvPixel[2]; // 0 ~ 1

            float R = 0.0f;
            float G = 0.0f;
            float B = 0.0f;

            // 保證 H 在 0 ~ 360
            if (H >= 360.0f) H -= 360.0f;
            if (H < 0.0f) H += 360.0f;

            // 如果 S = 0，代表灰階，RGB 都等於 V
            if (S == 0.0f) {
                R = G = B = V;
            }
            else {
                float h = H / 60.0f;
                int i = static_cast<int>(floor(h));
                float f = h - i;
                float p = V * (1.0f - S);
                float q = V * (1.0f - f * S);
                float t = V * (1.0f - (1.0f - f) * S);

                switch (i) {
                case 0:
                    R = V;
                    G = t;
                    B = p;
                    break;

                case 1:
                    R = q;
                    G = V;
                    B = p;
                    break;

                case 2:
                    R = p;
                    G = V;
                    B = t;
                    break;

                case 3:
                    R = p;
                    G = q;
                    B = V;
                    break;

                case 4:
                    R = t;
                    G = p;
                    B = V;
                    break;

                case 5:
                default:
                    R = V;
                    G = p;
                    B = q;
                    break;
                }
            }

            // 避免浮點誤差
            R = min(max(R, 0.0f), 1.0f);
            G = min(max(G, 0.0f), 1.0f);
            B = min(max(B, 0.0f), 1.0f);

            uchar r = static_cast<uchar>(R * 255.0f);
            uchar g = static_cast<uchar>(G * 255.0f);
            uchar b = static_cast<uchar>(B * 255.0f);

            // OpenCV 要存 BGR
            bgr.at<Vec3b>(y, x) = Vec3b(b, g, r);
        }
    }

    return bgr;
}

//BGR2YUV
Mat BGRtoYUV(const Mat& img)
{
    Mat yuv(img.rows, img.cols, CV_32FC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3b bgr = img.at<Vec3b>(y, x);

            // OpenCV 是 BGR
            float B = bgr[0];
            float G = bgr[1];
            float R = bgr[2];

            float Y = 0.299f * R + 0.587f * G + 0.114f * B;
            float U = 0.567f * (B - Y);
            float V = 0.713f * (R - Y);

            if (Y > 255) Y = 255;
            if (Y < 0) Y = 0;
            if (U > 255) U = 255;
            if (U < 0) U = 0;
            if (V > 255) V = 255;
            if (V < 0) V = 0;

            yuv.at<Vec3f>(y, x) = Vec3f(Y, U, V);
        }
    }

    return yuv;
}

//YUV2BGR
Mat YUVtoBGR(const Mat& img)
{
    Mat bgr(img.rows, img.cols, CV_8UC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3f yuv = img.at<Vec3f>(y, x);

            float Y = yuv[0];
            float U = yuv[1];
            float V = yuv[2];

            float R = Y + 1.402f * V;
            float G = Y - 0.344f * U - 0.714f * V;
            float B = Y + 1.772f * U;

            if (R > 255) R = 255;
            if (R < 0) R = 0;
            if (G > 255) G = 255;
            if (G < 0) G = 0;
            if (B > 255) B = 255;
            if (B < 0) B = 0;

            bgr.at<Vec3b>(y, x) = Vec3b(B, G, R);
        }
    }

    return bgr;
}

// BGR -> YIQ
Mat BGRtoYIQ(const Mat& img)
{
    Mat yiq(img.rows, img.cols, CV_32FC3);

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            Vec3b bgr = img.at<Vec3b>(y, x);

            // OpenCV 是 BGR
            float B = static_cast<float>(bgr[0]);
            float G = static_cast<float>(bgr[1]);
            float R = static_cast<float>(bgr[2]);

            float Y = 0.299f * R + 0.587f * G + 0.114f * B;
            float I = 0.596f * R - 0.274f * G - 0.322f * B;
            float Q = 0.211f * R - 0.523f * G + 0.312f * B;

            //if (Y > 255) Y = 255;
            //if (Y < 0) Y = 0;
            //if (I > 255) I = 255;
            //if (I < 0) I = 0;
            //if (Q > 255) Q = 255;
            //if (Q < 0) Q = 0;

            yiq.at<Vec3f>(y, x) = Vec3f(Y, I, Q);
        }
    }

    return yiq;
}

//YIQtoBGR
Mat YIQtoBGR(const Mat& yiqImg)
{
    Mat bgr(yiqImg.rows, yiqImg.cols, CV_8UC3);

    for (int y = 0; y < yiqImg.rows; y++) {
        for (int x = 0; x < yiqImg.cols; x++) {

            Vec3f yiq = yiqImg.at<Vec3f>(y, x);

            float Y = yiq[0];
            float I = yiq[1];
            float Q = yiq[2];

            float R = Y + 0.956f * I + 0.621f * Q;
            float G = Y - 0.272f * I - 0.647f * Q;
            float B = Y - 1.106f * I + 1.703f * Q;

            // 限制回 0 ~ 255
            R = min(max(R, 0.0f), 255.0f);
            G = min(max(G, 0.0f), 255.0f);
            B = min(max(B, 0.0f), 255.0f);

            uchar r = static_cast<uchar>(R);
            uchar g = static_cast<uchar>(G);
            uchar b = static_cast<uchar>(B);

            // OpenCV 是 BGR 順序
            bgr.at<Vec3b>(y, x) = Vec3b(b, g, r);
        }
    }

    return bgr;
}

//erode
Mat myErodeGray(const Mat& img, const Mat& kernel)
{
    Mat result(img.rows, img.cols, img.type(), Scalar(0));

    int kr = kernel.rows / 2;
    int kc = kernel.cols / 2;

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            uchar minVal = 255;
            for (int ky = 0; ky < kernel.rows; ky++) {
                for (int kx = 0; kx < kernel.cols; kx++) {
                    if (kernel.at<uchar>(ky, kx) == 0) continue;
                    int ny = y + ky - kr;
                    int nx = x + kx - kc;
                    if (ny < 0 || ny >= img.rows || nx < 0 || nx >= img.cols) {
                        minVal = 0;
                    }
                    else {
                        minVal = min(minVal, img.at<uchar>(ny, nx));
                    }
                }
            }
            

            result.at<uchar>(y, x) = minVal;
        }
    }

    return result;
}

//dilate
Mat myDilateGray(const Mat& img, const Mat& kernel)
{
    Mat result(img.rows, img.cols, img.type(), Scalar(0));

    int kr = kernel.rows / 2;
    int kc = kernel.cols / 2;

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            uchar maxVal = 0;

            for (int ky = 0; ky < kernel.rows; ky++) {
                for (int kx = 0; kx < kernel.cols; kx++) {

                    // kernel 為 0 的地方不參與運算
                    if (kernel.at<uchar>(ky, kx) == 0)
                        continue;

                    int ny = y + ky - kr;
                    int nx = x + kx - kc;

                    if (ny >= 0 && ny < img.rows &&
                        nx >= 0 && nx < img.cols) {

                        uchar val = img.at<uchar>(ny, nx);

                        if (val > maxVal) {
                            maxVal = val;
                        }
                    }
                    else {
                        // 超出邊界視為背景 0
                        // 對 dilation 來說不會影響 maxVal
                    }
                }
            }

            result.at<uchar>(y, x) = maxVal;
        }
    }

    return result;
}

// 開運算
Mat myOpenGray(const Mat& img, const Mat& kernel)
{
    Mat temp = myErodeGray(img, kernel);
    Mat result = myDilateGray(temp, kernel);

    return result;
}

//閉運算
Mat myCloseGray(const Mat& img, const Mat& kernel)
{
    Mat temp = myDilateGray(img, kernel);
    Mat result = myErodeGray(temp, kernel);

    return result;
}

//擊中與擊不中
Mat myHitOrMiss(const Mat& binary)
{
    // B1：要求「前景」的位置
    // 1 代表這個位置必須是白色
    // 0 代表不管
    Mat B1 = (Mat_<uchar>(3, 3) <<
        0, 0, 0,
        0, 1, 0,
        0, 1, 0
        );

    // B2：要求「背景」的位置
    // 1 代表這個位置在原圖必須是黑色
    // 0 代表不管
    Mat B2 = (Mat_<uchar>(3, 3) <<
        0, 1, 0,
        0, 0, 0,
        0, 0, 0
        );

    // A ⊖ B1
    Mat erodeForeground = myErodeGray(binary, B1);

    // A^c
    Mat complement;
    bitwise_not(binary, complement);

    // A^c ⊖ B2
    Mat erodeBackground = myErodeGray(complement, B2);

    // (A ⊖ B1) ∩ (A^c ⊖ B2)
    Mat result;
    bitwise_and(erodeForeground, erodeBackground, result);

    return result;
}

//邊緣提取
Mat myBoundaryExtract(const Mat& binary, const Mat& kernel)
{
    Mat eroded = myErodeGray(binary, kernel);

    Mat boundary;
    subtract(binary, eroded, boundary);

    return boundary;
}

//邊緣追蹤
Mat traceBoundary(const Mat& binary)
{
    Mat result(binary.rows, binary.cols, CV_8UC1, Scalar(255));

    int height = binary.rows;
    int width = binary.cols;

    // 方向順序：左下、下、右下、右、右上、上、左上、左
    // 以影像座標來看，這是逆時針順序
    int dx[8] = { -1,  0,  1,  1,  1,  0, -1, -1 };
    int dy[8] = { 1,  1,  1,  0, -1, -1, -1,  0 };

    Point ptStart(-1, -1);
    Point ptCur(-1, -1);

    // 為了避免邊界問題，掃描時略過最外圈
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            // 找第一個白色點作為起始邊界點
            if (binary.at<uchar>(y, x) == 255) {
                ptStart = Point(x, y);
                ptCur = ptStart;
                break;
            }
        }

        if (ptStart.x != -1)
            break;
    }

    if (ptStart.x == -1) {
        return result;
    }

    int nCurDirect = 0;   // 目前探查方向
    bool first = true;

    int maxSteps = width * height * 4;
    int steps = 0;

    while (true) {

        // 畫出目前邊界點
        result.at<uchar>(ptCur.y, ptCur.x) = 0;

        int xPos = ptCur.x + dx[nCurDirect];
        int yPos = ptCur.y + dy[nCurDirect];

        int searchTimes = 1;

        // 沿著 8 個方向找下一個白色邊界點
        while (xPos < 0 || xPos >= width ||
            yPos < 0 || yPos >= height ||
            binary.at<uchar>(yPos, xPos) != 255) {

            // 逆時針轉 45 度
            nCurDirect++;

            if (nCurDirect >= 8)
                nCurDirect -= 8;

            xPos = ptCur.x + dx[nCurDirect];
            yPos = ptCur.y + dy[nCurDirect];

            searchTimes++;

            // 8 個方向都找不到，代表追蹤失敗或孤立點
            if (searchTimes > 8) {
                return result;
            }
        }

        // 找到下一個邊界點
        ptCur.x = xPos;
        ptCur.y = yPos;

        // 找到下一點後，方向順時針轉 90 度，作為下一次起始搜尋方向
        nCurDirect -= 2;

        if (nCurDirect < 0)
            nCurDirect += 8;

        steps++;

        // 回到起點，停止
        if (!first && ptCur == ptStart) {
            break;
        }

        first = false;

        if (steps > maxSteps) {
            cout << "Boundary tracing stopped: too many steps" << endl;
            break;
        }
    }

    return result;
}

//區域填充
Mat regionFillBlackBoundary(const Mat& boundaryTrace, Point seed)
{
    Mat X(boundaryTrace.rows, boundaryTrace.cols, CV_8UC1, Scalar(0));

    if (boundaryTrace.at<uchar>(seed.y, seed.x) == 0) {
        cout << "Seed is on boundary." << endl;
        return X;
    }

    X.at<uchar>(seed.y, seed.x) = 255;

    Mat kernel = (Mat_<uchar>(3, 3) <<
        0, 1, 0,
        1, 1, 1,
        0, 1, 0
        );

    Mat prev;

    while (true) {
        X.copyTo(prev);

        Mat dilated = myDilateGray(X, kernel);

        // boundaryTrace 裡 255 的地方才可以填
        bitwise_and(dilated, boundaryTrace, X);

        Mat diff;
        absdiff(X, prev, diff);

        if (countNonZero(diff) == 0)
            break;
    }
    Mat Xc;
    bitwise_not(X, Xc);
    return Xc;
}

//連通分量
Mat LabelConnRgnByDilation(const Mat& src, int nConn)
{
    CV_Assert(src.type() == CV_8UC1);
    CV_Assert(nConn == 4 || nConn == 8);

    int rows = src.rows;
    int cols = src.cols;

    /*
        A：原始前景集合
        因為你的圖是黑色物件、白色背景，
        所以這裡把黑色像素當成前景，設成 255。

        A(y, x) = 255 表示這個點屬於黑色物件
        A(y, x) = 0   表示背景
    */
    Mat A(rows, cols, CV_8UC1, Scalar(0));

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            if (src.at<uchar>(y, x) == 0) {
                A.at<uchar>(y, x) = 255;
            }
        }
    }

    /*
        result 是輸出圖。
        先全部設成白色背景。
        之後每找到一個連通分量，就用不同灰階值標記。
    */
    Mat result(rows, cols, CV_8UC1, Scalar(255));

    /*
        structuring element S
        8 連通：3x3 全部都是 1
        4 連通：十字形
    */
    Mat se;

    if (nConn == 8) {
        se = Mat::ones(3, 3, CV_8UC1);
    }
    else {
        se = (Mat_<uchar>(3, 3) <<
            0, 1, 0,
            1, 1, 1,
            0, 1, 0);
    }

    int label = 100;

    while (true) {
        Point seed(-1, -1);

        /*
            找一個還沒被標記過的前景點。
            A 裡面值為 255 的點，代表還沒處理過的黑色物件像素。
        */
        bool found = false;

        for (int y = 0; y < rows && !found; y++) {
            for (int x = 0; x < cols; x++) {
                if (A.at<uchar>(y, x) == 255) {
                    seed = Point(x, y);
                    found = true;
                    break;
                }
            }
        }

        /*
            如果找不到新的前景點，代表所有連通分量都處理完了。
        */
        if (!found) {
            break;
        }

        /*
            B 是目前這個連通分量的成長結果。
            一開始只有 seed 這一點。
        */
        Mat B(rows, cols, CV_8UC1, Scalar(0));
        B.at<uchar>(seed.y, seed.x) = 255;

        /*
            根據公式：

            B(k+1) = (B(k) ⊕ S) ∩ A

            不斷膨脹，直到 B 不再變化。
        */
        while (true) {
            Mat dilated;
            dilate(B, dilated, se);

            Mat nextB;
            bitwise_and(dilated, A, nextB);

            /*
                如果 nextB 和 B 完全一樣，
                代表膨脹已經不能再長大了。
            */
            if (countNonZero(nextB != B) == 0) {
                break;
            }

            B = nextB;
        }

        /*
            B 現在就是一整個連通分量。
            把它標到 result 裡。
        */
        uchar grayValue;

        if (label <= 254) {
            grayValue = static_cast<uchar>(label);
        }
        else {
            grayValue = 254;
        }

        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                if (B.at<uchar>(y, x) == 255) {
                    result.at<uchar>(y, x) = grayValue;
                }
            }
        }
        //int lowerThres = 10;
        //int upperThres = 10000;
        //int area = 0;
        //int sumX = 0;
        //int sumY = 0;

        //for (int y = 0; y < rows; y++) {
        //    for (int x = 0; x < cols; x++) {
        //        if (B.at<uchar>(y, x) == 255) {
        //            area++;
        //            sumX += x;
        //            sumY += y;
        //        }
        //    }
        //}

        //if (area >= lowerThres && area <= upperThres) {
        //    int cx = sumX / area;
        //    int cy = sumY / area;
        //    circle(result, Point(cx, cy), 3, Scalar(0), -1);
        //}
        /*
            把已經找到的連通分量從 A 裡面移除。
            這樣下一輪才會找下一個連通分量。
        */
        A.setTo(0, B);

        label+=5;

        if (label > 255) {
            cout << "Warning: connected components exceed 255." << endl;
            break;
        }
    }

    return result;
}

//像素化
Mat PixelizeByDilation(const Mat& src, int nConn, int lowerThres, int upperThres)
{
    CV_Assert(src.type() == CV_8UC1);
    CV_Assert(nConn == 4 || nConn == 8);

    int rows = src.rows;
    int cols = src.cols;

    if (upperThres < lowerThres) {
        cout << "upperThres must be >= lowerThres" << endl;
        return Mat();
    }

    if (lowerThres < 0) lowerThres = 0;

    /*
        A：原始前景集合
        黑色物件 src == 0 轉成 A == 255
        背景 src == 255 轉成 A == 0
    */
    Mat A(rows, cols, CV_8UC1, Scalar(0));

    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            if (src.at<uchar>(y, x) == 0) {
                A.at<uchar>(y, x) = 255;
            }
        }
    }

    /*
        result：像素化後的結果
        一開始全部白色背景
        符合條件的連通分量會被畫成一個黑點
    */
    Mat result(rows, cols, CV_8UC1, Scalar(255));

    /*
        structuring element
    */
    Mat se;

    if (nConn == 8) {
        se = Mat::ones(3, 3, CV_8UC1);
    }
    else {
        se = (Mat_<uchar>(3, 3) <<
            0, 1, 0,
            1, 1, 1,
            0, 1, 0);
    }

    while (true) {
        Point seed(-1, -1);
        bool found = false;

        /*
            找一個尚未處理的前景點
        */
        for (int y = 0; y < rows && !found; y++) {
            for (int x = 0; x < cols; x++) {
                if (A.at<uchar>(y, x) == 255) {
                    seed = Point(x, y);
                    found = true;
                    break;
                }
            }
        }

        if (!found) {
            break;
        }

        /*
            B：目前正在成長的連通分量
        */
        Mat B(rows, cols, CV_8UC1, Scalar(0));
        B.at<uchar>(seed.y, seed.x) = 255;

        /*
            B(k+1) = (B(k) ⊕ S) ∩ A
        */
        while (true) {
            Mat dilated;
            dilate(B, dilated, se);

            Mat nextB;
            bitwise_and(dilated, A, nextB);

            if (countNonZero(nextB != B) == 0) {
                break;
            }

            B = nextB;
        }

        /*
            B 現在是一個完整連通分量
            接著計算它的面積與質心
        */
        int area = 0;
        int sumX = 0;
        int sumY = 0;

        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                if (B.at<uchar>(y, x) == 255) {
                    area++;
                    sumX += x;
                    sumY += y;
                }
            }
        }

        /*
            面積在 lowerThres 和 upperThres 之間，才保留
            保留方式：只畫該連通分量的質心
        */
        if (area >= lowerThres && area <= upperThres) {
            int cx = sumX / area;
            int cy = sumY / area;

            result.at<uchar>(cy, cx) = 0;
        }

        /*
            從 A 中移除已經處理過的連通分量
        */
        A.setTo(0, B);
    }

    return result;
}


static int transitions(const Mat& img, int y, int x)
{
    uchar p2 = img.at<uchar>(y - 1, x);
    uchar p3 = img.at<uchar>(y - 1, x + 1);
    uchar p4 = img.at<uchar>(y, x + 1);
    uchar p5 = img.at<uchar>(y + 1, x + 1);
    uchar p6 = img.at<uchar>(y + 1, x);
    uchar p7 = img.at<uchar>(y + 1, x - 1);
    uchar p8 = img.at<uchar>(y, x - 1);
    uchar p9 = img.at<uchar>(y - 1, x - 1);

    int A = 0;

    if (p2 == 0 && p3 == 1) A++;
    if (p3 == 0 && p4 == 1) A++;
    if (p4 == 0 && p5 == 1) A++;
    if (p5 == 0 && p6 == 1) A++;
    if (p6 == 0 && p7 == 1) A++;
    if (p7 == 0 && p8 == 1) A++;
    if (p8 == 0 && p9 == 1) A++;
    if (p9 == 0 && p2 == 1) A++;

    return A;
}


static int foregroundNeighbors(const Mat& img, int y, int x)
{
    int B = 0;

    B += img.at<uchar>(y - 1, x);     // P2
    B += img.at<uchar>(y - 1, x + 1); // P3
    B += img.at<uchar>(y, x + 1); // P4
    B += img.at<uchar>(y + 1, x + 1); // P5
    B += img.at<uchar>(y + 1, x);     // P6
    B += img.at<uchar>(y + 1, x - 1); // P7
    B += img.at<uchar>(y, x - 1); // P8
    B += img.at<uchar>(y - 1, x - 1); // P9

    return B;
}

//細化
Mat thinningZhangSuen(const Mat& src)
{
    CV_Assert(src.type() == CV_8UC1);

    Mat img(src.rows, src.cols, CV_8UC1, Scalar(0));

    /*
        轉成演算法內部格式：
        黑色 0   -> 前景 1
        白色 255 -> 背景 0
    */
    for (int y = 0; y < src.rows; y++) {
        for (int x = 0; x < src.cols; x++) {
            if (src.at<uchar>(y, x) == 0) {
                img.at<uchar>(y, x) = 1;
            }
        }
    }
    bool c1;
    bool c2;
    bool c3;
    bool c4;
    bool changed = true;

    while (changed) {
        changed = false;

        vector<Point> toDelete;

        for (int y = 2; y < img.rows - 2; y++) {
            for (int x = 2; x < img.cols - 2; x++) {

                if (img.at<uchar>(y, x) != 1) {
                    continue;
                }
                c1 = false;
                c2 = false;
                c3 = false;
                c4 = false;

                uchar p2 = img.at<uchar>(y - 1, x);
                uchar p4 = img.at<uchar>(y, x + 1);
                uchar p6 = img.at<uchar>(y + 1, x);
                uchar p8 = img.at<uchar>(y, x - 1);

                int A = transitions(img, y, x);
                int B = foregroundNeighbors(img, y, x);
                int Ap2 = transitions(img, y-1, x);
                int Ap4 = transitions(img, y, x+1);
                if (B >= 2 && B <= 6) c1 = true;
                if (A == 1) c2 = true;
                if(p2 * p4 * p8 == 0 || (Ap2!=1)) c3 = true;
                if (p2 * p4 * p6 == 0 || (Ap4 != 1)) c4 = true;
                
                if (c1 && c2 && c3 && c4) {
                    toDelete.push_back(Point(x, y));
                }
            }
        }

        if (!toDelete.empty()) {
            changed = true;
        }

        for (const Point& p : toDelete) {
            img.at<uchar>(p.y, p.x) = 0;
        }

        toDelete.clear();

        /*
            Step 2
        */
        //for (int y = 1; y < img.rows - 1; y++) {
        //    for (int x = 1; x < img.cols - 1; x++) {

        //        if (img.at<uchar>(y, x) != 1) {
        //            continue;
        //        }

        //        uchar p2 = img.at<uchar>(y - 1, x);
        //        uchar p4 = img.at<uchar>(y, x + 1);
        //        uchar p6 = img.at<uchar>(y + 1, x);
        //        uchar p8 = img.at<uchar>(y, x - 1);

        //        int A = transitions(img, y, x);
        //        int B = foregroundNeighbors(img, y, x);

        //        if (B >= 2 && B <= 6 &&
        //            A == 1 &&
        //            p2 * p4 * p8 == 0 &&
        //            p2 * p6 * p8 == 0) {

        //            toDelete.push_back(Point(x, y));
        //        }
        //    }
        //}

        //if (!toDelete.empty()) {
        //    changed = true;
        //}

        //for (const Point& p : toDelete) {
        //    img.at<uchar>(p.y, p.x) = 0;
        //}
    }

    /*
        轉回一般二值圖格式：
        前景 1 -> 黑色 0
        背景 0 -> 白色 255
    */
    Mat result(src.rows, src.cols, CV_8UC1, Scalar(255));

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            if (img.at<uchar>(y, x) == 1) {
                result.at<uchar>(y, x) = 0;
            }
        }
    }

    return result;
}

//腐蝕二值
Mat myErodeBinary(const Mat& img, const Mat& kernel)
{
    CV_Assert(img.type() == CV_8UC1);
    CV_Assert(kernel.type() == CV_8UC1);

    Mat result(img.rows, img.cols, CV_8UC1, Scalar(0));

    int kr = kernel.rows / 2;
    int kc = kernel.cols / 2;

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            bool fit = true;

            for (int ky = 0; ky < kernel.rows && fit; ky++) {
                for (int kx = 0; kx < kernel.cols; kx++) {

                    if (kernel.at<uchar>(ky, kx) == 0) {
                        continue;
                    }

                    int ny = y + ky - kr;
                    int nx = x + kx - kc;

                    if (ny < 0 || ny >= img.rows || nx < 0 || nx >= img.cols) {
                        fit = false;
                        break;
                    }

                    if (img.at<uchar>(ny, nx) != 255) {
                        fit = false;
                        break;
                    }
                }
            }

            if (fit) {
                result.at<uchar>(y, x) = 255;
            }
        }
    }

    return result;
}

//另一個擊中擊不中
Mat myHitOrMissBySE(const Mat& binary, const int se[3][3])
{
    CV_Assert(binary.type() == CV_8UC1);

    /*
        binary:
        255 = 前景
        0   = 背景

        se:
         1 = 必須是前景
        -1 = 必須是背景
         0 = don't care
    */

    Mat B1(3, 3, CV_8UC1, Scalar(0)); // 前景結構元素
    Mat B2(3, 3, CV_8UC1, Scalar(0)); // 背景結構元素

    for (int y = 0; y < 3; y++) {
        for (int x = 0; x < 3; x++) {

            if (se[y][x] == 1) {
                B1.at<uchar>(y, x) = 1;
            }
            else if (se[y][x] == -1) {
                B2.at<uchar>(y, x) = 1;
            }
        }
    }

    // A ⊖ B1
    Mat erodeForeground = myErodeBinary(binary, B1);

    // A^c
    Mat complement;
    bitwise_not(binary, complement);

    // A^c ⊖ B2
    Mat erodeBackground = myErodeBinary(complement, B2);

    // (A ⊖ B1) ∩ (A^c ⊖ B2)
    Mat result;
    bitwise_and(erodeForeground, erodeBackground, result);

    return result;
}

//單一凸點
Mat convexOneDirection(const Mat& A, const int se[3][3], const Mat& mask)
{
    CV_Assert(A.type() == CV_8UC1);
    CV_Assert(mask.type() == CV_8UC1);

    Mat X = A.clone();

    while (true) {

        // 找出目前可以補的凹陷點
        Mat hit = myHitOrMissBySE(X, se);

        // Xnew = X ∪ hit
        Mat Xnew;
        bitwise_or(X, hit, Xnew);

        // 限制只能在原物體 bounding box 裡面生長
        bitwise_and(Xnew, mask, Xnew);

        // 判斷是否收斂
        Mat diff;
        absdiff(Xnew, X, diff);

        if (countNonZero(diff) == 0) {
            break;
        }

        X = Xnew;
    }

    return X;
}

//凸函數
Mat convexHullIterativeAllSE(const Mat& binary, bool bConstrain)
{
    CV_Assert(binary.type() == CV_8UC1);

    /*
        binary:
        255 = 前景
        0   = 背景
    */

    int se1[3][3] = {
        { 1, -1, -1 },
        { 1,  0, -1 },
        { 1, -1, -1 }
    };

    int se2[3][3] = {
        { 1,  1,  1 },
        {-1,  0, -1 },
        {-1, -1, -1 }
    };

    int se3[3][3] = {
        {-1, -1,  1 },
        {-1,  0,  1 },
        {-1, -1,  1 }
    };

    int se4[3][3] = {
        {-1, -1, -1 },
        {-1,  0, -1 },
        { 1,  1,  1 }
    };

    Mat mask(binary.rows, binary.cols, CV_8UC1, Scalar(255));

    if (bConstrain) {
        vector<Point> points;
        findNonZero(binary, points);

        if (!points.empty()) {
            Rect box = boundingRect(points);

            mask.setTo(Scalar(0));
            rectangle(mask, box, Scalar(255), FILLED);
        }
    }

    Mat X = binary.clone();

    while (true) {

        Mat hit1 = myHitOrMissBySE(X, se1);
        Mat hit2 = myHitOrMissBySE(X, se2);
        Mat hit3 = myHitOrMissBySE(X, se3);
        Mat hit4 = myHitOrMissBySE(X, se4);

        Mat hits;
        bitwise_or(hit1, hit2, hits);
        bitwise_or(hits, hit3, hits);
        bitwise_or(hits, hit4, hits);

        Mat Xnew;
        bitwise_or(X, hits, Xnew);

        if (bConstrain) {
            bitwise_and(Xnew, mask, Xnew);
        }

        Mat diff;
        absdiff(Xnew, X, diff);

        if (countNonZero(diff) == 0) {
            break;
        }

        X = Xnew;
    }

    return X;
}

//頂帽運算
Mat myWhiteTopHat(const Mat& img, const Mat& kernel)
{
    CV_Assert(img.type() == CV_8UC1);

    Mat opened = myOpenGray(img, kernel);

    Mat result(img.rows, img.cols, img.type(), Scalar(0));

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {

            uchar original = img.at<uchar>(y, x);
            uchar openVal = opened.at<uchar>(y, x);

            if (original >= openVal) {
                result.at<uchar>(y, x) = original - openVal;
            }
            else {
                result.at<uchar>(y, x) = 0;
            }
        }
    }

    return result;
}

//sobel 邊緣
Mat mySobelEdge(const Mat& gray,int thresholdValue, int edgeType)
{
    CV_Assert(gray.type() == CV_8UC1);

    int rows = gray.rows;
    int cols = gray.cols;

    /*
        Sobel masks

        水平邊緣：
        偵測上下方向的灰階變化

        垂直邊緣：
        偵測左右方向的灰階變化
    */

    float sobelH[3][3] = {
        {-1, -1, -1},
        { 0,  0,  0},
        { 1,  1,  1}
    };

    float sobelV[3][3] = {
        {-1, 0, 1},
        {-1, 0, 1},
        {-1, 0, 1}
    };

    float sobel45[3][3] = {
        {-1, -1,  0},
        {-1,  0,  1},
        { 0,  1,  1}
    };

    float sobel135[3][3] = {
        { 0,  1,  1},
        {-1,  0,  1},
        {-1, -1,  0}
    };

    Mat magnitude(rows, cols, CV_32FC1, Scalar(0));

    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {

            float sumH = 0;
            float sumV = 0;
            float sum45 = 0;
            float sum135 = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {

                    uchar pixel = gray.at<uchar>(y + ky, x + kx);

                    sumH += pixel * sobelH[ky + 1][kx + 1];
                    sumV += pixel * sobelV[ky + 1][kx + 1];
                    sum45 += pixel * sobel45[ky + 1][kx + 1];
                    sum135 += pixel * sobel135[ky + 1][kx + 1];
                }
            }

            float value = 0;

            switch (edgeType) {
            case 0:
                // 所有方向
                value = abs(sumH) + abs(sumV) + abs(sum45) + abs(sum135);
                break;

            case 1:
                // 水平邊緣
                value = abs(sumH);
                break;

            case 2:
                // 垂直邊緣
                value = abs(sumV);
                break;

            case 3:
                // 45 度邊緣
                value = abs(sum45);
                break;

            case 4:
                // 135 度邊緣
                value = abs(sum135);
                break;

            default:
                cout << "edgeType error!" << endl;
                return Mat();
            }

            magnitude.at<float>(y, x) = value;
        }
    }

    /*  因為 Sobel 計算後的值可能大於 255，所以要先 normalize 到 0~255。*/
    Mat edgeGray;
    normalize(magnitude, edgeGray, 0, 255, NORM_MINMAX);
    edgeGray.convertTo(edgeGray, CV_8UC1);

    /*
        二值化：
        thresholdValue > 0：使用指定閾值
        thresholdValue <= 0：使用 Otsu 自動閾值
    */
    Mat edgeBinary;

    if (thresholdValue > 0) {
        threshold(edgeGray, edgeBinary, thresholdValue, 255, THRESH_BINARY);
    }
    else {
        threshold(edgeGray, edgeBinary, 0, 255, THRESH_BINARY | THRESH_OTSU);
    }

    return edgeBinary;
}

// canny
Mat myCannyEdge(const Mat& gray, int lowThreshold, int highThreshold, bool useGaussian = true)
{
    CV_Assert(gray.type() == CV_8UC1);

    int rows = gray.rows;
    int cols = gray.cols;

    /*
        1. 先做高斯平滑
        Canny 對雜訊很敏感，所以先平滑可以減少假邊緣
    */
    Mat src;

    if (useGaussian) {
        GaussianBlur(gray, src, Size(5, 5), 1.4);
    }
    else {
        src = gray.clone();
    }

    /*
        2. 定義 4 個方向的 mask

        H   : 水平邊緣
        V   : 垂直邊緣
        D45 : 45 度邊緣
        D135: 135 度邊緣

        這裡用的是類似你課本 Prewitt 的方向模板。
    */
    int maskH[3][3] = {
        {-1, -1, -1},
        { 0,  0,  0},
        { 1,  1,  1}
    };

    int maskV[3][3] = {
        {-1, 0, 1},
        {-1, 0, 1},
        {-1, 0, 1}
    };

    int mask45[3][3] = {
        {-1, -1,  0},
        {-1,  0,  1},
        { 0,  1,  1}
    };

    int mask135[3][3] = {
        { 0,  1,  1},
        {-1,  0,  1},
        {-1, -1,  0}
    };

    /*
        magnitude：存最大梯度強度
        direction：存最大梯度方向

        direction:
        1 = 水平方向
        2 = 垂直方向
        3 = 45 度方向
        4 = 135 度方向
    */
    Mat magnitude(rows, cols, CV_32FC1, Scalar(0));
    Mat direction(rows, cols, CV_8UC1, Scalar(0));

    /*
        3. 計算每個像素在 4 個方向的 response
    */
    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {

            int sumH = 0;
            int sumV = 0;
            int sum45 = 0;
            int sum135 = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {

                    int pixel = src.at<uchar>(y + ky, x + kx);

                    sumH += pixel * maskH[ky + 1][kx + 1];
                    sumV += pixel * maskV[ky + 1][kx + 1];
                    sum45 += pixel * mask45[ky + 1][kx + 1];
                    sum135 += pixel * mask135[ky + 1][kx + 1];
                }
            }

            int absH = abs(sumH);
            int absV = abs(sumV);
            int abs45 = abs(sum45);
            int abs135 = abs(sum135);

            int maxValue = absH;
            uchar maxDir = 1;

            if (absV > maxValue) {
                maxValue = absV;
                maxDir = 2;
            }

            if (abs45 > maxValue) {
                maxValue = abs45;
                maxDir = 3;
            }

            if (abs135 > maxValue) {
                maxValue = abs135;
                maxDir = 4;
            }

            magnitude.at<float>(y, x) = static_cast<float>(maxValue);
            direction.at<uchar>(y, x) = maxDir;
        }
    }

    /*
        4. normalize 到 0~255
        因為梯度值可能超過 255，所以先轉成 8-bit 灰階強度圖
    */
    Mat magNorm;
    normalize(magnitude, magNorm, 0, 255, NORM_MINMAX);
    magNorm.convertTo(magNorm, CV_8UC1);

    /*
        5. 非極大值抑制 Non-Maximum Suppression

        目的：
        只保留局部最大梯度，讓粗邊緣變細。
    */
    Mat nms(rows, cols, CV_8UC1, Scalar(0));

    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {

            uchar cur = magNorm.at<uchar>(y, x);
            uchar dir = direction.at<uchar>(y, x);

            uchar p1 = 0;
            uchar p2 = 0;

            switch (dir) {
            case 1:
                // 水平邊緣，沿垂直方向比較
                p1 = magNorm.at<uchar>(y - 1, x);
                p2 = magNorm.at<uchar>(y + 1, x);
                break;

            case 2:
                // 垂直邊緣，沿水平方向比較
                p1 = magNorm.at<uchar>(y, x - 1);
                p2 = magNorm.at<uchar>(y, x + 1);
                break;

            case 3:
                // 45 度方向
                p1 = magNorm.at<uchar>(y - 1, x + 1);
                p2 = magNorm.at<uchar>(y + 1, x - 1);
                break;

            case 4:
                // 135 度方向
                p1 = magNorm.at<uchar>(y - 1, x - 1);
                p2 = magNorm.at<uchar>(y + 1, x + 1);
                break;
            }

            if (cur >= p1 && cur >= p2) {
                nms.at<uchar>(y, x) = cur;
            }
            else {
                nms.at<uchar>(y, x) = 0;
            }
        }
    }

    /*
        6. 自動閾值處理

        如果 highThreshold <= 0，就用 Otsu 自動估高閾值。
        如果 lowThreshold <= 0，就設定成 highThreshold 的 0.4 倍。
    */
    if (highThreshold <= 0) {
        Mat temp;
        highThreshold = static_cast<int>(
            threshold(nms, temp, 0, 255, THRESH_BINARY | THRESH_OTSU)
            );
    }

    if (lowThreshold <= 0) {
        lowThreshold = static_cast<int>(0.4 * highThreshold);
    }

    if (lowThreshold > highThreshold) {
        cerr << "lowThreshold should not be greater than highThreshold." << endl;
        return Mat();
    }

    /*
        7. 雙閾值分類

        strong edge = 255
        weak edge   = 100
        non-edge    = 0
    */
    const uchar STRONG = 255;
    const uchar WEAK = 100;

    Mat edge(rows, cols, CV_8UC1, Scalar(0));

    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {

            uchar value = nms.at<uchar>(y, x);

            if (value >= highThreshold) {
                edge.at<uchar>(y, x) = STRONG;
            }
            else if (value >= lowThreshold) {
                edge.at<uchar>(y, x) = WEAK;
            }
            else {
                edge.at<uchar>(y, x) = 0;
            }
        }
    }

    /*
        8. 邊緣連接 Hysteresis

        從強邊緣出發，把相連的弱邊緣也保留下來。
        孤立的弱邊緣會被刪掉。
    */
    queue<Point> q;

    for (int y = 1; y < rows - 1; y++) {
        for (int x = 1; x < cols - 1; x++) {
            if (edge.at<uchar>(y, x) == STRONG) {
                q.push(Point(x, y));
            }
        }
    }

    int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

    while (!q.empty()) {
        Point p = q.front();
        q.pop();

        for (int k = 0; k < 8; k++) {
            int nx = p.x + dx[k];
            int ny = p.y + dy[k];

            if (nx <= 0 || nx >= cols - 1 || ny <= 0 || ny >= rows - 1) {
                continue;
            }

            if (edge.at<uchar>(ny, nx) == WEAK) {
                edge.at<uchar>(ny, nx) = STRONG;
                q.push(Point(nx, ny));
            }
        }
    }

    /*
        9. 把沒有連到強邊緣的弱邊緣刪掉
    */
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            if (edge.at<uchar>(y, x) != STRONG) {
                edge.at<uchar>(y, x) = 0;
            }
        }
    }

    return edge;
}

// hough struct
struct HoughLineInfo
{
    double rho;      // 直線距離參數 ρ
    double theta;    // 直線角度參數 θ，單位：degree
    int votes;       // 得票數
};

//hough
vector<HoughLineInfo> myHoughLines(const Mat& edgeBinary,int numLines,int voteThreshold,int thetaStep,int suppressRho,int suppressTheta)
{
    CV_Assert(edgeBinary.type() == CV_8UC1);

    int rows = edgeBinary.rows;
    int cols = edgeBinary.cols;

    /*
        rho 的最大範圍大約是影像對角線長度
        rho = x cosθ + y sinθ

        x 最大約 cols
        y 最大約 rows
        所以 rho 最大不會超過 sqrt(rows^2 + cols^2)
    */
    int maxRho = static_cast<int>(ceil(sqrt(rows * rows + cols * cols)));

    /*
        rho 範圍是 [-maxRho, maxRho]
        但是陣列 index 不能是負數，
        所以用 rhoIndex = rho + maxRho 做 offset。
    */
    int rhoSize = 2 * maxRho + 1;

    /*
        theta 範圍：0 ~ 179 度
        thetaStep = 1 表示每 1 度投一次票
    */
    int thetaSize = 180 / thetaStep;

    Mat accumulator(rhoSize, thetaSize, CV_32SC1, Scalar(0));

    /*
        預先建立 sin / cos table，避免每個點都重複算
    */
    vector<double> cosTable(thetaSize);
    vector<double> sinTable(thetaSize);

    for (int t = 0; t < thetaSize; t++) {
        double thetaDeg = t * thetaStep;
        double thetaRad = thetaDeg * CV_PI / 180.0;

        cosTable[t] = cos(thetaRad);
        sinTable[t] = sin(thetaRad);
    }

    /*
        1. Hough 投票

        對每一個白色邊緣點 (x, y)，
        嘗試所有 theta，
        算出 rho，
        然後 accumulator[rho][theta]++。
    */
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {

            if (edgeBinary.at<uchar>(y, x) == 255) {

                for (int t = 0; t < thetaSize; t++) {

                    double rho = x * cosTable[t] + y * sinTable[t];
                    int rhoIndex = cvRound(rho) + maxRho;

                    if (rhoIndex >= 0 && rhoIndex < rhoSize) {
                        accumulator.at<int>(rhoIndex, t)++;
                    }
                }
            }
        }
    }

    /*
        2. 找 accumulator 裡票數最高的 numLines 條線

        找到一個峰值後，會把附近區域清掉，
        避免同一條線被重複偵測。
    */
    vector<HoughLineInfo> lines;

    for (int n = 0; n < numLines; n++) {

        int bestVotes = 0;
        int bestRhoIndex = 0;
        int bestThetaIndex = 0;

        for (int r = 0; r < rhoSize; r++) {
            for (int t = 0; t < thetaSize; t++) {

                int votes = accumulator.at<int>(r, t);

                if (votes > bestVotes) {
                    bestVotes = votes;
                    bestRhoIndex = r;
                    bestThetaIndex = t;
                }
            }
        }

        /*
            如果最大票數還低於門檻，就停止
        */
        if (bestVotes < voteThreshold) {
            break;
        }

        double rho = bestRhoIndex - maxRho;
        double theta = bestThetaIndex * thetaStep;

        HoughLineInfo lineInfo;
        lineInfo.rho = rho;
        lineInfo.theta = theta;
        lineInfo.votes = bestVotes;

        lines.push_back(lineInfo);

        /*
            3. 抑制附近峰值

            因為同一條直線附近的 rho / theta 也可能得票很高，
            如果不清掉，下一次可能又找到幾乎同一條線。
        */
        for (int dr = -suppressRho; dr <= suppressRho; dr++) {
            for (int dt = -suppressTheta; dt <= suppressTheta; dt++) {

                int rr = bestRhoIndex + dr;
                int tt = bestThetaIndex + dt;

                if (rr >= 0 && rr < rhoSize && tt >= 0 && tt < thetaSize) {
                    accumulator.at<int>(rr, tt) = 0;
                }
            }
        }
    }

    return lines;
}

//畫出來
Mat drawHoughLines(const Mat& src,const vector<HoughLineInfo>& lines,Scalar color = Scalar(0, 0, 255),int thickness = 2)
{
    Mat output;

    if (src.channels() == 1) {
        cvtColor(src, output, COLOR_GRAY2BGR);
    }
    else {
        output = src.clone();
    }

    for (const auto& lineInfo : lines) {

        double rho = lineInfo.rho;
        double thetaRad = lineInfo.theta * CV_PI / 180.0;

        double a = cos(thetaRad);
        double b = sin(thetaRad);

        /*
            直線公式：
            rho = x cosθ + y sinθ

            OpenCV 常用畫法：
            先找直線上距離原點最近的點：
            x0 = rho cosθ
            y0 = rho sinθ

            再沿著直線方向延伸。
        */
        double x0 = a * rho;
        double y0 = b * rho;

        Point pt1, pt2;

        pt1.x = cvRound(x0 + 1000 * (-b));
        pt1.y = cvRound(y0 + 1000 * (a));

        pt2.x = cvRound(x0 - 1000 * (-b));
        pt2.y = cvRound(y0 - 1000 * (a));

        line(output, pt1, pt2, color, thickness);
    }

    return output;
}

//找threshold
int DetectThreshold(const Mat& gray, int maxIter, int& diffRet)
{
    CV_Assert(gray.type() == CV_8UC1);

    int histogram[256] = { 0 };

    int minGray = 255;
    int maxGray = 0;

    /*
        1. 掃描整張圖：
           - 建立灰階直方圖
           - 找最小灰階值
           - 找最大灰階值
    */
    for (int y = 0; y < gray.rows; y++) {
        for (int x = 0; x < gray.cols; x++) {

            uchar pixel = gray.at<uchar>(y, x);

            histogram[pixel]++;

            if (pixel < minGray) {
                minGray = pixel;
            }

            if (pixel > maxGray) {
                maxGray = pixel;
            }
        }
    }

    /*
        如果整張圖灰階都一樣，就沒有分割意義
    */
    diffRet = maxGray - minGray;

    if (maxGray == minGray) {
        return maxGray;
    }

    /*
        2. 初始閾值：
           T = (最大灰階 + 最小灰階) / 2
    */
    int oldThreshold = -1;
    int newThreshold = (maxGray + minGray) / 2;

    /*
        3. 開始迭代
           重複：
           - 用目前 threshold 分成兩群
           - 算兩群平均灰階
           - 新 threshold = 兩群平均的中間
    */
    for (int iter = 0; iter < maxIter; iter++) {

        oldThreshold = newThreshold;

        int sum1 = 0;
        int count1 = 0;

        int sum2 = 0;
        int count2 = 0;

        /*
            第一群：灰階值 <= oldThreshold
        */
        for (int i = minGray; i <= oldThreshold; i++) {
            sum1 += histogram[i] * i;
            count1 += histogram[i];
        }

        /*
            第二群：灰階值 > oldThreshold
        */
        for (int i = oldThreshold + 1; i <= maxGray; i++) {
            sum2 += histogram[i] * i;
            count2 += histogram[i];
        }

        /*
            避免某一群沒有像素，導致除以 0
        */
        if (count1 == 0 || count2 == 0) {
            break;
        }

        int mean1 = sum1 / count1;
        int mean2 = sum2 / count2;

        newThreshold = (mean1 + mean2) / 2;

        /*
            diffRet 這裡回傳兩群平均灰階差
            對應你課本裡面的 nDifRet
        */
        diffRet = abs(mean1 - mean2);

        /*
            如果新舊閾值一樣，代表收斂
        */
        if (newThreshold == oldThreshold) {
            break;
        }
    }

    return newThreshold;
}

//threshold分割
Mat myThreshold(const Mat& gray, int thresholdValue, bool inverse = false)
{
    CV_Assert(gray.type() == CV_8UC1);

    Mat binary(gray.rows, gray.cols, CV_8UC1, Scalar(0));

    for (int y = 0; y < gray.rows; y++) {
        for (int x = 0; x < gray.cols; x++) {

            uchar pixel = gray.at<uchar>(y, x);

            if (!inverse) {
                /*
                    一般二值化：
                    pixel > T  -> 255
                    pixel <= T -> 0
                */
                if (pixel > thresholdValue) {
                    binary.at<uchar>(y, x) = 255;
                }
                else {
                    binary.at<uchar>(y, x) = 0;
                }
            }
            else {
                /*
                    反向二值化：
                    pixel > T  -> 0
                    pixel <= T -> 255
                */
                if (pixel > thresholdValue) {
                    binary.at<uchar>(y, x) = 0;
                }
                else {
                    binary.at<uchar>(y, x) = 255;
                }
            }
        }
    }

    return binary;
}

//auto threshold
Mat myAutoThreshold(const Mat& gray, int maxIter, bool inverse, int* thresholdOut = nullptr,int* diffOut = nullptr)
{
    CV_Assert(gray.type() == CV_8UC1);

    int diffGray = 0;

    /*
        1. 自動找 threshold
    */
    int thresholdValue = DetectThreshold(gray, maxIter, diffGray);

    /*
        如果使用者想拿到 threshold，就存出去
    */
    if (thresholdOut != nullptr) {
        *thresholdOut = thresholdValue;
    }

    /*
        如果使用者想拿到兩群平均灰階差，也存出去
    */
    if (diffOut != nullptr) {
        *diffOut = diffGray;
    }

    /*
        2. 用找到的 threshold 做二值化
    */
    Mat binary = myThreshold(gray, thresholdValue, inverse);

    return binary;
}

// 區域生長
Mat regionGrowing(const Mat& gray,Point seed,int threshold,bool use8Connect = true,int compareMode = 1)
{
    CV_Assert(gray.type() == CV_8UC1);

    int rows = gray.rows;
    int cols = gray.cols;

    /*
        檢查 seed 是否在影像範圍內
    */
    if (seed.x < 0 || seed.x >= cols || seed.y < 0 || seed.y >= rows) {
        cerr << "Seed point is outside the image!" << endl;
        return Mat();
    }

    
    Mat mask(rows, cols, CV_8UC1, Scalar(0));

    Mat visited(rows, cols, CV_8UC1, Scalar(0));

    queue<Point> q;

    uchar seedValue = gray.at<uchar>(seed.y, seed.x);

    /*
        初始化：
        seed 點加入區域
    */
    q.push(seed);
    visited.at<uchar>(seed.y, seed.x) = 255;
    mask.at<uchar>(seed.y, seed.x) = 255;

    /*
        用於 compareMode = 1
        動態維護目前區域平均灰階
    */
    long long regionSum = seedValue;
    int regionCount = 1;
    double regionMean = seedValue;

    /*
        4-connected or 8-connected
    */
    int dx8[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    int dy8[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

    int dx4[4] = { 0, -1, 1, 0 };
    int dy4[4] = { -1, 0, 0, 1 };

    /*
        開始區域生長
    */
    while (!q.empty()) {

        Point cur = q.front();
        q.pop();

        uchar curValue = gray.at<uchar>(cur.y, cur.x);

        int neighborCount = use8Connect ? 8 : 4;

        for (int k = 0; k < neighborCount; k++) {

            int nx, ny;

            if (use8Connect) {
                nx = cur.x + dx8[k];
                ny = cur.y + dy8[k];
            }
            else {
                nx = cur.x + dx4[k];
                ny = cur.y + dy4[k];
            }

            /*
                超出範圍就跳過
            */
            if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) {
                continue;
            }

            /*
                已經檢查過就跳過
            */
            if (visited.at<uchar>(ny, nx) == 255) {
                continue;
            }

            uchar neighborValue = gray.at<uchar>(ny, nx);

            /*
                根據不同模式決定比較基準
            */
            int baseValue = 0;

            if (compareMode == 0) {
                // 跟最初 seed 灰階值比較
                baseValue = seedValue;
            }
            else if (compareMode == 1) {
                // 跟目前區域平均灰階比較
                baseValue = static_cast<int>(regionMean);
            }
            else if (compareMode == 2) {
                // 跟目前正在生長的點比較
                baseValue = curValue;
            }
            else {
                cerr << "compareMode should be 0, 1, or 2." << endl;
                return Mat();
            }

            /*
                相似性判斷
            */
            if (abs(static_cast<int>(neighborValue) - baseValue) <= threshold) {

                mask.at<uchar>(ny, nx) = 255;
                q.push(Point(nx, ny));

                /*
                    更新區域平均
                */
                regionSum += neighborValue;
                regionCount++;
                regionMean = static_cast<double>(regionSum) / regionCount;
            }

            /*
                不管有沒有加入區域，都標記成檢查過
                避免重複處理
            */
            visited.at<uchar>(ny, nx) = 255;
        }
    }

    return mask;
}



int main()
{
    Mat img = imread("soccer.png");
    Mat target = imread("target.png");

    if (img.empty()) {
        std::cout << "讀不到soccer.png\n";
        return -1;
    }
    if (target.empty()) {
        std::cout << "讀不到target.png\n";
        return -1;
    }
    //轉灰階
    Mat gray = convertToGray(img);
    //Mat targetGray = convertToGray(target);

    //灰階->linear, log, gamma
    //Mat linearGray = linearTransform(gray, 1.2, 20);
    //Mat logGray = logTransform(gray);
    //Mat gammaGray = gammaTransform(gray, 1.5, 0.02);

    //直方圖
    //Mat grayHist = createGrayHistogram(gray);
    //Mat linearGrayHist = createGrayHistogram(linearGray);
    //Mat logGrayHist = createGrayHistogram(logGray);
    //Mat gammaGrayHist = createGrayHistogram(gammaGray);

    // threshold, 分段線性
    //Mat thresholdGray = thresholdTransform(gray, 128);
    //Mat piecewiseGray = piecewiseLinearTransform(gray, 70, 30, 180, 230);
    
    //均衡化
    //Mat equalizedGray = histogramEqualization(gray);
    //Mat equalizedGrayHist = createGrayHistogram(equalizedGray);
    
    //規定化
    //Mat specifiedGray = histogramSpecification(gray, targetGray);
    //Mat targetGrayHist = createGrayHistogram(targetGray);
    //Mat specifiedGrayHist = createGrayHistogram(specifiedGray);

    // 平移 鏡像 轉置 縮放 旋轉
    //Mat translatedGray = translateImage(gray, 50, 30);
    //Mat mirrorGray = mirrorGrayHorizontalManual(gray);
    //Mat transposedGray = transposeImageManual(gray);
    //Mat scaledGray = scaleGrayImage(gray, 2.0, 2.0);
    //Mat rotatedGray = rotateGrayImage(gray, 30);
    
    //均值 高斯 中值
    //Mat meanGray = meanFilter3x3(gray);
    //Mat gaussianGray = gaussianSmooth3x3(gray);
    //Mat medianGray = medianFilter3x3(gray);
    
    // sobel, 拉普拉斯
    //Mat sobelSharpGray = sobelSharpen(gray, 0.5);
    //Mat laplaciansharp = laplacianSharpenGray(gray, 1.0);
    //Mat logImg = laplacianOfGaussian(gray);

    // 理想低通 高斯 拉普拉斯
    //Mat lowPass = idealLowPassFilterGray(gray, 100.0);
    //Mat gaussianLP = gaussianLowPassFilterGray(gray, 80.0);
    //Mat highPass = gaussianHighPassFilterGray(gray, 30.0);
    //Mat lap = frequencyLaplacianFilterGray(gray);
    
    //double D0 = 60.0;  // 要阻擋的頻率半徑
    //double W = 5.0;  // 阻帶寬度
    //Mat result = gaussianBandRejectFilterGray(gray, D0, W);

    //彩色圖
    //Mat cmy = BGRtoCMY(img);
    //Mat hsi = BGRtoHSI(img);
    //Mat recover = HSItoBGR(hsi);
    //Mat hsv = BGRtoHSV(img);
    //Mat hsvrecover = HSVtoBGR(hsv);
    //Mat yuv = BGRtoYUV(img);
    //Mat yuvrecover = YUVtoBGR(yuv);
    //Mat yiq = BGRtoYIQ(img);
    //Mat yiqrecover = YIQtoBGR(yiq);

    //形態學圖像 腐蝕 膨脹 開運算 閉運算
    //Mat thresholdGray = thresholdTransform(gray, 128);
    //Mat kernel = (Mat_<uchar>(3, 3) <<
    //    0, 1, 0,
    //    1, 1, 1,
    //    0, 1, 0
    //    );
    //Mat resulte = myErodeGray(thresholdGray, kernel);
    //Mat resultd = myDilateGray(thresholdGray, kernel);
    //Mat myopen = myOpenGray(thresholdGray, kernel);
    //Mat myclose = myCloseGray(thresholdGray, kernel);
    // 擊中與擊不中 邊緣提取 圖像填充 連通分量提取
    //Mat hitormiss = myHitOrMiss(thresholdGray);
    //Mat boundary = myBoundaryExtract(thresholdGray, kernel);
    Mat img1 = imread("head.png");
    Mat gray1 = convertToGray(img1);
    Mat thresholdGray1 = thresholdTransform(gray1, 128);
    Mat boundary = traceBoundary(thresholdGray1);

    Point seed(180, 180);
    Mat filled = regionFillBlackBoundary(boundary, seed);
    
    Mat labeled = LabelConnRgnByDilation(filled, 8);
    Mat pixelized = PixelizeByDilation(filled, 8, 3, 100000);
    
    //細化
    //Mat img2 = imread("digit.png");
    //Mat gray2 = convertToGray(img2);
    //Mat thresholdGray2 = thresholdTransform(gray2, 128);
    //Mat thin = thinningZhangSuen(thresholdGray2);
    //凸殼運算
    //Mat img3 = imread("lip.png");
    //Mat gray3 = convertToGray(img3);
    //Mat thresholdGray3 = thresholdTransform(gray3, 128);
    //Mat hull = convexHullIterativeAllSE(thresholdGray3, true);

    //灰度腐蝕 膨脹 開運算 閉運算
    //Mat kernel = (Mat_<uchar>(3, 3) <<
    //    1, 1, 1,
    //    1, 1, 1,
    //    1, 1, 1
    //    );
    //Mat resulte = myErodeGray(gray, kernel);
    //Mat resultd = myDilateGray(gray, kernel);
    //Mat myopen = myOpenGray(gray, kernel);
    //Mat myclose = myCloseGray(gray, kernel);
    //頂帽
    //Mat img4 = imread("rice.png");
    //Mat gray4 = convertToGray(img4);
    //Mat kernel1 = getStructuringElement(MORPH_ELLIPSE, Size(25, 25));
    //Mat tophat = myWhiteTopHat(gray4, kernel1);
    
    //sobel邊緣檢測
    //Mat edgeAll = mySobelEdge(gray, 120, 0);
    //Mat edge = myCannyEdge(gray, 40, 100, true);
    //Mat edges;
    //Canny(gray, edges, 50, 150);
    
    //hough
    //vector<HoughLineInfo> lines = myHoughLines(
    //    edge,
    //    3,      // 最多找 5 條線
    //    80,     // 票數至少 80 才算線
    //    1,      // theta 每 1 度取樣
    //    20,     // rho 附近 20 格清掉
    //    5       // theta 附近 5 度清掉
    //);
    //Mat result = drawHoughLines(edge, lines);

    //auto threshold
    //int thresholdValue;
    //int diffGray;
    //Mat binary = myAutoThreshold(
    //    gray,
    //    100,              // 最大迭代次數
    //    false,            // false = 一般二值化
    //    &thresholdValue,   // 回傳 threshold
    //    &diffGray          // 回傳兩群平均差
    //);

    //區域生長
    //Point seed(200, 200);
    //int thresholdValue = 20;
    //Mat mask = regionGrowing(
    //    gray,
    //    seed,
    //    thresholdValue,
    //    true,   // true = 8-connected
    //    1       // 1 = 跟區域平均灰階比較
    //);






    //imshow("Original", img);
    
    //imshow("Gray", gray);
    //imshow("Gray Histogram", grayHist);
    
    //imshow("Linear Gray", linearGray);
    //imshow("Linear Gray Histogram", linearGrayHist);
    
    //imshow("Log Gray", logGray);
    //imshow("Log Gray Histogram", logGrayHist);

    //imshow("Gamma Gray", gammaGray);
    //imshow("Gamma Gray Histogram", gammaGrayHist);

    //imshow("Threshold Gray", thresholdGray);
    //imshow("Piecewise Gray", piecewiseGray);

    //imshow("Equalized Gray", equalizedGray);
    //imshow("Equalized Gray Histogram", equalizedGrayHist);

    //imshow("Specified Gray", specifiedGray);
    //imshow("Specified Histogram", specifiedGrayHist);

    // 平移 鏡像 轉置 縮放 旋轉
    //imshow("Translated Gray", translatedGray);
    //imshow("Mirror", mirrorGray);
    //imshow("Transposed Gray", transposedGray);
    //imshow("Scaled Gray", scaledGray);
    //imshow("Rotated Gray", rotatedGray);

    //均值 高斯 中值
    //imshow("Mean Filter 3x3", meanGray);
    //imshow("Gaussian Smooth 3x3", gaussianGray);
    //imshow("Median Filter 3x3", medianGray);
    //imshow("Sobel Sharpen", sobelSharpGray);
    //imshow("Laplacian Sharpen", laplaciansharp);
    //imshow("LoG", logImg);

    // 理想低通 高斯 拉普拉斯
    //imshow("Ideal Low Pass", lowPass);
    //imshow("Gaussian Low Pass", gaussianLP);
    //imshow("Gaussian High Pass", highPass);
    //imshow("Frequency Laplacian", lap);
    //imshow("Gaussian Band Reject", result);

    //彩色圖
    //imshow("CMY Image", cmy);
    //saveHSIChannels(hsi);
    //imshow("Recover from HSI", recover);
    //saveHSVChannels(hsv);
    //imshow("Recover from HSV", hsvrecover);
    //imshow("BGR2YUV", yuv);
    //imshow("YUV2BGR", yuvrecover);
    //imshow("BGR2YIQ", yiq);
    //imshow("Recover from YIQ", yiqrecover);

    //形態學圖像 腐蝕 膨脹 開運算 閉運算
    //imshow("Binary", thresholdGray);
    //imshow("Erosion", resulte);
    //imshow("Dilation", resultd);
    //imshow("Opening", myopen);
    //imshow("Closing", myclose);
    // 擊中與擊不中 邊緣提取 圖像填充 連通分量提取
    //imshow("Hit or Miss", hitormiss);
    //imshow("Boundary", boundary);
    
    imshow("Boundary Trace", boundary);
    imshow("Filled Region", filled);
    imshow("labeled", labeled);
    imshow("Pixelized", pixelized);

    //細化運算 凸殼運算
    //imshow("binary", thresholdGray2);
    //imshow("thinning", thin);
    //imshow("b", thresholdGray1);
    //imshow("convex hull", hull);

    //灰度腐蝕 膨脹 開運算 閉運算
    //imshow("Binary", gray);
    //imshow("Erosion", resulte);
    //imshow("Dilation", resultd);
    //imshow("Opening", myopen);
    //imshow("Closing", myclose);

    //imshow("Binary", gray4);
    //imshow("tophat", tophat);

    //sobel邊緣檢測
    //imshow("All Edge", edgeAll);
    //imshow("My Canny Edge", edge);
    //imshow("Canny Edge", edges);
    //imshow("hough lines", result);

    // auto threshold
    //imshow("Binary", binary);
    //區域生長
    //imshow("Region Growing Mask", mask);





    waitKey(0);
    return 0;
}

// 執行程式: Ctrl + F5 或 [偵錯] > [啟動但不偵錯] 功能表
// 偵錯程式: F5 或 [偵錯] > [啟動偵錯] 功能表

// 開始使用的提示: 
//   1. 使用 [方案總管] 視窗，新增/管理檔案
//   2. 使用 [Team Explorer] 視窗，連線到原始檔控制
//   3. 使用 [輸出] 視窗，參閱組建輸出與其他訊息
//   4. 使用 [錯誤清單] 視窗，檢視錯誤
//   5. 前往 [專案] > [新增項目]，建立新的程式碼檔案，或是前往 [專案] > [新增現有項目]，將現有程式碼檔案新增至專案
//   6. 之後要再次開啟此專案時，請前往 [檔案] > [開啟] > [專案]，然後選取 .sln 檔案
