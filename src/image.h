// image.h - reading the target picture and writing snapshots.
// OOP topics: file handling in binary mode (ifstream / ofstream), encapsulation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <queue>
#include <string>
#include <vector>

#include "automaton.h"
#include "tensor.h"

// Turn one cell into a screen colour: the picture is drawn over a white background.
inline void cellToRGB(const float* cell, unsigned char& r, unsigned char& g, unsigned char& b) {
    float a = std::min(1.0f, std::max(0.0f, cell[Automaton::ALPHA]));
    auto channel = [a](float v) {
        float c = 1.0f - a + v;   // colours are stored already multiplied by alpha
        return static_cast<unsigned char>(255.0f * std::min(1.0f, std::max(0.0f, c)) + 0.5f);
    };
    r = channel(cell[0]);
    g = channel(cell[1]);
    b = channel(cell[2]);
}

// The picture the cells must learn to grow. Loaded from a .pam file (tools/make_target.ps1 makes
// one from any .png), shrunk to a small size and placed in the middle of the grid.
class TargetImage {
public:
    // size: the longer side of the shrunken picture, in cells.
    bool load(const std::string& path, int size) {
        int w = 0, h = 0;
        std::vector<float> rgba;
        if (!readPam(path, w, h, rgba)) return false;
        removeBackground(w, h, rgba);
        shrink(w, h, rgba, size);
        return true;
    }

    int width() const { return tw; }
    int height() const { return th; }

    // The target laid out on a grid: one row per cell, 4 columns (r, g, b, alpha), centred.
    Tensor onGrid(GridShape shape) const {
        Tensor t(shape.cells(), 4);
        int ox = (shape.w - tw) / 2, oy = (shape.h - th) / 2;
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++) {
                int gx = x + ox, gy = y + oy;
                if (gx < 0 || gy < 0 || gx >= shape.w || gy >= shape.h) continue;
                for (int c = 0; c < 4; c++) t[gy * shape.w + gx][c] = pixels[(y * tw + x) * 4 + c];
            }
        return t;
    }

private:
    int tw = 0, th = 0;
    std::vector<float> pixels;   // r, g, b already multiplied by alpha

    static bool readPam(const std::string& path, int& w, int& h, std::vector<float>& rgba) {
        std::ifstream in(path, std::ios::binary);
        std::string word;
        int depth = 0, maxval = 0;
        if (!(in >> word) || word != "P7") return false;
        while (in >> word && word != "ENDHDR") {
            if (word == "WIDTH") in >> w;
            else if (word == "HEIGHT") in >> h;
            else if (word == "DEPTH") in >> depth;
            else if (word == "MAXVAL") in >> maxval;
            else if (word == "TUPLTYPE") in >> word;
        }
        in.get();   // newline after ENDHDR
        if (!in || w <= 0 || h <= 0 || depth != 4 || maxval != 255) return false;
        std::vector<unsigned char> bytes(static_cast<std::size_t>(w) * h * 4);
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) return false;
        rgba.resize(bytes.size());
        for (std::size_t i = 0; i < bytes.size(); i++) rgba[i] = bytes[i] / 255.0f;
        return true;
    }

    // If the picture has no transparent part, flood-fill from the edges: everything connected to
    // the border with the border's colour becomes transparent. White areas inside the logo stay.
    static void removeBackground(int w, int h, std::vector<float>& p) {
        for (std::size_t i = 3; i < p.size(); i += 4)
            if (p[i] < 0.99f) return;   // already has transparency
        const float bg[3] = {p[0], p[1], p[2]};
        auto isBackground = [&](int i) {
            return std::fabs(p[i * 4] - bg[0]) + std::fabs(p[i * 4 + 1] - bg[1]) + std::fabs(p[i * 4 + 2] - bg[2]) < 0.25f;
        };
        std::vector<unsigned char> seen(static_cast<std::size_t>(w) * h, 0);
        std::queue<int> todo;
        auto visit = [&](int x, int y) {
            if (x < 0 || y < 0 || x >= w || y >= h) return;
            int i = y * w + x;
            if (seen[i] || !isBackground(i)) return;
            seen[i] = 1;
            todo.push(i);
        };
        for (int x = 0; x < w; x++) { visit(x, 0); visit(x, h - 1); }
        for (int y = 0; y < h; y++) { visit(0, y); visit(w - 1, y); }
        while (!todo.empty()) {
            int i = todo.front();
            todo.pop();
            p[i * 4 + 3] = 0;
            int x = i % w, y = i / w;
            visit(x + 1, y); visit(x - 1, y); visit(x, y + 1); visit(x, y - 1);
        }
    }

    // Average blocks of pixels down to the target size, with colours multiplied by alpha.
    void shrink(int w, int h, const std::vector<float>& p, int size) {
        double scale = static_cast<double>(size) / std::max(w, h);
        tw = std::max(1, static_cast<int>(w * scale + 0.5));
        th = std::max(1, static_cast<int>(h * scale + 0.5));
        pixels.assign(static_cast<std::size_t>(tw) * th * 4, 0.0f);
        for (int ty = 0; ty < th; ty++) {
            for (int tx = 0; tx < tw; tx++) {
                int x0 = tx * w / tw, x1 = std::max(x0 + 1, (tx + 1) * w / tw);
                int y0 = ty * h / th, y1 = std::max(y0 + 1, (ty + 1) * h / th);
                float sum[4] = {0, 0, 0, 0};
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++) {
                        const float* s = &p[(static_cast<std::size_t>(y) * w + x) * 4];
                        sum[0] += s[0] * s[3]; sum[1] += s[1] * s[3]; sum[2] += s[2] * s[3]; sum[3] += s[3];
                    }
                float n = static_cast<float>((x1 - x0) * (y1 - y0));
                for (int c = 0; c < 4; c++) pixels[(ty * tw + tx) * 4 + c] = sum[c] / n;
            }
        }
    }
};

// A plain 24-bit picture that can be saved as .bmp. Used for training snapshots and demo strips.
class Bitmap {
public:
    Bitmap(int w, int h) : w(w), h(h), rgb(static_cast<std::size_t>(w) * h * 3, 255) {}

    int width() const { return w; }
    int height() const { return h; }

    void set(int x, int y, unsigned char r, unsigned char g, unsigned char b) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        unsigned char* p = &rgb[(static_cast<std::size_t>(y) * w + x) * 3];
        p[0] = r; p[1] = g; p[2] = b;
    }

    // Draw a grid of cells at (ox, oy), each cell "scale" pixels wide. cols = 4 draws a target.
    void drawGrid(const Tensor& x, GridShape shape, int ox, int oy, int scale) {
        for (int cy = 0; cy < shape.h; cy++)
            for (int cx = 0; cx < shape.w; cx++) {
                unsigned char r, g, b;
                cellToRGB(x[cy * shape.w + cx], r, g, b);
                for (int sy = 0; sy < scale; sy++)
                    for (int sx = 0; sx < scale; sx++) set(ox + cx * scale + sx, oy + cy * scale + sy, r, g, b);
            }
    }

    bool save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        int rowSize = (w * 3 + 3) / 4 * 4;
        std::uint32_t dataSize = static_cast<std::uint32_t>(rowSize) * h;
        unsigned char header[54] = {'B', 'M'};
        put32(header + 2, 54 + dataSize);
        put32(header + 10, 54);
        put32(header + 14, 40);
        put32(header + 18, static_cast<std::uint32_t>(w));
        put32(header + 22, static_cast<std::uint32_t>(h));
        header[26] = 1;
        header[28] = 24;
        put32(header + 34, dataSize);
        out.write(reinterpret_cast<const char*>(header), 54);
        std::vector<unsigned char> row(rowSize, 0);
        for (int y = h - 1; y >= 0; y--) {   // BMP stores the bottom row first, in blue-green-red order
            for (int x = 0; x < w; x++) {
                const unsigned char* p = &rgb[(static_cast<std::size_t>(y) * w + x) * 3];
                row[x * 3] = p[2]; row[x * 3 + 1] = p[1]; row[x * 3 + 2] = p[0];
            }
            out.write(reinterpret_cast<const char*>(row.data()), rowSize);
        }
        return static_cast<bool>(out);
    }

private:
    int w, h;
    std::vector<unsigned char> rgb;

    static void put32(unsigned char* p, std::uint32_t v) {
        p[0] = v & 255; p[1] = (v >> 8) & 255; p[2] = (v >> 16) & 255; p[3] = (v >> 24) & 255;
    }
};
