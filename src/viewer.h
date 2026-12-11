// viewer.h - the live window (plain Win32, nothing to install).
// OOP topics: encapsulation (all window state is private), a static callback handing control to the object.
//
// While training: shows the target, the current batch and the loss curve.
// After training (or with "grownet play"): the picture grows from one cell.
//   left mouse  - erase cells (it regrows)        right mouse - plant a new seed
//   R - restart from one seed    C - clear everything    Space - pause
//   Up / Down - speed            + / -  - eraser size     Esc - quit
//   1..9 or Tab - switch picture                   H - cut the picture in half
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "automaton.h"
#include "image.h"
#include "tensor.h"

// What the training thread shares with the window. Guarded by "lock".
struct TrainFeed {
    std::mutex lock;
    int iteration = 0, total = 0;
    std::vector<float> losses;
    std::vector<Tensor> grids;
    Tensor target;
    std::atomic<bool> stop{false}, finished{false};
};

class Viewer {
public:
    Viewer(Automaton& first, TrainFeed* feed) : model(&first), feed(feed), rng(2026) {
        training = feed != nullptr;
        int available = GetSystemMetrics(SM_CYFULLSCREEN) - 10;   // tallest window that fits on this screen
        if (available > 400 && available < HEIGHT) { HEIGHT = available; WIDTH = HEIGHT - 120; }
        gallery.push_back(model);
        names.push_back("");
        show(0);
    }

    // More trained pictures to switch between with the number keys. The Viewer does not own them.
    void addPicture(Automaton& other, const std::string& name) {
        if (names.size() == 1 && names[0].empty()) names[0] = "1";
        gallery.push_back(&other);
        names.push_back(name);
    }
    void nameFirst(const std::string& name) { names[0] = name; }

    void run() {
        HINSTANCE instance = GetModuleHandleA(nullptr);
        WNDCLASSA wc = {};
        wc.lpfnWndProc = &Viewer::proc;
        wc.hInstance = instance;
        wc.lpszClassName = "GrowNetWindow";
        wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
        RegisterClassA(&wc);

        DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        RECT r = {0, 0, WIDTH, HEIGHT};
        AdjustWindowRect(&r, style, FALSE);
        window = CreateWindowA("GrowNetWindow", "GrowNet", style, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left,
                               r.bottom - r.top, nullptr, nullptr, instance, this);
        if (!window) return;

        BITMAPINFO info = {};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = WIDTH;
        info.bmiHeader.biHeight = -HEIGHT;   // negative: the first row is the top one
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        HDC screen = GetDC(window);
        memory = CreateCompatibleDC(screen);
        void* bits = nullptr;
        HBITMAP surface = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        ReleaseDC(window, screen);
        pixels = static_cast<std::uint32_t*>(bits);
        SelectObject(memory, surface);
        font = CreateFontA(22, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
        SelectObject(memory, font);
        SetBkMode(memory, TRANSPARENT);

        ShowWindow(window, SW_SHOW);
        SetTimer(window, 1, 16, nullptr);
        MSG msg;
        while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        DeleteObject(font);
        DeleteDC(memory);
        DeleteObject(surface);
    }

private:
    static const int MARGIN = 24;
    int WIDTH = 720, HEIGHT = 840;   // shrunk in the constructor if the screen is small

    Automaton* model;                    // the picture being shown now (one of the gallery)
    std::vector<Automaton*> gallery;
    std::vector<std::string> names;
    int current = 0;
    TrainFeed* feed;
    Workspace ws;
    Tensor state;
    Rng rng;
    bool training = false, paused = false;
    int cell = 10, speed = 2, steps = 0;
    float brush = 4.0f;
    HWND window = nullptr;
    HDC memory = nullptr;
    HFONT font = nullptr;
    std::uint32_t* pixels = nullptr;

    // Windows calls this plain function; it finds the Viewer object and passes the message on.
    static LRESULT CALLBACK proc(HWND hwnd, UINT message, WPARAM wp, LPARAM lp) {
        if (message == WM_NCCREATE) {
            CREATESTRUCTA* create = reinterpret_cast<CREATESTRUCTA*>(lp);
            SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
        }
        Viewer* self = reinterpret_cast<Viewer*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
        if (self) return self->handle(hwnd, message, wp, lp);
        return DefWindowProcA(hwnd, message, wp, lp);
    }

    LRESULT handle(HWND hwnd, UINT message, WPARAM wp, LPARAM lp) {
        switch (message) {
            case WM_TIMER:
                tick();
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps;
                HDC dc = BeginPaint(hwnd, &ps);
                draw();
                BitBlt(dc, 0, 0, WIDTH, HEIGHT, memory, 0, 0, SRCCOPY);
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_LBUTTONDOWN:
            case WM_MOUSEMOVE:
                if (!training && (wp & MK_LBUTTON)) {
                    float cx, cy;
                    if (toCell(lp, cx, cy)) model->erase(state, cx, cy, brush);
                }
                return 0;
            case WM_RBUTTONDOWN:
                if (!training) {
                    float cx, cy;
                    if (toCell(lp, cx, cy)) model->plantSeed(state, static_cast<int>(cx), static_cast<int>(cy));
                }
                return 0;
            case WM_KEYDOWN:
                if (wp == VK_ESCAPE) DestroyWindow(hwnd);
                else if (wp == VK_SPACE) paused = !paused;
                else if (wp == 'R') { model->reset(state); steps = 0; }
                else if (!training && wp >= '1' && wp <= '9' && wp - '1' < gallery.size()) show(static_cast<int>(wp - '1'));
                else if (!training && wp == VK_TAB) show((current + 1) % static_cast<int>(gallery.size()));
                else if (!training && wp == 'H') {   // cut it in half
                    GridShape g = model->grid();
                    for (int y = 0; y < g.h; y++)
                        for (int x = g.w / 2; x < g.w; x++) std::memset(state[y * g.w + x], 0, sizeof(float) * model->channelCount());
                }
                else if (wp == 'C') { state.fill(0); steps = 0; }
                else if (wp == VK_UP) speed = std::min(16, speed + 1);
                else if (wp == VK_DOWN) speed = std::max(1, speed - 1);
                else if (wp == VK_OEM_PLUS || wp == VK_ADD) brush = std::min(20.0f, brush + 1);
                else if (wp == VK_OEM_MINUS || wp == VK_SUBTRACT) brush = std::max(1.0f, brush - 1);
                return 0;
            case WM_DESTROY:
                KillTimer(hwnd, 1);
                PostQuitMessage(0);
                return 0;
        }
        return DefWindowProcA(hwnd, message, wp, lp);
    }

    // Switch to another trained picture: new grid, new scratch memory, start again from one seed.
    void show(int index) {
        current = index;
        model = gallery[index];
        ws = model->makeWorkspace();
        state = model->emptyGrid();
        model->reset(state);
        steps = 0;
        GridShape g = model->grid();
        cell = std::max(1, (WIDTH - 2 * MARGIN) / std::max(g.w, g.h));
    }

    bool toCell(LPARAM lp, float& cx, float& cy) const {
        int mx = static_cast<short>(LOWORD(lp)), my = static_cast<short>(HIWORD(lp));
        GridShape g = model->grid();
        cx = static_cast<float>(mx - MARGIN) / cell;
        cy = static_cast<float>(my - MARGIN) / cell;
        return cx >= 0 && cy >= 0 && cx < g.w && cy < g.h;
    }

    void tick() {
        if (training) {
            if (feed->finished) {   // training is over: the same window becomes the playground
                training = false;
                model->reset(state);
                steps = 0;
            }
            return;
        }
        if (paused) return;
        for (int i = 0; i < speed; i++) model->step(state, ws, rng);
        steps += speed;
    }

    // ---- drawing into the pixel buffer ----
    void fillRect(int x0, int y0, int w, int h, std::uint32_t colour) {
        for (int y = std::max(0, y0); y < std::min(HEIGHT, y0 + h); y++)
            for (int x = std::max(0, x0); x < std::min(WIDTH, x0 + w); x++) pixels[y * WIDTH + x] = colour;
    }
    // Draws the grid enlarged. Colours are blended between neighbouring cells (bilinear), so the
    // picture looks smooth instead of blocky.
    void drawGrid(const Tensor& x, int ox, int oy, int scale) {
        GridShape g = model->grid();
        std::vector<float> rgb(static_cast<std::size_t>(g.cells()) * 3);
        for (int i = 0; i < g.cells(); i++) {
            unsigned char r, gr, b;
            cellToRGB(x[i], r, gr, b);
            rgb[i * 3] = r; rgb[i * 3 + 1] = gr; rgb[i * 3 + 2] = b;
        }
        for (int py = 0; py < g.h * scale; py++) {
            int sy = oy + py;
            if (sy < 0 || sy >= HEIGHT) continue;
            float fy = std::min(g.h - 1.0f, std::max(0.0f, (py + 0.5f) / scale - 0.5f));
            int y0 = static_cast<int>(fy), y1 = std::min(g.h - 1, y0 + 1);
            float ty = fy - y0;
            for (int px = 0; px < g.w * scale; px++) {
                int sx = ox + px;
                if (sx < 0 || sx >= WIDTH) continue;
                float fx = std::min(g.w - 1.0f, std::max(0.0f, (px + 0.5f) / scale - 0.5f));
                int x0 = static_cast<int>(fx), x1 = std::min(g.w - 1, x0 + 1);
                float tx = fx - x0;
                std::uint32_t colour = 0;
                for (int c = 0; c < 3; c++) {
                    float top = rgb[(y0 * g.w + x0) * 3 + c] * (1 - tx) + rgb[(y0 * g.w + x1) * 3 + c] * tx;
                    float bottom = rgb[(y1 * g.w + x0) * 3 + c] * (1 - tx) + rgb[(y1 * g.w + x1) * 3 + c] * tx;
                    colour = (colour << 8) | static_cast<std::uint32_t>(top * (1 - ty) + bottom * ty + 0.5f);
                }
                pixels[sy * WIDTH + sx] = colour;
            }
        }
    }
    void text(int x, int y, const std::string& s, COLORREF colour = RGB(235, 235, 235)) {
        SetTextColor(memory, colour);
        TextOutA(memory, x, y, s.c_str(), static_cast<int>(s.size()));
    }

    void draw() {
        fillRect(0, 0, WIDTH, HEIGHT, 0x1b1f24);
        if (training) drawTraining();
        else drawPlay();
        GdiFlush();
    }

    void drawPlay() {
        GridShape g = model->grid();
        fillRect(MARGIN - 2, MARGIN - 2, g.w * cell + 4, g.h * cell + 4, 0x3a424c);
        drawGrid(state, MARGIN, MARGIN, cell);
        int y = MARGIN + g.h * cell + 14;
        char line[200];
        std::snprintf(line, sizeof line, "Step %d     speed %d     eraser %d%s", steps, speed, static_cast<int>(brush), paused ? "     PAUSED" : "");
        text(MARGIN, y, line, RGB(120, 220, 150));
        text(MARGIN, y + 28, "Left mouse: erase (it grows back)      Right mouse: plant a seed");
        text(MARGIN, y + 54, "R restart   H cut in half   C clear   Space pause   Up/Down speed   +/- eraser");
        if (gallery.size() > 1) {
            std::string list = "Pictures: ";
            for (std::size_t i = 0; i < gallery.size(); i++)
                list += (static_cast<int>(i) == current ? "[" : " ") + std::to_string(i + 1) + " " + names[i] + (static_cast<int>(i) == current ? "]  " : "   ");
            text(MARGIN, y + 80, list, RGB(240, 200, 110));
        }
    }

    void drawTraining() {
        std::vector<Tensor> grids;
        std::vector<float> losses;
        int iteration, total;
        {
            std::lock_guard<std::mutex> lock(feed->lock);
            grids = feed->grids;
            losses = feed->losses;
            iteration = feed->iteration;
            total = feed->total;
        }
        GridShape g = model->grid();
        const int scale = std::max(1, (WIDTH - 2 * MARGIN - 16) / (3 * g.w)), tile = g.w * scale + 8;

        Tensor target = model->emptyGrid();
        for (int i = 0; i < target.rows(); i++)
            for (int c = 0; c < 4; c++) target[i][c] = feed->target[i][c];
        drawGrid(target, MARGIN, MARGIN, scale);
        for (std::size_t b = 0; b < grids.size() && b < 8; b++) {
            int slot = static_cast<int>(b) + 1;
            drawGrid(grids[b], MARGIN + (slot % 3) * tile, MARGIN + (slot / 3) * tile, scale);
        }
        text(MARGIN + 6, MARGIN + 4, "target", RGB(200, 60, 60));

        // loss curve on a log scale: lower is better
        int top = MARGIN + 3 * tile + 6, height = HEIGHT - top - 58, width = WIDTH - 2 * MARGIN;
        fillRect(MARGIN, top, width, height, 0x11151a);
        if (losses.size() > 1) {
            float lo = 1e9f, hi = -1e9f;
            for (float l : losses) {
                float v = std::log10(std::max(l, 1e-6f));
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            if (hi - lo < 0.5f) hi = lo + 0.5f;
            for (int px = 0; px < width; px++) {
                std::size_t i = static_cast<std::size_t>(px) * (losses.size() - 1) / (width - 1);
                float v = (std::log10(std::max(losses[i], 1e-6f)) - lo) / (hi - lo);
                int py = top + height - 3 - static_cast<int>(v * (height - 6));
                fillRect(MARGIN + px, py, 2, 2, 0x5ad68c);
            }
        }
        char line[200];
        std::snprintf(line, sizeof line, "Training round %d of %d      loss %.5f", iteration, total, losses.empty() ? 0.0f : losses.back());
        text(MARGIN, HEIGHT - 52, line, RGB(120, 220, 150));
        text(MARGIN, HEIGHT - 26, "The network is learning to grow the target. Close the window to stop (progress is saved).");
    }
};
