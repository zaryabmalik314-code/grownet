// layer.h - the building blocks of the neural network.
// OOP topics: abstract class (Layer), pure virtual functions, inheritance, run-time polymorphism.
//
// Every layer can do two things:
//   forward  - turn its input into its output
//   backward - given "how wrong was my output" (gradOut), work out "how wrong was my input"
//              (gradIn) and how its own weights should change (paramGrads). This is backpropagation.
//
// A Tensor here has one row per cell of the grid and one column per channel.
// "active" marks which cells are alive; dead cells are skipped to save time.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "tensor.h"

struct GridShape {
    int w = 0, h = 0;
    int cells() const { return w * h; }
};

class Layer {
public:
    virtual ~Layer() {}   // virtual: layers are deleted through Layer* pointers

    virtual std::string name() const = 0;
    virtual int outChannels() const = 0;

    virtual void forward(const Tensor& in, Tensor& out, const unsigned char* active) const = 0;
    virtual void backward(const Tensor& in, const Tensor& out, const Tensor& gradOut, Tensor& gradIn,
                          std::vector<Tensor>& paramGrads, const unsigned char* active) const = 0;

    // Weights that training may change. Default: none (Perception and ReLU have nothing to learn).
    virtual std::vector<Tensor*> parameters() { return {}; }

    // Which saved values backward() needs. Lets the trainer keep only what is necessary in memory.
    virtual bool usesInput() const { return false; }
    virtual bool usesOutput() const { return false; }
};

// What a cell can "feel": its own state and how the state changes to its left/right and up/down.
// Fixed Sobel filters, nothing to learn. Output: [state, d/dx, d/dy] = 3 x channels.
class Perception : public Layer {
public:
    Perception(GridShape shape, int channels) : shape(shape), channels(channels) {}

    std::string name() const override { return "Perception"; }
    int outChannels() const override { return channels * 3; }

    void forward(const Tensor& in, Tensor& out, const unsigned char*) const override {
        const int C = channels;
        for (int y = 0; y < shape.h; y++) {
            for (int x = 0; x < shape.w; x++) {
                float* o = out[y * shape.w + x];
                const float* self = in[y * shape.w + x];
                for (int c = 0; c < C; c++) { o[c] = self[c]; o[C + c] = 0; o[2 * C + c] = 0; }
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= shape.h) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= shape.w) continue;
                        float kx = sobel(dx, dy), ky = sobel(dy, dx);
                        if (kx == 0 && ky == 0) continue;
                        const float* n = in[ny * shape.w + nx];
                        for (int c = 0; c < C; c++) { o[C + c] += kx * n[c]; o[2 * C + c] += ky * n[c]; }
                    }
                }
            }
        }
    }

    // The same filters run backwards: each output sends its error to the 9 inputs it looked at.
    void backward(const Tensor&, const Tensor&, const Tensor& gradOut, Tensor& gradIn,
                  std::vector<Tensor>&, const unsigned char*) const override {
        const int C = channels;
        gradIn.fill(0);
        for (int y = 0; y < shape.h; y++) {
            for (int x = 0; x < shape.w; x++) {
                const float* g = gradOut[y * shape.w + x];
                float* self = gradIn[y * shape.w + x];
                for (int c = 0; c < C; c++) self[c] += g[c];
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= shape.h) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= shape.w) continue;
                        float kx = sobel(dx, dy), ky = sobel(dy, dx);
                        if (kx == 0 && ky == 0) continue;
                        float* n = gradIn[ny * shape.w + nx];
                        for (int c = 0; c < C; c++) n[c] += kx * g[C + c] + ky * g[2 * C + c];
                    }
                }
            }
        }
    }

private:
    GridShape shape;
    int channels;

    // Sobel filter value at offset (a, b): a is along the direction being measured.
    static float sobel(int a, int b) { return a * (b == 0 ? 2.0f : 1.0f) / 8.0f; }
};

// Fully connected layer, applied to every cell separately: out = W * in + b.
class Dense : public Layer {
public:
    Dense(int inputs, int outputs, bool zeroStart, Rng& rng) : W(outputs, inputs), b(1, outputs) {
        if (!zeroStart) {   // small random weights (Glorot); zeroStart is used for the last layer
            float limit = std::sqrt(6.0f / (inputs + outputs));
            for (std::size_t i = 0; i < W.size(); i++) W.data()[i] = rng.uniform(-limit, limit);
        }
    }

    std::string name() const override { return "Dense"; }
    int outChannels() const override { return W.rows(); }
    bool usesInput() const override { return true; }
    std::vector<Tensor*> parameters() override { return {&W, &b}; }

    void forward(const Tensor& in, Tensor& out, const unsigned char* active) const override {
        const int I = W.cols(), O = W.rows();
        const float* bias = b[0];
        for (int i = 0; i < in.rows(); i++) {
            float* o = out[i];
            if (active && !active[i]) {
                for (int j = 0; j < O; j++) o[j] = 0;
                continue;
            }
            const float* x = in[i];
            for (int j = 0; j < O; j++) {
                const float* w = W[j];
                float sum = bias[j];
                for (int k = 0; k < I; k++) sum += w[k] * x[k];
                o[j] = sum;
            }
        }
    }

    void backward(const Tensor& in, const Tensor&, const Tensor& gradOut, Tensor& gradIn,
                  std::vector<Tensor>& paramGrads, const unsigned char* active) const override {
        const int I = W.cols(), O = W.rows();
        Tensor& gW = paramGrads[0];
        float* gb = paramGrads[1][0];
        gradIn.fill(0);
        for (int i = 0; i < in.rows(); i++) {
            if (active && !active[i]) continue;
            const float* x = in[i];
            const float* g = gradOut[i];
            float* gi = gradIn[i];
            for (int j = 0; j < O; j++) {
                float gj = g[j];
                if (gj == 0) continue;            // ReLU switched this unit off: nothing to pass back
                const float* w = W[j];
                float* gw = gW[j];
                gb[j] += gj;
                for (int k = 0; k < I; k++) {
                    gw[k] += gj * x[k];           // how this weight should change
                    gi[k] += gj * w[k];           // error passed back to the input
                }
            }
        }
    }

private:
    Tensor W, b;
};

// ReLU: negative numbers become 0. Gives the network the ability to make decisions.
class ReLU : public Layer {
public:
    explicit ReLU(int channels) : channels(channels) {}

    std::string name() const override { return "ReLU"; }
    int outChannels() const override { return channels; }
    bool usesOutput() const override { return true; }

    void forward(const Tensor& in, Tensor& out, const unsigned char*) const override {
        const float* a = in.data();
        float* o = out.data();
        for (std::size_t i = 0; i < in.size(); i++) o[i] = a[i] > 0 ? a[i] : 0;
    }

    void backward(const Tensor&, const Tensor& out, const Tensor& gradOut, Tensor& gradIn,
                  std::vector<Tensor>&, const unsigned char*) const override {
        const float* o = out.data();
        const float* g = gradOut.data();
        float* gi = gradIn.data();
        for (std::size_t i = 0; i < out.size(); i++) gi[i] = o[i] > 0 ? g[i] : 0;
    }

private:
    int channels;
};
