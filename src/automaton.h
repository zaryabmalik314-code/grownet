// automaton.h - the neural cellular automaton: a grid of cells that all run the same tiny network.
// OOP topics: composition (the Automaton HAS layers), polymorphism (it calls them through Layer*),
// destructor that deletes owned objects, deleted copy, file handling (save / load the trained brain).
//
// Each cell has 16 numbers: red, green, blue, alpha (how "alive" it is) and 12 hidden ones the
// network may use as it likes. One step:
//   1. every cell looks at itself and its 8 neighbours        (Perception)
//   2. the same small network decides how the cell changes    (Dense -> ReLU -> Dense)
//   3. a random half of the cells apply the change            (cells do not share a clock)
//   4. cells with no living neighbour are cleared             (alpha <= 0.1 everywhere around)
// Based on "Growing Neural Cellular Automata", Mordvintsev et al., Distill 2020.
#pragma once

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "layer.h"
#include "tensor.h"

using Gradients = std::vector<std::vector<Tensor>>;   // one list of tensors per layer

// What one step must remember so that it can be run backwards during training.
struct StepTape {
    std::vector<Tensor> saved;            // layer outputs that backward() needs (others stay empty)
    std::vector<unsigned char> life;      // which cells stayed alive
    std::vector<unsigned char> updated;   // which cells applied their change
};

// Scratch memory for one thread.
struct Workspace {
    std::vector<Tensor> acts;             // output of each layer
    std::vector<Tensor> gradIn;           // gradient at the input of each layer
    Tensor gradDelta;
    std::vector<unsigned char> pre, post;
};

class Automaton {
public:
    static const int ALPHA = 3;           // channel 3 is alpha; a cell is alive when alpha > 0.1

    Automaton(GridShape shape, int channels, int hidden, unsigned seed)
        : shape(shape), channels(channels), hidden(hidden) {
        Rng rng(seed);
        layers.push_back(new Perception(shape, channels));
        layers.push_back(new Dense(channels * 3, hidden, false, rng));
        layers.push_back(new ReLU(hidden));
        layers.push_back(new Dense(hidden, channels, true, rng));   // starts at zero: "do nothing"
        for (std::size_t i = 0; i < layers.size(); i++)
            keep.push_back(layers[i]->usesOutput() || (i + 1 < layers.size() && layers[i + 1]->usesInput()));
    }
    ~Automaton() {
        for (Layer* layer : layers) delete layer;   // ~Layer is virtual, so each real destructor runs
    }
    Automaton(const Automaton&) = delete;            // it owns the layers; copying would delete them twice
    Automaton& operator=(const Automaton&) = delete;

    GridShape grid() const { return shape; }
    int channelCount() const { return channels; }
    int hiddenCount() const { return hidden; }
    int layerCount() const { return static_cast<int>(layers.size()); }
    const Layer& layer(int i) const { return *layers[i]; }

    Tensor emptyGrid() const { return Tensor(shape.cells(), channels); }

    // One living cell: alpha and all hidden channels set to 1.
    void plantSeed(Tensor& x, int cx, int cy) const {
        if (cx < 0 || cy < 0 || cx >= shape.w || cy >= shape.h) return;
        float* cell = x[cy * shape.w + cx];
        for (int c = ALPHA; c < channels; c++) cell[c] = 1.0f;
    }
    void reset(Tensor& x) const {
        x.fill(0);
        plantSeed(x, shape.w / 2, shape.h / 2);
    }
    // Kill every cell inside a circle (used for damage in training and for the mouse eraser).
    void erase(Tensor& x, float cx, float cy, float radius) const {
        for (int y = 0; y < shape.h; y++)
            for (int px = 0; px < shape.w; px++)
                if ((px - cx) * (px - cx) + (y - cy) * (y - cy) <= radius * radius)
                    std::memset(x[y * shape.w + px], 0, sizeof(float) * channels);
    }

    Workspace makeWorkspace() const {
        Workspace ws;
        int in = channels;
        for (Layer* layer : layers) {
            ws.gradIn.emplace_back(shape.cells(), in);
            in = layer->outChannels();
            ws.acts.emplace_back(shape.cells(), in);
        }
        ws.gradDelta.resize(shape.cells(), channels);
        ws.pre.resize(shape.cells());
        ws.post.resize(shape.cells());
        return ws;
    }
    Gradients makeGradients() {
        Gradients g(layers.size());
        for (std::size_t i = 0; i < layers.size(); i++)
            for (Tensor* p : layers[i]->parameters()) g[i].emplace_back(p->rows(), p->cols());
        return g;
    }
    std::vector<Tensor*> parameters() {
        std::vector<Tensor*> all;
        for (Layer* layer : layers)
            for (Tensor* p : layer->parameters()) all.push_back(p);
        return all;
    }

    // Run one step on grid x. If tape is given, remember what backwardStep() will need.
    void step(Tensor& x, Workspace& ws, Rng& rng, StepTape* tape = nullptr) const {
        const int N = shape.cells();
        aliveMask(x, ws.pre);

        const Tensor* in = &x;
        for (std::size_t i = 0; i < layers.size(); i++) {     // polymorphism: one loop, every layer type
            layers[i]->forward(*in, ws.acts[i], ws.pre.data());
            in = &ws.acts[i];
        }
        const Tensor& delta = ws.acts.back();

        if (tape) {
            tape->updated.resize(N);
            tape->life.resize(N);
            tape->saved.resize(layers.size());
        }
        for (int i = 0; i < N; i++) {
            bool update = ws.pre[i] && rng.uniform() < 0.5f;
            if (tape) tape->updated[i] = update;
            if (!update) continue;
            float* cell = x[i];
            const float* d = delta[i];
            for (int c = 0; c < channels; c++) cell[c] += d[c];
        }

        aliveMask(x, ws.post);
        for (int i = 0; i < N; i++) {
            bool life = ws.pre[i] && ws.post[i];
            if (tape) tape->life[i] = life;
            if (!life) std::memset(x[i], 0, sizeof(float) * channels);
        }
        if (tape)
            for (std::size_t i = 0; i < layers.size(); i++)
                if (keep[i]) tape->saved[i] = ws.acts[i];
    }

    // Backpropagation through one step. gradX holds the error at the step's output and is
    // replaced by the error at its input. Weight gradients are added to grads.
    void backwardStep(const StepTape& tape, Tensor& gradX, Workspace& ws, Gradients& grads) const {
        const int N = shape.cells();
        Tensor& gDelta = ws.gradDelta;
        for (int i = 0; i < N; i++) {
            float* g = gradX[i];
            float* gd = gDelta[i];
            if (!tape.life[i]) {                              // the cell was cleared: no error flows through it
                for (int c = 0; c < channels; c++) { g[c] = 0; gd[c] = 0; }
            } else if (tape.updated[i]) {
                for (int c = 0; c < channels; c++) gd[c] = g[c];
            } else {
                for (int c = 0; c < channels; c++) gd[c] = 0;
            }
        }

        static const Tensor none;
        const Tensor* gOut = &gDelta;
        for (int i = static_cast<int>(layers.size()) - 1; i >= 0; i--) {
            const Tensor& in = i > 0 ? tape.saved[i - 1] : none;
            layers[i]->backward(in, tape.saved[i], *gOut, ws.gradIn[i], grads[i], tape.life.data());
            gOut = &ws.gradIn[i];
        }
        gradX += *gOut;                                       // x reaches the output directly and through the network
    }

    // ---- file handling: the trained brain ----
    bool save(const std::string& path) {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;
        out << "GROWNET1 " << shape.w << ' ' << shape.h << ' ' << channels << ' ' << hidden << '\n';
        for (Tensor* p : parameters())
            out.write(reinterpret_cast<const char*>(p->data()), static_cast<std::streamsize>(p->size() * sizeof(float)));
        return static_cast<bool>(out);
    }
    // Reads only the header, so the caller can build an Automaton of the right size.
    static bool readHeader(const std::string& path, GridShape& shape, int& channels, int& hidden) {
        std::ifstream in(path, std::ios::binary);
        std::string magic;
        return static_cast<bool>(in >> magic >> shape.w >> shape.h >> channels >> hidden) && magic == "GROWNET1";
    }
    bool load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        std::string magic;
        GridShape s;
        int c, h;
        if (!(in >> magic >> s.w >> s.h >> c >> h) || magic != "GROWNET1") return false;
        if (s.w != shape.w || s.h != shape.h || c != channels || h != hidden) return false;
        in.get();   // the newline after the header
        for (Tensor* p : parameters())
            in.read(reinterpret_cast<char*>(p->data()), static_cast<std::streamsize>(p->size() * sizeof(float)));
        return static_cast<bool>(in);
    }

private:
    GridShape shape;
    int channels, hidden;
    std::vector<Layer*> layers;
    std::vector<bool> keep;

    // A cell is alive if it or any of its 8 neighbours has alpha > 0.1.
    void aliveMask(const Tensor& x, std::vector<unsigned char>& mask) const {
        for (int y = 0; y < shape.h; y++) {
            for (int px = 0; px < shape.w; px++) {
                bool alive = false;
                for (int dy = -1; dy <= 1 && !alive; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= shape.h) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = px + dx;
                        if (nx < 0 || nx >= shape.w) continue;
                        if (x[ny * shape.w + nx][ALPHA] > 0.1f) { alive = true; break; }
                    }
                }
                mask[y * shape.w + px] = alive;
            }
        }
    }
};
