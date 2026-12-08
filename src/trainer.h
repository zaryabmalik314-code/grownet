// trainer.h - teaches the automaton to grow the target picture and to repair itself.
// OOP topics: composition (Trainer HAS a pool, an optimizer, workers), polymorphism (Optimizer*),
// multithreading (one thread per sample in the batch).
//
// One training round:
//   1. take a few grids from the pool (some are half-grown from earlier rounds)
//   2. replace the worst one with a fresh seed, and punch a hole in the best ones (damage)
//   3. run each for 48-80 steps, compare with the target picture -> loss
//   4. run the same steps backwards (backpropagation through time) -> gradients
//   5. the optimizer nudges the weights; the grown grids go back into the pool
// Putting grown grids back is what teaches the cells to KEEP the shape, and the damage is what
// teaches them to regrow it.
#pragma once

#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>
#include <vector>

#include "automaton.h"
#include "optimizer.h"
#include "tensor.h"

struct TrainSettings {
    int iterations = 4000;
    int batch = 8;
    int poolSize = 256;
    int minSteps = 48, maxSteps = 80;
    int damaged = 2;              // how many of the best samples get a hole each round
    float learningRate = 2e-3f;
};

class Trainer {
public:
    Trainer(Automaton& model, const Tensor& target, const TrainSettings& settings, unsigned seed = 7)
        : model(model), target(target), cfg(settings), rng(seed), optimizer(new Adam(settings.learningRate)) {
        pool.assign(cfg.poolSize, model.emptyGrid());
        for (Tensor& grid : pool) model.reset(grid);
        workers.resize(cfg.batch);
        for (int b = 0; b < cfg.batch; b++) {
            workers[b].ws = model.makeWorkspace();
            workers[b].grads = model.makeGradients();
            workers[b].gradX = model.emptyGrid();
            workers[b].tape.resize(cfg.maxSteps);
            workers[b].rng = Rng(seed * 977 + b * 131 + 1);
        }
        total = model.makeGradients();
    }
    ~Trainer() { delete optimizer; }
    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    int iteration() const { return done; }
    float lastLoss() const { return loss; }
    const std::vector<Tensor>& batchGrids() const { return grids; }   // the batch after the last round

    // How far a grid is from the target: mean squared error over r, g, b, alpha.
    float lossOf(const Tensor& x) const {
        double sum = 0;
        for (int i = 0; i < x.rows(); i++)
            for (int c = 0; c < 4; c++) {
                float d = x[i][c] - target[i][c];
                sum += d * d;
            }
        return static_cast<float>(sum / (x.rows() * 4.0));
    }

    // One training round. Returns the average loss of the batch.
    float trainOnce() {
        // 1. pick different grids from the pool, worst first
        std::vector<int> index;
        while (static_cast<int>(index.size()) < cfg.batch) {
            int i = rng.below(cfg.poolSize);
            if (std::find(index.begin(), index.end(), i) == index.end()) index.push_back(i);
        }
        std::vector<float> before(cfg.poolSize, 0.0f);
        for (int i : index) before[i] = lossOf(pool[i]);
        std::sort(index.begin(), index.end(), [&](int a, int b) { return before[a] > before[b]; });

        // 2. worst -> fresh seed; best ones -> damaged
        grids.resize(cfg.batch);
        for (int b = 0; b < cfg.batch; b++) grids[b] = pool[index[b]];
        model.reset(grids[0]);
        GridShape shape = model.grid();
        for (int k = 0; k < cfg.damaged && k < cfg.batch - 1; k++) {
            float r = rng.uniform(0.1f, 0.4f) * shape.w / 2;
            float cx = shape.w / 2 + rng.uniform(-0.5f, 0.5f) * shape.w / 2;
            float cy = shape.h / 2 + rng.uniform(-0.5f, 0.5f) * shape.h / 2;
            model.erase(grids[cfg.batch - 1 - k], cx, cy, r);
        }

        // 3 + 4. every sample runs forward and backward on its own thread
        int steps = cfg.minSteps + rng.below(cfg.maxSteps - cfg.minSteps + 1);
        std::vector<std::thread> threads;
        for (int b = 0; b < cfg.batch; b++)
            threads.emplace_back([this, b, steps]() { runSample(workers[b], grids[b], steps); });
        for (std::thread& t : threads) t.join();

        // 5. add the gradients up, normalise each tensor, let the optimizer update the weights
        float sum = 0;
        int good = 0;
        for (auto& layer : total)
            for (Tensor& g : layer) g.fill(0);
        for (int b = 0; b < cfg.batch; b++) {
            if (!std::isfinite(workers[b].loss)) {   // a sample blew up: throw it away
                model.reset(grids[b]);
                continue;
            }
            sum += workers[b].loss;
            good++;
            for (std::size_t l = 0; l < total.size(); l++)
                for (std::size_t p = 0; p < total[l].size(); p++) total[l][p] += workers[b].grads[l][p];
        }
        if (good > 0) {
            std::vector<Tensor*> grads;
            for (auto& layer : total)
                for (Tensor& g : layer) {
                    g /= (g.norm() + 1e-8f);
                    grads.push_back(&g);
                }
            // big steps for the first half of training, small careful ones after
            optimizer->setLearningRate(done < cfg.iterations / 2 ? cfg.learningRate : cfg.learningRate * 0.1f);
            optimizer->step(model.parameters(), grads);   // virtual call: Adam here, could be SGD
            loss = sum / good;
        }
        for (int b = 0; b < cfg.batch; b++) pool[index[b]] = grids[b];
        done++;
        return loss;
    }

private:
    struct Worker {
        Workspace ws;
        Gradients grads;
        Tensor gradX;
        std::vector<StepTape> tape;
        Rng rng;
        float loss = 0;
    };

    Automaton& model;
    Tensor target;
    TrainSettings cfg;
    Rng rng;
    Optimizer* optimizer;        // base-class pointer: the trainer does not care which optimizer it is
    std::vector<Tensor> pool;
    std::vector<Tensor> grids;
    std::vector<Worker> workers;
    Gradients total;
    int done = 0;
    float loss = 0;

    void runSample(Worker& w, Tensor& x, int steps) {
        for (int s = 0; s < steps; s++) model.step(x, w.ws, w.rng, &w.tape[s]);

        // loss and its gradient: only r, g, b, alpha are compared with the target
        const int N = x.rows();
        double sum = 0;
        w.gradX.fill(0);
        for (int i = 0; i < N; i++)
            for (int c = 0; c < 4; c++) {
                float d = x[i][c] - target[i][c];
                sum += d * d;
                w.gradX[i][c] = 2.0f * d / (N * 4.0f);
            }
        w.loss = static_cast<float>(sum / (N * 4.0));
        for (auto& layer : w.grads)
            for (Tensor& g : layer) g.fill(0);
        if (!std::isfinite(w.loss)) return;

        for (int s = steps - 1; s >= 0; s--) model.backwardStep(w.tape[s], w.gradX, w.ws, w.grads);
    }
};
