// GrowNet - a neural cellular automaton written from scratch in C++.
// A tiny neural network, copied into every cell of a grid, learns to grow a picture from one
// living cell and to regrow it when part of it is destroyed.
//
//   grownet train <target.pam> [brain file] [iterations] [--headless] [--size cells]   learn a picture (window shows it live)
//   grownet play  <brain file> [more brain files]                      window: watch it grow, erase with the mouse
//   grownet demo  <brain file> <out.bmp>                                save a strip: growing, damaged, healed
//   grownet check                                                       test backpropagation against numbers
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "automaton.h"
#include "image.h"
#include "trainer.h"
#include "viewer.h"

static const int CHANNELS = 16;
static const int HIDDEN = 128;
static const int TARGET_SIZE = 40;   // the picture is shrunk to 40 cells
static const int PADDING = 8;        // empty cells around it

static int usage() {
    std::cout << "GrowNet\n"
                 "  grownet train <target.pam> [brain file] [iterations] [--headless]\n"
                 "  grownet play  <brain file> [more brain files]\n"
                 "  grownet demo  <brain file> <out.bmp>\n"
                 "  grownet check\n";
    return 1;
}

static Automaton* loadBrain(const std::string& path) {
    GridShape shape;
    int channels, hidden;
    if (!Automaton::readHeader(path, shape, channels, hidden)) {
        std::cerr << "Cannot read brain file " << path << '\n';
        return nullptr;
    }
    Automaton* model = new Automaton(shape, channels, hidden, 1);
    if (!model->load(path)) {
        std::cerr << "Brain file " << path << " is damaged\n";
        delete model;
        return nullptr;
    }
    return model;
}

// Save a row of pictures: the batch after a training round, with the target first.
static void saveSnapshot(const Trainer& trainer, const Automaton& model, const Tensor& target, const std::string& path) {
    GridShape shape = model.grid();
    const int scale = 4, gap = 4;
    const std::vector<Tensor>& grids = trainer.batchGrids();
    Bitmap bmp((shape.w * scale + gap) * (static_cast<int>(grids.size()) + 1) + gap, shape.h * scale + 2 * gap);
    Tensor t = model.emptyGrid();
    for (int i = 0; i < t.rows(); i++)
        for (int c = 0; c < 4; c++) t[i][c] = target[i][c];
    bmp.drawGrid(t, shape, gap, gap, scale);
    for (std::size_t b = 0; b < grids.size(); b++)
        bmp.drawGrid(grids[b], shape, gap + (static_cast<int>(b) + 1) * (shape.w * scale + gap), gap, scale);
    bmp.save(path);
}

static int train(int argc, char* argv[]) {
    if (argc < 3) return usage();
    std::string targetPath = argv[2];
    std::string brainPath = "brains/brain.bin";
    TrainSettings settings;
    bool headless = false;
    int positional = 0, hidden = HIDDEN, size = TARGET_SIZE;
    for (int i = 3; i < argc; i++) {
        if (std::strcmp(argv[i], "--headless") == 0) headless = true;
        else if (std::strcmp(argv[i], "--lr") == 0 && i + 1 < argc) settings.learningRate = static_cast<float>(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--size") == 0 && i + 1 < argc) size = std::max(8, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) hidden = std::max(8, std::atoi(argv[++i]));
        else if (positional == 0) { brainPath = argv[i]; positional++; }
        else if (positional == 1) { settings.iterations = std::max(1, std::atoi(argv[i])); positional++; }
    }

    TargetImage image;
    if (!image.load(targetPath, size)) {
        std::cerr << "Cannot read " << targetPath << " (needs a .pam picture, see tools/make_target.ps1)\n";
        return 1;
    }
    GridShape shape{image.width() + 2 * PADDING, image.height() + 2 * PADDING};
    Automaton model(shape, CHANNELS, hidden, 42);
    Tensor target = image.onGrid(shape);
    Trainer trainer(model, target, settings);
    std::cout << "Target " << image.width() << " x " << image.height() << " cells on a " << shape.w << " x " << shape.h
              << " grid, " << settings.iterations << " training rounds\n";

    TrainFeed feed;
    feed.total = settings.iterations;
    feed.target = target;

    auto work = [&]() {
        auto start = std::chrono::steady_clock::now();
        for (int it = 1; it <= settings.iterations && !feed.stop; it++) {
            float loss = trainer.trainOnce();
            {
                std::lock_guard<std::mutex> lock(feed.lock);
                feed.iteration = it;
                feed.losses.push_back(loss);
                feed.grids = trainer.batchGrids();
            }
            if (it % 10 == 0 || it == 1) {
                double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::printf("\rround %d / %d   loss %.5f   %.2f s per round   about %d min left   ", it, settings.iterations,
                            loss, spent / it, static_cast<int>(spent / it * (settings.iterations - it) / 60));
                std::fflush(stdout);
            }
            if (it % 100 == 0 || it == settings.iterations) {
                model.save(brainPath);
                char name[64];
                std::snprintf(name, sizeof name, "out/train_%05d.bmp", it);
                saveSnapshot(trainer, model, target, name);
            }
        }
        model.save(brainPath);
        std::cout << "\nSaved " << brainPath << '\n';
        feed.finished = true;
    };

    if (headless) {
        work();
        return 0;
    }
    std::thread worker(work);
    Viewer viewer(model, &feed);
    viewer.run();              // shows training live, then becomes the play window
    feed.stop = true;
    worker.join();
    return 0;
}

// Short name of a brain file: "brains/lgu.bin" -> "lgu".
static std::string pictureName(const std::string& path) {
    std::size_t slash = path.find_last_of("/\\"), dot = path.find_last_of('.');
    std::size_t from = slash == std::string::npos ? 0 : slash + 1;
    return path.substr(from, dot == std::string::npos || dot < from ? std::string::npos : dot - from);
}

static int play(int argc, char* argv[]) {
    if (argc < 3) return usage();
    std::vector<Automaton*> models;                 // main owns the brains; the Viewer only shows them
    std::vector<std::string> names;
    for (int i = 2; i < argc && models.size() < 9; i++) {
        Automaton* model = loadBrain(argv[i]);
        if (!model) continue;
        models.push_back(model);
        names.push_back(pictureName(argv[i]));
    }
    if (models.empty()) return 1;
    {
        Viewer viewer(*models[0], nullptr);
        viewer.nameFirst(names[0]);
        for (std::size_t i = 1; i < models.size(); i++) viewer.addPicture(*models[i], names[i]);
        viewer.run();
    }
    for (Automaton* model : models) delete model;
    return 0;
}

// Growth, then damage, then healing, saved side by side.
static int demo(int argc, char* argv[]) {
    if (argc < 4) return usage();
    Automaton* model = loadBrain(argv[2]);
    if (!model) return 1;
    GridShape shape = model->grid();
    Workspace ws = model->makeWorkspace();
    Rng rng(5);
    Tensor x = model->emptyGrid();
    model->reset(x);

    const int growAt[] = {0, 15, 30, 50, 90, 300};
    const int healAt[] = {0, 30, 90, 300};
    const int scale = 5, gap = 6, frames = 10;
    Bitmap bmp((shape.w * scale + gap) * frames + gap, shape.h * scale + 2 * gap);
    int frame = 0, step = 0;
    for (int at : growAt) {
        for (; step < at; step++) model->step(x, ws, rng);
        bmp.drawGrid(x, shape, gap + frame++ * (shape.w * scale + gap), gap, scale);
    }
    model->erase(x, shape.w * 0.68f, shape.h * 0.5f, shape.w * 0.24f);   // punch a hole in the right side
    step = 0;
    for (int at : healAt) {
        for (; step < at; step++) model->step(x, ws, rng);
        bmp.drawGrid(x, shape, gap + frame++ * (shape.w * scale + gap), gap, scale);
    }
    delete model;
    if (!bmp.save(argv[3])) {
        std::cerr << "Cannot write " << argv[3] << '\n';
        return 1;
    }
    std::cout << "Saved " << argv[3] << " (6 frames growing, then damaged and 3 frames healing)\n";
    return 0;
}

// Compare the gradients from backpropagation with gradients measured by nudging a weight.
static int check() {
    GridShape shape{9, 9};
    Automaton model(shape, 6, 10, 3);
    Rng init(11);
    std::vector<Tensor*> params = model.parameters();
    for (Tensor* p : params)
        for (std::size_t i = 0; i < p->size(); i++) p->data()[i] = init.uniform(-0.3f, 0.3f);
    Tensor target(shape.cells(), 4);
    for (std::size_t i = 0; i < target.size(); i++) target.data()[i] = init.uniform(0, 1);

    const int steps = 5;
    auto run = [&](Gradients* grads) {
        Workspace ws = model.makeWorkspace();
        Rng rng(99);   // same random updates every time
        Tensor x = model.emptyGrid();
        for (int i = 0; i < x.rows(); i++)
            for (int c = 0; c < x.cols(); c++) x[i][c] = 0.5f + 0.4f * std::sin(i * 0.7f + c);
        std::vector<StepTape> tape(steps);
        for (int s = 0; s < steps; s++) model.step(x, ws, rng, &tape[s]);
        double loss = 0;
        Tensor gradX = model.emptyGrid();
        for (int i = 0; i < x.rows(); i++)
            for (int c = 0; c < 4; c++) {
                float d = x[i][c] - target[i][c];
                loss += d * d;
                gradX[i][c] = 2 * d;
            }
        if (grads)
            for (int s = steps - 1; s >= 0; s--) model.backwardStep(tape[s], gradX, ws, *grads);
        return loss;
    };

    Gradients grads = model.makeGradients();
    run(&grads);
    std::vector<Tensor*> flat;
    for (auto& layer : grads)
        for (Tensor& g : layer) flat.push_back(&g);

    double worst = 0;
    Rng pick(5);
    for (std::size_t p = 0; p < params.size(); p++) {
        for (int trial = 0; trial < 6; trial++) {
            std::size_t i = pick.below(static_cast<int>(params[p]->size()));
            float saved = params[p]->data()[i];
            const float eps = 1e-2f;
            params[p]->data()[i] = saved + eps;
            double up = run(nullptr);
            params[p]->data()[i] = saved - eps;
            double down = run(nullptr);
            params[p]->data()[i] = saved;
            double numeric = (up - down) / (2 * eps), analytic = flat[p]->data()[i];
            // compare against the size of the gradients in this tensor: tiny ones drown in float rounding
            double error = std::fabs(numeric - analytic) / std::max(0.05 * flat[p]->norm(), std::fabs(numeric) + std::fabs(analytic));
            worst = std::max(worst, error);
            std::printf("tensor %d weight %4d   backprop %+.5f   measured %+.5f\n", static_cast<int>(p), static_cast<int>(i), analytic, numeric);
        }
    }
    std::printf("largest relative difference: %.4f  (%s)\n", worst, worst < 0.05 ? "backpropagation is correct" : "MISMATCH");
    return worst < 0.05 ? 0 : 1;
}

int main(int argc, char* argv[]) {
    if (argc < 2) return usage();
    std::string command = argv[1];
    if (command == "train") return train(argc, argv);
    if (command == "play") return play(argc, argv);
    if (command == "demo") return demo(argc, argv);
    if (command == "check") return check();
    return usage();
}
