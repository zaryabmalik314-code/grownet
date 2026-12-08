// optimizer.h - how the weights are changed once the gradients are known.
// OOP topics: abstract class (Optimizer) with two derived classes; the trainer only knows the base.
#pragma once

#include <cmath>
#include <vector>

#include "tensor.h"

class Optimizer {
public:
    virtual ~Optimizer() {}
    virtual void step(const std::vector<Tensor*>& params, const std::vector<Tensor*>& grads) = 0;

    void setLearningRate(float lr) { learningRate = lr; }
    float getLearningRate() const { return learningRate; }

protected:
    float learningRate = 0.001f;   // protected: derived classes use it, outsiders go through the setter
};

// Plain gradient descent: weight -= learningRate * gradient.
class SGD : public Optimizer {
public:
    explicit SGD(float lr) { learningRate = lr; }

    void step(const std::vector<Tensor*>& params, const std::vector<Tensor*>& grads) override {
        for (std::size_t p = 0; p < params.size(); p++) *params[p] -= (*grads[p]) * learningRate;
    }
};

// Adam: keeps a running average of each gradient and of its square, so every weight gets
// its own step size. Trains much faster than SGD on this problem.
class Adam : public Optimizer {
public:
    explicit Adam(float lr, float beta1 = 0.9f, float beta2 = 0.999f) : beta1(beta1), beta2(beta2) { learningRate = lr; }

    void step(const std::vector<Tensor*>& params, const std::vector<Tensor*>& grads) override {
        if (m.empty()) {
            for (Tensor* p : params) {
                m.emplace_back(p->rows(), p->cols());
                v.emplace_back(p->rows(), p->cols());
            }
        }
        t++;
        float correction1 = 1.0f - std::pow(beta1, static_cast<float>(t));
        float correction2 = 1.0f - std::pow(beta2, static_cast<float>(t));
        for (std::size_t p = 0; p < params.size(); p++) {
            float* w = params[p]->data();
            const float* g = grads[p]->data();
            float* mp = m[p].data();
            float* vp = v[p].data();
            for (std::size_t i = 0; i < params[p]->size(); i++) {
                mp[i] = beta1 * mp[i] + (1 - beta1) * g[i];
                vp[i] = beta2 * vp[i] + (1 - beta2) * g[i] * g[i];
                w[i] -= learningRate * (mp[i] / correction1) / (std::sqrt(vp[i] / correction2) + 1e-8f);
            }
        }
    }

private:
    float beta1, beta2;
    int t = 0;
    std::vector<Tensor> m, v;
};
