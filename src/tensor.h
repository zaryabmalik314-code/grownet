// tensor.h - a 2D block of numbers (rows x columns) with arithmetic operators.
// OOP topics: class template, operator overloading, friend function, encapsulation.
//
// GrowNet uses it for everything: a grid of cells (one row per cell, one column per channel),
// the weights of a layer (one row per output, one column per input) and their gradients.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

template <typename T>
class TensorT {
public:
    TensorT() : r(0), c(0) {}
    TensorT(int rows, int cols, T value = T()) : r(rows), c(cols), d(static_cast<std::size_t>(rows) * cols, value) {}

    int rows() const { return r; }
    int cols() const { return c; }
    std::size_t size() const { return d.size(); }
    bool empty() const { return d.empty(); }

    // t[i] is a pointer to row i, so t[i][j] is one number.
    T* operator[](int row) { return d.data() + static_cast<std::size_t>(row) * c; }
    const T* operator[](int row) const { return d.data() + static_cast<std::size_t>(row) * c; }
    T* data() { return d.data(); }
    const T* data() const { return d.data(); }

    void resize(int rows, int cols) {
        r = rows;
        c = cols;
        d.assign(static_cast<std::size_t>(rows) * cols, T());
    }
    void fill(T value) { std::fill(d.begin(), d.end(), value); }

    TensorT& operator+=(const TensorT& o) {
        for (std::size_t i = 0; i < d.size(); i++) d[i] += o.d[i];
        return *this;
    }
    TensorT& operator-=(const TensorT& o) {
        for (std::size_t i = 0; i < d.size(); i++) d[i] -= o.d[i];
        return *this;
    }
    TensorT& operator*=(T s) {
        for (T& v : d) v *= s;
        return *this;
    }
    TensorT& operator/=(T s) { return *this *= (T(1) / s); }

    // Length of the tensor seen as one long vector.
    T norm() const {
        double sum = 0;
        for (T v : d) sum += double(v) * v;
        return static_cast<T>(std::sqrt(sum));
    }

    // Friend: the left side is a std::ostream, so this cannot be a member function.
    template <typename U>
    friend std::ostream& operator<<(std::ostream& out, const TensorT<U>& t);

private:
    int r, c;
    std::vector<T> d;
};

template <typename T>
TensorT<T> operator+(TensorT<T> a, const TensorT<T>& b) { return a += b; }
template <typename T>
TensorT<T> operator-(TensorT<T> a, const TensorT<T>& b) { return a -= b; }
template <typename T>
TensorT<T> operator*(TensorT<T> a, float s) { return a *= static_cast<T>(s); }
template <typename T>
TensorT<T> operator*(float s, TensorT<T> a) { return a *= static_cast<T>(s); }

template <typename T>
std::ostream& operator<<(std::ostream& out, const TensorT<T>& t) {
    return out << "Tensor(" << t.r << " x " << t.c << ", norm " << t.norm() << ")";
}

using Tensor = TensorT<float>;

// Small, fast random number generator (xorshift). One per thread.
struct Rng {
    unsigned state;
    explicit Rng(unsigned seed = 1) : state(seed * 2654435761u + 0x9E3779B9u) {
        if (state == 0) state = 1;
        for (int i = 0; i < 16; i++) next();   // small seeds give poor first numbers: throw them away
    }
    unsigned next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }           // 0 .. 1
    float uniform(float lo, float hi) { return lo + (hi - lo) * uniform(); }
    int below(int n) { return static_cast<int>(next() % static_cast<unsigned>(n)); }
};
