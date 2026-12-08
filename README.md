# GrowNet

A neural network, written from scratch in C++, that **grows a picture from a single living cell** and **regrows it when you erase part of it**.

No PyTorch, no TensorFlow, no graphics library: tensors, layers, backpropagation, the Adam optimizer, the trainer and the window are all in this repository, using only the C++ standard library and Win32.

![Growing, damaged, healed](docs/demo.png)

Zaryab Malik, Roll No. 069, BS-CMAI, Lahore Garrison University. OOP project, instructor Ms. Fizza Shabbir.

## How it works

The grid is 56 x 56 cells. Every cell holds 16 numbers: red, green, blue, alpha (how alive it is) and 12 hidden numbers the network uses as its own memory. Every cell runs the **same tiny neural network** (about 8,300 weights), and each step:

1. a cell looks at itself and its 8 neighbours (`Perception`)
2. the network decides how the cell should change (`Dense` -> `ReLU` -> `Dense`)
3. a random half of the cells apply the change
4. cells with no living neighbour are cleared

Nothing tells a cell where it is or what the whole picture looks like. The picture appears because every cell follows the same learned rule, the way cells in an embryo do. Training runs the grid for 48 to 80 steps, compares it with the target, and sends the error backwards through every step (backpropagation through time). Punching holes in good samples during training is what teaches it to heal.

This is a C++ re-implementation of the method in *Growing Neural Cellular Automata* (Mordvintsev, Randazzo, Niklasson, Levin, Distill 2020, https://distill.pub/2020/growing-ca). The original is TensorFlow; here the maths is written by hand.

## Run it

Needs g++ (`winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT`) on Windows.

```powershell
.\build.ps1                          # compile
.\play.ps1                           # live window with the trained LGU emblem
.\play.ps1 brains\lizard.bin         # the lizard from the Distill article
.\train.ps1 C:\path\to\picture.png   # teach it a new picture (window shows training live)
.\grownet.exe check                  # proves backpropagation is correct
```

In the window: **left mouse erases** (it grows back), **right mouse plants a seed**, `R` restart, `C` clear, `Space` pause, `Up/Down` speed, `+/-` eraser size.

Training takes about 20 minutes on a 20-thread laptop CPU (6000 rounds).

## Class design

| Class | Job | OOP topic |
|---|---|---|
| `TensorT<T>` | block of numbers with `+ - * += -= *= /= []` and `<<` | class template, operator overloading, friend function |
| `Layer` | abstract: `forward()` and `backward()` | abstract class, pure virtual functions |
| `Perception`, `Dense`, `ReLU` | the three kinds of layer | inheritance, overriding |
| `Automaton` | owns the layers, runs one step forwards or backwards, saves/loads the brain | composition, polymorphism through `Layer*`, virtual destructor, binary file handling |
| `Optimizer` | abstract: `step()` | abstract class, protected member |
| `SGD`, `Adam` | two ways to update weights | inheritance |
| `Trainer` | sample pool, damage, threads, loss | composition, `Optimizer*` polymorphism, multithreading |
| `TargetImage`, `Bitmap` | read the target picture, write snapshots | file handling (`ifstream` / `ofstream`, binary) |
| `Viewer` | the live window | encapsulation, static callback to member function |

Adding a new layer type (for example `Tanh`) means writing one class that inherits `Layer`. `Automaton`, `Trainer` and `Viewer` do not change.

## Is the maths right?

`grownet check` builds a small automaton, runs backpropagation, then measures every gradient the slow way (nudge one weight, see how the loss moves) and compares. They agree to within a few percent, which is what 32-bit floats allow.

## Files

```
src/tensor.h      numbers          src/trainer.h   training loop
src/layer.h       Layer + 3 kinds  src/image.h     target picture, .bmp snapshots
src/optimizer.h   SGD, Adam        src/viewer.h    Win32 window
src/automaton.h   the cell rule    src/main.cpp    commands
brains/           trained networks: lizard.bin, lgu.bin (33 KB each)
```
