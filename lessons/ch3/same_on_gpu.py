# Lesson 3.3's model, again, in PyTorch: the same thing, computed by a library, on the Mac's GPU.
#
# No new idea here. The lessons from 3.4 on train with PyTorch (on the CPU or the GPU, whichever is faster at their
# size), so this script shows that the library does what the lessons did by hand, before anything new is built on it:
#
#   A. Its autograd is chapter 1's Value grown up: the same backward(), the same .grad, the same numbers.
#   B. Its version of 3.3's model gives 3.3's loss and every gradient, on the same knobs and the same text.
#   C. How fast it is, honestly: at 3.3's tiny size, about as fast as NumPy. At a larger size, several times faster,
#      and only part of that is the GPU: it also computes with fewer digits, and with faster arithmetic, than NumPy.
#
# Two words. A tensor is PyTorch's array: NumPy's array that can also live on the GPU and remember how it was
# computed. A device is where a tensor lives: "cpu", or "mps" for the Mac's GPU (Apple calls its GPU toolkit Metal
# Performance Shaders).
#
# It reads lesson 3.3's trained model, so run lessons/ch3/causal.py first. It runs in under a minute.
import time

import numpy as np
import torch

from lessons.ch1.fit_line import POINTS, loss_of
from lessons.ch3 import causal
from tinylm.bigram import encode_corpus
from tinylm.mlp import load
from tinylm.split import load_split
from tinylm.value import Value
from tinylm.vocab import load_vocab

GPU = torch.device("mps")


def forward(p, X):
    # 3.3's forward pass (causal.forward), step for step. p holds tensors instead of NumPy arrays; X is a
    # tensor of character numbers, windows × places. Returns the scores for the next character at every place.
    n = X.shape[1]
    x = p["C"][X] + p["P"][:n]  # what each character is, plus where it is
    Q, K, Vals = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
    S = Q @ K.transpose(1, 2) / Q.shape[-1] ** 0.5  # NumPy's K.transpose(0, 2, 1): swap the last two axes
    later = torch.triu(torch.ones(n, n, dtype=torch.bool, device=X.device), diagonal=1)
    S = S.masked_fill(later, float("-inf"))  # NumPy's np.where(later, -np.inf, S)
    A = torch.softmax(S, dim=-1)  # causal.softmax_last, PyTorch's own
    h = torch.tanh(A @ Vals @ p["W1"] + p["b1"])
    return h @ p["W2"] + p["b2"]


def loss_of_windows(p, X, Y):
    # The loss averaged over every guess, as causal.loss_and_grads computes it: −log of the probability given to the
    # right character. log_softmax is log(softmax(z)) in one step, which stays accurate where the probability is tiny.
    logp = torch.log_softmax(forward(p, X), dim=-1)
    return -logp.gather(-1, Y[..., None]).mean()  # pick, at every place, the log-probability of the right character


def to_tensors(p, device, dtype):
    # A NumPy model as tensors, every one a knob: requires_grad=True asks PyTorch to record every computation that
    # uses it, so backward() can walk back to it later. That record is chapter 1's graph of Values.
    return {name: torch.tensor(value, dtype=dtype, device=device, requires_grad=True) for name, value in p.items()}


def step(p, X, Y, lr):
    # One training step, as 3.3's: the loss, every gradient, and each knob a little against its gradient.
    loss = loss_of_windows(p, X, Y)
    loss.backward()
    with torch.no_grad():  # the knob turn itself must not be recorded: chapter 1's "on .data, the plain number"
        for knob in p.values():
            knob -= lr * knob.grad
            knob.grad = None  # chapter 1's zeroing: backward() adds into .grad, as Value's did
    return loss


def numpy_step(p, X, Y, lr):
    _, grads = causal.loss_and_grads(p, X, Y)
    for name in p:
        p[name] -= lr * grads[name]


def ms_per_step(run_one, steps, sync=lambda: None):
    # A few steps first, untimed: the first ones pay for setting the GPU up.
    for _ in range(3):
        run_one()
    sync()
    start = time.perf_counter()
    for _ in range(steps):
        run_one()
    sync()  # the GPU works behind Python's back: wait until it has finished before reading the clock
    return (time.perf_counter() - start) / steps * 1000


def time_three(stream, V, T, d, hidden, batch, steps):
    # The full loop step, as training runs it: pick windows (NumPy, on the CPU), then one training step. Three ways:
    # NumPy by hand (float64, about 16 digits), PyTorch on the CPU in float32 (about 7 digits, the most the Mac's GPU
    # can do), and PyTorch on the GPU in float32. The middle one splits the gain in two: fewer digits and PyTorch's
    # faster arithmetic, then the GPU.
    # For the GPU the step includes carrying the windows over to it.
    p_np = causal.init(V, T=T, d=d, head=d, hidden=hidden)
    p_cpu, p_gpu = to_tensors(p_np, "cpu", torch.float32), to_tensors(p_np, GPU, torch.float32)
    rng = np.random.default_rng(0)

    def windows():
        return causal.windows(stream, rng.integers(0, len(stream) - T - 1, batch), n=T)

    def on_cpu():
        X, Y = windows()
        step(p_cpu, torch.from_numpy(X), torch.from_numpy(Y), 0.01)

    def on_gpu():
        X, Y = windows()
        step(p_gpu, torch.from_numpy(X).to(GPU), torch.from_numpy(Y).to(GPU), 0.01)

    knobs = sum(value.size for value in p_np.values())
    by_hand = ms_per_step(lambda: numpy_step(p_np, *windows(), 0.01), steps)
    return knobs, by_hand, ms_per_step(on_cpu, steps), ms_per_step(on_gpu, steps, torch.mps.synchronize)


if __name__ == "__main__":
    # A. Autograd is chapter 1's Value, grown up. Lesson 1.4's line y = w·x + b and its loss_of, untouched: it only
    #    uses * + −, so it runs on Values and on tensors alike. Both start at w = 0, b = 0, as lesson 1.4 did.
    print("A. Lesson 1.4's first step, on chapter 1's Value and on a PyTorch tensor")
    w, b = Value(0.0), Value(0.0)
    L = loss_of(w, b, POINTS)
    L.backward()  # Value's backward: walk the graph back, every input's grad += its share
    tw = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)  # float64: the plain Python float Value holds
    tb = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    TL = loss_of(tw, tb, POINTS)
    TL.backward()  # PyTorch's: the same walk, written in C++
    print(f"   {'':8}{'loss':>7}{'w.grad':>9}{'b.grad':>9}")
    print(f"   {'Value':8}{L.data:7g}{w.grad:9g}{b.grad:9g}")
    print(f"   {'PyTorch':8}{TL.item():7g}{tw.grad.item():9g}{tb.grad.item():9g}")
    # Here the two agree to the last bit. Both miss the exact -14 and -6 by a hair (-14.000000000000002): × (1/5) is
    # 0.2, which a float can't store exactly. So the check allows rounding, as lesson 1.4's did: the order PyTorch
    # adds things up in isn't promised to stay the same from one version to the next.
    for mine, theirs, exact in [(L.data, TL.item(), 17), (w.grad, tw.grad.item(), -14), (b.grad, tb.grad.item(), -6)]:
        assert abs(mine - theirs) < 1e-12 and abs(mine - exact) < 1e-9
    print("   The same numbers. And the same habits: the knob turn goes on the plain number (Value's .data, PyTorch's")
    print("   torch.no_grad()), and the grads are zeroed before the next backward() (Value's grad = 0, PyTorch's")
    print("   grad = None). What PyTorch adds: whole arrays as one node instead of one number each, and the GPU.\n")

    # B. 3.3's model, the same in both. Its saved knobs, and 16 windows of unseen text.
    itos, stoi = load_vocab()
    V = len(itos)
    _, val_articles = load_split()
    val_stream = encode_corpus(val_articles[:200], stoi)
    p = load(causal.SAVED)
    X, Y = causal.windows(val_stream, np.arange(16) * 1_000)
    loss, grads = causal.loss_and_grads(p, X, Y)
    print(f"B. Lesson 3.3's trained model, 16 windows of 32 unseen characters. Loss by hand (NumPy): {loss:.6f}")
    print("   Each knob array's largest gradient difference, as a share of its largest gradient:")
    # How close is close: the CPU can compute in float64, as NumPy does (about 16 significant digits), so the two
    # should agree to rounding. The Mac's GPU has no float64; it computes in float32 (about 7 digits), so there they
    # agree to a few millionths of the gradient's size, not to the last digit. And its sums run in no fixed order: the
    # same step run twice on the GPU can differ in its last digits.
    for device, dtype, tolerance in [("cpu", torch.float64, 1e-12), (GPU, torch.float32, 1e-4)]:
        t = to_tensors(p, device, dtype)
        L = loss_of_windows(t, torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device))
        L.backward()  # every knob's .grad, by autograd: no loss_and_grads written by hand
        share = {name: np.abs(t[name].grad.cpu().double().numpy() - grads[name]).max() / np.abs(grads[name]).max()
                 for name in p}
        shares = "  ".join(f"{name} {s:.0e}" for name, s in share.items())
        print(f"   {device!s:4} {str(dtype)[6:]}: loss {L.item():.6f}  {shares}")
        assert abs(L.item() - loss) < tolerance and max(share.values()) < tolerance
    print("   The same loss and the same gradients, all nine arrays. 3.3's backward pass, written out by hand in")
    print("   causal.loss_and_grads, is one loss.backward() call.\n")

    # C. Speed, honestly. Each step includes picking the windows, as training does.
    print("C. One training step (milliseconds): NumPy by hand, and PyTorch on the CPU and on the GPU")
    # The larger copy is the same model with every size turned up: 256 numbers per character instead of 16, 1,024
    # tanh neurons instead of 200, windows of 128 characters, 64 windows a step.
    small = time_three(val_stream, V, T=32, d=16, hidden=200, batch=16, steps=1_000)
    big = time_three(val_stream, V, T=128, d=256, hidden=1024, batch=64, steps=10)
    print(f"   {'':45}{'NumPy':>8}{'Torch':>8}{'Torch':>8}{'GPU vs NumPy':>14}{'GPU vs CPU':>12}")
    print(f"   {'':45}{'':>8}{'CPU':>8}{'GPU':>8}")
    print(f"   {'':45}{'float64':>8}{'float32':>8}{'float32':>8}")
    for label, (knobs, ms_np, ms_cpu, ms_gpu) in [("3.3's size, 16 windows of 32", small),
                                                  ("larger, 64 windows of 128", big)]:
        print(f"   {label + f' ({knobs:,} knobs)':45}{ms_np:8.2f}{ms_cpu:8.2f}{ms_gpu:8.2f}"
              f"{ms_np / ms_gpu:13.1f}×{ms_cpu / ms_gpu:11.1f}×")
    print("   At 3.3's size the GPU is about as fast as NumPy: each step is many tiny jobs, and handing each one to")
    print("   the GPU costs about as long as doing it. PyTorch on the CPU beats both, for the reasons below. At the")
    print("   larger size the jobs are big enough to be worth handing over. Read that gain in two parts. NumPy to")
    print("   Torch CPU: float32 instead of float64 (half the digits, so less to move and compute), and PyTorch's own")
    print("   faster arithmetic. Torch CPU to GPU: the GPU itself. Training in float32 is the common practice; B")
    print("   showed one step's gradients agree with float64 to a few millionths.")
    _, big_np, big_cpu, big_gpu = big
    assert big_gpu < big_cpu < big_np  # the order, not the exact factors: those change from run to run
