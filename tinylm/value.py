# Lesson 1.2: a Value that remembers how it was made, the computation graph.
#
# Lesson 1.1 found slopes by nudging: run the function again for every input. A model has millions of numbers,
# so that is far too slow. The way out (lesson 1.3) needs one thing first: when we compute a result, keep a
# record of how it was computed. Which numbers went in, and which operation combined them. That record is the
# computation graph, and this lesson builds it.
#
# A plain Python number forgets: after e = a * b, e is just -6.0, with no trace of a or b. A Value is a number
# that remembers its inputs and the operation that made it, so from the final result we can walk back to
# every number it depends on.
#
# Lesson 1.3 adds the walk back: grad and backward in the class, SLOPES and order below walk, and wrap for plain
# numbers. The lesson that uses them is backprop.py. Lesson 1.4 adds subtraction, for fit_line.py. Lesson 1.5 adds
# tanh, for nn.py.
import math


class Value:
    def __init__(self, data, inputs=(), op="", label=""):
        self.data = data  # the number itself
        # The Values this one was made from: none for a number we typed in (a "leaf"), one for tanh,
        # two for a + or a ×.
        # A tuple, not a set, so that a + a keeps both of its inputs, even though they are the same Value.
        self.inputs = inputs
        self.op = op  # the operation that made it: "+", "×", "tanh", or "" for a leaf
        self.label = label  # a name, only for printing and drawing
        # Lesson 1.3: how much the final result moves per nudge of this Value (its slope, or gradient).
        # 0 until backward() fills it in.
        self.grad = 0.0

    def __add__(self, other):
        # self + other: compute the number as usual, and also record where it came from.
        other = wrap(other)
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        # self * other: the same, for ×.
        other = wrap(other)
        return Value(self.data * other.data, (self, other), "×")

    # 3 * a: Python first asks 3 to multiply by a, 3 doesn't know how, so Python asks a instead. These two make
    # a plain number on the left work too.
    def __radd__(self, other):
        return wrap(other) + self

    def __rmul__(self, other):
        return wrap(other) * self

    # Lesson 1.4: subtraction, built from what we already have, so it needs no slope rule of its own:
    # -a is a × (-1), and a - b is a + (-b). Backprop walks through the × and the + as usual.
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-wrap(other))

    def __rsub__(self, other):
        return wrap(other) + (-self)

    def tanh(self):
        # Lesson 1.5: the squash. tanh takes any number and squeezes it into the range -1 to 1: about the number
        # itself near 0, flattening out towards +1 for big positive numbers and -1 for big negative ones. One input,
        # so one local slope.
        return Value(math.tanh(self.data), (self,), "tanh")

    def backward(self):
        # Lesson 1.3: fill in the grad of every Value this one depends on, in one walk backwards.
        # The result moves 1 per nudge of itself, so its own grad is 1. Then, going from the result back towards
        # the leaves, each Value hands its grad to its inputs, each multiplied by that input's local slope: how
        # much this one operation moves per nudge of that input. That is the chain rule: slopes multiply along a
        # path. With +=, an input used in several places collects a share from each of them.
        # The order matters: a Value may hand on its grad only once every Value it feeds has handed it theirs.
        self.grad = 1.0
        for v in reversed(order(self)):
            if v.inputs:
                for x, local in zip(v.inputs, SLOPES[v.op](v)):
                    x.grad += local * v.grad

    def __repr__(self):
        return f"Value({self.label}={self.data})"


def walk(root):
    # Every Value the result depends on, and every edge (input -> the Value made from it), found by following
    # the records back from the result. That is all the graph is: the Values, and who was made from whom.
    values, edges = [], []
    seen = set()

    def visit(v):
        # A Value can be used more than once (part 2 below), so it is reached more than once. The `seen` set
        # makes sure it is counted, and its inputs followed, only the first time.
        if v in seen:
            return
        seen.add(v)
        values.append(v)
        for x in v.inputs:
            edges.append((x, v))
            visit(x)

    visit(root)
    return values, edges


def wrap(x):
    # A plain number typed into an expression, like the 3 in 3 * a, becomes a leaf Value named after itself.
    return x if isinstance(x, Value) else Value(float(x), label=f"{x:g}")


# Lesson 1.3: the local slopes. For each operation, how much its result moves per nudge of each input, the
# other input held still. That is lesson 1.1's g = a·b + c again: a nudge of a sum passes straight through
# (slope 1), and a nudge of one side of a product is multiplied by the other side.
# Each rule takes the Value an operation made and returns one local slope per input, in the order of its inputs.
SLOPES = {
    "+": lambda v: (1.0, 1.0),
    "×": lambda v: (v.inputs[1].data, v.inputs[0].data),
    # Lesson 1.5: tanh's slope is 1 - tanh², from its own output: 1 at 0, where tanh is steepest, and close to 0
    # far out, where it has flattened and a nudge of its input barely moves it. (Calculus gives this; nn.py part 3
    # checks it against nudging, and grad.py does for any tanh(...) you type.)
    "tanh": lambda v: (1.0 - v.data**2,),
}


def order(root):
    # Lesson 1.3: every Value the result depends on, each one listed after all of its inputs (a "topological
    # order"). Read backwards, every Value comes before its inputs, which is the order backward() needs.
    # It is not walk's order: walk lists a Value before its inputs, but a Value used in two places can be
    # reached first by the short way round, and then it would come too early.
    values, seen = [], set()

    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for x in v.inputs:
            visit(x)
        values.append(v)  # after its inputs: this one line is the whole difference from walk

    visit(root)
    return values


def show(v, indent=0, grads=False):
    # Print the graph as an indented tree, from the result back to the numbers we typed in. Each Value is
    # followed by what it was made from, one step further in. grads=True (lesson 1.3) adds each Value's grad.
    op = f"  (made by {v.op})" if v.op else ""
    grad = f"  grad = {v.grad:g}" if grads else ""
    print("   " + "    " * indent + f"{v.label} = {v.data}{op}{grad}")
    for x in v.inputs:
        show(x, indent + 1, grads)


def example():
    # Lesson 1.1's g = a·b + c, at the same numbers, then one more step: L = g·k.
    # L stands for "loss": like the loss from lesson 0.4, it is one number at the end of a chain of computation.
    # (A real loss is never negative, since surprise is never below 0; this L is just the number at the end.)
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    e = a * b
    e.label = "e"
    g = e + c
    g.label = "g"
    k = Value(-2.0, label="k")
    L = g * k
    L.label = "L"
    return L


if __name__ == "__main__":
    # 1. An expression, and the graph it remembers.
    L = example()
    g, k = L.inputs
    e, c = g.inputs
    a, b = e.inputs
    print(f"1. L = (a·b + c)·k, with a = {a.data}, b = {b.data}, c = {c.data}, k = {k.data}:  L = {L.data}")
    print("\n   The graph, from L back to the numbers we typed in:")
    show(L)
    values, edges = walk(L)
    print(f"\n   {len(values)} Values: {', '.join(v.label for v in values)}")
    print(f"   {len(edges)} edges:  {', '.join(f'{x.label}->{v.label}' for x, v in edges)}")
    # The check: the same number as ordinary arithmetic, and every Value, edge and operation of the graph found.
    assert L.data == (2.0 * -3.0 + 10.0) * -2.0 == -8.0
    assert [f"{x.label}->{v.label}" for x, v in edges] == ["g->L", "e->g", "a->e", "b->e", "c->g", "k->L"]
    assert [v.op for v in values] == ["×", "+", "×", "", "", "", ""]

    # 2. A Value used twice. In h = a + a, a goes into h twice. The tree prints a twice, because it follows
    #    each input in turn. But there is only one a: walk finds 2 Values (a and h) and 2 edges, both from a to
    #    h. So a graph is not a tree: one Value can feed several others, or the same one twice. One Value
    #    feeding several others is the usual case in a network, where every input feeds every neuron (lesson
    #    1.5); a + a is just the smallest graph where one Value is reached twice.
    a = Value(2.0, label="a")
    h = a + a
    h.label = "h"
    print(f"\n2. A Value used twice: h = a + a = {h.data}")
    show(h)
    values, edges = walk(h)
    print(f"\n   {len(values)} Values: {', '.join(v.label for v in values)}")
    print(f"   {len(edges)} edges:  {', '.join(f'{x.label}->{v.label}' for x, v in edges)}")
    assert len(values) == 2 and len(edges) == 2
