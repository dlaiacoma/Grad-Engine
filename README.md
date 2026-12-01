# Grad Engine and ML Learning

This is a playground for learning my ways through Machine Learning topics

## micrograd

A tiny scalar autograd engine, built step by step by hand.

- [micrograd/engine.py](micrograd/engine.py): the `Value` class (operations, graph, `backward()`)
- [micrograd/test_engine.py](micrograd/test_engine.py): test cases, one section per learning step, each with asserted expected values

Run the tests:

```bash
cd micrograd
python3 test_engine.py
```
