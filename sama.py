import numpy as np
np.random.seed(42)
def tanh(x):
    return np.tanh(x)
i1, i2 = 0.05, 0.10
w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)
w4 = np.random.uniform(-0.5, 0.5)
w5 = np.random.uniform(-0.5, 0.5)
w6 = np.random.uniform(-0.5, 0.5)
w7 = np.random.uniform(-0.5, 0.5)
w8 = np.random.uniform(-0.5, 0.5)
b1, b2 = 0.5, 0.7

print("Random weights:")
print(f"w1 = {w1:.6f}")
print(f"w2 = {w2:.6f}")
print(f"w3 = {w3:.6f}")
print(f"w4 = {w4:.6f}")
print(f"w5 = {w5:.6f}")
print(f"w6 = {w6:.6f}")
print(f"w7 = {w7:.6f}")
print(f"w8 = {w8:.6f}")
print(f"b1 = {b1}")
print(f"b2 = {b2}")
print("-" * 50)
h1_input = i1 * w1 + i2 * w2 + b1
h2_input = i1 * w3 + i2 * w4 + b1

h1_output = tanh(h1_input)
h2_output = tanh(h2_input)

print("Hidden layer:")
print(f"net_h1 = {h1_input:.6f}")
print(f"net_h2 = {h2_input:.6f}")
print(f"out_h1 = tanh({h1_input:.6f}) = {h1_output:.6f}")
print(f"out_h2 = tanh({h2_input:.6f}) = {h2_output:.6f}")
print("-" * 50)
o1_input = h1_output * w5 + h2_output * w6 + b2
o2_input = h1_output * w7 + h2_output * w8 + b2

o1_output = tanh(o1_input)
o2_output = tanh(o2_input)

print("Output layer:")
print(f"net_o1 = {o1_input:.6f}")
print(f"net_o2 = {o2_input:.6f}")
print(f"out_o1 = tanh({o1_input:.6f}) = {o1_output:.6f}")
print(f"out_o2 = tanh({o2_input:.6f}) = {o2_output:.6f}")
print("-" * 50)
print(f"o1 = {o1_output:.6f}")
print(f"o2 = {o2_output:.6f}")