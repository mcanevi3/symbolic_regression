import sympy as sp
import numpy as np
import control as con

# Map first order system pole to settling time
# X: system parameters (pole magnitudes, positive real numbers)
# y: settling time of H(s) = 1 / (s + pole_magnitude)
X = np.random.uniform(0.1, 10, (100, 1))
y = np.zeros(100)

for i in range(100):
    pole_mag = X[i, 0]
    sys = con.TransferFunction([1], [1, pole_mag])
    info = con.step_info(sys)
    y[i] = info['SettlingTime']

from pysr import PySRRegressor

model = PySRRegressor(
    maxsize=20,
    niterations=40,  # < Increase me for better results
    binary_operators=["+", "*"],
    unary_operators=[
        "cos",
        "exp",
        "sin",
        "inv(x) = 1/x",
        # ^ Custom operator (julia syntax)
    ],
    extra_sympy_mappings={"inv": lambda x: 1 / x},
    # ^ Define operator for SymPy as well
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
    # ^ Custom loss function (julia syntax)
)

model.fit(X, y)

eqn=model.get_best().equation
print(model.sympy())

x0 = sp.symbols('x0')
f = sp.lambdify(x0, model.sympy(), 'numpy')

print(f(1))

