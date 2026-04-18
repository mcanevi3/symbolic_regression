import sympy as sp
import numpy as np
import control as con
from pysr import PySRRegressor
import matplotlib.pyplot as plt

# Number of samples
N = 500

X_params = np.zeros((N, 3))
X_params[:, 0] = np.random.uniform(0.05, 0.95, N)
X_params[:, 1] = np.random.uniform(0.1, 100.0, N)
X_params[:, 2] = np.random.uniform(0.1, 100.0, N)

y_os = np.zeros(N)
y_ts = np.zeros(N)

for i in range(N):
    zeta = X_params[i, 0]
    wn = X_params[i, 1]
    p = X_params[i, 2]
    
    # G(s) = (wn^2 * p) / ((s + p) * (s^2 + 2*zeta*wn*s + wn^2))
    sys1 = con.TransferFunction([wn**2], [1, 2*zeta*wn, wn**2])
    sys2 = con.TransferFunction([p], [1, p])
    sys = sys1 * sys2
    
    info = con.step_info(sys)
    y_os[i] = info['Overshoot'] / 100.0
    y_ts[i] = info['SettlingTime']

# Calculate structural variables
sigma = X_params[:, 0] * X_params[:, 1]
p_val = X_params[:, 2]

# The ratio of the real pole to the real part of the complex poles
# ratio = p / (zeta * wn)
ratio = p_val / sigma

print("Fitting for Settling Time (ts) from p and ratio (p / sigma)...")
X_ts = np.column_stack((p_val, ratio))
model_ts = PySRRegressor(
    maxsize=30,
    niterations=300,
    populations=40,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=[
        "inv(x) = 1/x",
        "log_abs(x) = log(abs(x) + 1f-8)",
        "sqrt_abs(x) = sqrt(abs(x))",
        "square(x) = x^2"
    ],
    complexity_of_constants=1,
    extra_sympy_mappings={
        "inv": lambda x: 1 / x,
        "log_abs": lambda x: sp.log(sp.Abs(x) + 1e-8),
        "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
        "square": lambda x: x**2,
    },
    verbosity=0,
    progress=False,
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
)
model_ts.fit(X_ts, y_ts, variable_names=["p", "ratio"])

# Bonus: Dimensionally sound fit!
# Since ts has dimension of [Time], and p has dimension of [1/Time],
# ts * p is dimensionless. ratio is also dimensionless.
# Therefore, ts * p = f(ratio) is a theoretically pure way to express this!
print("\nFitting for Normalized Settling Time (ts * p) from ratio...")
y_ts_norm = y_ts * p_val
X_ratio = ratio.reshape(-1, 1)

model_ts_norm = PySRRegressor(
    maxsize=30,
    niterations=300,
    populations=40,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=[
        "inv(x) = 1/x",
        "log_abs(x) = log(abs(x) + 1f-8)",
        "sqrt_abs(x) = sqrt(abs(x))",
        "square(x) = x^2"
    ],
    complexity_of_constants=1,
    extra_sympy_mappings={
        "inv": lambda x: 1 / x,
        "log_abs": lambda x: sp.log(sp.Abs(x) + 1e-8),
        "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
        "square": lambda x: x**2,
    },
    verbosity=0,
    progress=False,
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
)
model_ts_norm.fit(X_ratio, y_ts_norm, variable_names=["ratio"])

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print("Found ts equation using (p, ratio):      ", model_ts.sympy())
print("\nFound (ts * p) equation using (ratio): ", model_ts_norm.sympy())
print("=> This implies: ts = (", model_ts_norm.sympy(), ") / p")
print("="*60)
