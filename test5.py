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
# sigma is the real part of the complex poles, and usually dictates ts alongside p
sigma = X_params[:, 0] * X_params[:, 1]
# wn_sq = wn^2 is the magnitude squared
wn_sq = X_params[:, 1]**2

print("Fitting for sigma (zeta*wn) from ts and p...")
# We use ts and p to find sigma, because settling time is heavily dependent on the dominant pole
# which is the minimum of p and sigma. 
X_sigma = np.column_stack((y_ts, X_params[:, 2]))
model_sigma = PySRRegressor(
    maxsize=20,
    niterations=200,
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
model_sigma.fit(X_sigma, sigma, variable_names=["ts", "p"])


print("Fitting for p from ts and sigma (zeta*wn)...")
X_p = np.column_stack((y_ts, sigma))
model_p = PySRRegressor(
    maxsize=20,
    niterations=200,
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
model_p.fit(X_p, X_params[:, 2], variable_names=["ts", "sigma"])

print("\n" + "="*60)
print("FINAL RESULTS WITH STRUCTURAL INFO")
print("="*60)
print("Found sigma (zeta*wn) equation: ", model_sigma.sympy())
print("Found p equation:             ", model_p.sympy())
print("="*60)
