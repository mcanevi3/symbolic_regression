import sympy as sp
import numpy as np
import control as con
from pysr import PySRRegressor
import matplotlib.pyplot as plt

# Number of samples
N = 500

# X: system parameters
# X[:, 0] = zeta (damping ratio)
# X[:, 1] = wn (natural frequency)
# X[:, 2] = p (the real pole magnitude, denoted as 'z' by the user)
X = np.zeros((N, 3))
X[:, 0] = np.random.uniform(0.05, 0.95, N)
X[:, 1] = np.random.uniform(0.1, 100.0, N)
X[:, 2] = np.random.uniform(0.1, 100.0, N)

y_os = np.zeros(N)
y_ts = np.zeros(N)

for i in range(N):
    zeta = X[i, 0]
    wn = X[i, 1]
    p = X[i, 2]
    
    # G(s) = (wn^2 * p) / ((s + p) * (s^2 + 2*zeta*wn*s + wn^2))
    sys1 = con.TransferFunction([wn**2], [1, 2*zeta*wn, wn**2])
    sys2 = con.TransferFunction([p], [1, p])
    sys = sys1 * sys2
    
    info = con.step_info(sys)
    y_os[i] = info['Overshoot'] / 100.0
    y_ts[i] = info['SettlingTime']

print("Fitting for Settling Time (ts) from zeta, wn, and p...")
model_ts = PySRRegressor(
    maxsize=20,
    niterations=200,  # Adjustable for longer runs
    populations=40,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=[], 
    verbosity=0,
    progress=False,
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
)
model_ts.fit(X, y_ts, variable_names=["z", "wn", "p"])

# print("Fitting for Overshoot (os) from zeta, wn, and p...")
# model_os = PySRRegressor(
#     maxsize=30,
#     niterations=100,
#     populations=20,
#     binary_operators=["+", "-", "*", "/"],
#     unary_operators=[
#         "log_abs(x) = log(abs(x) + 1f-8)",
#         "sqrt_abs(x) = sqrt(abs(x))",
#         "square(x) = x^2",
#         "exp"
#     ],
#     complexity_of_constants=1,
#     extra_sympy_mappings={
#         "log_abs": lambda x: sp.log(sp.Abs(x) + 1e-8),
#         "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
#         "square": lambda x: x**2,
#     },
#     verbosity=0,
#     progress=False,
#     elementwise_loss="loss(prediction, target) = (prediction - target)^2",
# )
# model_os.fit(X, y_os, variable_names=["z", "wn", "p"])

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print("\nBest equation for Settling Time:")
print("Found: ", model_ts.sympy())

# print("\n" + "-"*60)
# print("\nBest equation for Overshoot:")
# print("Found: ", model_os.sympy())
# print("\n" + "="*60)

print("\nPlotting true vs predicted results...")
# Lambdify the models for plotting
zeta_sym, wn_sym, p_sym = sp.symbols('z wn p')
ts_func = sp.lambdify((zeta_sym, wn_sym, p_sym), model_ts.sympy(), 'numpy')
# os_func = sp.lambdify((zeta_sym, wn_sym, p_sym), model_os.sympy(), 'numpy')

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Get predictions on training data
ts_pred = np.zeros(N)
os_pred = np.zeros(N)

for i in range(N):
    try:
        val = ts_func(X[i, 0], X[i, 1], X[i, 2])
        ts_pred[i] = val if not np.isnan(val) else 0
    except:
        ts_pred[i] = 0
        
    # try:
    #     val = os_func(X[i, 0], X[i, 1], X[i, 2])
    #     os_pred[i] = val if not np.isnan(val) else 0
    # except:
    #     os_pred[i] = 0

# Plot 1: Settling Time (True vs Pred)
axs[0].scatter(y_ts, ts_pred, alpha=0.5, color='blue')
# x=y line
min_ts = min(np.min(y_ts), np.min(ts_pred))
max_ts = max(np.max(y_ts), np.max(ts_pred))
axs[0].plot([min_ts, max_ts], [min_ts, max_ts], 'k--', label='Perfect Fit')
axs[0].set_title('Settling Time: True vs Predicted')
axs[0].set_xlabel('True Settling Time (s)')
axs[0].set_ylabel('Predicted Settling Time (s)')
axs[0].legend()
axs[0].grid(True)

# # Plot 2: Overshoot (True vs Pred)
# axs[1].scatter(y_os, os_pred, alpha=0.5, color='red')
# # x=y line
# min_os = min(np.min(y_os), np.min(os_pred))
# max_os = max(np.max(y_os), np.max(os_pred))
# axs[1].plot([min_os, max_os], [min_os, max_os], 'k--', label='Perfect Fit')
# axs[1].set_title('Overshoot: True vs Predicted')
# axs[1].set_xlabel('True Overshoot (fraction)')
# axs[1].set_ylabel('Predicted Overshoot (fraction)')
# axs[1].legend()
# axs[1].grid(True)

plt.tight_layout()
plt.savefig("comparison_plot_3rd_order.png")
print("Plot saved as 'comparison_plot_3rd_order.png'")
# plt.show()

print("ts:")
# zeta wn p
print(ts_func(0.5,2,0.1))

# 3.6567442/(wn*z) + 3.6154118/p
