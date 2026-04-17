import sympy as sp
import numpy as np
import control as con
from pysr import PySRRegressor
import matplotlib.pyplot as plt

# Number of samples
N = 500

# X: system parameters
# X[:, 0] = zeta (damping ratio, typically 0.05 to 0.95 for underdamped with overshoot)
# X[:, 1] = wn (natural frequency, positive)
X = np.zeros((N, 2))
X[:, 0] = np.random.uniform(0.05, 0.95, N)
X[:, 1] = np.random.uniform(0.1, 10.0, N)

y_os = np.zeros(N)
y_ts = np.zeros(N)

for i in range(N):
    zeta = X[i, 0]
    wn = X[i, 1]
    # G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    sys = con.TransferFunction([wn**2], [1, 2*zeta*wn, wn**2])
    info = con.step_info(sys)
    
    # control.step_info returns Overshoot as a percentage (0-100+)
    # We divide by 100 to map it to a fraction (0-1) for mathematical simplicity
    y_os[i] = info['Overshoot'] / 100.0
    y_ts[i] = info['SettlingTime']

# For Zeta from OS, we need strictly positive OS (underdamped)
valid_idx = y_os > 0.0001
os_valid = y_os[valid_idx].reshape(-1, 1)
zeta_valid = X[valid_idx, 0]

print("Fitting for Settling Time (ts) from zeta and wn...")
model_ts = PySRRegressor(
    maxsize=15,
    niterations=800,  # Increased for better convergence
    binary_operators=["+", "-", "*", "/"],
    unary_operators=[], # Keeping this simple forces it to find algebraic forms like 4/(z*wn)
    verbosity=0,        # Declutters the console
    progress=False,     # Turns off the progress bar
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
)
model_ts.fit(X, y_ts, variable_names=["z", "wn"])

print("Fitting for Damping Ratio (zeta) from Overshoot (os)...")
model_zeta = PySRRegressor(
    maxsize=30,
    niterations=2000,
    populations=60,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=[
        "log_abs(x) = log(abs(x) + 1f-8)",
        "sqrt_abs(x) = sqrt(abs(x))",
        "square(x) = x^2"
    ],
    complexity_of_constants=1,
    extra_sympy_mappings={
        "log_abs": lambda x: sp.log(sp.Abs(x) + 1e-8),
        "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
        "square": lambda x: x**2,
    },
    verbosity=0,
    progress=False,
    elementwise_loss="loss(prediction, target) = (prediction - target)^2",
)
model_zeta.fit(os_valid, zeta_valid, variable_names=["os"])

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print("\nBest equation for Settling Time")
print("Theoretical expectation: ~ 4 / (z * wn)")
print("Found: ", model_ts.sympy())

print("\n" + "-"*60)
print("\nBest equation for Damping Ratio (zeta) from Overshoot (os)")
print("Theoretical expectation: ~ -log(os) / sqrt(pi^2 + log(os)^2)")
print("Found: ", model_zeta.sympy())
print("\n" + "="*60)

print("\nPlotting results...")
# Lambdify the models for plotting
z_sym, wn_sym = sp.symbols('z wn')
ts_func = sp.lambdify((z_sym, wn_sym), model_ts.sympy(), 'numpy')

os_sym = sp.symbols('os')
zeta_func = sp.lambdify(os_sym,sp.simplify(model_zeta.sympy()), 'numpy')

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Settling Time vs Zeta (wn=1.0)
z_test = np.linspace(0.05, 0.95, 200)
wn_test = 1.0
ts_theo = 4.0 / (z_test * wn_test)

try:
    ts_fit = ts_func(z_test, wn_test)
    if isinstance(ts_fit, (int, float)):
        ts_fit = np.ones_like(z_test) * ts_fit
except Exception as e:
    ts_fit = np.zeros_like(z_test)
    print("Error evaluating ts model:", e)

axs[0].plot(z_test, ts_theo, label='Theoretical: 4/(z*wn)', color='blue', linestyle='--')
axs[0].plot(z_test, ts_fit, label='Fitted Model', color='red', alpha=0.7)
axs[0].set_title('Settling Time vs Damping Ratio (wn=1.0)')
axs[0].set_xlabel('Damping Ratio (zeta)')
axs[0].set_ylabel('Settling Time (s)')
axs[0].legend()
axs[0].grid(True)

# Plot 2: Zeta vs Overshoot
os_test = np.linspace(0.01, 0.95, 200)
zeta_theo = -np.log(os_test) / np.sqrt(np.pi**2 + np.log(os_test)**2)

try:
    zeta_fit = zeta_func(os_test)
    if isinstance(zeta_fit, (int, float)):
        zeta_fit = np.ones_like(os_test) * zeta_fit
except Exception as e:
    zeta_fit = np.zeros_like(os_test)
    print("Error evaluating zeta model:", e)

axs[1].plot(os_test, zeta_theo, label='Theoretical: -log(os)/sqrt(pi^2+log(os)^2)', color='blue', linestyle='--')
axs[1].plot(os_test, zeta_fit, label='Fitted Model', color='red', alpha=0.7)
axs[1].set_title('Damping Ratio vs Overshoot')
axs[1].set_xlabel('Overshoot (fraction)')
axs[1].set_ylabel('Damping Ratio (zeta)')
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.savefig("comparison_plot.png")
print("Plot saved as 'comparison_plot.png'")
plt.show()
