import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import TransferFunction, impulse
from math import factorial

# --- Configuração Inicial Comum ---
t = np.linspace(0, 5, 501)
a = 2.0
w = 5.0
n = 3

fig, axs = plt.subplots(3, 3, figsize=(18, 15))
fig.suptitle('Laboratório 4: Resposta ao Impulso vs. Função no Tempo (Python/SciPy)', fontsize=16)

# --- INÍCIO DOS CÁLCULOS POR ITEM ---

# Item 1.1: f(t) = t | F(s) = 1/s^2
num = [1]; den = [1, 0, 0]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = t
axs[0, 0].plot(t_out, y, 'b-', label='Resposta ao Impulso'); axs[0, 0].plot(t, f, 'r--', label='Função no Tempo')
axs[0, 0].set_title('Item 1.1: f(t) = t')

# Item 1.2: f(t) = (1 - e^(-at))/a | F(s) = 1 / (s^2 + as)
num = [1]; den = [1, a, 0]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = (1 - np.exp(-a * t)) / a
axs[0, 1].plot(t_out, y, 'b-', label='Impulso'); axs[0, 1].plot(t, f, 'r--', label='Função')
axs[0, 1].set_title('Item 1.2: f(t) = (1 - e^(-at))/a')

# Item 1.3: f(t) = sinh(at) | F(s) = a / (s^2 - a^2)
num = [a]; den = [1, 0, -a**2]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = np.sinh(a * t)
axs[0, 2].plot(t_out, y, 'b-', label='Impulso'); axs[0, 2].plot(t, f, 'r--', label='Função')
axs[0, 2].set_title('Item 1.3: f(t) = sinh(at)')

# Item 2.1: f(t) = t^(n-1) (t^2) | F(s) = 2! / s^3
num = [factorial(n - 1)]; den = [1] + [0] * n
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = t**(n - 1)
axs[1, 0].plot(t_out, y, 'b-', label='Impulso'); axs[1, 0].plot(t, f, 'r--', label='Função')
axs[1, 0].set_title(f'Item 2.1: f(t) = t^({n-1})')

# Item 2.2: f(t) = cos(wt) | F(s) = s / (s^2 + w^2)
num = [1, 0]; den = [1, 0, w**2]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = np.cos(w * t)
axs[1, 1].plot(t_out, y, 'b-', label='Impulso'); axs[1, 1].plot(t, f, 'r--', label='Função')
axs[1, 1].set_title('Item 2.2: f(t) = cos(wt)')

# Item 2.3: f(t) = e^(-at)sin(wt) | F(s) = w / (s^2 + 2as + a^2+w^2)
num = [w]; den = [1, 2 * a, a**2 + w**2]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = np.exp(-a * t) * np.sin(w * t)
axs[1, 2].plot(t_out, y, 'b-', label='Impulso'); axs[1, 2].plot(t, f, 'r--', label='Função')
axs[1, 2].set_title('Item 2.3: f(t) = e^(-at)sin(wt)')

# Item 3.1: f(t) = e^(-at) | F(s) = 1 / (s + a)
num = [1]; den = [1, a]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = np.exp(-a * t)
axs[2, 0].plot(t_out, y, 'b-', label='Impulso'); axs[2, 0].plot(t, f, 'r--', label='Função')
axs[2, 0].set_title('Item 3.1: f(t) = e^(-at)')

# Item 3.2: f(t) = t*e^(-at) | F(s) = 1 / (s^2 + 2as + a^2)
num = [1]; den = [1, 2 * a, a**2]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = t * np.exp(-a * t)
axs[2, 1].plot(t_out, y, 'b-', label='Impulso'); axs[2, 1].plot(t, f, 'r--', label='Função')
axs[2, 1].set_title('Item 3.2: f(t) = t*e^(-at)')

# Item 3.3: f(t) = e^(-at)cos(wt) | F(s) = (s+a) / (s^2 + 2as + a^2+w^2)
num = [1, a]; den = [1, 2 * a, a**2 + w**2]
sis = TransferFunction(num, den); t_out, y = impulse(sis, T=t)
f = np.exp(-a * t) * np.cos(w * t)
axs[2, 2].plot(t_out, y, 'b-', label='Impulso'); axs[2, 2].plot(t, f, 'r--', label='Função')
axs[2, 2].set_title('Item 3.3: f(t) = e^(-at)cos(wt)')

# --- Formatação Final do Gráfico ---
for ax_row in axs:
    for ax in ax_row:
        ax.set_xlabel('Tempo (s)')
        ax.set_ylabel('Amplitude')
        ax.legend()
        ax.grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.show()