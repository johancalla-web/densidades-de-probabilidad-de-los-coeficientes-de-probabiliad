# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from sympy import symbols, sqrt, exp, I 

# ==============================================================================
# 1. Carga de Datos y Parámetros
# ==============================================================================
nombre_archivo = 'datos_simulacion.pkl'
ruta_carga = os.path.join(os.getcwd(), nombre_archivo) 

print(f"Intentando cargar datos desde: {ruta_carga}")

try:
    with open(ruta_carga, 'rb') as file:
        data = pickle.load(file)
except FileNotFoundError:
    print(f"❌ Error: No se encontró el archivo '{nombre_archivo}'.")
    exit()

V0_VAL = data['V0_VAL']
ANCHO_L = data['ANCHO_L']
M_EFF = data['M_EFF']
REAL_C_QM = data['REAL_C_QM']
E_sym = data['E_sym']

# Definición de las energías a comparar
ENERGIES = {
    "E_MAYOR": 0.38, # E > V0 (Resonancia)
    "E_MENOR": 0.10  # E < V0 (Tunelamiento)
}

# ==============================================================================
# 2. Funciones de Ayuda
# ==============================================================================
def get_coeffs_for_E(E_val):
    """Devuelve los coeficientes numéricos B, C, D, F."""
    if E_val < V0_VAL:
        B_func, C_func, D_func, F_func = (data['B_func_lt'], data['C_func_lt'],data['D_func_lt'], data['F_func_lt'])
    else:
        B_func, C_func, D_func, F_func = (data['B_func_gt'], data['C_func_gt'],data['D_func_gt'], data['F_func_gt'])
    
    try:
        B_val = B_func.subs(E_sym, E_val).evalf()
        C_val = C_func.subs(E_sym, E_val).evalf()
        D_val = D_func.subs(E_sym, E_val).evalf()
        F_val = F_func.subs(E_sym, E_val).evalf()
        return complex(B_val), complex(C_val), complex(D_val), complex(F_val)
    except Exception as e:
        print(f"Error al evaluar coeficientes para E={E_val}: {e}")
        return 0, 0, 0, 0

def calculate_psi_data(E_val):
    """Calcula la función de onda y las constantes para una energía dada."""
    B, C, D, F = get_coeffs_for_E(E_val)
    A = 1.0 
    E_gt_V0 = (E_val >= V0_VAL)

    K = np.sqrt(REAL_C_QM * E_val)
    if E_gt_V0:
        K_prime = np.sqrt(REAL_C_QM * (E_val - V0_VAL))
        Q = 1j * K_prime
    else:
        Q = np.sqrt(REAL_C_QM * (V0_VAL - E_val))

    def psi_x_func(x):
        if x <= 0:
            return A * np.exp(1j * K * x) + B * np.exp(-1j * K * x)
        elif x < ANCHO_L:
            return C * np.exp(Q * x) + D * np.exp(-Q * x)
        else:
            return F * np.exp(1j * K * x)

    x_min, x_max = -ANCHO_L * 1.5, ANCHO_L * 2.5 
    x_range = np.linspace(x_min, x_max, 1000)
    psi_x = np.array([psi_x_func(x) for x in x_range])
    
    return x_range, psi_x

# ==============================================================================
# 3. GENERACIÓN DE SUBPLOTS
# ==============================================================================

# Crear una figura y dos ejes (2 filas, 1 columna)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
fig.suptitle(f"Comparación de Función de Onda en Barrera ($L={ANCHO_L}$ nm, $m^*={M_EFF}m_e$)", fontsize=14)

# --- FUNCIÓN PARA DIBUJAR EN UN EJE DADO ---
def draw_plot(ax, E_val, title):
    x_range, psi_x = calculate_psi_data(E_val)
    
    # 1. Potencial V(x) y Energía E
    V_x = np.where((x_range >= 0) & (x_range <= ANCHO_L), V0_VAL, 0)
    ax.plot(x_range, V_x, 'k-', linewidth=3, label='Potencial $V(x)$')
    ax.fill_between(x_range, 0, V_x, where=(V_x > 0), color='grey', alpha=0.3)
    ax.axhline(E_val, color='blue', linestyle='--', label=f'Energía $E = {E_val:.2f}$ eV')

    # 2. Densidad de Probabilidad |psi|^2
    max_prob = np.max(np.abs(psi_x)**2)
    scale = V0_VAL * 0.8 / max_prob if max_prob > 0 else 1.0
    prob_density = scale * np.abs(psi_x)**2

    ax.plot(x_range, prob_density, 'red', linewidth=2, label='$|\psi(x)|^2$')
    
    # 3. Parte Real de psi
    offset = V0_VAL * 0.1 
    ax.plot(x_range, offset + scale * psi_x.real, 'red', linestyle=':', alpha=0.6, label='Re($\psi(x)$) (desplazado)')

    # Configuración del Eje
    ax.set_title(title, fontsize=12)
    ax.set_ylim(0, V0_VAL * 1.5)
    ax.grid(True)
    ax.set_ylabel("V / Probabilidad Escalda")

# --- GRAFICAR CASO 1: E > V0 ---
draw_plot(ax1, ENERGIES["E_MAYOR"],f"A) Resonancia: E > V₀ ({ENERGIES['E_MAYOR']:.2f} eV)")

# --- GRAFICAR CASO 2: E < V0 ---
draw_plot(ax2, ENERGIES["E_MENOR"],f"B) Tunelamiento: E < V₀ ({ENERGIES['E_MENOR']:.2f} eV)")


# Configuración final de la figura
ax1.legend(loc='upper right')
ax2.set_xlabel("Posición $x$ (nm)")
fig.tight_layout(rect=[0, 0, 1, 0.98]) # Ajusta el layout para no cortar el título
plt.show()