# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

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
REAL_C_QM = data['REAL_C_QM']
E_sym = data['E_sym']
M_EFF = data['M_EFF']

# --- Rango de cálculo (Ajusta estos parámetros) ---
# Rango de Posición (x) en nm
X_MIN, X_MAX = -ANCHO_L * 1.5, ANCHO_L * 2.5
N_X = 200

# Rango de Energía (E) en eV
E_MIN, E_MAX = 0.001, 1.0  # Desde casi cero hasta 1.0 eV
N_E = 300

X_grid = np.linspace(X_MIN, X_MAX, N_X)
E_grid = np.linspace(E_MIN, E_MAX, N_E)

# Inicializar la matriz de densidad de probabilidad
Prob_Density_Map = np.zeros((N_E, N_X))

print(f"V0 = {V0_VAL:.2f} eV. Calculando matriz de {N_E}x{N_X}...")

# ==============================================================================
# 2. Funciones de Cálculo de Onda (Reutilizadas)
# ==============================================================================

def get_coeffs_for_E(E_val):
    """Devuelve los coeficientes numéricos B, C, D, F."""
    if E_val < V0_VAL:
        B_func, C_func, D_func, F_func = (data['B_func_lt'], data['C_func_lt'], 
                                          data['D_func_lt'], data['F_func_lt'])
    else:
        B_func, C_func, D_func, F_func = (data['B_func_gt'], data['C_func_gt'], 
                                          data['D_func_lt'], data['F_func_gt'])
    
    try:
        B_val = B_func.subs(E_sym, E_val).evalf()
        C_val = C_func.subs(E_sym, E_val).evalf()
        D_val = D_func.subs(E_sym, E_val).evalf()
        F_val = F_func.subs(E_sym, E_val).evalf()
        return complex(B_val), complex(C_val), complex(D_val), complex(F_val)
    except:
        return 0, 0, 0, 0

# ==============================================================================
# 3. Bucle Principal: Llenar la Matriz de Densidad
# ==============================================================================

for i, E_val in enumerate(E_grid):
    B, C, D, F = get_coeffs_for_E(E_val)
    A = 1.0 
    E_gt_V0 = (E_val >= V0_VAL)

    # Cálculo de K y Q
    K = np.sqrt(REAL_C_QM * E_val)
    if E_gt_V0:
        K_prime = np.sqrt(REAL_C_QM * (E_val - V0_VAL))
        Q = 1j * K_prime
    else:
        Q = np.sqrt(REAL_C_QM * (V0_VAL - E_val))

    # Definición de la función de onda espacial para esta E
    def psi_x_func(x):
        if x <= 0:
            return A * np.exp(1j * K * x) + B * np.exp(-1j * K * x)
        elif x < ANCHO_L:
            return C * np.exp(Q * x) + D * np.exp(-Q * x)
        else:
            return F * np.exp(1j * K * x)

    # Calcular |psi|^2 para cada posición x
    psi_x_row = np.array([psi_x_func(x) for x in X_grid])
    Prob_Density_Map[i, :] = np.abs(psi_x_row)**2

for i in range(N_E):
    max_val = np.max(Prob_Density_Map[i, :])
    if max_val > 0:
        Prob_Density_Map[i, :] /= max_val

# ==============================================================================
# 5. GRAFICACIÓN DEL MAPA DE COLORES
# ==============================================================================

plt.figure(figsize=(9, 7))

# Usamos imshow. El parámetro aspect='auto' es importante.
# extent define los límites de los ejes x e y.
plt.imshow(Prob_Density_Map, 
           aspect='auto', 
           origin='lower', 
           extent=[X_MIN, X_MAX, E_MIN, E_MAX],
           cmap='jet')

# Dibuja la barrera de potencial V0 como una línea horizontal
plt.axhline(V0_VAL, color='white', linestyle='--', linewidth=1.5, label='Potencial $V_0$')

# Dibuja la ubicación de la barrera (x=0 y x=L)
plt.axvline(0, color='k', linestyle='-', linewidth=2.5)
plt.axvline(ANCHO_L, color='k', linestyle='-', linewidth=2.5)

# Añadir etiquetas y título
cbar = plt.colorbar(label='Densidad de Probabilidad Relativa $|\psi|^2$')
plt.xlabel("Posición $x$ (nm)")
plt.ylabel("Energía $E$ (eV)")
plt.title(f"Mapa de Densidad de Probabilidad $|\psi(x, E)|^2$ (V₀={V0_VAL:.2f} eV, L={ANCHO_L} nm)")

plt.show()