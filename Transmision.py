# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from sympy import (symbols, exp, I, sqrt, Matrix, simplify, conjugate, Eq)
import pickle

# ==============================================================================
# 1. DEFINICIÓN SIMBÓLICA (C_QM representa 2m/hbar^2)
# ==============================================================================
def build_T_expr(is_E_gt_V0):
    V0, E = symbols('V0 E', positive=True)
    C_QM = symbols('C_QM', positive=True) 
    a, b = symbols('a b', real=True)
    A, B, C, D, F, G = symbols('A B C D F G')

    K = sqrt(C_QM * E)

    if is_E_gt_V0:
        # Caso E > V0: K_prime es número de onda real, Q_param es imaginario
        K_prime = sqrt(C_QM * (E - V0))
        Q_param = I * K_prime 
    else:
        # Caso E < V0: Q_param es coeficiente de decaimiento real
        Q_param = sqrt(C_QM * (V0 - E))

    x = symbols('x', real=True)
    psi1 = A*exp(I*K*x) + B*exp(-I*K*x)
    psi2 = C*exp(Q_param*x) + D*exp(-Q_param*x)
    psi3 = F*exp(I*K*x) + G*exp(-I*K*x)
    
    # Condiciones de frontera (continuidad de psi y d(psi)/dx)
    psi1p = psi1.diff(x); psi2p = psi2.diff(x); psi3p = psi3.diff(x)
    eq1 = Eq( psi1.subs(x, a), psi2.subs(x, a) )
    eq2 = Eq( psi1p.subs(x, a), psi2p.subs(x, a) )
    eq3 = Eq( psi2.subs(x, b), psi3.subs(x, b) )
    eq4 = Eq( psi2p.subs(x, b), psi3p.subs(x, b) )
    
    # Condiciones físicas (A=1, G=0)
    subs_phys = {A: 1, G: 0}
    eqs = [eq1.subs(subs_phys), eq2.subs(subs_phys), eq3.subs(subs_phys), eq4.subs(subs_phys)]
    
    # Resolver sistema para B, C, D, F
    unknowns = [B, C, D, F]
    lin_eqs = [(e.lhs - e.rhs).expand() for e in eqs]
    M = Matrix([[expr.coeff(var, 1) for var in unknowns] for expr in lin_eqs])
    rhs = -Matrix([expr.subs({B: 0, C: 0, D: 0, F: 0}) for expr in lin_eqs])
    sol = M.LUsolve(rhs) # sol = [B_expr, C_expr, D_expr, F_expr]
    
    t_expr = simplify(sol[3]) # F es el cuarto elemento
    T_expr = simplify(t_expr * conjugate(t_expr))

    # ⭐️ CORRECCIÓN CLAVE: Devolver T, los 4 coeficientes y los símbolos
    return T_expr, sol[0], sol[1], sol[2], sol[3], (C_QM, V0, E, a, b)

# ==============================================================================
# 2. CONFIGURACIÓN FÍSICA Y SUSTITUCIÓN DE COEFICIENTES
# ==============================================================================
print("Generando fórmulas...")

# ⭐️ CORRECCIÓN CLAVE: Extraer B, C, D, F simbólicos del retorno
T_expr_lt, B_expr_lt, C_expr_lt, D_expr_lt, F_expr_lt, syms = build_T_expr(is_E_gt_V0=False)
T_expr_gt, B_expr_gt, C_expr_gt, D_expr_gt, F_expr_gt, syms = build_T_expr(is_E_gt_V0=True)

C_QM_sym, V0_sym, E_sym, a_sym, b_sym = syms

M_EFF = 0.250 # Masa efectiva (ajustado para GaAs/AlGaAs) 
BASE_C_QM = 26.246 
REAL_C_QM = BASE_C_QM * M_EFF

# --- PARÁMETROS GEOMÉTRICOS ---
V0_VAL = 0.23    
ANCHO_L = 6.0      
a_pos = 0.0
b_pos = ANCHO_L

params = {
    C_QM_sym: REAL_C_QM,
    V0_sym: V0_VAL,
    a_sym: a_pos,
    b_sym: b_pos
}

# Sustitución de T
T_func_lt = T_expr_lt.subs(params)
T_func_gt = T_expr_gt.subs(params)

# ⭐️ CORRECCIÓN CLAVE: Sustituir los COEFICIENTES (para que solo dependan de E)
# Coeficientes para E < V0
B_func_lt = B_expr_lt.subs(params)
C_func_lt = C_expr_lt.subs(params)
D_func_lt = D_expr_lt.subs(params)
F_func_lt = F_expr_lt.subs(params)

# Coeficientes para E > V0
B_func_gt = B_expr_gt.subs(params)
C_func_gt = C_expr_gt.subs(params)
D_func_gt = D_expr_gt.subs(params)
F_func_gt = F_expr_gt.subs(params)


def T_num_unified(E_val):
    if E_val <= 0: return 0.0
    if abs(E_val - V0_VAL) < 1e-5: return 1.0
    
    if E_val < V0_VAL:
        val = T_func_lt.subs(E_sym, E_val).evalf()
    else:
        val = T_func_gt.subs(E_sym, E_val).evalf()
        
    try:
        return float(abs(complex(val)))
    except:
        return 0.0

# ==============================================================================
# 3. GUARDAR DATOS PARA EL SEGUNDO SCRIPT (PLOT DE PSI)
# ==============================================================================

datos_para_guardar = {
    # Constantes físicas y geométricas
    'V0_VAL': V0_VAL,
    'ANCHO_L': ANCHO_L,
    'M_EFF': M_EFF,
    'BASE_C_QM': BASE_C_QM,
    'REAL_C_QM': REAL_C_QM,
    
    # Expresiones de los coeficientes (Funciones que solo dependen de E)
    'B_func_lt': B_func_lt,
    'C_func_lt': C_func_lt,
    'D_func_lt': D_func_lt,
    'F_func_lt': F_func_lt,
    
    'B_func_gt': B_func_gt,
    'C_func_gt': C_func_gt,
    'D_func_gt': D_func_gt,
    'F_func_gt': F_func_gt,
    
    'E_sym': E_sym, 
}

nombre_archivo = 'datos_simulacion.pkl'
with open(nombre_archivo, 'wb') as file:
    pickle.dump(datos_para_guardar, file)

print(f"\n✅ Datos de simulación guardados en '{nombre_archivo}'.")

# ==============================================================================
# 4. GRAFICACIÓN T(E) (Opcional en este archivo)
# ==============================================================================
print(f"Calculando T(E) para ancho L={ANCHO_L} nm y Masa Efectiva m*={M_EFF} me")
Es = np.linspace(0.001, 1.0, 500)
Ts = [T_num_unified(Ei) for Ei in Es]

plt.figure(figsize=(8, 5))
plt.plot(Es, Ts, color='navy', linewidth=2, label=f'L={ANCHO_L}nm, m*={M_EFF}')
plt.axvline(x=V0_VAL, color='red', linestyle='--', alpha=0.5, label='V0')
plt.hlines(1.0, 0, 1.0, colors='gray', linestyles=':', linewidth=1)
plt.xlabel("Energía E (eV)")
plt.ylabel("Transmisión T")
plt.title(f"Barrera Rectangular (m* = {M_EFF} $m_e$)")
plt.legend()
plt.grid(True)
plt.show()