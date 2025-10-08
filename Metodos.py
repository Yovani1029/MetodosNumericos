import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ==========================
#  FUNCIONES MATEMÁTICAS
# ==========================
def f(x):
    """Función base usada por los métodos de raíces"""
    return math.exp(-x) - x


# ==========================
#  MÉTODO DE BISECCIÓN
# ==========================
def biseccion(a, b, tol=1e-8, max_iter=100):
    if f(a) * f(b) >= 0:
        raise ValueError("f(a) y f(b) deben tener signos opuestos")

    resultados = []
    m_old = None

    for i in range(1, max_iter + 1):
        m = (a + b) / 2
        fa, fb, fm = f(a), f(b), f(m)
        error = None if m_old is None else abs(m - m_old)

        resultados.append([i, a, b, m, fa, fb, fm, error])

        if abs(fm) < tol or (b - a) / 2 < tol or (error is not None and error < tol):
            return m, resultados

        if fa * fm < 0:
            b = m
        else:
            a = m
        m_old = m

    return (a + b) / 2, resultados


# ==========================
#  MÉTODO DEL PUNTO FIJO
# ==========================
def punto_fijo(x0, tol=1e-8, max_iter=100):
    resultados = []
    for i in range(1, max_iter + 1):
        x1 = math.exp(-x0)
        error = abs(x1 - x0)
        resultados.append([i, x0, x1, error])
        if error < tol:
            return x1, resultados
        x0 = x1
    return x1, resultados


# ==========================
#  MÉTODOS DE ELIMINACIÓN
# ==========================
def eliminacion_gaussiana(A, b):
    A = A.astype(float)
    b = b.astype(float)
    n = len(b)
    for k in range(n - 1):
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
    return x


def gauss_jordan(A, b):
    A = A.astype(float)
    b = b.astype(float)
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)])

    for i in range(n):
        M[i] = M[i] / M[i, i]
        for j in range(n):
            if i != j:
                M[j] -= M[i] * M[j, i]
    x = M[:, -1]
    return x


# ==========================
#  MÉTODOS ITERATIVOS
# ==========================
def jacobi(A, b, x0, tol=1e-8, max_iter=100):
    A = np.array(A, float)
    b = np.array(b, float)
    x = np.array(x0, float)
    resultados = []

    for k in range(max_iter):
        x_new = np.zeros_like(x)
        for i in range(len(b)):
            s = sum(A[i, j] * x[j] for j in range(len(b)) if j != i)
            x_new[i] = (b[i] - s) / A[i, i]
        error = np.linalg.norm(x_new - x, np.inf)
        resultados.append([k + 1] + list(x_new) + [error])
        if error < tol:
            break
        x = x_new.copy()

    return x_new, resultados


def gauss_seidel(A, b, x0, tol=1e-8, max_iter=100):
    A = np.array(A, float)
    b = np.array(b, float)
    x = np.array(x0, float)
    resultados = []

    for k in range(max_iter):
        x_old = x.copy()
        for i in range(len(b)):
            s1 = sum(A[i, j] * x[j] for j in range(i))
            s2 = sum(A[i, j] * x_old[j] for j in range(i + 1, len(b)))
            x[i] = (b[i] - s1 - s2) / A[i, i]
        error = np.linalg.norm(x - x_old, np.inf)
        resultados.append([k + 1] + list(x) + [error])
        if error < tol:
            break

    return x, resultados


# ==========================
#  GRAFICAR FUNCIÓN f(x)
# ==========================
def graficar_funcion(raiz=None):
    x_vals = np.linspace(-3, 3, 200)
    y_vals = np.exp(-x_vals) - x_vals

    plt.figure(figsize=(8, 5))
    plt.axhline(0, color="black", linewidth=1)
    plt.axvline(0, color="black", linewidth=1)
    plt.plot(x_vals, y_vals, label="f(x) = e^(-x) - x")

    if raiz is not None:
        plt.scatter([raiz], [f(raiz)], color="red", zorder=5, label=f"Raíz ≈ {raiz:.6f}")

    plt.title("Gráfica de f(x)")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True)
    plt.legend()
    plt.show()


# ==========================
#  MENÚ PRINCIPAL
# ==========================
def menu():
    while True:
        print("\n===== MENÚ DE MÉTODOS NUMÉRICOS =====")
        print("1. Método de Bisección")
        print("2. Método del Punto Fijo")
        print("3. Eliminación Gaussiana")
        print("4. Gauss-Jordan")
        print("5. Método de Jacobi")
        print("6. Método de Gauss-Seidel")
        print("7. Graficar función f(x)")
        print("0. Salir")

        opcion = input("Seleccione una opción: ")

        if opcion == "1":
            a = float(input("Ingrese el valor de a: "))
            b = float(input("Ingrese el valor de b: "))
            raiz, tabla = biseccion(a, b)
            df = pd.DataFrame(tabla, columns=["Iter", "a", "b", "m", "f(a)", "f(b)", "f(m)", "Error"]).round(6)
            print(df.to_string(index=False))
            print(f"\nRaíz aproximada: {raiz:.6f}")
            graficar_funcion(raiz)

        elif opcion == "2":
            x0 = float(input("Ingrese el valor inicial x0: "))
            raiz, tabla = punto_fijo(x0)
            df = pd.DataFrame(tabla, columns=["Iter", "x0", "x1", "Error"]).round(6)
            print(df.to_string(index=False))
            print(f"\nRaíz aproximada: {raiz:.6f}")
            graficar_funcion(raiz)

        elif opcion == "3":
            A = np.array([[2 , 2], [3 , 2]], float)
            b = np.array([4 , 3], float)
            x = eliminacion_gaussiana(A, b)
            print(f"\nSolución por Eliminación Gaussiana:\n{x}")

        elif opcion == "4":
            A = np.array([[3, 2, -4], [2, 3, 3], [5, -3, 1]], float)
            b = np.array([3, 15, 14], float)
            x = gauss_jordan(A, b)
            print(f"\nSolución por Gauss-Jordan:\n{x}")

        elif opcion == "5":
            A = np.array([[10, -1, 2, 0], [-1, 11, -1, 3], [2, -1, 10, -1], [0, 3, -1, 8]], float)
            b = np.array([6, 25, -11, 15], float)
            x0 = np.zeros(len(b))
            x, tabla = jacobi(A, b, x0)
            df = pd.DataFrame(tabla, columns=["Iter"] + [f"x{i+1}" for i in range(len(b))] + ["Error"]).round(6)
            print(df.to_string(index=False))
            print(f"\nSolución aproximada: {x}")

        elif opcion == "6":
            A = np.array([[10, -1, 2, 0], [-1, 11, -1, 3], [2, -1, 10, -1], [0, 3, -1, 8]], float)
            b = np.array([6, 25, -11, 15], float)
            x0 = np.zeros(len(b))
            x, tabla = gauss_seidel(A, b, x0)
            df = pd.DataFrame(tabla, columns=["Iter"] + [f"x{i+1}" for i in range(len(b))] + ["Error"]).round(6)
            print(df.to_string(index=False))
            print(f"\nSolución aproximada: {x}")

        elif opcion == "7":
            graficar_funcion()

        elif opcion == "0":
            print("Saliendo del programa...")
            break

        else:
            print("Opción no válida. Intente de nuevo.")


if __name__ == "__main__":
    menu()
