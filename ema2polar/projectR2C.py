import sympy as sp

# Définir les variables complexes
a_re, a_im, b_re, b_im = sp.symbols('a_re a_im b_re b_im', real=True)

# Exemple : trois points sources réels
z1r = 1 + 0j
z2r = 0 + 1j
z3r = -1 + 0j

# Cibles sur le cercle unité (angles bien répartis)
z1c = sp.exp(sp.I * sp.pi / 3)
z2c = sp.exp(sp.I * sp.pi)
z3c = sp.exp(sp.I * 5 * sp.pi / 3)

# Transformation affine : f(z) = A*z + B
A = a_re + sp.I * a_im
B = b_re + sp.I * b_im

# Créer les équations complexes f(z_k) = z_k^c
eqs = []
for zr, zc in zip([z1r, z2r, z3r], [z1c, z2c, z3c]):
    fz = A * zr + B
    diff = sp.expand_complex(fz - zc)
    re, im = diff.as_real_imag()
    eqs += [sp.Eq(re, 0), sp.Eq(im, 0)]

# Résolution
sols = sp.solve(eqs, (a_re, a_im, b_re, b_im), dict=True)
if not sols:
    raise ValueError("Aucune solution trouvée pour le système.")

# Affichage
sol = sols[0]
A_sol = sol[a_re] + sp.I * sol[a_im]
B_sol = sol[b_re] + sp.I * sol[b_im]

print(f"A = {A_sol.evalf()}")
print(f"B = {B_sol.evalf()}")
