import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, pinv

clicked_points = []

def draw_ellipse_from_three_points_direct(p1, p2, p3, theta):

     # lg = len(theta) - 1
    # nb = 2  # dimension du plan (x, y)

    # cx1 = np.random.rand(nb, 3) # a definir à partir de p1, p2, p3
    cx1=np.zeros((2, 3))
    cx1[:,0] = p1
    cx1[:,1] = p2
    cx1[:,2] = p3
    # Méthode directe
    dc1 = ((cx1[0, 0] + cx1[0, 2]) - 2 * cx1[0, 1]) / 3
    dc2 = ((cx1[1, 0] + cx1[1, 2]) - 2 * cx1[1, 1]) / 3
    ds1 = 2 * np.sin(np.pi / 3) * (cx1[0, 0] - cx1[0, 2]) / 3
    ds2 = 2 * np.sin(np.pi / 3) * (cx1[1, 0] - cx1[1, 2]) / 3

    SD4 = np.zeros((len(theta),2))

    for k1, th in enumerate(theta):
        d1 = np.mean(cx1[0, :]) + dc1 * np.cos(th) + ds1 * np.sin(th)
        d2 = np.mean(cx1[1, :]) + dc2 * np.cos(th) + ds2 * np.sin(th)
        SD4[k1, :] = [d1, d2]

    return SD4

    # Affichage
    # plt.plot(SD4[0, :], SD4[1, :], 'r-', label="Méthode directe")
    # plt.plot(cx1[0, :], cx1[1, :], 'ko', label="Points initiaux")
    # plt.plot(cx1[0, 0], cx1[1, 0], 'k+')

    # plt.axis('square')
    # plt.xlim(-0.5, 1.5)
    # plt.ylim(-0.5, 1.5)
    # plt.xlabel('Cx1')
    # plt.ylabel('Cx2')
    # plt.title('Ellipse passant par 3 points aléatoires')
    # plt.legend()
    # plt.show()
    # plt.clf()

def r2_to_complex_transform(p1, p2, p3):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    h = (x1 + x2 + x3) / 3
    k = (y1 + y2 + y3) / 3

    U1, V1 = x1 - h, y1 - k
    U2, V2 = x2 - h, y2 - k
    U3, V3 = x3 - h, y3 - k

    a2 = U2**2 + V2**2
    a = np.sqrt(a2)
    b2 = (4 / 3) * (U1**2 + V1**2 - (1 / 4) * a2)
    if b2 <= 0:
        raise ValueError("Invalid ellipse: b² ≤ 0")
    b = np.sqrt(b2)

    denom = U1**2 + V1**2
    cos_alpha = (U1 * (a / 2) + V1 * (b * np.sqrt(3) / 2)) / denom
    sin_alpha = (V1 * (a / 2) - U1 * (b * np.sqrt(3) / 2)) / denom

    def transform(x, y):
        X = x - h
        Y = y - k
        real = (X * cos_alpha + Y * sin_alpha) / a
        imag = (-X * sin_alpha + Y * cos_alpha) / b
        return complex(real, imag)

    return transform

def triangle_orientation(p1, p2, p3):
    """Retourne un scalaire >0 si CCW, <0 si CW"""
    mat = np.array([
        [p1[0], p1[1], 1],
        [p2[0], p2[1], 1],
        [p3[0], p3[1], 1]
    ])
    return np.linalg.det(mat)

def r2_to_complex_transform_direct(p1, p2, p3):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    h = (x1 + x2 + x3) / 3
    k = (y1 + y2 + y3) / 3

    cx1r=np.zeros((2, 3))
    cx1r[:,0] = x1 - h, y1 - k
    cx1r[:,1] = x2 - h, y2 - k
    cx1r[:,2] = x3 - h, y3 - k
    
    # 2. Vérifier si les points sont CCW
    ori = triangle_orientation(cx1r[:,0], cx1r[:,1], cx1r[:,2])
    if ori < 0:
    # Inverser l’ordre cela n'impacte que le sens de rotation de transform
        cx1r = cx1r[:, [0, 2, 1]]
 
    # Mise à l'échelle
    M = np.sqrt(2/3) * cx1r

    # SVD : M = U @ S @ Vh  (où Vh = V.T)
    Ur, S, Vh = svd(M)  # S est un vecteur (valeurs singulières)

    # On forme la matrice diagonale des valeurs singulières
    Dr = np.diag(S)

    # Pseudoinverse de Dr puis multiplication par Ur.T
    iM = pinv(Dr) @ Ur.T

    icx1r = iM @ cx1r
    phi1 = np.angle(icx1r[0, 0] + 1j * icx1r[1, 0])
    arot = (np.pi / 3) - phi1
    R = np.array([[np.cos(arot), -np.sin(arot)],
               [np.sin(arot),  np.cos(arot)]])
          
    def transform(x, y):
        X = x - h
        Y = y - k
        real, imag = R @ iM @ np.array([X, Y])  # 
        return complex(real, imag)

    return transform, ori
    
def r2_to_unit_circle_affine(p1, p2, p3):
    """
    Crée une transformation affine complexe envoyant trois points du plan réel
    sur trois points du cercle unité à des phases données.
    """

    # Points réels en entrée
    z1_r = complex(*p1)
    z2_r = complex(*p2)
    z3_r = complex(*p3)

    # Cibles sur le cercle unité
    z1_c = np.exp(1j * np.pi / 3)
    z2_c = np.exp(1j * np.pi)
    z3_c = np.exp(1j * 5 * np.pi / 3)

    # Résoudre le système affine : trouver A et B tels que :
    # A * z1_r + B = z1_c
    # A * z2_r + B = z2_c
    # A * z3_r + B = z3_c

    # Matrice et second membre
    M = np.array([
        [z1_r, 1],
        [z2_r, 1],
        [z3_r, 1]
    ], dtype=complex)

    b = np.array([z1_c, z2_c, z3_c], dtype=complex)

    # Résolution du système
    A, B = np.linalg.lstsq(M, b, rcond=None)[0]

    def transform(x, y):
        z = complex(x, y)
        return A * z + B

    return transform
    
def draw_ellipse_from_three_points(p1, p2, p3):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    h = (x1 + x2 + x3) / 3
    k = (y1 + y2 + y3) / 3

    U1, V1 = x1 - h, y1 - k
    U2, V2 = x2 - h, y2 - k

    a2 = U2**2 + V2**2
    a = np.sqrt(a2)
    b2 = (4 / 3) * (U1**2 + V1**2 - (1 / 4) * a2)
    if b2 <= 0:
        print("Ellipse non définie : b² <= 0")
        return
    b = np.sqrt(b2)

    denom = U1**2 + V1**2
    cos_alpha = (U1 * (a / 2) + V1 * (b * np.sqrt(3) / 2)) / denom
    sin_alpha = (V1 * (a / 2) - U1 * (b * np.sqrt(3) / 2)) / denom

    R = np.array([[cos_alpha, -sin_alpha], [sin_alpha, cos_alpha]])
 
    theta = np.linspace(0, 2 * np.pi, 200)
    x_unit = np.cos(theta)
    y_unit = np.sin(theta)
    ellipse_points = np.stack([a * x_unit, b * y_unit], axis=0)
    rotated = R @ ellipse_points
    rotated[0, :] += h
    rotated[1, :] += k

    plt.plot(rotated[0, :], rotated[1, :], 'b--', linewidth=2, label='Ellipse')
    # ax.legend()
    return rotated.T


def rhotheta2rgb(v, phase):
    phase = np.mod(phase, 2 * np.pi)
    Ti = int(np.floor(phase * 3 / np.pi)) % 6
    f = phase * 3 / np.pi - int(np.floor(phase * 3 / np.pi))
    m = v * (1 - f)
    n = v * f

    if Ti == 1:
        r, g, b = v, n, 0
    elif Ti == 2:
        r, g, b = m, v, 0
    elif Ti == 3:
        r, g, b = 0, v, n
    elif Ti == 4:
        r, g, b = 0, m, v
    elif Ti == 5:
        r, g, b = n, 0, v
    else:  # Ti == 0
        r, g, b = v, 0, m

    return np.array([r, g, b])

# 1. Base: 3 non-aligned points defining the ellipse
# p1 = (-1, np.sqrt(3)/2)
# p2 = (2, 1)
# p3 = (-1, -np.sqrt(3)/2)
p1 = (np.random.rand(), np.random.rand())
p2 = (np.random.rand(), np.random.rand())
p3 = (np.random.rand(), np.random.rand())

# Generate transformation function - différentes versions
transform, ori = r2_to_complex_transform_direct(p1, p2, p3)
# transform = r2_to_unit_circle_affine(p1, p2, p3)

# # 2. Generate elliptical Gaussian cloud
# np.random.seed(0)
# mean = np.array([(p1[0] + p2[0] + p3[0])/3, (p1[1] + p2[1] + p3[1])/3])
# cov = np.array([[4, 1.5], [1.5, 1]])  # elliptical shape
# points = np.random.multivariate_normal(mean, cov, 500)


# 4. Plot original cloud
plt.figure(figsize=(14, 6))

pastheta = np.pi / 320
theta = np.arange(0, 2 * np.pi + pastheta, pastheta)

SDcol = []
for k1 in range(len(theta)):
    colrgb = rhotheta2rgb(1, theta[k1])
    SDcol.append(colrgb)
SDcol = np.array(SDcol)

plt.subplot(1, 2, 1)
pts = [p1, p2, p3]
x_vals = [p[0] for p in pts]
y_vals = [p[1] for p in pts]

# Couleurs associées
colors = ['red', 'green', 'blue']
plt.scatter(x_vals, y_vals, c=colors, s=60, alpha=0.6)

points = draw_ellipse_from_three_points_direct(p1, p2, p3, theta)
# points = draw_ellipse_from_three_points(p1, p2, p3)
for k1 in range(points.shape[0]):
    plt.plot(points[k1, 0], points[k1, 1], marker='.', color=SDcol[k1,:], markersize=8)

# plt.scatter(points[0, :], points[1, :], alpha=0.6, s=10, color='blue')
plt.plot(*zip(p1, p2, p3, p1), 'r-')
plt.axis('equal')


# 5. Plot transformed points in polar coordinates
plt.subplot(1, 2, 2, projection='polar')
z_points = np.array([transform(x, y) for x, y in points])
magnitudes = np.abs(z_points)
angles = np.angle(z_points)
# plt.scatter(angles, magnitudes, alpha=0.5, s=10, color='green')
for k1 in range(angles.shape[0]):
    plt.plot(angles[k1], magnitudes[k1], marker='.', color=SDcol[k1,:], markersize=8)


# Transformation des points originaux
points_orig = [p1, p2, p3]
z_points_orig = np.array([transform(x, y) for x, y in points_orig])
magnitudes_orig = np.abs(z_points_orig)
angles_orig = np.angle(z_points_orig)

colors = ['red', 'green', 'blue']
if ori < 0:
    colors = ['red', 'blue', 'green']
plt.scatter(angles_orig, magnitudes_orig, alpha=1, s=60, c=colors)



plt.title('Transformed Points in Polar Coordinates')

plt.tight_layout()
plt.show()

# def onclick(event):
    # if event.inaxes:
        # x, y = event.xdata, event.ydata
        # print(f"Point cliqué : ({x:.2f}, {y:.2f})")
        # clicked_points.append((x, y))
        # ax.plot(x, y, 'ro')
        # plt.draw()
        # if len(clicked_points) % 3 == 0:
            # p1, p2, p3 = clicked_points[-3:]
            # draw_ellipse_from_three_points(p1, p2, p3, ax)
            # draw_ellipse_from_three_points_direct(p1, p2, p3, ax)
 

# # Exemple : on affiche une courbe de fond pour cliquer dessus
# fig, ax = plt.subplots(subplot_kw={'aspect': 'equal', 'xlim': (-1, 1), 'ylim': (-1, 1)})
# # x_curve = np.linspace(-3, 3, 100)
# # y_curve = np.sin(x_curve)
# # ax.plot(x_curve, y_curve, label="Courbe de fond")
# ax.set_title("Cliquez 3 points pour tracer une ellipse")
# cid = fig.canvas.mpl_connect('button_press_event', onclick)
# plt.grid(True)
# plt.show()

# print("Points cliqués :", clicked_points)
